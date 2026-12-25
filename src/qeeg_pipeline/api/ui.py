"""Web UI + run-oriented API (``/``, ``/api/*``) layered on the stage endpoints.

Kept free of torch/MNE imports: ``register_ui`` receives the pipeline callables from ``create_app`` so it can be
tested with stubs as well as with the real app.

Runs (D-027): ``POST /api/analyze`` (multipart upload) and ``POST /api/analyze_path`` (server path) run the chain
predict -> recommend -> report. ``mode=async`` (upload form field) or ``?wait=false`` returns 202 at once and the
run executes in a bounded worker pool (``api.max_concurrent_runs``); the record shows the real stage
(``load_model``, ``preprocess``, ``features``, ``model``, ``recommendation``, ``report``) with timings, and
``POST /api/runs/{id}/cancel`` stops it at the next stage boundary. The synchronous form stays for n8n, the
watch-folder runner and scripts.

Privacy (D-028): an upload is stored under a random name (the original file name is never stored or logged), its
SHA-256 and size are recorded, a pseudonymous subject id (``subj-<hash>``) is used when none is given, and the
upload and the run's working files are deleted after the run unless ``api.keep_uploads``. Run records live in
``<work_dir>/runs/<run_id>.json`` (bounded by ``api.max_runs``) and carry the provenance the audit view shows:
operator (``X-Operator`` header or form field, pseudonymous), checkpoint and its SHA-256, config / preprocessing /
feature / montage hashes, knowledge-base status and hash.

Optional shared-secret auth: set ``QEEG_API_KEY`` and send ``X-API-Key`` (the UI asks for it; ``/``, ``/health``
and ``/static/*`` stay public). The watermark, synthetic flag and treatment text always come from the server.
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import ValidationError

from qeeg_pipeline.api.signals import prune_excerpts, save_run_excerpt

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
_PUBLIC = ("/", "/health", "/ready", "/static/", "/favicon.ico")
_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store", "Cross-Origin-Opener-Policy": "same-origin",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()"}
_CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "frame-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
# The report is a self-contained page: inline style and data images only, no scripts, nothing loaded from anywhere. It is
# served with its own policy because a frame filled by script would inherit the app's style-src and lose all formatting.
_REPORT_CSP = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'"
_STATIC_NAME = re.compile(r"^[a-z0-9_-]+\.(js|mjs|css|svg)$")
_FIGURE_NAME = re.compile(r"^fig_[a-z0-9_]+\.png$")
_ID_OK = set("0123456789abcdef")
RUN_ID_HEX_CHARS = 12          # uuid4 prefix; 48 bits - collisions are negligible for a run log  # not-a-channel-count
_RUN_ID_MAX_LEN = 2 * RUN_ID_HEX_CHARS
STAGES = ["load_model", "validate", "filter", "artifacts", "epochs", "features", "model", "recommendation", "report"]
CONFIDENCE_NOTE = "Model confidence is the classifier's probability for the predicted subtype. It is not clinical certainty."
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pseudonym(value: str | None, fallback: str) -> str:
    """Operator / subject pseudonym in the API's safe-name form; ``fallback`` if empty."""
    s = _SAFE.sub("_", value or "").strip("._-")[:64]
    return s if s and s[0].isalnum() and ".." not in s else fallback


def _runs_dir(state: Any) -> Path:
    d = Path(state.work_dir) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


_IO_TRIES, _IO_WAIT_S = 50, 0.02       # Windows refuses to replace a file another thread has open; it clears quickly


def _retry(fn: Callable[[], Any]) -> Any:
    for attempt in range(_IO_TRIES):
        try:
            return fn()
        except (PermissionError, json.JSONDecodeError):
            if attempt == _IO_TRIES - 1:
                raise
            time.sleep(_IO_WAIT_S)
    return None


def _save_run(state: Any, rec: dict[str, Any], max_runs: int | None = None) -> None:
    d = _runs_dir(state)
    tmp = d / f"{rec['run_id']}.{uuid.uuid4().hex[:6]}.tmp"      # one temp file per write: concurrent writers never share it
    tmp.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    try:
        _retry(lambda: tmp.replace(d / f"{rec['run_id']}.json"))
    finally:
        tmp.unlink(missing_ok=True)
    if max_runs:
        prune_runs(d, max_runs)


def _mtime(q: Path) -> float:
    try:
        return q.stat().st_mtime
    except OSError:                         # pruned or replaced between glob and stat
        return 0.0


def prune_runs(d: Path, max_runs: int) -> int:
    """Keep the newest ``max_runs`` records (by modification time)."""
    files = sorted(d.glob("*.json"), key=_mtime)
    excess = files[: max(0, len(files) - max_runs)]
    for p in excess:
        try:
            p.unlink()
        except OSError:
            pass
    return len(excess)


def _load_run(state: Any, run_id: str) -> dict[str, Any]:
    if not run_id or len(run_id) > _RUN_ID_MAX_LEN or not set(run_id) <= _ID_OK:
        raise HTTPException(400, "invalid run id")
    p = _runs_dir(state) / f"{run_id}.json"
    if not p.is_file():
        raise HTTPException(404, "run not found")
    return _retry(lambda: json.loads(p.read_text(encoding="utf-8")))


def _summary(r: dict[str, Any]) -> dict[str, Any]:
    pred, rec = r.get("prediction") or {}, r.get("recommendation") or {}
    return {"run_id": r["run_id"], "created_at": r["created_at"], "finished_at": r.get("finished_at"), "status": r["status"],
            "stage": r.get("stage"), "source": r.get("source"), "operator": r.get("operator"),
            "subject_id": pred.get("subject_id") or r.get("subject_id"),
            "predicted_subtype": pred.get("predicted_subtype"), "biotype_label": rec.get("biotype_label"),
            "model_confidence": pred.get("model_confidence"), "synthetic": pred.get("synthetic"),
            "watermarked": (r.get("report") or {}).get("watermarked"), "watermark": rec.get("watermark"),
            "low_confidence_flag": rec.get("low_confidence_flag"), "task_dependent": rec.get("task_dependent"),
            "qc_status": (pred.get("qc") or {}).get("status"),
            "total_s": (r.get("timing_s") or {}).get("total"), "error": r.get("error"), "mode": rec.get("mode"),
            "clinical": r.get("clinical")}


def _audit_row(r: dict[str, Any]) -> dict[str, Any]:
    prov = r.get("provenance") or {}
    return {"run_id": r["run_id"], "created_at": r["created_at"], "finished_at": r.get("finished_at"), "status": r["status"],
            "operator": r.get("operator"), "source": r.get("source"), "subject_id": (r.get("prediction") or {}).get("subject_id")
            or r.get("subject_id"), "input_sha256": (r.get("input") or {}).get("sha256"),
            "predicted_subtype": (r.get("prediction") or {}).get("predicted_subtype"), **prov}


SCALE_LIMITS = {"ham_a_total": ("HAM-A", 56), "madrs_total": ("MADRS", 60)}


def clinical_scales(values: dict[str, Any]) -> list[dict[str, Any]]:
    """Rating scales entered for a run -> report rows; out-of-range or non-integer totals are refused (422)."""
    out = []
    for key, (title, hi) in SCALE_LIMITS.items():
        v = values.get(key)
        if v is None or v == "":
            continue
        try:
            n = int(str(v).strip())
        except ValueError:
            raise HTTPException(422, f"{title} total must be a whole number 0-{hi}") from None
        if not 0 <= n <= hi or str(v).strip().lstrip("+") != str(n):
            raise HTTPException(422, f"{title} total must be a whole number 0-{hi}")
        out.append({"key": key, "title": title, "value": n, "max": hi})
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bundle_dir(state: Any, cfg: Any) -> Path | None:
    """The experiment bundle to show: api.results_dir, else the run folder of the served checkpoint."""
    cand = []
    if getattr(cfg.api, "results_dir", None):
        cand.append(Path(cfg.resolve(cfg.api.results_dir)))
    if getattr(state, "checkpoint", None):
        cand.append(Path(state.checkpoint).parent)
    for c in cand:
        if (c / "bundle.json").is_file():
            return c
    return None


def register_ui(app: FastAPI, state: Any, *, cfg: Any, montage: Any, request_model: type,
                predict: Callable, recommend: Callable, report: Callable, errors: Callable) -> None:
    api_key = os.environ.get("QEEG_API_KEY") or None
    max_runs = int(getattr(cfg.api, "max_runs", 0) or 0) or None
    keep_uploads = bool(getattr(cfg.api, "keep_uploads", False))
    pool = ThreadPoolExecutor(max_workers=int(getattr(cfg.api, "max_concurrent_runs", 1) or 1), thread_name_prefix="qeeg-run")
    active: dict[str, dict[str, Any]] = {}          # run_id -> {"cancel": Event, "future": Future}
    staged_predict = {"progress", "work"} <= set(inspect.signature(predict).parameters)
    lock = threading.Lock()
    # back-pressure: analyses are CPU-bound, so beyond this many waiting or running ones a new upload is refused early
    max_queued = int(os.environ.get("QEEG_MAX_QUEUED", "16"))
    app.add_middleware(GZipMiddleware, minimum_size=1024)      # JSON and assets travel about 4-8x smaller

    @app.middleware("http")
    async def _security(request: Request, call_next):  # noqa: ANN001
        path = request.url.path
        public = any(path == p or (p.endswith("/") and p != "/" and path.startswith(p)) for p in _PUBLIC)
        if api_key and not public and not hmac.compare_digest(request.headers.get("x-api-key", ""), api_key):
            return JSONResponse({"detail": "missing or invalid X-API-Key"}, status_code=401, headers=_HEADERS)
        if (request.method == "POST" and (path.startswith("/api/analyze") or path.endswith("/analyze"))
                and len(active) >= max_queued):                    # decided before the upload body is read
            return JSONResponse({"detail": "the analysis queue is full; try again shortly"}, status_code=503,
                                headers=_HEADERS | {"Retry-After": "30"})
        resp = await call_next(request)
        for k, v in _HEADERS.items():
            resp.headers.setdefault(k, v)
        if path == "/" or path.startswith("/static/"):
            resp.headers.setdefault("Content-Security-Policy", _CSP)
        return resp

    def _stage(rec: dict[str, Any], name: str) -> None:
        """Close the current stage and open ``name``; persist so the UI can poll it."""
        now = time.perf_counter()
        for st in rec["stages"]:
            if st["status"] == "running":
                st.update(status="done", seconds=round(now - st.pop("_t0"), 3))
        nxt = next((st for st in rec["stages"] if st["name"] == name), None)
        if nxt is not None:
            nxt.update(status="running", _t0=now)
        rec.update(status="running", stage=name)
        snap = {**rec, "stages": [{k: v for k, v in st.items() if k != "_t0"} for st in rec["stages"]]}
        with lock:
            if rec["run_id"] in active:
                active[rec["run_id"]]["snapshot"] = snap
        _save_run(state, snap, None)

    def _finish(rec: dict[str, Any], status: str, error: dict[str, Any] | None = None) -> None:
        now = time.perf_counter()
        for st in rec["stages"]:
            if st["status"] == "running":
                st.update(status="done" if status == "completed" else status, seconds=round(now - st.pop("_t0"), 3))
            st.pop("_t0", None)
        rec.update(status=status, stage=None, finished_at=_now(), **({"error": error} if error else {}))
        _save_run(state, rec, max_runs)
        prune_excerpts(Path(state.work_dir), _runs_dir(state))

    def _cleanup(rec: dict[str, Any], upload: Path | None, work: Path | None) -> None:
        if upload is not None and not keep_uploads:
            upload.unlink(missing_ok=True)
            rec.setdefault("input", {})["kept"] = False
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)

    def _execute(rec: dict[str, Any], path: str, subject_id: str | None, synthetic: bool | None,
                 upload: Path | None, clinical: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """predict -> recommend -> report, recording the run (also on failure or cancellation)."""
        run_id = rec["run_id"]
        cancel = active.get(run_id, {}).get("cancel") or threading.Event()
        work = Path(state.work_dir) / "predict" / run_id
        t0 = time.perf_counter()

        def progress(name: str) -> None:
            if cancel.is_set():
                from qeeg_pipeline.inference import RunCancelled
                raise RunCancelled(f"cancelled before {name}")
            _stage(rec, name)

        try:
            if cancel.is_set():
                raise _Cancelled()
            try:
                req = request_model(path=path, subject_id=subject_id, synthetic=synthetic)
            except ValidationError as exc:
                raise HTTPException(422, f"invalid request: {exc.errors()[0].get('msg', exc)}") from exc
            if staged_predict:
                pred = predict(req, progress=progress, work=work).to_dict()
            else:                                  # a predict without stage reporting (stubs, older callers)
                _stage(rec, "validate")
                pred = predict(req).to_dict()
            if clinical:
                pred["clinical_scales"] = clinical      # entered by the clinician; shown in the report, never a model input
            # a short local copy of the signal for the viewer and report, taken before the upload and work files are removed
            rec["signal_excerpt"] = save_run_excerpt(state, cfg, montage, run_id, path, pred)
            t1 = time.perf_counter()
            if cancel.is_set():
                raise _Cancelled()
            _stage(rec, "recommendation")
            r = recommend(pred)
            t2 = time.perf_counter()
            if cancel.is_set():
                raise _Cancelled()
            _stage(rec, "report")
            # one report file per run, so an older run's record never points at a newer subject's report
            rep = report(pred, r, f"{pred['subject_id']}_{run_id}", run_id)
            t3 = time.perf_counter()
        except _Cancelled:
            _finish(rec, "cancelled", {"status_code": 499, "detail": "cancelled by the user"})
            _cleanup(rec, upload, work)
            raise HTTPException(499, "run cancelled") from None
        except HTTPException as exc:
            _finish(rec, "failed", {"status_code": exc.status_code, "detail": str(exc.detail)})
            _cleanup(rec, upload, work)
            raise
        except Exception as exc:  # noqa: BLE001 - cancellation, the app's error table, or a 500
            if type(exc).__name__ == "RunCancelled":
                _finish(rec, "cancelled", {"status_code": 499, "detail": "cancelled by the user"})
                _cleanup(rec, upload, work)
                raise HTTPException(499, "run cancelled") from exc
            try:
                mapped = errors(exc)            # returns an HTTPException for known errors, re-raises otherwise
            except HTTPException as he:
                mapped = he
            except Exception:  # noqa: BLE001
                mapped = None
            if isinstance(mapped, HTTPException):
                _finish(rec, "failed", {"status_code": mapped.status_code, "detail": str(mapped.detail)})
                _cleanup(rec, upload, work)
                raise mapped from exc
            logger.exception("run %s failed unexpectedly", run_id)
            _finish(rec, "failed", {"status_code": 500, "detail": f"unexpected error ({type(exc).__name__}); run id {run_id}"})
            _cleanup(rec, upload, work)
            raise HTTPException(500, f"unexpected error ({type(exc).__name__}); run id {run_id}") from exc
        finally:
            with lock:
                active.pop(run_id, None)
        rec.update(prediction=pred, recommendation=r.model_dump(), report=rep.model_dump(),
                   subject_id=pred.get("subject_id"),
                   timing_s={"predict": round(t1 - t0, 3), "recommend": round(t2 - t1, 3), "report": round(t3 - t2, 3),
                             "total": round(t3 - t0, 3)})
        _cleanup(rec, upload, work)
        _finish(rec, "completed")
        return rec

    def _new_record(request: Request, source: str, operator: str | None, info: dict[str, Any],
                    subject_id: str | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "record_version": 2, "run_id": uuid.uuid4().hex[:RUN_ID_HEX_CHARS], "created_at": _now(), "status": "queued",
            "stage": None, "source": source, "subject_id": subject_id,
            "operator": _pseudonym(operator or request.headers.get("x-operator"), "unspecified"),
            "request_id": getattr(request.state, "request_id", None), "input": info,
            "provenance": dict(getattr(state, "provenance", {}) or {}),
            "stages": [{"name": s, "status": "pending", "seconds": None} for s in STAGES]}
        _save_run(state, rec, None)
        return rec

    def _launch(rec: dict[str, Any], path: str, subject_id: str | None, synthetic: bool | None, upload: Path | None,
                wait: bool, clinical: list[dict[str, Any]] | None = None) -> Any:
        cancel = threading.Event()
        with lock:
            active[rec["run_id"]] = {"cancel": cancel}
        if clinical:
            rec["clinical"] = clinical
        if wait:
            return _execute(rec, path, subject_id, synthetic, upload, clinical)

        def job() -> None:
            try:
                _execute(rec, path, subject_id, synthetic, upload, clinical)
            except HTTPException:
                pass                                # already recorded

        fut: Future = pool.submit(job)
        with lock:
            if rec["run_id"] in active:
                active[rec["run_id"]]["future"] = fut
        return JSONResponse(_summary(rec) | {"queued_behind": max(0, len(active) - 1)}, status_code=202)

    @app.get("/ready", include_in_schema=False)
    def ready() -> Response:
        """For a load balancer: 200 only while this instance can accept an analysis."""
        ok = state.checkpoint_meta is not None and len(active) < max_queued
        return JSONResponse({"ready": ok, "queued": len(active), "capacity": max_queued}, status_code=200 if ok else 503)

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/static/{name}", include_in_schema=False)
    def static(name: str, request: Request) -> Response:
        if not _STATIC_NAME.match(name) or not (STATIC / name).is_file():
            raise HTTPException(404, "not found")
        media = {"js": "text/javascript", "mjs": "text/javascript", "css": "text/css", "svg": "image/svg+xml"}[name.rsplit(".", 1)[1]]
        # assets are cached by the browser but revalidated every time (no version in the name): an unchanged file costs a 304
        stat = (STATIC / name).stat()
        etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        cache = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=cache)
        return FileResponse(STATIC / name, media_type=media, headers=cache)

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        kb = state.kb
        registry = getattr(state, "registry", None)
        ctx = _dataset_context()
        disc = _read_json(ctx["processed"] / "subtypes" / "discovery.json") if ctx else None
        derived = bool(ctx and ctx["bundle"].get("label_provenance") == "cluster_derived")
        return {"subtype_structure": {"derived": derived, "validated": None if disc is None else disc.get("structure_validated")},
                "montage": montage.name, "n_channels": montage.n_channels,
                "checkpoint_loaded": state.checkpoint_meta is not None,
                "checkpoint_error": getattr(state, "checkpoint_error", None),
                "knowledge_base_status": kb.status, "knowledge_base_mode": kb.mode,
                "kb_watermark": bool(getattr(kb, "watermark", False)),
                "kb_watermark_text": getattr(kb, "watermark_text", None),
                "biotypes": registry.public()["biotypes"] if registry else [],
                "recoverability_levels": registry.recoverability_levels if registry else {},
                "source": registry.source if registry else {},
                "max_upload_mb": cfg.api.max_upload_mb, "channels": list(getattr(montage, "channels", [])),
                "max_runs": max_runs, "auth_required": api_key is not None,
                "keep_uploads": keep_uploads, "stages": STAGES,
                "provenance": getattr(state, "provenance", {}),
                "disclaimer": cfg.agent.disclaimer, "confidence_note": CONFIDENCE_NOTE}

    @app.post("/api/analyze")
    async def analyze(request: Request, file: UploadFile = File(...), subject_id: str | None = Form(None),
                      synthetic: bool | None = Form(None), operator: str | None = Form(None),
                      mode: str | None = Form(None), ham_a_total: str | None = Form(None),
                      madrs_total: str | None = Form(None)) -> Any:
        from starlette.concurrency import run_in_threadpool
        clinical = clinical_scales({"ham_a_total": ham_a_total, "madrs_total": madrs_total})   # 422 before any upload
        work = Path(state.work_dir) / "uploads"
        work.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload.edf").suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix or ""):
            raise HTTPException(400, "the file needs an extension such as .edf, .bdf, .fif or .csv")
        dest = work / f"{uuid.uuid4().hex}{suffix}"            # never the original file name (privacy, D-028)
        limit, size = int(cfg.api.max_upload_mb * 1e6), 0
        h = hashlib.sha256()
        with dest.open("wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"upload exceeds api.max_upload_mb = {cfg.api.max_upload_mb}")
                h.update(chunk)
                fh.write(chunk)
        digest = h.hexdigest()
        sid = subject_id or f"subj-{digest[:10]}"             # pseudonymous default, never the file name
        rec = _new_record(request, "upload", operator, {"sha256": digest, "bytes": size, "suffix": suffix, "kept": True}, sid)
        if (mode or "").lower() == "async":
            return _launch(rec, str(dest), sid, synthetic, dest, wait=False, clinical=clinical)
        return await run_in_threadpool(_launch, rec, str(dest), sid, synthetic, dest, True, clinical)

    def analyze_path(request: Request, req: Any, wait: bool = True, ham_a_total: str | None = None,
                     madrs_total: str | None = None) -> Any:
        clinical = clinical_scales({"ham_a_total": ham_a_total, "madrs_total": madrs_total})
        p = Path(state.resolve_input(req.path))   # 400/404 before any work is recorded
        info: dict[str, Any] = {"suffix": p.suffix.lower(), "kept": True}
        if p.is_file():                            # a directory input (e.g. a BIDS folder) has no single checksum
            info.update(sha256=_sha256_file(p), bytes=p.stat().st_size)
        rec = _new_record(request, "path", request.headers.get("x-operator"), info, req.subject_id)
        return _launch(rec, req.path, req.subject_id, req.synthetic, None, wait, clinical)

    # `from __future__ import annotations` turns hints into strings FastAPI cannot resolve for a closure
    # variable, so the real request model is attached to the function's annotations explicitly.
    analyze_path.__annotations__["req"] = request_model
    analyze_path.__annotations__["request"] = Request
    app.post("/api/analyze_path")(analyze_path)

    def _dataset_context() -> dict[str, Any] | None:
        """The served bundle plus the data set it was trained on (None when the model is not from a data set)."""
        from qeeg_pipeline.paths import REPO_ROOT
        d = _bundle_dir(state, cfg)
        if d is None:
            return None
        b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        name = str(b.get("cohort", "")).removeprefix("ds_")
        folder = REPO_ROOT / "data" / "datasets" / name
        return {"bundle": b, "bundle_dir": d, "name": name, "folder": folder,
                "processed": cfg.resolve(cfg.data.processed_dir) / str(b.get("cohort", ""))}

    def _read_json(p: Path) -> Any:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _n_regions() -> int | None:
        try:
            from qeeg_pipeline.cortical import node_space
            return int(node_space(montage, cfg.features).n_channels)
        except Exception:                                   # no cortical operator for this montage: report nothing
            return None

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        ctx = _dataset_context()
        if ctx is None:
            return {"available": False, "reason": "the served model has no results bundle"}
        b = ctx["bundle"]
        disc = _read_json(ctx["processed"] / "subtypes" / "discovery.json")
        inv = _read_json(ctx["folder"] / "source_inventory.json")
        feat = _read_json(ctx["processed"] / "features" / "features_summary.json")
        rows = []
        for c in b.get("comparison") or []:
            t = ((b.get("models") or {}).get(c.get("model")) or {}).get("test") or {}
            rows.append({"model": c.get("model"), "kind": c.get("kind"), "cv_macro_f1": c.get("cv_macro_f1"),
                         "cv_macro_f1_sd": c.get("cv_macro_f1_sd"), "test_macro_f1": t.get("macro_f1")})
        return {"available": True, "dataset": ctx["name"], "cohort": b.get("cohort"), "n_subjects": b.get("n_subjects"),
                "n_test": b.get("n_test"), "class_names": b.get("class_names"), "label_provenance": b.get("label_provenance"),
                "montage": b.get("montage"), "n_channels": b.get("n_channels"), "synthetic": b.get("synthetic"),
                "n_regions": _n_regions(), "sfreq_hz": cfg.preprocess.target_fs,
                "minutes": b.get("minutes"), "primary_endpoint": b.get("primary_endpoint"), "chance": b.get("chance"),
                "shuffle_controls": b.get("shuffle_controls"), "models": rows,
                "inventory": None if inv is None else {k: v for k, v in inv.items() if k not in ("issues", "channels")},
                "n_inventory_issues": None if inv is None else len(inv.get("issues", [])),
                "features": feat,
                "discovery": None if disc is None else {k: disc.get(k) for k in (
                    "chosen_k", "structure_validated", "criteria", "cluster_sizes", "solutions", "associations",
                    "n_development", "n_test", "caveat")},
                "bundle": ctx["bundle_dir"].name}

    @app.get("/api/samples")
    def samples() -> dict[str, Any]:
        """Participants of the served model's data set, by pseudonymous id only (file names can carry personal names)."""
        import pandas as pd

        from qeeg_pipeline.training.splits import load_splits
        ctx = _dataset_context()
        sheet = None if ctx is None else ctx["folder"] / "participants.csv"
        if ctx is None or sheet is None or not sheet.is_file() or not (ctx["bundle_dir"] / "splits.json").is_file():
            return {"available": False, "items": []}
        spec = load_splits(ctx["bundle_dir"] / "splits.json")
        test, dev = set(map(str, spec.test)), set(map(str, spec.dev))
        table = pd.read_csv(sheet, keep_default_na=False)
        items = [{"id": str(r["participant_id"]), "split": "held-out test" if str(r["participant_id"]) in test
                  else "development" if str(r["participant_id"]) in dev else "not used (rejected at preprocessing)"}
                 for _, r in table.iterrows()]
        return {"available": True, "dataset": ctx["name"], "items": items}

    @app.post("/api/samples/{sample_id}/analyze")
    def analyze_sample(sample_id: str, request: Request) -> Any:
        """Analyse one participant's own recording of the served data set: the path is resolved here, never by the browser."""
        from types import SimpleNamespace

        import pandas as pd
        ctx = _dataset_context()
        if ctx is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", sample_id):
            raise HTTPException(404, "no such sample")
        sheet = ctx["folder"] / "participants.csv"
        table = pd.read_csv(sheet, keep_default_na=False) if sheet.is_file() else pd.DataFrame()
        hit = table[table["participant_id"].astype(str) == sample_id] if len(table) else table
        if not len(hit):
            raise HTTPException(404, "no such sample")
        import yaml as _yaml
        spec = _yaml.safe_load((ctx["folder"] / "dataset.yaml").read_text(encoding="utf-8")) or {}
        rec = (ctx["folder"] / str(spec.get("recordings_dir", "."))).resolve() / str(hit.iloc[0]["recording_file"])
        if not rec.is_file():
            raise HTTPException(404, "the recording of this sample is not available")
        return analyze_path(request, SimpleNamespace(path=str(rec), subject_id=sample_id, synthetic=None), wait=False)

    from qeeg_pipeline.api.signals import register_run_signals
    register_run_signals(app, state, _load_run)

    from qeeg_pipeline.api.recordings import register_recordings
    register_recordings(app, state, cfg, montage, _dataset_context)

    @app.get("/api/validation")
    def validation() -> dict[str, Any]:
        """What the study behind the served model has and has not established (from its artifacts)."""
        from qeeg_pipeline.study import Study
        return Study(state, cfg).validation()

    @app.get("/api/runs/{run_id}/evidence")
    def run_evidence(run_id: str) -> dict[str, Any]:
        """Observations of one completed run against the comparison participants, with processing and validation."""
        from qeeg_pipeline.study import Study, processing_rows
        rec = _load_run(state, run_id)
        pred = rec.get("prediction")
        if rec.get("status") != "completed" or not pred:
            raise HTTPException(409, "evidence exists only for completed runs")
        study = Study(state, cfg)
        served = (getattr(state, "provenance", {}) or {}).get("checkpoint_sha256")
        same_model = (rec.get("provenance") or {}).get("checkpoint_sha256") == served
        return {"observations": study.observe(pred) if same_model else None,
                "unavailable_reason": None if same_model else "this run used another model than the one being served",
                "processing": [list(r) for r in processing_rows(cfg)], "validation": study.validation()}

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, Any]:
        rec = _load_run(state, run_id)
        with lock:
            entry = active.get(run_id)
        if rec["status"] not in ("queued", "running") or entry is None:
            raise HTTPException(409, f"run is {rec['status']}; only queued or running runs can be cancelled")
        entry["cancel"].set()
        fut = entry.get("future")
        if fut is not None and fut.cancel():     # still queued: it will never start
            for st in rec["stages"]:
                st["status"] = "cancelled"
            rec.update(status="cancelled", finished_at=_now(), error={"status_code": 499, "detail": "cancelled before it started"})
            _save_run(state, rec, max_runs)
            with lock:
                active.pop(run_id, None)
        return {"run_id": run_id, "cancel_requested": True}

    @app.get("/api/runs")
    def runs(limit: int = 50) -> dict[str, Any]:
        items = []
        files = sorted(_runs_dir(state).glob("*.json"), key=_mtime, reverse=True)
        for p in files[: max(1, min(limit, 200))]:
            try:
                items.append(_summary(json.loads(p.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                continue
        return {"runs": items, "total": len(files)}

    @app.get("/api/audit")
    def audit(limit: int = 200) -> dict[str, Any]:
        rows = []
        files = sorted(_runs_dir(state).glob("*.json"), key=_mtime, reverse=True)
        for p in files[: max(1, min(limit, 500))]:
            try:
                rows.append(_audit_row(json.loads(p.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                continue
        return {"rows": rows, "total": len(files)}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        with lock:                                  # an active run is answered from memory (no file contention)
            snap = (active.get(run_id) or {}).get("snapshot")
        return json.loads(json.dumps(snap, default=str)) if snap else _load_run(state, run_id)

    @app.get("/api/runs/{run_id}/report")
    def run_report(run_id: str, download: bool = False) -> Response:
        r = _load_run(state, run_id)
        html = (r.get("report") or {}).get("html_path")
        if not html:
            raise HTTPException(404, "run has no report")
        p, root = Path(html).resolve(), Path(state.reports_dir).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "report file not available")
        headers = {"Content-Security-Policy": _REPORT_CSP, "X-Frame-Options": "SAMEORIGIN"}   # framed by this app only
        if download:
            headers["Content-Disposition"] = f'attachment; filename="qeeg_report_{run_id}.html"'
        return HTMLResponse(p.read_text(encoding="utf-8"), headers=headers)

    @app.get("/api/runs/{run_id}/report.pdf")
    def run_report_pdf(run_id: str) -> Response:
        """The report as a PDF, printed on demand by a locally installed browser (offline, nothing uploaded)."""
        from qeeg_pipeline.recommendation.report import html_to_pdf_browser
        r = _load_run(state, run_id)
        html = (r.get("report") or {}).get("html_path")
        if not html:
            raise HTTPException(404, "run has no report")
        p, root = Path(html).resolve(), Path(state.reports_dir).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "report file not available")
        pdf = p.with_suffix(".pdf")
        stale = not pdf.is_file() or pdf.stat().st_mtime < p.stat().st_mtime
        if stale and html_to_pdf_browser(p, pdf) is None:
            raise HTTPException(501, "PDF export needs a locally installed Edge, Chrome or Chromium (or set "
                                     "QEEG_PDF_BROWSER); alternatively open the HTML report and print it to PDF")
        return Response(pdf.read_bytes(), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="qeeg_report_{run_id}.pdf"'})

    @app.get("/api/experiments")
    def experiments() -> dict[str, Any]:
        d = _bundle_dir(state, cfg)
        if d is None:
            return {"available": False, "reason": "no results bundle next to the served checkpoint (api.results_dir)"}
        b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        for m in b.get("models", {}).values():          # per-subject probabilities stay in the bundle file
            for k in ("oof_probabilities", "test_probabilities"):
                m.pop(k, None)
            if m.get("final_checkpoint"):               # file name only: no server paths in responses
                m["final_checkpoint"] = Path(m["final_checkpoint"]).name
        return {"available": True, "run_dir": d.name, "bundle": b}

    @app.get("/api/pipeline")
    def pipeline_view() -> dict[str, Any]:
        from qeeg_pipeline.api.about import pipeline
        return pipeline(cfg, montage)

    @app.get("/api/about")
    def about_view() -> dict[str, Any]:
        from qeeg_pipeline.api.about import about
        return about((getattr(state, "provenance", {}) or {}).get("label_provenance"))

    @app.get("/api/biotype_protocol")
    def biotype_protocol_view() -> dict[str, Any]:
        """The locked EEG biotype-replication protocol: circuits, the six biotypes with their evidence levels, what each dataset can
        measure, and the claim limits (decision D-046). Read-only; nothing here is a result."""
        from qeeg_pipeline.circuits import load_protocol
        from qeeg_pipeline.circuits.report import summary
        return summary(load_protocol())

    @app.get("/api/experiments/figures/{name}")
    def experiment_figure(name: str) -> Response:
        d = _bundle_dir(state, cfg)
        if d is None or not _FIGURE_NAME.match(name) or not (d / name).is_file():
            raise HTTPException(404, "figure not found")
        return FileResponse(d / name, media_type="image/png")

    @app.get("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        root = Path(cfg.resolve("reports/benchmark"))
        auto = root / "automated_benchmark.json"
        out: dict[str, Any] = {"automated": json.loads(auto.read_text(encoding="utf-8")) if auto.is_file() else None,
                               "raters": []}
        packets = Path(cfg.resolve("benchmark"))
        if packets.is_dir():
            for p in sorted(packets.glob("rating_packet_*/results*.json")):
                data = json.loads(p.read_text(encoding="utf-8"))
                out["raters"].append({"packet": p.parent.name, "file": p.name, "simulated": bool(data.get("simulated")),
                                      "watermark": data.get("watermark"), "results": data})
        return out


class _Cancelled(Exception):
    """Internal: the cancel flag was seen between two stages."""
