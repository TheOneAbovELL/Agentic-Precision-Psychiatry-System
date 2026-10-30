"""Web UI + run-oriented API (``/``, ``/api/*``) layered on the stage endpoints.

Kept free of torch/MNE imports: ``register_ui`` receives the pipeline callables from ``create_app`` so it
can be tested with stubs as well as with the real app. Optional shared-secret auth: set ``QEEG_API_KEY``
and send ``X-API-Key`` (the UI asks for it; ``/``, ``/health`` and ``/static/*`` stay public).
Run records live in ``<work_dir>/runs/<run_id>.json`` (bounded by ``api.max_runs``); reports are served
only from ``state.reports_dir``. The watermark, synthetic flag and treatment text in a run come from the
server's own prediction/recommendation/report calls - never from the client.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import ValidationError

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
_PUBLIC = ("/", "/health", "/static/", "/favicon.ico")
_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store"}
_CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "frame-ancestors 'none'")
_ID_OK = set("0123456789abcdef")
RUN_ID_HEX_CHARS = 12          # uuid4 prefix; 48 bits - collisions are negligible for a run log  # not-a-channel-count
_RUN_ID_MAX_LEN = 2 * RUN_ID_HEX_CHARS


def _runs_dir(state: Any) -> Path:
    d = Path(state.work_dir) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_run(state: Any, rec: dict[str, Any], max_runs: int | None = None) -> None:
    d = _runs_dir(state)
    tmp = d / f"{rec['run_id']}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    tmp.replace(d / f"{rec['run_id']}.json")
    if max_runs:
        prune_runs(d, max_runs)


def prune_runs(d: Path, max_runs: int) -> int:
    """Keep the newest ``max_runs`` records (by creation time stored in the file name order = mtime)."""
    files = sorted(d.glob("*.json"), key=lambda q: q.stat().st_mtime)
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
    return json.loads(p.read_text(encoding="utf-8"))


def _summary(r: dict[str, Any]) -> dict[str, Any]:
    pred, rec = r.get("prediction") or {}, r.get("recommendation") or {}
    return {"run_id": r["run_id"], "created_at": r["created_at"], "status": r["status"], "source": r.get("source"),
            "filename": r.get("filename"), "subject_id": pred.get("subject_id"),
            "predicted_subtype": pred.get("predicted_subtype"), "model_confidence": pred.get("model_confidence"),
            "synthetic": pred.get("synthetic"), "watermarked": (r.get("report") or {}).get("watermarked"),
            "watermark": rec.get("watermark"), "low_confidence_flag": rec.get("low_confidence_flag"),
            "total_s": (r.get("timing_s") or {}).get("total"), "error": r.get("error"),
            "mode": rec.get("mode")}


def register_ui(app: FastAPI, state: Any, *, cfg: Any, montage: Any, request_model: type,
                predict: Callable, recommend: Callable, report: Callable, errors: Callable) -> None:
    api_key = os.environ.get("QEEG_API_KEY") or None
    max_runs = int(getattr(cfg.api, "max_runs", 0) or 0) or None

    @app.middleware("http")
    async def _security(request: Request, call_next):  # noqa: ANN001
        path = request.url.path
        public = any(path == p or (p.endswith("/") and p != "/" and path.startswith(p)) for p in _PUBLIC)
        if api_key and not public and not hmac.compare_digest(request.headers.get("x-api-key", ""), api_key):
            return JSONResponse({"detail": "missing or invalid X-API-Key"}, status_code=401, headers=_HEADERS)
        resp = await call_next(request)
        for k, v in _HEADERS.items():
            resp.headers.setdefault(k, v)
        if path == "/" or path.startswith("/static/"):
            resp.headers.setdefault("Content-Security-Policy", _CSP)
        return resp

    def _fail(rec: dict[str, Any], status_code: int, detail: str) -> None:
        rec.update(status="failed", error={"status_code": status_code, "detail": detail},
                   finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        _save_run(state, rec, max_runs)

    def _run(source: str, filename: str | None, path: str, subject_id: str | None, synthetic: bool | None) -> dict[str, Any]:
        """Predict -> recommend -> report, recording the run (also on failure). Runs in a worker thread."""
        run_id = uuid.uuid4().hex[:RUN_ID_HEX_CHARS]
        rec: dict[str, Any] = {"run_id": run_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "status": "running", "source": source, "filename": filename}
        t0 = time.perf_counter()
        try:
            try:
                req = request_model(path=path, subject_id=subject_id, synthetic=synthetic)
            except ValidationError as exc:
                raise HTTPException(422, f"invalid request: {exc.errors()[0].get('msg', exc)}") from exc
            pred = predict(req).to_dict()
            t1 = time.perf_counter()
            r = recommend(pred)
            t2 = time.perf_counter()
            # one report file per run, so an older run's record never points at a newer subject's report
            rep = report(pred, r, f"{pred['subject_id']}_{run_id}")
            t3 = time.perf_counter()
        except HTTPException as exc:
            _fail(rec, exc.status_code, str(exc.detail))
            raise
        except Exception as exc:  # noqa: BLE001 - map through the app's error table; anything else is a 500
            try:
                mapped = errors(exc)            # returns an HTTPException for known errors, re-raises otherwise
            except HTTPException as he:
                mapped = he
            except Exception:  # noqa: BLE001
                mapped = None
            if isinstance(mapped, HTTPException):
                _fail(rec, mapped.status_code, str(mapped.detail))
                raise mapped from exc
            logger.exception("run %s failed unexpectedly", run_id)
            _fail(rec, 500, f"unexpected error ({type(exc).__name__}); run id {run_id}")
            raise HTTPException(500, f"unexpected error ({type(exc).__name__}); run id {run_id}") from exc
        rec.update(status="completed", prediction=pred, recommendation=r.model_dump(), report=rep.model_dump(),
                   finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   timing_s={"predict": round(t1 - t0, 3), "recommend": round(t2 - t1, 3),
                             "report": round(t3 - t2, 3), "total": round(t3 - t0, 3)})
        _save_run(state, rec, max_runs)
        return rec

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/static/{name}", include_in_schema=False)
    def static(name: str) -> Response:
        if name not in {"app.css", "app.js"}:
            raise HTTPException(404, "not found")
        return FileResponse(STATIC / name)

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        kb = state.kb
        return {"montage": montage.name, "n_channels": montage.n_channels,
                "checkpoint_loaded": state.checkpoint_meta is not None,
                "knowledge_base_status": kb.status, "knowledge_base_mode": kb.mode,
                "kb_watermark": bool(getattr(kb, "watermark", False)),
                "max_upload_mb": cfg.api.max_upload_mb, "max_runs": max_runs, "auth_required": api_key is not None,
                "disclaimer": cfg.agent.disclaimer,
                "confidence_note": "Model confidence is the classifier's probability for the predicted subtype. "
                                   "It is not clinical certainty."}

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...), subject_id: str | None = Form(None),
                      synthetic: bool | None = Form(None)) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool
        work = Path(state.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        safe = Path(file.filename or "upload.edf").name
        dest = work / f"{uuid.uuid4().hex[:8]}_{safe}"
        limit, size = int(cfg.api.max_upload_mb * 1e6), 0
        with dest.open("wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"upload exceeds api.max_upload_mb = {cfg.api.max_upload_mb}")
                fh.write(chunk)
        return await run_in_threadpool(_run, "upload", safe, str(dest), subject_id or None, synthetic)

    def analyze_path(req: Any) -> dict[str, Any]:
        state.resolve_input(req.path)   # 400/404 before any work is recorded
        return _run("path", Path(req.path).name, req.path, req.subject_id, req.synthetic)

    # `from __future__ import annotations` turns hints into strings FastAPI cannot resolve for a closure
    # variable, so the real request model is attached to the function's annotations explicitly.
    analyze_path.__annotations__["req"] = request_model
    app.post("/api/analyze_path")(analyze_path)

    @app.get("/api/runs")
    def runs(limit: int = 50) -> dict[str, Any]:
        items = []
        files = sorted(_runs_dir(state).glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)
        for p in files[: max(1, min(limit, 200))]:
            try:
                items.append(_summary(json.loads(p.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                continue
        return {"runs": items, "total": len(files)}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        return _load_run(state, run_id)

    @app.get("/api/runs/{run_id}/report")
    def run_report(run_id: str) -> Response:
        r = _load_run(state, run_id)
        html = (r.get("report") or {}).get("html_path")
        if not html:
            raise HTTPException(404, "run has no report")
        p, root = Path(html).resolve(), Path(state.reports_dir).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "report file not available")
        return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Content-Security-Policy": "sandbox"})
