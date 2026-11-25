"""WU-30: FastAPI service - one endpoint per stage, no logic beyond calling the library.

Endpoints: /health, /upload, /validate, /preprocess, /features, /predict, /recommend, /report, /run_all.
Every request carries an ``X-Request-ID`` (generated if absent) that is logged with every line and
returned in the response headers. Error codes: 400 bad input, 404 file/checkpoint not found,
409 montage/config mismatch, 413 upload too large, 422 recording rejected by validation or
preprocessing, 503 service not configured (no checkpoint), 500 unexpected (with the request id).

The app is built by ``create_app(cfg, montage, ...)`` so tests can inject a tiny model; ``main.py``
builds it from the config for ``uvicorn``.
"""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from qeeg_pipeline import __version__
from qeeg_pipeline.api.signals import load_excerpt
from qeeg_pipeline.config.schema import ProjectConfig
from qeeg_pipeline.data.loader import LoadError, load_recording, validate_recording
from qeeg_pipeline.features.assembly import FeatureArtifactError, extract_subject_features, save_subject_features
from qeeg_pipeline.inference import InferenceError, PredictionResult, RunCancelled, predict_subject
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.preprocessing.base import PreprocessingError
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording
from qeeg_pipeline.recommendation.agent import AgentError, AgentInput, Recommendation, RecommendationAgent
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import KnowledgeBase, KnowledgeBaseError, load_knowledge_base
from qeeg_pipeline.recommendation.report import ReportError, render_report, write_report
from qeeg_pipeline.study import Study, processing_rows
from qeeg_pipeline.utils.names import UnsafeNameError, safe_name

logger = logging.getLogger(__name__)


# ---- request / response models ------------------------------------------------------------------------
class PathRequest(BaseModel):
    path: str = Field(description="recording path on the server (inside api.allowed_input_roots) or an /upload result")
    subject_id: str | None = None
    synthetic: bool | None = Field(None, description="flag the data as synthetic; null = read from the file header "
                                                     "(files written by the synthetic generator are always flagged)")

    @field_validator("subject_id")
    @classmethod
    def _safe_subject(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                safe_name(v, "subject_id")
            except UnsafeNameError as exc:
                raise ValueError(str(exc)) from exc
        return v


class ValidateResponse(BaseModel):
    ok: bool
    reasons: list[str]
    warnings: list[str]
    channels_found: list[str]
    sfreq: float
    duration_s: float
    channel_reduction: bool


class PreprocessResponse(BaseModel):
    subject_id: str
    status: str
    processed_path: str | None
    qc_path: str | None
    epochs_kept: int | None
    epochs_total: int | None
    channels_interpolated: list[str]
    ica_removed: list[int]
    preprocess_config_hash: str


class FeaturesRequest(BaseModel):
    processed_path: str


class FeaturesResponse(BaseModel):
    subject_id: str
    features_path: str
    n_epochs: int
    n_node_features: int
    n_flat: int
    bands: list[str]
    connectivity_measure: str | None
    feature_set_version: str


class PredictResponse(BaseModel):
    prediction: dict[str, Any]


class RecommendRequest(BaseModel):
    prediction: dict[str, Any]


class RecommendResponse(BaseModel):
    recommendation: dict[str, Any]


class ReportRequest(BaseModel):
    prediction: dict[str, Any]
    recommendation: dict[str, Any]
    output_name: str | None = None

    @field_validator("output_name")
    @classmethod
    def _safe_output(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                safe_name(v, "output_name")
            except UnsafeNameError as exc:
                raise ValueError(str(exc)) from exc
        return v


class ReportResponse(BaseModel):
    html_path: str
    pdf_path: str | None
    watermarked: bool
    n_bytes: int


class RunAllResponse(BaseModel):
    prediction: dict[str, Any]
    recommendation: dict[str, Any]
    report: ReportResponse
    timing_s: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    version: str
    montage: str
    n_channels: int
    checkpoint: str | None
    checkpoint_loaded: bool
    knowledge_base_status: str
    knowledge_base_mode: str
    reference_stats: bool
    config_hash: str


# ---- app factory ---------------------------------------------------------------------------------------
class ServiceState:
    def __init__(self, cfg: ProjectConfig, montage: Montage, checkpoint_path: str | Path | None,
                 reference_stats_path: str | Path | None, kb: KnowledgeBase | None = None) -> None:
        from qeeg_pipeline.biotypes import load_registry
        self.cfg, self.montage = cfg, montage
        self.checkpoint = Path(checkpoint_path) if checkpoint_path else None
        self.registry = load_registry(cfg.model.class_registry)
        self.kb = kb or load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema or
                                            "knowledge_base/subtype_profiles.schema.json", cfg.agent.mode_literal,
                                            registry=self.registry)
        self.checkpoint_error: str | None = None
        if self.checkpoint and self.checkpoint.exists():   # an incompatible model must not stop the application
            from qeeg_pipeline.training.trainer import checkpoint_problem
            self.checkpoint_error = checkpoint_problem(self.checkpoint, cfg, montage)
            if self.checkpoint_error:
                logger.error("no model served: %s", self.checkpoint_error)
                self.checkpoint, reference_stats_path = None, None
        self.stats = ReferenceStats.load(reference_stats_path) if reference_stats_path else None
        self.work_dir = cfg.resolve(cfg.api.work_dir)
        self.reports_dir = cfg.resolve(cfg.api.reports_dir) / "api"
        from qeeg_pipeline.cortical import node_space
        self.space = node_space(montage, cfg.features)      # biomarkers live on the feature nodes (D-033)
        self.agent = RecommendationAgent(cfg.agent, self.kb, self.space, self.stats or ReferenceStats(montage=self.space.name),
                                         registry=self.registry)
        self.checkpoint_meta: dict[str, Any] | None = None
        self.checkpoint_sha256: str | None = None
        if self.checkpoint and self.checkpoint.exists():   # load once at start-up so /health reports a real verification
            import hashlib

            from qeeg_pipeline.training.trainer import load_checkpoint
            _, self.checkpoint_meta, _ = load_checkpoint(self.checkpoint, cfg, montage)
            self.checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        # provenance written into every run record (the UI's audit trail)
        self.provenance = {
            "checkpoint": self.checkpoint.name if self.checkpoint else None, "checkpoint_sha256": self.checkpoint_sha256,
            "config_hash": cfg.hash, "preprocess_hash": cfg.preprocess_hash_for(montage),
            "features_hash": cfg.features_hash_for(montage), "montage": montage.name,
            "channel_hash": montage.channel_hash, "montage_signal_hash": montage.signal_hash,
            "knowledge_base_status": self.kb.status, "knowledge_base_hash": self.kb.content_hash,
            "knowledge_base_schema": self.kb.schema_version, "mode": self.kb.mode,
            "label_provenance": (self.checkpoint_meta or {}).get("label_provenance"),
            "reference": self.stats.description if self.stats else "no reference statistics"}

    def resolve_input(self, path: str) -> Path:
        """Only files inside the allowed roots (or the work dir) may be read by path."""
        p = Path(path)
        p = p if p.is_absolute() else REPO_ROOT / p
        p = p.resolve()
        roots = [(REPO_ROOT / r).resolve() for r in self.cfg.api.allowed_input_roots] + [self.work_dir.resolve()]
        if not any(p == r or r in p.parents for r in roots):
            raise HTTPException(400, f"path must be inside {[str(r) for r in roots]}")
        if not p.exists():
            raise HTTPException(404, f"file not found: {p}")
        return p


def create_app(cfg: ProjectConfig, montage: Montage, *, checkpoint_path: str | Path | None = None,
               reference_stats_path: str | Path | None = None, kb: KnowledgeBase | None = None) -> FastAPI:
    state = ServiceState(cfg, montage, checkpoint_path or cfg.api.checkpoint_path,
                         reference_stats_path or cfg.api.reference_stats_path, kb)
    app = FastAPI(title="qEEG subtyping and recommendation pipeline", version=__version__,
                  description="AI-generated clinical decision support for qualified clinician review. "
                              "Endpoints wrap library functions; no logic lives here.")
    app.state.service = state

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        logger.info("[%s] %s %s", rid, request.method, request.url.path)
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] unexpected error", rid)
            return JSONResponse({"detail": f"unexpected error ({type(exc).__name__}); request id {rid}", "request_id": rid},
                                status_code=500, headers={"X-Request-ID": rid})
        response.headers["X-Request-ID"] = rid
        return response

    def _errors(exc: Exception) -> HTTPException:
        msg = str(exc)
        if isinstance(exc, HTTPException):
            return exc
        if isinstance(exc, (LoadError, FileNotFoundError)):
            return HTTPException(404 if "not found" in msg else 400, msg)
        if isinstance(exc, InferenceError):
            if "checkpoint not found" in msg:
                return HTTPException(404, msg)
            if "refusing to run on" in msg or "hash" in msg or "differ" in msg:
                return HTTPException(409, msg)
            return HTTPException(422, msg)
        if isinstance(exc, (PreprocessingError, FeatureArtifactError)):
            return HTTPException(422 if not isinstance(exc, FeatureArtifactError) else 409, msg)
        if isinstance(exc, (AgentError, KnowledgeBaseError, ReportError, UnsafeNameError)):
            return HTTPException(400, msg)
        raise exc   # anything else (incl. a bare ValueError from a bug) is a 500 with the request id, not a client error

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, montage=montage.name, n_channels=montage.n_channels,
                              checkpoint=str(state.checkpoint) if state.checkpoint else None,
                              checkpoint_loaded=state.checkpoint_meta is not None,
                              knowledge_base_status=state.kb.status, knowledge_base_mode=state.kb.mode,
                              reference_stats=state.stats is not None, config_hash=cfg.hash)

    @app.post("/upload")
    async def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        state.work_dir.mkdir(parents=True, exist_ok=True)
        safe = Path(file.filename or "upload.edf").name
        dest = state.work_dir / f"{uuid.uuid4().hex[:8]}_{safe}"
        limit = int(cfg.api.max_upload_mb * 1e6)
        size = 0
        with dest.open("wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"upload exceeds api.max_upload_mb = {cfg.api.max_upload_mb}")
                fh.write(chunk)
        return {"path": str(dest), "bytes": size}

    @app.post("/validate", response_model=ValidateResponse)
    def validate(req: PathRequest) -> ValidateResponse:
        p = state.resolve_input(req.path)
        try:
            raw, info = load_recording(p)
            res = validate_recording(raw, info, montage, cfg.data)
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc
        return ValidateResponse(ok=res.ok, reasons=res.reasons, warnings=res.warnings, channels_found=info.ch_names,
                                sfreq=info.sfreq, duration_s=round(info.duration_s, 3), channel_reduction=res.reduced)

    @app.post("/preprocess", response_model=PreprocessResponse)
    def preprocess(req: PathRequest) -> PreprocessResponse:
        p = state.resolve_input(req.path)
        out = state.work_dir / "processed"
        try:
            qc = preprocess_recording(p, cfg, montage, out_dir=out, subject_id=req.subject_id, synthetic=bool(req.synthetic))
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc
        if qc.status != "ok":
            raise HTTPException(422, f"{qc.subject_id} rejected at {qc.reject_stage}: {qc.reject_reason}")
        return PreprocessResponse(subject_id=qc.subject_id, status=qc.status, processed_path=qc.output_path,
                                  qc_path=str(out / f"{qc.subject_id}_qc.json"), epochs_kept=qc.epochs_kept,
                                  epochs_total=qc.epochs_total, channels_interpolated=list(qc.channels_interpolated),
                                  ica_removed=qc.ica_removed, preprocess_config_hash=qc.preprocess_config_hash)

    @app.post("/features", response_model=FeaturesResponse)
    def features(req: FeaturesRequest) -> FeaturesResponse:
        p = state.resolve_input(req.processed_path)
        try:
            sf = extract_subject_features(p, cfg, montage)
            fp = save_subject_features(sf, state.work_dir / "features" / f"{sf.subject_id}_features.npz")
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc
        return FeaturesResponse(subject_id=sf.subject_id, features_path=str(fp), n_epochs=sf.n_epochs,
                                n_node_features=int(sf.node.shape[-1]), n_flat=int(sf.flat.shape[-1]), bands=sf.band_names,
                                connectivity_measure=sf.connectivity_measure, feature_set_version=sf.feature_set_version)

    def _predict(req: PathRequest, progress: Any = None, work: Path | None = None) -> PredictionResult:
        if not state.checkpoint:
            raise HTTPException(503, "no checkpoint configured (api.checkpoint_path)")
        p = state.resolve_input(req.path)
        try:
            return predict_subject(p, cfg, montage, state.checkpoint, work_dir=work or state.work_dir / "predict",
                                   subject_id=req.subject_id, synthetic=req.synthetic, progress=progress)
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PathRequest) -> PredictResponse:
        return PredictResponse(prediction=_predict(req).to_dict())

    def _recommend(pred: dict[str, Any]) -> Recommendation:
        try:
            inp = AgentInput(subject_id=pred["subject_id"], predicted_subtype=pred["predicted_subtype"],
                             model_confidence=pred["model_confidence"], class_probabilities=pred.get("class_probabilities", {}),
                             supporting_features=pred.get("subject_features", {}), qc_summary=pred.get("qc", {}),
                             montage=pred.get("montage", montage.name), synthetic=bool(pred.get("synthetic", False)),
                             provenance={"checkpoint_id": pred.get("checkpoint_id"),
                                         "label_source": pred.get("checkpoint_meta", {}).get("label_provenance"),
                                         **{k: pred.get("checkpoint_meta", {}).get(k) for k in
                                            ("config_hash", "feature_set_version", "preprocess_config_hash")}})
            return state.agent.recommend(inp)
        except KeyError as exc:
            raise HTTPException(400, f"prediction is missing field {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest) -> RecommendResponse:
        return RecommendResponse(recommendation=_recommend(req.prediction).model_dump())

    def _check_recommendation_against_server(rec: Recommendation) -> None:
        """A posted recommendation may not claim another knowledge base, mode or treatment text than the
        server's own record for that subtype (otherwise a client could talk the watermark away or inject text)."""
        kb = state.kb
        if rec.provenance.knowledge_base_hash != kb.content_hash or rec.mode != kb.mode \
                or rec.provenance.knowledge_base_status != kb.status:
            raise HTTPException(409, "recommendation provenance (knowledge base hash / status / mode) does not match this server")
        try:
            prof = kb.get_profile(rec.predicted_subtype)
        except KnowledgeBaseError as exc:
            raise HTTPException(400, str(exc)) from exc
        if (rec.pharmacotherapy_class, rec.tms_target_modality, rec.psychotherapy_type, rec.interpretation) != \
                (prof.pharmacotherapy_class, prof.tms_target_modality, prof.psychotherapy_type, prof.interpretation):
            raise HTTPException(409, "recommendation treatment fields differ from the server's knowledge-base record")
        if rec.safety_disclaimer != cfg.agent.disclaimer:
            raise HTTPException(409, "recommendation disclaimer differs from the server's")

    def _study() -> Study:
        return Study(state, cfg)

    def _observe(pred: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return _study().observe(pred)
        except Exception:                                   # noqa: BLE001 - evidence is additional, never blocks a report
            logger.exception("observations could not be computed")
            return None

    def _report(pred: dict[str, Any], rec: Recommendation, name: str | None, run_id: str | None = None) -> ReportResponse:
        _check_recommendation_against_server(rec)
        synthetic = bool(pred.get("synthetic", True)) or rec.synthetic      # either flag marks it synthetic
        try:
            conn = np.array(pred["connectivity_mean"]) if pred.get("connectivity_mean") else None
            nodes: dict[str, Any] | None = None
            if pred.get("node_definition") == "cortical":
                from qeeg_pipeline.cortical import get_operator
                op = get_operator(montage, cfg.features.cortical)
                nodes = {"definition": "cortical", "n_labels": op.n_labels, "method": op.method,
                         "atlas_name": "Desikan-Killiany" if op.atlas == "aparc" else op.atlas,
                         "template": op.meta.get("template", "fsaverage"), "lobes": op.meta.get("lobes", {}),
                         "n_channels": len(op.channels)}
            elif pred.get("node_definition"):
                nodes = {"definition": pred["node_definition"]}
            study = _study()
            html = render_report(rec, qc=pred.get("qc"), band_rel=pred.get("band_power_by_region"), conn_matrix=conn,
                                 observations=_observe(pred), validation=study.validation(),
                                 processing=processing_rows(cfg), n_channels=len(pred.get("channels") or []) or None,
                                 signal=load_excerpt(Path(state.work_dir), run_id) if run_id else None,
                                 channels=pred.get("connectivity_nodes") or pred.get("channels"),
                                 conn_label=pred.get("connectivity_label", "connectivity"),
                                 montage_name=pred.get("montage", montage.name), data_source_real=not synthetic,
                                 kb_verified=not state.kb.watermark, kb_watermark=state.kb.watermark_text,
                                 run_id=run_id, clinical=pred.get("clinical_scales"), nodes=nodes)
            safe = safe_name(name or rec.subject_id, "output_name")
            out = write_report(html, state.reports_dir / f"{safe}_report.html")
        except Exception as exc:  # noqa: BLE001
            raise _errors(exc) from exc
        return ReportResponse(html_path=out["html"], pdf_path=out["pdf"], watermarked='id="watermark"' in html, n_bytes=len(html))

    @app.post("/report", response_model=ReportResponse)
    def report(req: ReportRequest) -> ReportResponse:
        try:
            rec = Recommendation.model_validate(req.recommendation)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"recommendation fails the schema: {exc}") from exc
        return _report(req.prediction, rec, req.output_name)

    @app.post("/run_all", response_model=RunAllResponse)
    def run_all(req: PathRequest) -> RunAllResponse:
        import time
        t0 = time.perf_counter()
        pred = _predict(req)
        t1 = time.perf_counter()
        rec = _recommend(pred.to_dict())
        t2 = time.perf_counter()
        rep = _report(pred.to_dict(), rec, None)
        t3 = time.perf_counter()
        return RunAllResponse(prediction=pred.to_dict(), recommendation=rec.model_dump(), report=rep,
                              timing_s={"predict": round(t1 - t0, 3), "recommend": round(t2 - t1, 3),
                                        "report": round(t3 - t2, 3), "total": round(t3 - t0, 3)})

    from qeeg_pipeline.api.ui import register_ui
    register_ui(app, state, cfg=cfg, montage=montage, request_model=PathRequest,
                predict=_predict, recommend=_recommend, report=_report, errors=_errors)
    from qeeg_pipeline.api.datasets import register_datasets
    app.state.jobs = register_datasets(app, state, cfg)

    return app


def cleanup_work_dir(state: ServiceState) -> None:
    shutil.rmtree(state.work_dir, ignore_errors=True)
