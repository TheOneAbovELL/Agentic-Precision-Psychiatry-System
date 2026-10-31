"""WU-29: library-level inference - one recording in, a typed prediction out.

``predict_subject(path)`` loads a checkpoint (verifying the montage hash and feature config), validates
and preprocesses the recording, extracts features with the same config, standardises with the
checkpoint's stored training-fold statistics, runs the model on every clean epoch, aggregates to one
subject prediction with its model confidence, and returns a ``PredictionResult``. Mismatched montages
and missing checkpoints are refused with precise errors; a 32-channel recording on a 19-channel model
is reduced by name only when ``data.validation.allow_channel_reduction`` is true, and that is logged
and recorded in the result.
"""
from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qeeg_pipeline.config.schema import ProjectConfig
from qeeg_pipeline.cortical import get_operator
from qeeg_pipeline.evaluation.metrics import aggregate_epochs, softmax
from qeeg_pipeline.features.assembly import FeatureArtifactError, check_compatible, extract_subject_features
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.pipeline import QCRecord, preprocess_recording
from qeeg_pipeline.training.data import Standardiser
from qeeg_pipeline.training.trainer import CheckpointError, load_checkpoint

logger = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    pass


class RunCancelled(RuntimeError):
    """Raised by a progress callback to stop a run between stages (the UI's Cancel button, D-027)."""


ProgressFn = Callable[[str], None]
STAGES = ("load_model", "preprocess", "features", "model")   # reported to the progress callback in this order


@dataclass
class PredictionResult:
    subject_id: str
    predicted_subtype: str
    model_confidence: float
    class_probabilities: dict[str, float]
    class_names: list[str]
    n_epochs: int
    aggregation: str
    epoch_probabilities: list[list[float]]
    subject_features: dict[str, float]          # subject-mean flat features (for the agent)
    band_power_by_region: dict[str, dict[str, float]]
    connectivity_mean: list[list[float]] | None  # subject-mean alpha (or first band) matrix
    connectivity_label: str
    channels: list[str]
    montage: str
    channel_reduction: bool
    qc: dict[str, Any]
    synthetic: bool
    checkpoint_id: str
    checkpoint_meta: dict[str, Any]
    timing_s: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    node_definition: str = "electrode"
    connectivity_nodes: list[str] = field(default_factory=list)          # row/column names of connectivity_mean
    node_relative_power: dict[str, dict[str, float]] = field(default_factory=dict)   # node -> band -> subject mean
    node_positions_mm: dict[str, list[float]] = field(default_factory=dict)          # cortical region centroids (MNI)
    cortical: dict[str, Any] | None = None                                 # operator description (D-033)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _subject_band_power(sf, space: Montage) -> dict[str, dict[str, float]]:
    """Relative band power per region of the feature node space (montage regions, or lobes for cortical nodes)."""
    out: dict[str, dict[str, float]] = {}
    rel_cols = [(i, n[4:]) for i, n in enumerate(sf.node_names) if n.startswith("rel_")]
    for region, members in space.regions.items():
        idx = [space.index(c) for c in members if c in space.channels]
        if not idx:
            continue
        out[region] = {band: float(sf.node[:, idx, col].mean()) for col, band in rel_cols}
    return out


def _node_relative_power(sf) -> dict[str, dict[str, float]]:
    rel_cols = [(i, n[4:]) for i, n in enumerate(sf.node_names) if n.startswith("rel_")]
    mean = sf.node.mean(axis=0)
    return {node: {band: round(float(mean[j, col]), 5) for col, band in rel_cols} for j, node in enumerate(sf.space_nodes)}


def predict_subject(path: str | Path, cfg: ProjectConfig, montage: Montage, checkpoint_path: str | Path, *,
                    work_dir: str | Path | None = None, subject_id: str | None = None,
                    synthetic: bool | None = None, progress: ProgressFn | None = None) -> PredictionResult:
    """``progress(stage)`` is called before each stage in ``STAGES``; it may raise ``RunCancelled``."""
    def step(name: str) -> None:
        if progress is not None:
            progress(name)

    t0 = time.perf_counter()
    timing: dict[str, float] = {}
    step("load_model")
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise InferenceError(f"checkpoint not found: {ckpt}")
    try:
        model, meta, _ = load_checkpoint(ckpt, cfg, montage)
    except CheckpointError as exc:
        raise InferenceError(str(exc)) from exc
    class_names = list(meta["class_names"])
    timing["load_checkpoint"] = round(time.perf_counter() - t0, 3)

    step("preprocess")
    t1 = time.perf_counter()
    work = Path(work_dir) if work_dir else cfg.resolve(cfg.api.work_dir) / "infer" / uuid.uuid4().hex[:8]
    # synthetic: an explicit flag wins; otherwise the preprocessing step reads the generator's header mark
    qc: QCRecord = preprocess_recording(path, cfg, montage, out_dir=work, subject_id=subject_id,
                                        synthetic=bool(synthetic) if synthetic is not None else False)
    if qc.status != "ok":
        raise InferenceError(f"{qc.subject_id} rejected at {qc.reject_stage}: {qc.reject_reason}")
    if qc.preprocess_config_hash != meta["preprocess_config_hash"]:
        raise InferenceError(f"preprocessing config hash {qc.preprocess_config_hash} differs from the checkpoint's "
                             f"{meta['preprocess_config_hash']}: the model was trained on differently preprocessed data")
    if qc.channel_reduction:
        logger.warning("%s: recording had extra channels and was REDUCED to montage '%s' by name (allowed by config)",
                       qc.subject_id, montage.name)
    timing["preprocess"] = round(time.perf_counter() - t1, 3)

    step("features")
    t2 = time.perf_counter()
    try:
        if qc.output_path is None:
            raise InferenceError(f"{qc.subject_id}: preprocessing produced no output file")
        sf = extract_subject_features(qc.output_path, cfg, montage)
        check_compatible(sf, montage, meta["preprocess_config_hash"], meta["feature_set_version"], meta["features_config_hash"])
    except FeatureArtifactError as exc:
        raise InferenceError(str(exc)) from exc
    if sf.node_names != list(meta["node_names"]):
        raise InferenceError("node feature names differ from the checkpoint's (feature config mismatch)")
    if list(sf.graph_node_names) != list(meta.get("graph_node_names") or montage.channels):
        raise InferenceError(f"graph nodes ({sf.node_definition}) differ from the checkpoint's "
                             f"({meta.get('node_definition', 'electrode')}): features config mismatch")
    op_now = (sf.info.get("cortical") or {}).get("operator_hash")
    op_ckpt = (meta.get("cortical") or {}).get("operator_hash")
    if op_now != op_ckpt:
        raise InferenceError(f"cortical operator {op_now} differs from the checkpoint's {op_ckpt}: the model was trained "
                             "on a different source projection (rebuild or retrain)")
    timing["features"] = round(time.perf_counter() - t2, 3)

    step("model")
    t3 = time.perf_counter()
    std = Standardiser.from_dict(meta["standardiser"])
    from qeeg_pipeline.training.data import SubjectArrays
    assert sf.graph_node is not None and sf.graph_adjacency is not None
    arrays = SubjectArrays(sf.subject_id, sf.load_epochs(), sf.graph_node, sf.graph_adjacency, sf)
    ep, nd = std.transform(arrays)
    batch = {"epochs": torch.from_numpy(ep), "node": torch.from_numpy(nd), "adj": torch.from_numpy(arrays.adj.astype(np.float32))}
    model.eval()
    with torch.no_grad():
        logits = model(batch)["logits"].float().cpu().numpy()
    temperature = float(meta.get("temperature", 1.0) or 1.0)
    probs = softmax(logits / temperature)
    _, subj = aggregate_epochs(probs, [sf.subject_id] * len(probs), cfg.model.subject_aggregation)
    p = subj[0]
    k = int(p.argmax())
    timing["model"] = round(time.perf_counter() - t3, 3)
    timing["total"] = round(time.perf_counter() - t0, 3)

    space, positions = montage, {}
    if sf.node_definition == "cortical":
        op = get_operator(montage, cfg.features.cortical)
        space = op.node_montage()
        positions = {lab: [round(float(v), 1) for v in xyz] for lab, xyz in zip(op.labels, op.centroids_mm)}
    conn_label = "alpha" if "alpha" in sf.band_names else (sf.band_names[0] if sf.band_names else "")
    conn_mean = sf.conn[:, sf.band_names.index(conn_label)].mean(axis=0).round(4).tolist() if sf.band_names else None
    result = PredictionResult(
        subject_id=sf.subject_id, predicted_subtype=class_names[k], model_confidence=float(p[k]),
        class_probabilities={c: float(v) for c, v in zip(class_names, p)}, class_names=class_names,
        n_epochs=int(len(probs)), aggregation=cfg.model.subject_aggregation,
        epoch_probabilities=probs.round(4).tolist(),
        subject_features=dict(zip(sf.flat_names, sf.flat.mean(axis=0).astype(float).tolist())),
        band_power_by_region=_subject_band_power(sf, space), connectivity_mean=conn_mean,
        connectivity_label=f"{sf.connectivity_measure or 'connectivity'} {conn_label} (subject mean)",
        channels=list(montage.channels), montage=montage.name, channel_reduction=qc.channel_reduction,
        qc={k2: v for k2, v in qc.to_dict().items() if k2 not in ("steps", "ica_decisions", "psd_before", "psd_after")},
        synthetic=bool(sf.synthetic), checkpoint_id=ckpt.stem, checkpoint_meta={k2: meta[k2] for k2 in (
            "montage_name", "channel_hash", "config_hash", "feature_set_version", "preprocess_config_hash",
            "features_config_hash", "branches", "seed", "synthetic", "label_source", "label_provenance",
            "node_definition", "cortical") if k2 in meta},
        timing_s=timing, temperature=temperature, node_definition=sf.node_definition,
        connectivity_nodes=list(sf.space_nodes), node_relative_power=_node_relative_power(sf),
        node_positions_mm=positions, cortical=sf.info.get("cortical"))
    logger.info("%s -> %s (model confidence %.2f over %d epochs) in %.1f s", result.subject_id, result.predicted_subtype,
                result.model_confidence, result.n_epochs, timing["total"])
    return result
