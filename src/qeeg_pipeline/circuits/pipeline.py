"""From a recording file to circuit scores, through the project's existing preprocessing and cortical projection.

    recording -> preprocess_recording (same cleaning as everywhere) -> clean 2 s epochs -> CorticalOperator.project
              -> resting_pair_values (per circuit, band, node pair) -> circuit_raw_values

Nothing in the cleaning or the projection is specific to the biotype work, so every dataset goes through the same steps
and a result states the preprocessing hash, the cortical operator hash and the protocol hash it was produced with.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits.protocol import Protocol
from qeeg_pipeline.circuits.scores import circuit_raw_values, frontal_midline_theta, resting_pair_values
from qeeg_pipeline.config import ProjectConfig
from qeeg_pipeline.cortical import CorticalOperator, get_operator
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.pipeline import load_processed, preprocess_recording

logger = logging.getLogger(__name__)


class CircuitPipelineError(RuntimeError):
    """The recording was rejected by preprocessing or cannot be scored."""


@dataclass
class RecordingScores:
    subject_id: str
    measure: str
    n_epochs: int
    pair_values: pd.Series  # (circuit|band|pair) -> value
    circuit_raw: pd.DataFrame  # circuits x bands
    fm_theta: float | None  # exploratory proxy, not used in the primary assignment
    provenance: dict[str, Any]


def scores_from_epochs(
    epochs_uv: np.ndarray,
    sfreq: float,
    op: CorticalOperator,
    protocol: Protocol,
    *,
    subject_id: str = "",
    measure: str | None = None,
    qc: dict[str, Any] | None = None,
) -> RecordingScores:
    """Score clean epochs ``(epochs, channels, times)`` in microvolts that are already average-referenced."""
    regions = op.project(epochs_uv)
    measure = measure or protocol.resting_measures["default"]
    pairs = resting_pair_values(regions, sfreq, list(op.labels), protocol, measure)
    fm = frontal_midline_theta(regions, sfreq, list(op.labels), protocol) if protocol.circuits["C"].exploratory_proxy else None
    prov = {
        "protocol_sha": protocol.sha,
        "protocol_version": protocol.protocol_version,
        "measure": measure,
        "operator_hash": op.content_hash,
        "montage": op.montage,
        "n_epochs": int(epochs_uv.shape[0]),
        "sfreq": float(sfreq),
        **(qc or {}),
    }
    return RecordingScores(subject_id, measure, int(epochs_uv.shape[0]), pairs, circuit_raw_values(pairs), fm, prov)


def split_halves(epochs_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Odd and even epochs: two interleaved halves of the same recording (split-half reliability, gate G1)."""
    return epochs_uv[0::2], epochs_uv[1::2]


def recording_scores(
    path: str | Path,
    cfg: ProjectConfig,
    montage: Montage,
    protocol: Protocol,
    *,
    subject_id: str | None = None,
    measure: str | None = None,
    work_dir: str | Path | None = None,
    synthetic: bool = False,
    session: str = "",
) -> RecordingScores:
    """Preprocess one recording file and score it. A recording rejected by preprocessing raises ``CircuitPipelineError``
    with the reason (the QC record says where), it is never silently skipped."""
    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="circuits_"))
    qc = preprocess_recording(path, cfg, montage, out_dir=work, subject_id=subject_id, synthetic=synthetic, session=session)
    if qc.status != "ok" or qc.output_path is None:
        raise CircuitPipelineError(f"{qc.subject_id} rejected at {qc.reject_stage}: {qc.reject_reason}")
    epochs, meta = load_processed(qc.output_path)
    op = get_operator(montage, cfg.features.cortical)
    info = {
        "preprocess_config_hash": qc.preprocess_config_hash,
        "n_epochs_kept": int(epochs.shape[0]),
        "channel_reduction": bool(qc.channel_reduction),
    }
    return scores_from_epochs(epochs, float(meta["sfreq"]), op, protocol, subject_id=qc.subject_id, measure=measure, qc=info)


def scores_table(items: list[RecordingScores], *, bands: list[str]) -> pd.DataFrame:
    """One row per recording, one column per ``circuit|band`` raw score (the input of harmonisation and z-scoring)."""
    rows = {}
    for it in items:
        flat = {f"{c}|{b}": it.circuit_raw.loc[c, b] for c in it.circuit_raw.index for b in bands if b in it.circuit_raw.columns}
        rows[it.subject_id] = flat
    return pd.DataFrame.from_dict(rows, orient="index")


def composite_circuit_scores(z_table: pd.DataFrame, protocol: Protocol, bands: list[str] | None = None) -> pd.DataFrame:
    """Circuit z-score = mean over the primary bands of the z-scored ``circuit|band`` columns (protocol: circuit_score)
    a task circuit has the single column ``circuit|task``."""
    bands = bands or list(protocol.bands)
    out = {}
    for cid in protocol.circuit_ids:
        names = bands if cid in protocol.resting_circuits else ["task"]
        cols = [f"{cid}|{b}" for b in names if f"{cid}|{b}" in z_table.columns]
        if cols:
            out[cid] = z_table[cols].mean(axis=1)
    return pd.DataFrame(out)
