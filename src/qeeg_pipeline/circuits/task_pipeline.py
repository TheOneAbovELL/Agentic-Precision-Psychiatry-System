"""Event-locked trials from a continuous recording (the MODMA dot-probe), cleaned like every other recording.

The fixed-window preprocessing in ``preprocessing.pipeline`` cuts 2 s windows; a task needs windows locked to the cue. This
module runs the SAME cleaning steps (filter and resample, bad channels, average reference, ICA with ICLabel) on the continuous
data and only then epochs around the cue marks, rejecting trials by the same peak-to-peak rule. The cleaned trials are
projected to cortical regions with the montage's operator so ``task_scores`` can score them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mne
import numpy as np

from qeeg_pipeline.config import ProjectConfig
from qeeg_pipeline.cortical import get_operator
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.bad_channels import detect_bad_channels, interpolate_bad_channels
from qeeg_pipeline.preprocessing.epoching import rereference
from qeeg_pipeline.preprocessing.filtering import filter_and_resample
from qeeg_pipeline.preprocessing.ica import run_ica

TMIN_S, TMAX_S = -0.2, 1.2  # the cue is at 0 s; baseline -0.2..0, power window 0.3..0.7, wPLI window 0..0.5
MIN_TRIALS = 20  # a block with fewer clean trials is not scored


@dataclass
class TaskTrials:
    sfreq: float
    t0_s: float  # position of the cue inside a trial window (seconds from the start)
    regions: dict[str, np.ndarray]  # block -> (trials, regions, times) in nA*m
    region_labels: tuple[str, ...]
    counts: dict[str, dict[str, int]] = field(default_factory=dict)  # block -> {found, kept}
    qc: dict[str, Any] = field(default_factory=dict)


def clean_continuous(raw: mne.io.BaseRaw, cfg: ProjectConfig, montage: Montage, *, seed: int | None = None) -> tuple[mne.io.BaseRaw, dict]:
    pre = cfg.preprocess
    seed = pre.random_seed if seed is None else seed
    raw, log = filter_and_resample(raw, pre)
    report = detect_bad_channels(raw, pre.bad_channels, montage)
    raw, _ = interpolate_bad_channels(raw, report, pre.bad_channels)
    raw, _ = rereference(raw, pre.reference)
    raw, _, dec = run_ica(
        raw, pre.ica, seed=seed, n_interpolated=len(report.bads), average_reference=(pre.reference.lower() == "average"), eog=None
    )
    return raw, {
        "sfreq_out": float(raw.info["sfreq"]),
        "n_bad_channels": len(report.bads),
        "ica_removed": list(dec.removed) if dec is not None else [],
    }


def block_trials(raw: mne.io.BaseRaw, cue_onsets_s: dict[str, list[float]], cfg: ProjectConfig, montage: Montage) -> TaskTrials:
    """Clean ``raw``, epoch around the cue marks of every block, drop trials by the peak-to-peak rule, project to regions."""
    clean, qc = clean_continuous(raw, cfg, montage)
    sf = float(clean.info["sfreq"])
    limit = cfg.preprocess.epoch.reject_peak_to_peak_uv
    reject_uv = float(limit) if limit is not None else 200.0
    op = get_operator(montage, cfg.features.cortical)
    regions: dict[str, np.ndarray] = {}
    counts: dict[str, dict[str, int]] = {}
    for block, onsets in cue_onsets_s.items():
        usable = [t for t in onsets if t + TMIN_S >= 0 and t + TMAX_S <= clean.times[-1]]
        counts[block] = {"found": len(onsets), "kept": 0}
        if not usable:
            continue
        events = np.array([[int(round(t * sf)), 0, 1] for t in usable], int)
        ep = mne.Epochs(clean, events, event_id=1, tmin=TMIN_S, tmax=TMAX_S, baseline=None, preload=True, reject=None, verbose="ERROR")
        arr = ep.get_data(picks="eeg") * 1e6
        keep = np.ptp(arr, axis=-1).max(axis=1) <= reject_uv
        counts[block]["kept"] = int(keep.sum())
        if keep.sum() >= MIN_TRIALS:
            regions[block] = op.project(arr[keep].astype(np.float32))
    return TaskTrials(sf, -TMIN_S, regions, tuple(op.labels), counts, qc)
