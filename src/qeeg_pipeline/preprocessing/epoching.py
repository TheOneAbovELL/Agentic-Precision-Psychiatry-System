"""WU-10: re-referencing, fixed-length epoching, and amplitude/flatness rejection.

Plain-language note: EEG is always a voltage *difference*; the reference is the point everything is
measured against. The average reference subtracts the mean of all channels at every instant, so no
single electrode dominates; it needs a reasonably full head coverage, which is why it is recorded in
the metadata and should be reconsidered for montages with few channels. Epochs are fixed windows
(2 s here) that feed the feature extractor and the models. Epochs with a huge peak-to-peak swing
(a remaining blink or movement) or a flat channel are dropped, and a subject with too few clean
epochs is excluded rather than quietly contributing noise.
"""
from __future__ import annotations

import logging
from typing import Any

import mne
import numpy as np

from qeeg_pipeline.config.schema import EpochConfig
from qeeg_pipeline.preprocessing.base import PreprocessingError, StepLog

logger = logging.getLogger(__name__)


def rereference(raw: mne.io.BaseRaw, reference: str) -> tuple[mne.io.BaseRaw, StepLog]:
    """``average``, ``none`` (leave as recorded) or a channel name. Returns a new Raw."""
    out = raw.copy().load_data()
    ref = (reference or "none").strip()
    if ref.lower() == "average":
        out.set_eeg_reference("average", projection=False, verbose="ERROR")
        applied = "average"
    elif ref.lower() == "none":
        applied = "none (as recorded)"
    elif ref in out.ch_names:
        out.set_eeg_reference([ref], projection=False, verbose="ERROR")
        applied = ref
    else:
        raise PreprocessingError(f"unknown reference '{reference}': use average, none or a channel name")
    return out, StepLog("rereference", params={"reference": ref}, details={"applied": applied})


def expected_epoch_count(duration_s: float, length_s: float, overlap_s: float, sfreq: float) -> int:
    """Number of fixed-length windows that fit: floor((T - L) / (L - O)) + 1 (in samples, like MNE)."""
    n_times = int(round(duration_s * sfreq))
    win = int(round(length_s * sfreq))
    step = win - int(round(overlap_s * sfreq))
    if n_times < win:
        return 0
    return (n_times - win) // step + 1


def make_epochs(raw: mne.io.BaseRaw, cfg: EpochConfig, min_clean_epochs: int | None,
                ) -> tuple[mne.Epochs, StepLog]:
    """Cut fixed windows, drop epochs by peak-to-peak / flatness, refuse subjects with too few left."""
    sfreq = float(raw.info["sfreq"])
    epochs = mne.make_fixed_length_epochs(raw, duration=cfg.length_s, overlap=cfg.overlap_s, preload=True,
                                          verbose="ERROR")
    # every window that fitted, including any already dropped for crossing a BAD annotation (a join between two segments),
    # because drop_log is indexed over all of them
    n_total = len(epochs.drop_log)
    reject = {"eeg": cfg.reject_peak_to_peak_uv * 1e-6} if cfg.reject_peak_to_peak_uv else None
    flat = {"eeg": cfg.flat_uv * 1e-6} if cfg.flat_uv is not None else None
    if reject or flat:
        epochs.drop_bad(reject=reject, flat=flat, verbose="ERROR")
    n_clean = len(epochs)
    if cfg.max_kept and n_clean > cfg.max_kept:           # D-038: the first N clean epochs (bounded storage)
        epochs = epochs[: cfg.max_kept]
    kept = epochs.selection.tolist()
    dropped = {i: list(r) for i, r in enumerate(epochs.drop_log) if r and tuple(r) != ("IGNORED",)}   # not the cap
    n_kept = len(epochs)
    starts = (np.arange(n_total) * (cfg.length_s - cfg.overlap_s)).round(3)
    details: dict[str, Any] = {
        "sfreq": sfreq, "n_samples_per_epoch": int(round(cfg.length_s * sfreq)),
        "n_total": n_total, "n_clean": n_clean, "n_kept": n_kept, "n_dropped": n_total - n_clean,
        "n_not_used_cap": n_clean - n_kept,
        "kept_indices": kept, "dropped": {int(i): r for i, r in dropped.items()},
        "dropped_start_times_s": [float(starts[i]) for i in dropped],
        "excluded_subject": False,
    }
    log = StepLog("epoching", params={"length_s": cfg.length_s, "overlap_s": cfg.overlap_s,
                                      "reject_peak_to_peak_uv": cfg.reject_peak_to_peak_uv, "flat_uv": cfg.flat_uv,
                                      "max_kept": cfg.max_kept,
                                      "min_clean_epochs": min_clean_epochs}, details=details)
    logger.info("epochs: %d total, %d clean, %d kept (cap %s), %d dropped (ptp>%s µV / flat<%s µV)", n_total, n_clean,
                n_kept, cfg.max_kept, n_total - n_clean, cfg.reject_peak_to_peak_uv, cfg.flat_uv)
    if min_clean_epochs is not None and n_kept < min_clean_epochs:
        details["excluded_subject"] = True
        err = PreprocessingError(f"only {n_kept} clean epochs (< min_clean_epochs_per_subject={min_clean_epochs}); "
                                 f"subject excluded")
        err.step_log = log  # type: ignore[attr-defined]  # the evidence travels with the rejection
        raise err
    return epochs, log


def epochs_to_array_uv(epochs: mne.Epochs) -> np.ndarray:
    """(n_epochs, n_channels, n_times) float32 in microvolts."""
    return (epochs.get_data(copy=True) * 1e6).astype(np.float32)

