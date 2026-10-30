"""WU-07: notch, band-pass and resampling on CONTINUOUS data (filter first, epoch later, so filter
edge effects stay at the recording ends and not inside every epoch).

Plain-language note: a band-pass keeps the frequencies we study (0.5-45 Hz in the protocol profile, D-017)
and removes slow drifts below the low edge and high-frequency noise above the high edge. A notch removes
the narrow mains line (50 Hz in India and most of Europe/Asia, 60 Hz in the Americas and parts of Asia)
and its harmonics. Resampling to a fixed ``target_fs`` makes every recording comparable regardless of
the amplifier it came from; MNE low-passes before decimating so no aliasing is introduced.
"""
from __future__ import annotations

import logging

import mne
import numpy as np

from qeeg_pipeline.config.schema import PreprocessConfig
from qeeg_pipeline.preprocessing.base import PreprocessingError, StepLog

logger = logging.getLogger(__name__)


def notch_frequencies(notch_hz: float | None, sfreq: float, harmonics: bool) -> list[float]:
    """Mains frequency and (optionally) its harmonics below Nyquist."""
    if not notch_hz:
        return []
    nyq = sfreq / 2.0
    if notch_hz >= nyq:
        return []
    if not harmonics:
        return [float(notch_hz)]
    return [float(f) for f in np.arange(notch_hz, nyq, notch_hz) if f < nyq - 1.0]


def fir_transition_bandwidths(l_freq: float, h_freq: float, sfreq: float) -> tuple[float, float]:
    """MNE's 'auto' rule, reproduced so the design can be logged (and checked) explicitly."""
    l_trans = min(max(l_freq * 0.25, 2.0), l_freq) if l_freq > 0 else 0.0
    h_trans = min(max(h_freq * 0.25, 2.0), sfreq / 2.0 - h_freq)
    return float(l_trans), float(h_trans)


def filter_and_resample(raw: mne.io.BaseRaw, cfg: PreprocessConfig) -> tuple[mne.io.BaseRaw, StepLog]:
    """Notch -> band-pass -> resample. Returns a new Raw and a log of the exact filter design."""
    out = raw.copy().load_data()
    sfreq_in = float(out.info["sfreq"])
    lo, hi = float(cfg.bandpass_hz[0]), float(cfg.bandpass_hz[1])
    if hi >= sfreq_in / 2.0:
        raise PreprocessingError(f"bandpass high edge {hi} Hz is not below Nyquist ({sfreq_in / 2:g} Hz) for this recording")
    if cfg.target_fs and hi >= float(cfg.target_fs) / 2.0:
        raise PreprocessingError(f"bandpass high edge {hi} Hz is not below Nyquist of target_fs ({cfg.target_fs / 2:g} Hz)")

    notches = notch_frequencies(cfg.notch_hz, sfreq_in, cfg.notch_harmonics)
    if notches:
        out.notch_filter(notches, method="fir", fir_design=cfg.filter_design, phase="zero", verbose="ERROR")

    l_trans, h_trans = fir_transition_bandwidths(lo, hi, sfreq_in)
    out.filter(lo, hi, method="fir", fir_design=cfg.filter_design, phase="zero",
               l_trans_bandwidth=l_trans, h_trans_bandwidth=h_trans, verbose="ERROR")
    filt = mne.filter.create_filter(None, sfreq_in, lo, hi, l_trans_bandwidth=l_trans, h_trans_bandwidth=h_trans,
                                    method="fir", fir_design=cfg.filter_design, phase="zero", verbose="ERROR")

    target = float(cfg.target_fs) if cfg.target_fs else sfreq_in
    resampled = False
    if abs(target - sfreq_in) > 1e-6:
        out.resample(target, npad="auto", verbose="ERROR")
        resampled = True

    log = StepLog(
        step="filter_and_resample",
        params={"bandpass_hz": [lo, hi], "notch_hz": cfg.notch_hz, "notch_harmonics": cfg.notch_harmonics,
                "filter_design": cfg.filter_design, "phase": "zero", "target_fs": target},
        details={"sfreq_in": sfreq_in, "sfreq_out": float(out.info["sfreq"]), "resampled": resampled,
                 "notch_frequencies_applied": notches, "fir_length_samples": int(len(filt)),
                 "fir_length_s": round(len(filt) / sfreq_in, 3), "l_trans_bandwidth_hz": l_trans,
                 "h_trans_bandwidth_hz": h_trans, "n_times_out": int(out.n_times)},
    )
    logger.info("filtered %s: notch %s, band-pass %g-%g Hz (FIR %d taps), %s -> %g Hz",
                getattr(raw, "filenames", [""])[0] or "raw", notches, lo, hi, len(filt), sfreq_in, out.info["sfreq"])
    return out, log
