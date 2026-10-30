"""WU-12: spectral features per epoch and channel, plus pair (asymmetry) and regional features.

Everything is shaped by the montage: per-channel arrays are (epochs, channels, features); pair and
regional arrays are built from the montage's ``homologous_pairs`` and ``regions`` and are skipped with
a logged warning when the montage lacks them. Nothing assumes a channel count or a sampling rate.

Plain-language note: the power spectral density (PSD) says how much signal there is at each
frequency. Welch's method averages the spectra of short overlapping windows, which trades frequency
resolution for a much less noisy estimate. Band power is the area under the PSD between two
frequencies; relative power divides by the total so recordings with different gains become
comparable; asymmetry compares the two hemispheres at mirrored electrodes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import welch

from qeeg_pipeline.config.schema import FeaturesConfig
from qeeg_pipeline.montage import Montage

logger = logging.getLogger(__name__)


@dataclass
class SpectralFeatures:
    per_channel: np.ndarray                 # (epochs, channels, n_features) float32
    per_channel_names: list[str]
    pairs: np.ndarray                       # (epochs, n_pair_features) float32 (may be empty)
    pair_names: list[str]
    regional: np.ndarray                    # (epochs, n_regional_features) float32 (may be empty)
    regional_names: list[str]
    freqs: np.ndarray                       # Welch frequency grid
    psd: np.ndarray                         # (epochs, channels, freqs) µV²/Hz
    notes: list[str] = field(default_factory=list)


def welch_psd(epochs_uv: np.ndarray, sfreq: float, window_s: float | None, overlap: float,
              ) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD along the last axis. Returns ``(freqs, psd)`` with psd shaped like the input minus time."""
    n_times = epochs_uv.shape[-1]
    nperseg = n_times if not window_s else min(int(round(window_s * sfreq)), n_times)
    noverlap = int(nperseg * overlap)
    freqs, psd = welch(epochs_uv.astype(np.float64), fs=sfreq, window="hann", nperseg=nperseg,
                       noverlap=noverlap, axis=-1, detrend="constant")
    return freqs, psd


def band_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs < hi)


def band_power(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Trapezoidal integral of the PSD over [lo, hi) along the last axis (µV²)."""
    sel = band_mask(freqs, lo, hi)
    if sel.sum() < 2:   # fewer than two bins: fall back to sum * df so narrow bands never return 0
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        return psd[..., sel].sum(axis=-1) * df
    return np.trapezoid(psd[..., sel], freqs[sel], axis=-1)


def compute_spectral(epochs_uv: np.ndarray, sfreq: float, montage: Montage, cfg: FeaturesConfig) -> SpectralFeatures:
    """Spectral feature set for ``epochs_uv`` shaped (epochs, channels, times) in microvolts."""
    if epochs_uv.ndim != 3 or epochs_uv.shape[1] != montage.n_channels:
        raise ValueError(f"expected (epochs, {montage.n_channels}, times) for montage '{montage.name}', got {epochs_uv.shape}")
    sp = cfg.spectral
    bands = cfg.bands_hz
    freqs, psd = welch_psd(epochs_uv, sfreq, cfg.psd.window_s, cfg.psd.overlap)
    notes: list[str] = []

    abs_pow = {b: band_power(psd, freqs, lo, hi) for b, (lo, hi) in bands.items()}   # each (epochs, channels)
    total = np.sum([abs_pow[b] for b in bands], axis=0)
    total = np.maximum(total, 1e-12)

    cols: list[np.ndarray] = []
    names: list[str] = []
    if sp.absolute_power:
        for b in bands:
            cols.append(abs_pow[b])
            names.append(f"abs_{b}")
    if sp.relative_power:
        for b in bands:
            cols.append(abs_pow[b] / total)
            names.append(f"rel_{b}")
    if sp.peak_frequency_range_hz:
        lo, hi = sp.peak_frequency_range_hz
        sel = band_mask(freqs, lo, hi)
        if sel.sum() == 0:
            notes.append(f"peak frequency skipped: no PSD bins in {lo}-{hi} Hz (resolution {freqs[1] - freqs[0]:.2f} Hz)")
            logger.warning(notes[-1])
        else:
            peak = freqs[sel][np.argmax(psd[..., sel], axis=-1)]
            cols.append(peak)
            names.append(f"peak_freq_{sp.peak_frequency_name}")
    for ratio in sp.ratios:
        a, b = ratio.split("_", 1)
        if a not in bands or b not in bands:
            raise ValueError(f"ratio '{ratio}' refers to unknown band(s); bands are {list(bands)}")
        cols.append(abs_pow[a] / np.maximum(abs_pow[b], 1e-12))
        names.append(f"ratio_{a}_{b}")
    per_channel = np.stack(cols, axis=-1).astype(np.float32) if cols else np.zeros((len(epochs_uv), montage.n_channels, 0), np.float32)

    # pair features (asymmetry) from the montage's homologous pairs: log(right) - log(left)
    pairs = [tuple(p) for p in sp.asymmetry_pairs] if sp.asymmetry_pairs else montage.pairs_present()
    pairs = [p for p in pairs if p[0] in montage.channels and p[1] in montage.channels]
    pair_cols, pair_names = [], []
    if not pairs:
        notes.append(f"asymmetry skipped: montage '{montage.name}' defines no usable homologous pairs")
        logger.warning(notes[-1])
    for b in sp.asymmetry_bands:
        if b not in bands:
            raise ValueError(f"asymmetry band '{b}' is not a configured band")
        for left, right in pairs:
            li, ri = montage.index(left), montage.index(right)
            pair_cols.append(np.log(np.maximum(abs_pow[b][:, ri], 1e-12)) - np.log(np.maximum(abs_pow[b][:, li], 1e-12)))
            pair_names.append(f"asym_{b}_{left}_{right}")
    pair_arr = np.stack(pair_cols, axis=-1).astype(np.float32) if pair_cols else np.zeros((len(epochs_uv), 0), np.float32)

    # regional means of absolute band power
    reg_cols, reg_names = [], []
    if sp.regional:
        if not montage.regions:
            notes.append(f"regional features skipped: montage '{montage.name}' defines no regions")
            logger.warning(notes[-1])
        for region, members in montage.regions.items():
            idx = [montage.index(c) for c in members if c in montage.channels]
            if not idx:
                continue
            for b in bands:
                reg_cols.append(abs_pow[b][:, idx].mean(axis=1))
                reg_names.append(f"region_{region}_abs_{b}")
    reg_arr = np.stack(reg_cols, axis=-1).astype(np.float32) if reg_cols else np.zeros((len(epochs_uv), 0), np.float32)

    return SpectralFeatures(per_channel, names, pair_arr, pair_names, reg_arr, reg_names, freqs,
                            psd.astype(np.float32), notes)
