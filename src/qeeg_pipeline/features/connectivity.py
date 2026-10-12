"""WU-13: per-epoch functional connectivity, one (channels x channels) matrix per band.

The measure is chosen in config behind one interface (``wpli`` default, ``coh`` and ``plv``
alternatives) so it can be swapped without touching callers. Output is (epochs, bands, channels,
channels), symmetric, with the diagonal set to ``connectivity.diagonal`` (0: a channel's connection to
itself is excluded; graph self-loops are added explicitly, later, by the GCN adjacency builder).

Why wPLI by default - volume conduction in one paragraph. Every scalp electrode sees a blurred mix of
the same brain sources, so two neighbouring channels are correlated *with zero time lag* even when
no two brain regions are talking to each other. Coherence and PLV count this zero-lag similarity as
"connectivity", which inflates every matrix and especially its near-diagonal entries. The weighted
phase-lag index (Vinck et al. 2011) only counts interactions whose phase difference is consistently
non-zero (the imaginary part of the cross-spectrum), so instantaneous mixing contributes nothing. Its
costs: it is blind to genuine zero-lag coupling, it is biased upward for short data (a 2 s epoch gives
few samples per band), and it is noisier than coherence. Coherence and PLV are kept as config options
for comparison; the choice is reported with every artifact.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from qeeg_pipeline.config.schema import ConnectivityConfig
from qeeg_pipeline.montage import Montage

logger = logging.getLogger(__name__)

MEASURES = {"wpli": "wpli", "coh": "coh", "coherence": "coh", "plv": "plv"}


def _segments(x: np.ndarray, nperseg: int, step: int) -> np.ndarray:
    """(..., times) -> (..., n_segments, nperseg) using strides (no copy)."""
    n_seg = (x.shape[-1] - nperseg) // step + 1
    shape = x.shape[:-1] + (n_seg, nperseg)
    strides = x.strides[:-1] + (x.strides[-1] * step, x.strides[-1])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)


def connectivity_fft(epochs_uv: np.ndarray, sfreq: float, bands: dict[str, list[float]], method: str,
                     segment_s: float, overlap: float, chunk: int = 8) -> np.ndarray:
    """Vectorised Welch-segment estimator of wpli / coh / plv -> (epochs, bands, ch, ch), upper+lower filled.

    Per epoch: Hann-windowed segments -> FFT -> cross-spectra S_xy(seg, f). Then over the segments and the
    frequency bins of each band:  wpli = |sum Im S_xy| / sum |Im S_xy| ;  coh = |sum S_xy|^2 / (sum S_xx sum S_yy) ;
    plv = |mean exp(i arg S_xy)|.  Same definitions as the mne backend; the time-frequency decomposition differs
    (Welch segments instead of multitapers per frequency), so values agree closely but not bit-for-bit.
    """
    n_ep, n_ch, n_t = epochs_uv.shape
    nperseg = min(int(round(segment_s * sfreq)), n_t)
    step = max(int(round(nperseg * (1 - overlap))), 1)
    win = np.hanning(nperseg).astype(np.float32)
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sfreq)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in bands.values()]
    for name, m in zip(bands, masks):
        if not m.any():
            raise ValueError(f"fft backend: band '{name}' has no frequency bin at resolution {freqs[1]:.2f} Hz; "
                             f"increase connectivity.segment_s")
    out = np.zeros((n_ep, len(bands), n_ch, n_ch), np.float32)
    x = np.ascontiguousarray(epochs_uv, dtype=np.float32)
    x = x - x.mean(axis=-1, keepdims=True)
    for e0 in range(0, n_ep, chunk):
        seg = _segments(x[e0:e0 + chunk], nperseg, step) * win                    # (E, C, S, T)
        X = np.fft.rfft(seg, axis=-1).astype(np.complex64)                        # (E, C, S, F)
        Sxy = X[:, :, None] * np.conj(X[:, None, :])                               # (E, C, C, S, F)
        for b, mask in enumerate(masks):
            s = Sxy[..., mask]                                                     # (E, C, C, S, Fb)
            if method == "wpli":
                im = s.imag
                num = np.abs(im.sum(axis=(-1, -2)))
                den = np.abs(im).sum(axis=(-1, -2))
                val = np.where(den > 0, num / np.maximum(den, 1e-20), 0.0)
            elif method == "coh":
                sxy = s.sum(axis=(-1, -2))
                auto = np.real(np.einsum("eccsf->ec", s))                          # sum S_xx per channel
                val = np.abs(sxy) ** 2 / np.maximum(auto[:, :, None] * auto[:, None, :], 1e-20)
            else:  # plv
                phase = s / np.maximum(np.abs(s), 1e-20)
                val = np.abs(phase.mean(axis=(-1, -2)))
            out[e0:e0 + chunk, b] = val
    return out


def compute_connectivity(epochs_uv: np.ndarray, sfreq: float, montage: Montage, bands: dict[str, list[float]],
                         cfg: ConnectivityConfig) -> tuple[np.ndarray, list[str], dict]:
    """Return ``(conn, band_names, info)`` with ``conn`` shaped (epochs, bands, channels, channels)."""
    if cfg.measure is None:
        raise ValueError("connectivity.measure is null (family disabled); set wpli, coh or plv")
    method = MEASURES.get(cfg.measure.lower())
    if method is None:
        raise ValueError(f"unknown connectivity measure '{cfg.measure}' (use wpli, coh or plv)")
    if epochs_uv.ndim != 3 or epochs_uv.shape[1] != montage.n_channels:
        raise ValueError(f"expected (epochs, {montage.n_channels}, times), got {epochs_uv.shape}")
    if cfg.backend not in ("mne", "fft"):
        raise ValueError(f"unknown connectivity backend '{cfg.backend}' (mne | fft)")
    n_ep, n_ch, n_t = epochs_uv.shape
    band_names = list(bands)
    idx = np.arange(n_ch)

    if cfg.backend == "fft":
        t0 = time.perf_counter()
        conn = connectivity_fft(epochs_uv, sfreq, bands, method, cfg.segment_s, cfg.segment_overlap)
        conn = 0.5 * (conn + np.swapaxes(conn, -1, -2))   # exact symmetry (float32 rounding otherwise)
        conn[:, :, idx, idx] = cfg.diagonal
        conn = np.clip(np.nan_to_num(conn, nan=0.0), 0.0, 1.0).astype(np.float32)
        elapsed = time.perf_counter() - t0
        info = {"measure": method, "backend": "fft", "segment_s": cfg.segment_s, "segment_overlap": cfg.segment_overlap,
                "bands": band_names, "diagonal": cfg.diagonal, "seconds_total": round(elapsed, 3),
                "seconds_per_epoch": round(elapsed / max(n_ep, 1), 5)}
        logger.info("connectivity %s [fft]: %d epochs x %d bands x %dx%d in %.2f s (%.1f ms/epoch)", method, n_ep,
                    len(band_names), n_ch, n_ch, elapsed, 1000 * elapsed / max(n_ep, 1))
        return conn, band_names, info

    from mne_connectivity import spectral_connectivity_time

    epoch_s = n_t / sfreq
    fmin = tuple(float(bands[b][0]) for b in band_names)
    fmax = tuple(float(bands[b][1]) for b in band_names)
    f_lo, f_hi = min(fmin), min(max(fmax), sfreq / 2.0 - cfg.freq_step_hz)
    freqs = np.arange(f_lo, f_hi + 1e-9, cfg.freq_step_hz)
    n_cycles = np.maximum(freqs * cfg.n_cycles_factor, 1.0)
    # a wavelet/taper window must fit inside the epoch
    too_long = n_cycles / freqs > epoch_s
    if too_long.any():
        n_cycles = np.where(too_long, freqs * epoch_s * 0.9, n_cycles)

    t0 = time.perf_counter()
    con = spectral_connectivity_time(
        epochs_uv.astype(np.float64), freqs=freqs, method=method, average=False, sfreq=float(sfreq),
        fmin=fmin, fmax=fmax, faverage=True, mode=cfg.mode, n_cycles=n_cycles, n_jobs=1, verbose="ERROR")
    dense = con.get_data(output="dense")               # (epochs, nodes, nodes, bands), lower triangle filled
    if dense.shape != (n_ep, n_ch, n_ch, len(band_names)):
        raise RuntimeError(f"unexpected connectivity shape {dense.shape}")
    conn = np.transpose(dense, (0, 3, 1, 2))           # (epochs, bands, ch, ch)
    conn = conn + np.transpose(conn, (0, 1, 3, 2))      # symmetrise (one triangle is zero)
    conn[:, :, idx, idx] = cfg.diagonal
    conn = np.clip(np.nan_to_num(conn, nan=0.0), 0.0, 1.0).astype(np.float32)
    elapsed = time.perf_counter() - t0
    info = {"measure": method, "backend": "mne", "mode": cfg.mode, "freqs_hz": [float(f) for f in freqs],
            "n_cycles": [round(float(c), 3) for c in n_cycles], "bands": band_names, "diagonal": cfg.diagonal,
            "seconds_total": round(elapsed, 3), "seconds_per_epoch": round(elapsed / max(n_ep, 1), 4)}
    logger.info("connectivity %s: %d epochs x %d bands x %dx%d in %.1f s (%.1f ms/epoch)", method, n_ep,
                len(band_names), n_ch, n_ch, elapsed, 1000 * elapsed / max(n_ep, 1))
    return conn, band_names, info
