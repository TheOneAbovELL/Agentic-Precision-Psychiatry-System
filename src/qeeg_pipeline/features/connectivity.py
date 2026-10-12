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


def compute_connectivity(epochs_uv: np.ndarray, sfreq: float, montage: Montage, bands: dict[str, list[float]],
                         cfg: ConnectivityConfig) -> tuple[np.ndarray, list[str], dict]:
    """Return ``(conn, band_names, info)`` with ``conn`` shaped (epochs, bands, channels, channels)."""
    from mne_connectivity import spectral_connectivity_time

    if cfg.measure is None:
        raise ValueError("connectivity.measure is null (family disabled); set wpli, coh or plv")
    method = MEASURES.get(cfg.measure.lower())
    if method is None:
        raise ValueError(f"unknown connectivity measure '{cfg.measure}' (use wpli, coh or plv)")
    if epochs_uv.ndim != 3 or epochs_uv.shape[1] != montage.n_channels:
        raise ValueError(f"expected (epochs, {montage.n_channels}, times), got {epochs_uv.shape}")
    n_ep, n_ch, n_t = epochs_uv.shape
    epoch_s = n_t / sfreq
    band_names = list(bands)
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
    idx = np.arange(n_ch)
    conn[:, :, idx, idx] = cfg.diagonal
    conn = np.clip(np.nan_to_num(conn, nan=0.0), 0.0, 1.0).astype(np.float32)
    elapsed = time.perf_counter() - t0
    info = {"measure": method, "mode": cfg.mode, "freqs_hz": [float(f) for f in freqs],
            "n_cycles": [round(float(c), 3) for c in n_cycles], "bands": band_names, "diagonal": cfg.diagonal,
            "seconds_total": round(elapsed, 3), "seconds_per_epoch": round(elapsed / max(n_ep, 1), 4)}
    logger.info("connectivity %s: %d epochs x %d bands x %dx%d in %.1f s (%.1f ms/epoch)", method, n_ep,
                len(band_names), n_ch, n_ch, elapsed, 1000 * elapsed / max(n_ep, 1))
    return conn, band_names, info
