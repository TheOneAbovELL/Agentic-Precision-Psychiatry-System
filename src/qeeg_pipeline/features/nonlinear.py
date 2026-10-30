"""WU-14: nonlinear / complexity features per epoch and channel.

Hjorth parameters (activity, mobility, complexity), sample entropy and Higuchi fractal dimension, using
``antropy`` (numba-accelerated) for the last two. Constant or very short signals never produce NaN or
crash: undefined values are set to 0 and counted in the returned info.

Plain-language note: these describe the *shape* of the signal rather than its frequency content. Hjorth
mobility is roughly the dominant frequency, complexity how far the waveform is from a pure sine; sample
entropy measures unpredictability (a sine is predictable, white noise is not); the fractal dimension
measures how "rough" the trace is between 1 (a smooth line) and 2 (fills the plane).
"""
from __future__ import annotations

import logging
import time

import numpy as np

from qeeg_pipeline.config.schema import NonlinearConfig

logger = logging.getLogger(__name__)


def hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activity, mobility, complexity along the last axis; 0 where undefined (constant signal)."""
    x = x.astype(np.float64)
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var_x, var_dx, var_ddx = x.var(axis=-1), dx.var(axis=-1), ddx.var(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mobility = np.sqrt(var_dx / var_x)
        mob_dx = np.sqrt(var_ddx / var_dx)
        complexity = mob_dx / mobility
    mobility = np.where(var_x > 0, mobility, 0.0)
    complexity = np.where((var_x > 0) & (var_dx > 0), complexity, 0.0)
    return var_x, np.nan_to_num(mobility), np.nan_to_num(complexity)


def compute_nonlinear(epochs_uv: np.ndarray, cfg: NonlinearConfig) -> tuple[np.ndarray, list[str], dict]:
    """Return ``(features (epochs, channels, F) float32, names, info)``."""
    import antropy as ant

    if epochs_uv.ndim != 3:
        raise ValueError(f"expected (epochs, channels, times), got {epochs_uv.shape}")
    n_ep, n_ch, n_t = epochs_uv.shape
    t0 = time.perf_counter()
    cols: list[np.ndarray] = []
    names: list[str] = []
    n_undefined = 0
    if cfg.hjorth:
        act, mob, comp = hjorth(epochs_uv)
        cols += [act, mob, comp]
        names += ["hjorth_activity", "hjorth_mobility", "hjorth_complexity"]
    if cfg.sample_entropy:
        se = np.zeros((n_ep, n_ch))
        for i in range(n_ep):
            for j in range(n_ch):
                x = epochs_uv[i, j].astype(np.float64)
                if n_t < cfg.sample_entropy_order + 2 or x.std() == 0:
                    n_undefined += 1
                    continue
                v = ant.sample_entropy(x, order=cfg.sample_entropy_order)
                if not np.isfinite(v):
                    n_undefined += 1
                    v = 0.0
                se[i, j] = v
        cols.append(se)
        names.append("sample_entropy")
    if cfg.fractal_dimension:
        if cfg.fractal_dimension.lower() != "higuchi":
            raise ValueError(f"unknown fractal_dimension '{cfg.fractal_dimension}' (implemented: higuchi)")
        fd = np.ones((n_ep, n_ch))
        for i in range(n_ep):
            for j in range(n_ch):
                x = epochs_uv[i, j].astype(np.float64)
                if n_t <= cfg.higuchi_kmax * 2 or x.std() == 0:
                    n_undefined += 1
                    continue
                v = ant.higuchi_fd(x, kmax=cfg.higuchi_kmax)
                if not np.isfinite(v):
                    n_undefined += 1
                    v = 1.0
                fd[i, j] = v
        cols.append(fd)
        names.append("higuchi_fd")
    feats = np.stack(cols, axis=-1).astype(np.float32) if cols else np.zeros((n_ep, n_ch, 0), np.float32)
    feats = np.nan_to_num(feats)
    elapsed = time.perf_counter() - t0
    info = {"seconds_total": round(elapsed, 3), "seconds_per_epoch": round(elapsed / max(n_ep, 1), 4),
            "n_undefined_set_to_default": n_undefined, "sample_entropy_order": cfg.sample_entropy_order,
            "higuchi_kmax": cfg.higuchi_kmax}
    logger.info("nonlinear: %d epochs x %d ch in %.1f s (%.1f ms/epoch), %d undefined values defaulted",
                n_ep, n_ch, elapsed, 1000 * elapsed / max(n_ep, 1), n_undefined)
    return feats, names, info
