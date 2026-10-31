"""WU-14: nonlinear / complexity features per epoch and channel.

Hjorth parameters (activity, mobility, complexity), sample entropy and Higuchi fractal dimension, using
``antropy``'s numba kernels for the last two. Constant or very short signals never produce NaN or crash:
undefined values are set to 0 (sample entropy) or 1 (fractal dimension) and counted in the returned info.

Speed (WU-41): the two antropy kernels used to be called once per epoch and channel from Python (9 600 calls
for a 10-minute, 32-channel recording), and importing antropy compiled all of its numba code (~14 s per
process, I-010). The kernels are now vendored in ``_nonlinear_kernels.py`` (BSD-3, attribution there), cached on
disk by numba and run from ``prange`` loops over all series; the values are bit-identical to antropy's
(``tests/test_features_families.py``). If numba cannot provide the batch, antropy is called per series.

Plain-language note: these describe the *shape* of the signal rather than its frequency content. Hjorth
mobility is roughly the dominant frequency, complexity how far the waveform is from a pure sine; sample
entropy measures unpredictability (a sine is predictable, white noise is not); the fractal dimension
measures how "rough" the trace is between 1 (a smooth line) and 2 (fills the plane).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from qeeg_pipeline.config.schema import NonlinearConfig

logger = logging.getLogger(__name__)
_BATCH: dict[str, Any] = {}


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


def _batch_kernels() -> tuple[Callable[..., np.ndarray], Callable[..., np.ndarray]] | None:
    """The parallel kernels (compiled or loaded from numba's disk cache once per process), or None if numba cannot
    provide them - the caller then calls antropy per series. The compile time is reported, not hidden."""
    if "kernels" in _BATCH:
        return _BATCH["kernels"]
    t0 = time.perf_counter()
    try:
        from qeeg_pipeline.features._nonlinear_kernels import higuchi_batch, sampen_batch
        probe = np.ascontiguousarray(np.random.default_rng(0).normal(size=(2, 64)))
        probe.setflags(write=False)
        sampen_batch(probe, np.int32(2), np.full(2, 0.2))
        higuchi_batch(probe, np.int32(5))
        _BATCH["kernels"] = (sampen_batch, higuchi_batch)
    except Exception as exc:  # noqa: BLE001 - fall back to the per-series loop, loudly
        logger.warning("parallel nonlinear kernels unavailable (%s: %s); using the per-series loop",
                       type(exc).__name__, exc)
        _BATCH["kernels"] = None
    _BATCH["load_s"] = round(time.perf_counter() - t0, 2)
    return _BATCH["kernels"]


def _readonly(x: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(x, dtype=np.float64)
    out.setflags(write=False)
    return out


def sample_entropy_batch(series: np.ndarray, order: int, parallel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Sample entropy of each row of ``series`` (n, t), tolerance r = 0.2 * std (ddof 0), Chebyshev distance.
    Returns ``(values, defined)``; undefined rows (too short, constant, non-finite result) are 0."""
    n, t = series.shape
    std = series.std(axis=1)
    ok = (std > 0) if t >= order + 2 else np.zeros(n, bool)
    out = np.zeros(n)
    kernels = _batch_kernels() if parallel else None
    if ok.any():
        rows = _readonly(series[ok])
        if kernels is not None and t < 5000:              # antropy itself uses this kernel below 5000 samples
            vals = kernels[0](rows, np.int32(order), 0.2 * std[ok])
        else:
            import antropy as ant  # slow import (eager JIT, I-010): only on the fallback path
            vals = np.array([ant.sample_entropy(r, order=order) for r in rows])
        out[ok] = vals
    finite = np.isfinite(out)
    out[~finite] = 0.0
    return out, ok & finite


def higuchi_batch(series: np.ndarray, kmax: int, parallel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Higuchi fractal dimension of each row; undefined rows (too short, constant, non-finite) are 1."""
    n, t = series.shape
    ok = (series.std(axis=1) > 0) if t > kmax * 2 else np.zeros(n, bool)
    out = np.ones(n)
    kernels = _batch_kernels() if parallel else None
    if ok.any():
        rows = _readonly(series[ok])
        if kernels is not None:
            vals = kernels[1](rows, np.int32(kmax))
        else:
            import antropy as ant
            vals = np.array([ant.higuchi_fd(r, kmax=kmax) for r in rows])
        out[ok] = vals
    finite = np.isfinite(out)
    out[~finite] = 1.0
    return out, ok & finite


def compute_nonlinear(epochs_uv: np.ndarray, cfg: NonlinearConfig, parallel: bool = True,
                      ) -> tuple[np.ndarray, list[str], dict]:
    """Return ``(features (epochs, channels, F) float32, names, info)``."""
    if epochs_uv.ndim != 3:
        raise ValueError(f"expected (epochs, channels, times), got {epochs_uv.shape}")
    n_ep, n_ch, n_t = epochs_uv.shape
    if parallel and (cfg.sample_entropy or cfg.fractal_dimension):
        _batch_kernels()                       # one-off compile/cache load, reported separately below
    t0 = time.perf_counter()
    cols: list[np.ndarray] = []
    names: list[str] = []
    n_undefined = 0
    series = epochs_uv.reshape(n_ep * n_ch, n_t).astype(np.float64)
    if cfg.hjorth:
        act, mob, comp = hjorth(epochs_uv)
        cols += [act, mob, comp]
        names += ["hjorth_activity", "hjorth_mobility", "hjorth_complexity"]
    if cfg.sample_entropy:
        se, defined = sample_entropy_batch(series, cfg.sample_entropy_order, parallel)
        n_undefined += int((~defined).sum())
        cols.append(se.reshape(n_ep, n_ch))
        names.append("sample_entropy")
    if cfg.fractal_dimension:
        if cfg.fractal_dimension.lower() != "higuchi":
            raise ValueError(f"unknown fractal_dimension '{cfg.fractal_dimension}' (implemented: higuchi)")
        fd, defined = higuchi_batch(series, cfg.higuchi_kmax, parallel)
        n_undefined += int((~defined).sum())
        cols.append(fd.reshape(n_ep, n_ch))
        names.append("higuchi_fd")
    feats = np.stack(cols, axis=-1).astype(np.float32) if cols else np.zeros((n_ep, n_ch, 0), np.float32)
    feats = np.nan_to_num(feats)
    elapsed = time.perf_counter() - t0
    info = {"seconds_total": round(elapsed, 3), "seconds_per_epoch": round(elapsed / max(n_ep, 1), 4),
            "n_undefined_set_to_default": n_undefined, "sample_entropy_order": cfg.sample_entropy_order,
            "higuchi_kmax": cfg.higuchi_kmax, "parallel_kernels": bool(parallel and _BATCH.get("kernels") is not None),
            "kernel_load_s": _BATCH.get("load_s")}
    logger.info("nonlinear: %d epochs x %d ch in %.1f s (%.1f ms/epoch), %d undefined values defaulted",
                n_ep, n_ch, elapsed, 1000 * elapsed / max(n_ep, 1), n_undefined)
    return feats, names, info
