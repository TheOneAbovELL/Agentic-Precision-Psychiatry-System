"""Numba kernels for sample entropy and Higuchi fractal dimension, run in parallel over many series (WU-41).

The two per-series kernels and the regression helper are copied from antropy 0.2.2
(https://github.com/raphaelvallat/antropy, BSD 3-clause licence, Copyright (c) 2018 Raphael Vallat):
``antropy.entropy._numba_sampen``, ``antropy.fractal._higuchi_fd`` and ``antropy.utils._linear_regression``.
They are vendored, unchanged in arithmetic, for one reason: antropy compiles all of its numba functions eagerly
at import (about 14 s per process on the development machine, IMPROVEMENTS I-010) and does not cache them.
Here they compile once per machine (``cache=True``) and are called from ``prange`` loops over every
epoch-channel series. ``tests/test_features_families.py`` checks that the results are bit-identical to calling
antropy itself.
"""
from __future__ import annotations

from math import floor, log

import numpy as np
from numba import njit, prange

EPSILON = 1e-9   # antropy.utils.epsilon


@njit(cache=True)
def _numba_sampen(sequence, order, r):  # pragma: no cover - compiled by numba
    """Sample entropy with the Chebyshev distance (antropy's fast path, used there for < 5000 samples)."""
    size = sequence.size
    numerator = 0
    denominator = 0
    for offset in range(1, size - order):
        n_numerator = int(abs(sequence[order] - sequence[order + offset]) >= r)
        n_denominator = 0
        for idx in range(order):
            n_numerator += abs(sequence[idx] - sequence[idx + offset]) >= r
            n_denominator += abs(sequence[idx] - sequence[idx + offset]) >= r
        if n_numerator == 0:
            numerator += 1
        if n_denominator == 0:
            denominator += 1
        prev_in_diff = int(abs(sequence[order] - sequence[offset + order]) >= r)
        for idx in range(1, size - offset - order):
            out_diff = int(abs(sequence[idx - 1] - sequence[idx + offset - 1]) >= r)
            in_diff = int(abs(sequence[idx + order] - sequence[idx + offset + order]) >= r)
            n_numerator += in_diff - out_diff
            n_denominator += prev_in_diff - out_diff
            prev_in_diff = in_diff
            if n_numerator == 0:
                numerator += 1
            if n_denominator == 0:
                denominator += 1
    if denominator == 0:
        return np.nan  # undefined: no templates of length m matched within r
    elif numerator == 0:
        return np.inf
    else:
        return -log(numerator / denominator)


@njit(cache=True)
def _linear_regression(x, y):  # pragma: no cover - compiled by numba
    n_times = x.size
    sx2 = 0.0
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    for j in range(n_times):
        sx2 += x[j] ** 2
        sx += x[j]
        sxy += x[j] * y[j]
        sy += y[j]
    den = n_times * sx2 - (sx ** 2)
    num = n_times * sxy - sx * sy
    slope = num / (den + EPSILON)
    intercept = np.mean(y) - slope * np.mean(x)
    return slope, intercept


@njit(cache=True)
def _higuchi_fd(x, kmax):  # pragma: no cover - compiled by numba
    n_times = x.size
    lk = np.empty(kmax)
    x_reg = np.empty(kmax)
    y_reg = np.empty(kmax)
    for k in range(1, kmax + 1):
        lm = np.empty((k,))
        for m in range(k):
            ll = 0.0
            n_max = floor((n_times - m - 1) / k)
            n_max = int(n_max)
            for j in range(1, n_max + 1):
                ll += abs(x[m + j * k] - x[m + (j - 1) * k])
            ll /= k
            ll *= (n_times - 1) / (k * n_max)
            lm[m] = ll
        m_lm = 0.0
        for m in range(k):
            m_lm += lm[m]
        m_lm /= k
        lk[k - 1] = m_lm
        x_reg[k - 1] = log(1.0 / k)
        y_reg[k - 1] = log(m_lm) if m_lm > 0 else -np.inf
    higuchi, _ = _linear_regression(x_reg, y_reg)
    return higuchi


@njit(parallel=True, cache=True)
def sampen_batch(series, order, r):  # pragma: no cover - compiled by numba
    out = np.empty(series.shape[0])
    for i in prange(series.shape[0]):
        out[i] = _numba_sampen(series[i], order, r[i])
    return out


@njit(parallel=True, cache=True)
def higuchi_batch(series, kmax):  # pragma: no cover - compiled by numba
    out = np.empty(series.shape[0])
    for i in prange(series.shape[0]):
        out[i] = _higuchi_fd(series[i], kmax)
    return out
