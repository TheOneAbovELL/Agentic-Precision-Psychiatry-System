"""Resting circuit scores: network connectivity between cortical regions, per band, pooled over epochs.

Input is a recording's cortical region time courses ``(epochs, regions, times)`` (the output of
``CorticalOperator.project`` on clean epochs) and the region labels. Output is one value per (circuit, band, node pair),
then one raw value per circuit. Two connectivity measures are implemented, chosen in the protocol by a pre-specified rule:

* ``wpli`` - weighted phase-lag index (Vinck 2011), pooled over every Welch segment of every epoch (one estimate per
  recording, not an average of noisy per-epoch estimates). Insensitive to zero-lag mixing.
* ``aec_orth`` - amplitude-envelope correlation after pairwise orthogonalisation (Hipp 2012, Brookes 2012): the part of
  one signal in phase with the other is removed before envelopes are correlated, which also removes zero-lag leakage.

A node is one or more regions; a node pair's value is the mean over its region pairs. Nothing here uses a diagnosis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from qeeg_pipeline.circuits.protocol import Protocol

MEASURES = ("wpli", "aec_orth")


class ScoreError(ValueError):
    """The input cannot be scored (wrong shape, missing region, too little data)."""


# ---------------------------------------------------------------------------------------------- node resolution
def resolve_nodes(protocol: Protocol, circuit_id: str, labels: list[str] | tuple[str, ...]) -> dict[str, list[int]]:
    """Node name -> region indices in ``labels``. A region the operator does not have is an error, not a silent drop."""
    index = {lab: i for i, lab in enumerate(labels)}
    out: dict[str, list[int]] = {}
    for node, regions in protocol.circuits[circuit_id].nodes.items():
        missing = [r for r in regions if r not in index]
        if missing:
            raise ScoreError(f"circuit {circuit_id} node {node}: regions {missing} are not in the cortical operator")
        out[node] = [index[r] for r in regions]
    return out


# ---------------------------------------------------------------------------------------------------- estimators
def _segments(x: np.ndarray, nperseg: int, step: int) -> np.ndarray:
    n_seg = (x.shape[-1] - nperseg) // step + 1
    shape = x.shape[:-1] + (n_seg, nperseg)
    strides = x.strides[:-1] + (x.strides[-1] * step, x.strides[-1])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)


def pooled_wpli(
    x: np.ndarray, sfreq: float, bands: dict[str, list[float]], *, segment_s: float = 1.0, overlap: float = 0.5
) -> dict[str, np.ndarray]:
    """wPLI of every region pair, one ``(regions, regions)`` matrix per band, pooled over all segments and epochs."""
    if x.ndim != 3:
        raise ScoreError(f"expected (epochs, regions, times), got {x.shape}")
    n_ep, n_reg, n_t = x.shape
    nperseg = min(int(round(segment_s * sfreq)), n_t)
    step = max(int(round(nperseg * (1 - overlap))), 1)
    xx = np.ascontiguousarray(x, dtype=np.float32)
    xx = xx - xx.mean(axis=-1, keepdims=True)
    seg = _segments(xx, nperseg, step) * np.hanning(nperseg).astype(np.float32)  # (E, R, S, T)
    spec = np.fft.rfft(seg, axis=-1).astype(np.complex64)  # (E, R, S, F)
    spec = spec.transpose(0, 2, 1, 3).reshape(-1, n_reg, spec.shape[-1])  # (E*S, R, F)
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sfreq)
    out: dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            raise ScoreError(f"band {name} has no frequency bin at {freqs[1]:.2f} Hz resolution; increase segment_s")
        xb = spec[:, :, mask]  # (N, R, Fb)
        num = np.zeros((n_reg, n_reg), np.float64)
        den = np.zeros((n_reg, n_reg), np.float64)
        for chunk in range(0, xb.shape[0], 64):  # bound memory
            c = xb[chunk : chunk + 64]
            im = (c[:, :, None, :] * np.conj(c[:, None, :, :])).imag  # (n, R, R, Fb)
            num += im.sum(axis=(0, 3))
            den += np.abs(im).sum(axis=(0, 3))
        m = np.where(den > 0, np.abs(num) / np.maximum(den, 1e-20), 0.0)
        np.fill_diagonal(m, np.nan)
        out[name] = m
    return out


def aec_orth(x: np.ndarray, sfreq: float, bands: dict[str, list[float]], *, trim_s: float = 0.25) -> dict[str, np.ndarray]:
    """Orthogonalised amplitude-envelope correlation of every region pair, per band, Fisher-averaged over epochs."""
    if x.ndim != 3:
        raise ScoreError(f"expected (epochs, regions, times), got {x.shape}")
    n_ep, n_reg, n_t = x.shape
    trim = int(round(trim_s * sfreq))
    if n_t <= 2 * trim + 8:
        raise ScoreError("epochs are too short for envelope correlation after trimming")
    out: dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        sos = butter(4, [lo, hi], btype="band", fs=sfreq, output="sos")
        filt = sosfiltfilt(sos, x.astype(np.float64), axis=-1)
        a = hilbert(filt, axis=-1)[..., trim : n_t - trim]  # (E, R, T')
        env = np.abs(a)
        zero = (env - env.mean(-1, keepdims=True)) / np.maximum(env.std(-1, keepdims=True), 1e-20)
        m = np.zeros((n_reg, n_reg))
        for i in range(n_reg):
            ai = a[:, i]
            unit_i = np.conj(ai) / np.maximum(np.abs(ai), 1e-20)
            for j in range(i + 1, n_reg):
                aj = a[:, j]
                # j with the part in phase with i removed, and i with the part in phase with j removed
                oj = np.abs(np.imag(aj * unit_i))
                oi = np.abs(np.imag(ai * np.conj(aj) / np.maximum(np.abs(aj), 1e-20)))
                cj = _corr_rows(zero[:, i], oj)
                ci = _corr_rows(zero[:, j], oi)
                r = 0.5 * (np.arctanh(np.clip(cj, -0.999, 0.999)) + np.arctanh(np.clip(ci, -0.999, 0.999)))
                m[i, j] = m[j, i] = float(np.tanh(r.mean()))
        np.fill_diagonal(m, np.nan)
        out[name] = m
    return out


def _corr_rows(z_ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Per-epoch Pearson correlation of an already z-scored row set with another row set."""
    o = (other - other.mean(-1, keepdims=True)) / np.maximum(other.std(-1, keepdims=True), 1e-20)
    return (z_ref * o).mean(-1)


def region_connectivity(x: np.ndarray, sfreq: float, bands: dict[str, list[float]], measure: str) -> dict[str, np.ndarray]:
    if measure == "wpli":
        return pooled_wpli(x, sfreq, bands)
    if measure == "aec_orth":
        return aec_orth(x, sfreq, bands)
    raise ScoreError(f"unknown measure '{measure}' (use one of {MEASURES})")


# -------------------------------------------------------------------------------------------------- circuit pairs
def node_pair_value(mat: np.ndarray, a: list[int], b: list[int]) -> float:
    """Mean connectivity between two nodes (all region pairs between them; a region paired with itself is skipped)."""
    vals = [mat[i, j] for i in a for j in b if i != j]
    return float(np.nanmean(vals)) if vals else float("nan")


def resting_pair_values(
    region_epochs: np.ndarray,
    sfreq: float,
    labels: list[str] | tuple[str, ...],
    protocol: Protocol,
    measure: str | None = None,
    *,
    min_epochs: int = 20,
) -> pd.Series:
    """One value per (circuit, band, node pair) for the protocol's resting circuits.

    Index: ``"D|alpha|AG_L-AG_R"``. The region subset is the union of every node used, so the cost does not depend on how
    many of the 68 regions exist.
    """
    measure = measure or protocol.resting_measures["default"]
    if region_epochs.shape[0] < min_epochs:
        raise ScoreError(f"{region_epochs.shape[0]} epochs; at least {min_epochs} are needed for a stable estimate")
    if region_epochs.shape[1] != len(labels):
        raise ScoreError(f"{region_epochs.shape[1]} regions but {len(labels)} labels")
    nodes_by_circuit = {cid: resolve_nodes(protocol, cid, labels) for cid in protocol.resting_circuits}
    union = sorted({i for nodes in nodes_by_circuit.values() for idxs in nodes.values() for i in idxs})
    position = {r: k for k, r in enumerate(union)}
    mats = region_connectivity(region_epochs[:, union, :], sfreq, protocol.band_list(), measure)
    values: dict[str, float] = {}
    for cid, nodes in nodes_by_circuit.items():
        for a, b in protocol.circuits[cid].pairs:
            ia, ib = [position[r] for r in nodes[a]], [position[r] for r in nodes[b]]
            for band, mat in mats.items():
                values[f"{cid}|{band}|{a}-{b}"] = node_pair_value(mat, ia, ib)
    return pd.Series(values, name=measure, dtype=float)


def circuit_raw_values(pair_values: pd.Series) -> pd.DataFrame:
    """Mean over the pairs of each circuit, per band: rows circuits, columns bands."""
    parts = pair_values.index.to_series().str.split("|", expand=True)
    parts.columns = ["circuit", "band", "pair"]
    return pair_values.groupby([parts["circuit"], parts["band"]]).mean().unstack("band")


def frontal_midline_theta(region_epochs: np.ndarray, sfreq: float, labels: list[str] | tuple[str, ...], protocol: Protocol) -> float:
    """EXPLORATORY proxy for cognitive control (never used in the primary assignment): log10 relative theta power over the
    protocol's frontal-midline regions."""
    spec = protocol.circuits["C"].exploratory_proxy
    if not spec:
        raise ScoreError("the protocol defines no exploratory proxy for cognitive control")
    index = {lab: i for i, lab in enumerate(labels)}
    idx = [index[r] for r in spec["nodes"] if r in index]
    if not idx:
        raise ScoreError("frontal-midline regions are not in the cortical operator")
    x = region_epochs[:, idx, :].astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    freqs = np.fft.rfftfreq(x.shape[-1], 1.0 / sfreq)
    psd = (np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), axis=-1)) ** 2).mean(axis=(0, 1))
    lo, hi = protocol.bands[spec["band"]]
    total = (freqs >= 1.0) & (freqs < 45.0)
    theta = (freqs >= lo) & (freqs < hi)
    return float(np.log10(max(psd[theta].sum() / max(psd[total].sum(), 1e-30), 1e-30)))
