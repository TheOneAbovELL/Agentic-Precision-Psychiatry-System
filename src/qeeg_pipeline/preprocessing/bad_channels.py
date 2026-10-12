"""WU-08: bad-channel detection with documented thresholds, and interpolation from montage positions.

Three detectors, all on band-passed data in microvolts, all thresholds from config:

* **flat** - channel std below ``flat_std_uv`` (a disconnected or bridged electrode).
* **noisy** - robust z-score of log(std) above ``noisy_z`` (robust z = (x - median) / (1.4826 * MAD)),
  or robust z of the high-frequency share (std above ``hf_cut_hz`` / total std) above ``hf_noise_z``
  (muscle or electrode noise).
* **uncorrelated** - median correlation with its ``neighbour_k`` nearest neighbours (3-D montage
  distance) below ``min_neighbour_corr`` (a channel not recording the brain).

Plain-language note: EEG from neighbouring electrodes is strongly correlated because the skull
blurs everything; a channel that disagrees with all its neighbours is almost certainly broken, not
interesting. Interpolation estimates the channel from its neighbours with spherical splines using the
montage's electrode positions, which is why the montage file must carry positions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import mne
import numpy as np

from qeeg_pipeline.config.schema import BadChannelsConfig
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.base import PreprocessingError, StepLog, data_uv

logger = logging.getLogger(__name__)


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-12:
        return np.zeros_like(x)
    return (x - med) / mad


def nearest_neighbours(raw: mne.io.BaseRaw, k: int) -> dict[str, list[str]]:
    """k nearest channels by Euclidean distance between the montage's 3-D electrode positions."""
    montage = raw.get_montage()
    if montage is None:
        raise PreprocessingError("recording has no montage positions; call align_to_montage/to_raw first")
    pos = montage.get_positions()["ch_pos"]
    names = [c for c in raw.ch_names if c in pos]
    xyz = np.array([pos[c] for c in names])
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    out: dict[str, list[str]] = {}
    kk = min(k, len(names) - 1)
    for i, c in enumerate(names):
        order = np.argsort(d[i])[1:kk + 1]
        out[c] = [names[j] for j in order]
    return out


@dataclass
class BadChannelReport:
    bads: dict[str, list[str]] = field(default_factory=dict)   # channel -> reasons
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    neighbours: dict[str, list[str]] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return list(self.bads)

    def to_dict(self) -> dict[str, Any]:
        return {"bads": self.bads, "metrics": self.metrics}


def detect_bad_channels(raw: mne.io.BaseRaw, cfg: BadChannelsConfig, montage: Montage) -> BadChannelReport:
    """Score every channel and flag the ones breaking a configured threshold. Does not modify ``raw``."""
    if cfg.method not in (None, "robust_stats"):
        raise PreprocessingError(f"unknown bad_channels.method '{cfg.method}' (implemented: robust_stats)")
    names = list(raw.ch_names)
    x = data_uv(raw, picks=names)
    sfreq = float(raw.info["sfreq"])
    # Per-channel statistics are MEDIANS over short windows, so a transient burst (a few seconds of
    # muscle) cannot make a channel look persistently noisy; a genuinely bad electrode is bad in most windows.
    win = max(int(round(cfg.metric_window_s * sfreq)), 1)
    if x.shape[1] < win:
        raise PreprocessingError(f"recording ({x.shape[1] / sfreq:.2f} s) shorter than "
                                 f"bad_channels.metric_window_s={cfg.metric_window_s}")
    n_win = x.shape[1] // win
    xw = x[:, : n_win * win].reshape(len(names), n_win, win)
    std_w = xw.std(axis=2)                                    # (channels, windows)
    std = np.median(std_w, axis=1)
    log_std = np.log(np.maximum(std, 1e-9))
    z_std = robust_z(log_std)

    if cfg.hf_cut_hz < sfreq / 2 - 1:
        hf = data_uv(raw.copy().filter(cfg.hf_cut_hz, None, verbose="ERROR"), picks=names)
        hf_w = hf[:, : n_win * win].reshape(len(names), n_win, win).std(axis=2)
        hf_share = np.median(hf_w / np.maximum(std_w, 1e-9), axis=1)
    else:
        hf_share = np.zeros(len(names))
    z_hf = robust_z(hf_share)

    # neighbour correlation: flat channels are excluded as neighbours (their correlation is undefined)
    flat_mask = std < (cfg.flat_std_uv if cfg.flat_std_uv is not None else 0.0)
    neigh = nearest_neighbours(raw, cfg.neighbour_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(x) if len(names) > 1 else np.ones((1, 1))
    corr = np.nan_to_num(corr)
    idx = {c: i for i, c in enumerate(names)}
    neigh_corr = np.empty(len(names))
    for i, c in enumerate(names):
        usable = [n for n in neigh.get(c, []) if not flat_mask[idx[n]]]
        neigh_corr[i] = np.median([abs(corr[i, idx[n]]) for n in usable]) if usable else 1.0

    std_ratio = std / max(float(np.median(std)), 1e-9)
    hf_ratio = hf_share / max(float(np.median(hf_share)), 1e-9)

    report = BadChannelReport(neighbours=neigh)
    for i, c in enumerate(names):
        reasons: list[str] = []
        if c in raw.info["bads"]:
            reasons.append("marked_bad_on_load")
        if cfg.flat_std_uv is not None and std[i] < cfg.flat_std_uv:
            reasons.append(f"flat(std={std[i]:.3g}uV<{cfg.flat_std_uv})")
        if cfg.noisy_z is not None and z_std[i] > cfg.noisy_z and std_ratio[i] >= cfg.noisy_min_ratio:
            reasons.append(f"noisy(z_logstd={z_std[i]:.2f}>{cfg.noisy_z},ratio={std_ratio[i]:.1f})")
        if cfg.hf_noise_z is not None and z_hf[i] > cfg.hf_noise_z and hf_ratio[i] >= cfg.hf_min_ratio:
            reasons.append(f"hf_noise(z={z_hf[i]:.2f}>{cfg.hf_noise_z},ratio={hf_ratio[i]:.1f})")
        if cfg.min_neighbour_corr is not None and "flat" not in " ".join(reasons) and neigh_corr[i] < cfg.min_neighbour_corr:
            reasons.append(f"uncorrelated(median_r={neigh_corr[i]:.2f}<{cfg.min_neighbour_corr})")
        report.metrics[c] = {"std_uv": float(std[i]), "z_log_std": float(z_std[i]), "std_ratio": float(std_ratio[i]),
                             "hf_share": float(hf_share[i]), "z_hf": float(z_hf[i]), "hf_ratio": float(hf_ratio[i]),
                             "neighbour_corr": float(neigh_corr[i])}
        if reasons:
            report.bads[c] = reasons
    if report.bads:
        logger.info("bad channels in %d/%d: %s", len(report.bads), montage.n_channels, report.bads)
    return report


def interpolate_bad_channels(raw: mne.io.BaseRaw, report: BadChannelReport, cfg: BadChannelsConfig,
                             ) -> tuple[mne.io.BaseRaw, StepLog]:
    """Interpolate the reported channels (spherical splines) or reject the recording if too many."""
    n_bad = len(report.bads)
    limit = cfg.max_interpolate
    if limit is not None and n_bad > limit:
        raise PreprocessingError(f"{n_bad} bad channels {report.names} exceed max_interpolate={limit}; recording rejected")
    out = raw.copy().load_data()
    out.info["bads"] = report.names
    interpolated: list[str] = []
    if report.bads and cfg.interpolate:
        out.interpolate_bads(reset_bads=True, mode="accurate", verbose="ERROR")
        interpolated = report.names
    log = StepLog(
        step="bad_channels",
        params={"method": cfg.method or "robust_stats", "flat_std_uv": cfg.flat_std_uv, "noisy_z": cfg.noisy_z,
                "hf_noise_z": cfg.hf_noise_z, "hf_cut_hz": cfg.hf_cut_hz, "min_neighbour_corr": cfg.min_neighbour_corr,
                "neighbour_k": cfg.neighbour_k, "max_interpolate": limit, "interpolate": cfg.interpolate},
        details={"n_bad": n_bad, "bads": report.bads, "interpolated": interpolated,
                 "still_marked_bad": list(out.info["bads"])},
    )
    return out, log
