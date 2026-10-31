"""Synthetic multichannel EEG generator (plumbing tests only).

Generates "realistic-enough" EEG for ANY montage and sampling rate:

* a 1/f background per channel,
* band-limited oscillations (delta..gamma) with a spatial profile taken from the montage's regions,
  a per-subject random gain, and a share common to all channels (crude volume conduction),
* one class per registry biotype (``knowledge_base/biotypes.yaml``), built from ASSUMED sensor-level proxies
  for each biotype's circuits: band gains per region or channel, lateralisation, and lagged inter-region coupling
  on top of a baseline coupling every class shares (all parameters in ``configs/synthetic.yaml``),
* a per-subject multiplier on each class's effects (``effect_jitter``) so classes overlap instead of being
  trivially separable (IMPROVEMENTS I-012),
* optional artifacts: eye blinks on frontal channels, muscle bursts on temporal channels, one flat or
  noisy bad channel, and mains line noise.

Nothing here is clinical: the classes carry biotype ids so the whole product speaks the project's language,
but the signals encode this project's assumptions, not biotype data, and the knowledge base's qEEG
expectations were written from the same assumptions - on synthetic data a "match" is true by construction.

Determinism: each subject has its own seed derived from the cohort seed, the archetype index and the
subject index, so the same config gives byte-identical files and no two subjects share a draw.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from qeeg_pipeline.config.schema import ArchetypeConfig, SyntheticConfig, config_hash
from qeeg_pipeline.montage import Montage, dig_montage

logger = logging.getLogger(__name__)

_TRAILING_DIGITS = re.compile(r"(\d+)$")


# ---- helpers ---------------------------------------------------------------------------------------
def hemisphere(channel: str) -> str:
    """'left', 'right' or 'midline' from the 10-20 naming rule (odd = left, even = right, z = midline)."""
    m = _TRAILING_DIGITS.search(channel)
    if m is None:
        return "midline"
    return "left" if int(m.group(1)) % 2 == 1 else "right"


def subject_seed(cohort_seed: int, archetype_index: int, subject_index: int) -> int:
    """Independent, reproducible seed per subject (hashed so neighbours are unrelated)."""
    key = f"{cohort_seed}:{archetype_index}:{subject_index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def pink_noise(rng: np.random.Generator, n_times: int, fs: float, exponent: float, rms_uv: float) -> np.ndarray:
    """1/f^exponent noise with the given RMS, built by shaping white noise in the frequency domain."""
    white = rng.standard_normal(n_times)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_times, 1.0 / fs)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = freqs[nonzero] ** (-exponent / 2.0)   # amplitude ~ f^(-exp/2) -> power ~ f^(-exp)
    scale[0] = 0.0
    out = np.fft.irfft(spectrum * scale, n=n_times)
    return out * (rms_uv / (out.std() + 1e-12))


def band_noise(rng: np.random.Generator, n_times: int, fs: float, center: float, width: float) -> np.ndarray:
    """Unit-RMS band-limited noise: white noise windowed with a Gaussian around ``center`` in frequency."""
    white = rng.standard_normal(n_times)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_times, 1.0 / fs)
    sigma = max(width / 2.0, 0.25)
    spectrum *= np.exp(-0.5 * ((freqs - center) / sigma) ** 2)
    out = np.fft.irfft(spectrum, n=n_times)
    return out / (out.std() + 1e-12)


def region_of(montage: Montage, channel: str) -> list[str]:
    return [r for r, members in montage.regions.items() if channel in members]


# ---- generation ------------------------------------------------------------------------------------
@dataclass
class InjectedArtifacts:
    """What was injected into one subject, so later tests can check it was found and removed."""
    blink_times_s: list[float] = field(default_factory=list)
    muscle_windows_s: list[tuple[float, float]] = field(default_factory=list)
    bad_channel: str | None = None
    bad_channel_kind: str | None = None
    line_noise_hz: float | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "n_blinks": len(self.blink_times_s),
            "n_muscle_bursts": len(self.muscle_windows_s),
            "bad_channel": self.bad_channel or "",
            "bad_channel_kind": self.bad_channel_kind or "",
            "line_noise_hz": self.line_noise_hz if self.line_noise_hz is not None else "",
            "blink_times_s": json.dumps([round(t, 3) for t in self.blink_times_s]),
            "muscle_windows_s": json.dumps([[round(a, 3), round(b, 3)] for a, b in self.muscle_windows_s]),
        }


def channel_band_gain(cfg: SyntheticConfig, arche: ArchetypeConfig, montage: Montage,
                      channel: str, band: str, effect: float = 1.0) -> float:
    """Amplitude multiplier for one channel and band: region profile x archetype x lateralisation.
    ``effect`` scales the archetype's own deviations (gain g becomes g**effect; 0 = reference profile)."""
    gain = 1.0
    regions = region_of(montage, channel)
    for r in regions:
        gain *= cfg.region_profile.get(band, {}).get(r, 1.0)
        gain *= arche.region_band_gain.get(r, {}).get(band, 1.0) ** effect
    gain *= arche.band_gain.get(band, 1.0) ** effect
    gain *= arche.channel_band_gain.get(channel, {}).get(band, 1.0) ** effect
    lat = arche.lateralisation.get(band, 0.0) * effect
    if lat:
        side = hemisphere(channel)
        if side == "right":
            gain *= float(np.exp(lat / 2.0))
        elif side == "left":
            gain *= float(np.exp(-lat / 2.0))
    return gain


def generate_subject(cfg: SyntheticConfig, montage: Montage, arche: ArchetypeConfig, seed: int,
                     fs: float | None = None, duration_s: float | None = None,
                     ) -> tuple[np.ndarray, InjectedArtifacts]:
    """Return ``(data_uv, injected)`` with ``data_uv`` shaped (n_channels, n_times) in microvolts."""
    fs = float(fs or cfg.fs_hz)
    duration_s = float(duration_s or cfg.duration_s)
    n_ch, n_t = montage.n_channels, int(round(fs * duration_s))
    rng = np.random.default_rng(seed)
    subject_gain = float(np.exp(rng.normal(0.0, cfg.subject_variability)))
    effect = float(max(0.0, rng.normal(1.0, cfg.effect_jitter))) if cfg.effect_jitter > 0 else 1.0
    data = np.zeros((n_ch, n_t), dtype=np.float64)

    # 1) background: a common 1/f part seen by every channel (volume conduction) plus an independent part
    common_bg = pink_noise(rng, n_t, fs, cfg.background_exponent, cfg.background_amp_uv) * np.sqrt(cfg.common_fraction)
    for i in range(n_ch):
        data[i] += common_bg + pink_noise(rng, n_t, fs, cfg.background_exponent,
                                          cfg.background_amp_uv) * np.sqrt(1.0 - cfg.common_fraction)

    # 2) band oscillations: common part (all channels) + independent part, scaled per channel
    for band, center in cfg.band_centers_hz.items():
        width, base_amp = cfg.band_width_hz[band], cfg.band_amp_uv[band]
        common = band_noise(rng, n_t, fs, center, width) * np.sqrt(cfg.common_fraction)
        for i, ch in enumerate(montage.channels):
            indep = band_noise(rng, n_t, fs, center, width) * np.sqrt(1.0 - cfg.common_fraction)
            amp = base_amp * subject_gain * channel_band_gain(cfg, arche, montage, ch, band, effect)
            data[i] += amp * (common + indep)

    # 3) coupling: one shared oscillation into two region groups, the second lagged. The baseline couplings
    #    are present in every class; an archetype entry with the same regions and band replaces the baseline
    #    one (stronger or weaker), moved towards the baseline strength by the subject's ``effect``.
    for cpl in effective_couplings(cfg, arche, effect):
        members_a = [c for c in montage.regions.get(cpl.regions[0], ()) if c in montage.channels]
        members_b = [c for c in montage.regions.get(cpl.regions[1], ()) if c in montage.channels]
        if not members_a or not members_b:
            logger.warning("coupling %s skipped: regions missing from montage '%s'", cpl.regions, montage.name)
            continue
        shared = band_noise(rng, n_t, fs, cfg.band_centers_hz[cpl.band], cfg.band_width_hz[cpl.band])
        amp = cfg.band_amp_uv[cpl.band] * cpl.strength * subject_gain
        lag = int(round(cpl.lag_ms / 1000.0 * fs))
        lagged = np.roll(shared, lag)
        for ch in members_a:
            data[montage.index(ch)] += amp * shared
        for ch in members_b:
            data[montage.index(ch)] += amp * lagged

    # 4) artifacts
    inj = InjectedArtifacts()
    art = cfg.artifacts
    t = np.arange(n_t) / fs
    if art.blink_rate_per_min > 0:
        n_blinks = rng.poisson(art.blink_rate_per_min * duration_s / 60.0)
        half = art.blink_duration_s / 2.0
        for _ in range(n_blinks):
            t0 = float(rng.uniform(half, duration_s - half))
            inj.blink_times_s.append(t0)
            shape = np.exp(-0.5 * ((t - t0) / (half / 2.0)) ** 2)   # Gaussian bump, ~duration wide
            for i, ch in enumerate(montage.channels):
                w = 1.0 if ch.upper().startswith("FP") else (0.4 if ch.upper().startswith("F") else 0.0)
                if w:
                    data[i] += w * art.blink_amp_uv * shape
    if art.muscle_rate_per_min > 0:
        temporal = [c for c in montage.channels if c.upper().startswith(("T", "FT", "TP"))]
        n_bursts = rng.poisson(art.muscle_rate_per_min * duration_s / 60.0) if temporal else 0
        for _ in range(n_bursts):
            length = float(rng.uniform(0.5, 1.5))
            t0 = float(rng.uniform(0.0, max(duration_s - length, 0.0)))
            a, b = int(t0 * fs), int((t0 + length) * fs)
            inj.muscle_windows_s.append((t0, t0 + length))
            lo, hi = art.muscle_band_hz
            burst = band_noise(rng, b - a, fs, (lo + hi) / 2.0, hi - lo) * art.muscle_amp_uv
            for ch in temporal:
                data[montage.index(ch), a:b] += burst * float(rng.uniform(0.6, 1.0))
    if art.line_noise_uv > 0:
        inj.line_noise_hz = art.mains_hz
        data += art.line_noise_uv * np.sqrt(2.0) * np.sin(2 * np.pi * art.mains_hz * t + rng.uniform(0, 2 * np.pi))
    # the bad channel comes last so a "flat" channel really is flat (no mains, no oscillations)
    if art.bad_channel_prob > 0 and rng.uniform() < art.bad_channel_prob:
        i = int(rng.integers(n_ch))
        inj.bad_channel = montage.channels[i]
        if rng.uniform() < 0.5:
            inj.bad_channel_kind = "flat"
            data[i] = rng.normal(0.0, 0.01, n_t)
        else:
            inj.bad_channel_kind = "noisy"
            data[i] += rng.normal(0.0, 8.0 * cfg.background_amp_uv, n_t)

    return data.astype(np.float32), inj


def reference_archetype(cfg: SyntheticConfig) -> ArchetypeConfig:
    """The class without deviations from the default profile (``no_dysfunction`` in the shipped config)."""
    for a in cfg.archetypes:
        if not (a.band_gain or a.region_band_gain or a.channel_band_gain or a.lateralisation or a.coupling):
            return a
    raise ValueError("the synthetic config has no reference class (one without deviations)")


def effective_couplings(cfg: SyntheticConfig, arche: ArchetypeConfig, effect: float = 1.0) -> list[Any]:
    """Baseline couplings with the archetype's replacements, strengths interpolated by ``effect``."""
    def key(c: Any) -> tuple[str, str, str]:
        regions = sorted(c.regions)
        return (regions[0], regions[1], c.band)
    base = {key(c): c for c in cfg.baseline_coupling}
    out = dict(base)
    for c in arche.coupling:
        b = base.get(key(c))
        ref = b.strength if b is not None else 0.0
        out[key(c)] = c.model_copy(update={"strength": max(0.0, ref + effect * (c.strength - ref))})
    return list(out.values())


def to_raw(data_uv: np.ndarray, montage: Montage, fs: float, meas_date: str) -> mne.io.RawArray:
    """Wrap microvolt data as an MNE Raw with channel positions and a fixed measurement date."""
    info = mne.create_info(list(montage.channels), sfreq=fs, ch_types="eeg")
    raw = mne.io.RawArray(data_uv.astype(np.float64) * 1e-6, info, verbose="ERROR")
    raw.set_montage(dig_montage(montage), verbose="ERROR")
    raw.set_meas_date(datetime.fromisoformat(meas_date).replace(tzinfo=UTC))
    raw.info["subject_info"] = {"his_id": "SYNTHETIC"}  # travels into the EDF/FIF header
    return raw


def write_recording(raw: mne.io.BaseRaw, path_stem: Path, fmt: str) -> Path:
    """Write EDF (needs the ``edfio`` writer) or FIF; falls back to FIF if EDF is unavailable."""
    fmt = fmt.lower()
    if fmt == "edf":
        try:
            path = path_stem.with_suffix(".edf")
            raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")
            return path
        except ImportError as exc:  # edfio missing -> fall back loudly (other errors propagate)
            logger.warning("EDF export unavailable (%s); writing FIF instead", exc)
            fmt = "fif"
    if fmt == "fif":
        path = path_stem.with_name(path_stem.name + "_raw.fif")
        raw.save(path, fmt="single", overwrite=True, verbose="ERROR")  # float32 (int16 would need cal factors)
        return path
    raise ValueError(f"unsupported file_format '{fmt}' (use edf or fif)")


def synthetic_participants(meta: pd.DataFrame, seed: int) -> pd.DataFrame:
    """An Appendix-1 participant sheet for a synthetic cohort, so the clinical-scale path is exercised end to end.

    Age, sex and the HAM-A / MADRS totals are drawn at random and INDEPENDENTLY of the class: no association between
    scales and subtypes exists in synthetic data, and none may be reported. Every row says it is synthetic."""
    rng = np.random.default_rng([seed, 2026])
    n = len(meta)
    return pd.DataFrame({
        "participant_id": meta["subject_id"], "recording_file": meta["path"], "recording_condition": "resting_eyes_closed",
        "age_years": rng.integers(18, 61, n), "sex": rng.choice(["male", "female"], n),
        "ham_a_total": rng.integers(4, 36, n), "madrs_total": rng.integers(4, 46, n),
        "biotype_label": meta["archetype"], "label_source": "other",
        "label_source_other": "synthetic generator (SYNTHETIC DATA)",
        "remarks": "SYNTHETIC - generated recording, not a person; scales drawn at random"})


def generate_cohort(cfg: SyntheticConfig, montage: Montage, out_dir: str | Path, *,
                    fs: float | None = None, duration_s: float | None = None,
                    subjects_per_archetype: int | None = None) -> pd.DataFrame:
    """Generate the whole cohort into ``out_dir`` and write ``metadata.csv`` + ``synthetic_config.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fs = float(fs or cfg.fs_hz)
    duration_s = float(duration_s or cfg.duration_s)
    n_per = int(subjects_per_archetype or cfg.subjects_per_archetype)
    rows: list[dict[str, Any]] = []
    sub_no = 0
    for a_idx, arche in enumerate(cfg.archetypes):
        n_this = int(cfg.subjects_per_class.get(arche.name, n_per)) if subjects_per_archetype is None else n_per
        for k in range(n_this):
            sub_no += 1
            sid = f"sub-{sub_no:03d}"
            seed = subject_seed(cfg.seed, a_idx, k)
            data, inj = generate_subject(cfg, montage, arche, seed, fs=fs, duration_s=duration_s)
            raw = to_raw(data, montage, fs, cfg.meas_date)
            path = write_recording(raw, out / sid, cfg.file_format)
            rows.append({
                "subject_id": sid, "archetype": arche.name, "archetype_index": a_idx, "seed": seed,
                "path": str(path.relative_to(out)), "fs_hz": fs, "duration_s": duration_s,
                "n_channels": montage.n_channels, "montage": montage.name,
                "channel_hash": montage.channel_hash, "synthetic": True, **inj.to_record(),
            })
            logger.info("wrote %s (%s, %s)", path.name, arche.name, path.stat().st_size // 1024)
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    synthetic_participants(meta, cfg.seed).to_csv(out / "participants.csv", index=False)
    formats_written = sorted({Path(p).suffix.lstrip(".") for p in meta["path"]})
    (out / "synthetic_config.json").write_text(
        json.dumps({"config_hash": config_hash(cfg), "fs_hz": fs, "duration_s": duration_s,
                    "file_formats_written": formats_written,
                    "subjects_per_archetype": n_per, "subjects_per_class": cfg.subjects_per_class or None,
                    "montage": montage.name,
                    "channel_hash": montage.channel_hash, "config": cfg.model_dump(mode="json")},
                   indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    logger.info("cohort: %d subjects, %d channels, %.1f MB in %s", len(meta), montage.n_channels, total_mb, out)
    return meta
