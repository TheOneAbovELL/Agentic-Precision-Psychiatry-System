"""WU-05: synthetic cohort generator — loads with MNE, archetypes differ as configured, deterministic,
channel-agnostic. The 8-channel cohort is tiny; 19 and 32 use a few short subjects to stay fast."""
from __future__ import annotations

import hashlib
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.signal import welch

from qeeg_pipeline.config import load_config
from qeeg_pipeline.config.schema import SyntheticConfig
from qeeg_pipeline.data.synthetic import (
    generate_cohort,
    generate_subject,
    hemisphere,
    subject_seed,
    to_raw,
    write_recording,
)
from qeeg_pipeline.montage import Montage, load_montage

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(scope="module")
def syn() -> SyntheticConfig:
    cfg = load_config(profile="synthetic_dev").synthetic
    assert cfg is not None
    return cfg


def band_power(data_uv: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    f, p = welch(data_uv, fs=fs, nperseg=int(2 * fs), axis=-1)
    sel = (f >= lo) & (f < hi)
    return p[..., sel].mean(axis=-1)


def region_idx(m: Montage, region: str) -> list[int]:
    return [m.index(c) for c in m.regions.get(region, ())]


@pytest.mark.parametrize("name, side", [("Fp1", "left"), ("C4", "right"), ("Cz", "midline"),
                                         ("TP9", "left"), ("TP10", "right"), ("Oz", "midline")])
def test_hemisphere_rule(name: str, side: str) -> None:
    assert hemisphere(name) == side


def test_subject_seeds_are_distinct() -> None:
    seeds = {subject_seed(7, a, k) for a in range(6) for k in range(10)}
    assert len(seeds) == 60


@pytest.mark.parametrize("mname", MONTAGES)
def test_generate_subject_shape_and_range(syn: SyntheticConfig, mname: str) -> None:
    m = load_montage(mname)
    data, inj = generate_subject(syn, m, syn.archetypes[0], seed=1, duration_s=10.0)
    assert data.shape == (m.n_channels, int(10.0 * syn.fs_hz))
    assert data.dtype == np.float32 and np.isfinite(data).all()
    rms = data.std(axis=1)
    assert (rms > 1.0).all() and (rms < 200.0).all(), rms  # microvolt scale, not volts


def test_same_seed_identical_arrays(syn: SyntheticConfig) -> None:
    m = load_montage("test8")
    a, _ = generate_subject(syn, m, syn.archetypes[1], seed=99, duration_s=5.0)
    b, _ = generate_subject(syn, m, syn.archetypes[1], seed=99, duration_s=5.0)
    c, _ = generate_subject(syn, m, syn.archetypes[1], seed=100, duration_s=5.0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def _mean_band_power(syn: SyntheticConfig, m: Montage, arche_idx: int, band: tuple[float, float],
                     chans: list[int] | None = None, n: int = 4, dur: float = 20.0) -> float:
    vals = []
    quiet = syn.model_copy(update={"artifacts": syn.artifacts.model_copy(update={
        "blink_rate_per_min": 0.0, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    for k in range(n):
        data, _ = generate_subject(quiet, m, syn.archetypes[arche_idx], subject_seed(1, arche_idx, k), duration_s=dur)
        bp = band_power(data, syn.fs_hz, *band)
        vals.append(bp[chans].mean() if chans is not None else bp.mean())
    return float(np.mean(vals))


def test_archetype_1_has_more_frontal_theta(syn: SyntheticConfig) -> None:
    m = load_montage("std19_1020")
    fr = region_idx(m, "frontal")
    ref = _mean_band_power(syn, m, 0, (4, 8), fr)
    a1 = _mean_band_power(syn, m, 1, (4, 8), fr)
    assert a1 > 2.0 * ref, (ref, a1)  # configured gain 2.5 on amplitude -> ~6x power


def test_archetype_2_low_alpha_high_beta(syn: SyntheticConfig) -> None:
    m = load_montage("std19_1020")
    assert _mean_band_power(syn, m, 2, (8, 13)) < 0.5 * _mean_band_power(syn, m, 0, (8, 13))
    assert _mean_band_power(syn, m, 2, (13, 30)) > 1.5 * _mean_band_power(syn, m, 0, (13, 30))


def test_archetype_3_alpha_is_right_lateralised(syn: SyntheticConfig) -> None:
    m = load_montage("std19_1020")
    left = [m.index(c) for c in ("O1", "P3", "T5")]
    right = [m.index(c) for c in ("O2", "P4", "T6")]
    ratio_ref = _mean_band_power(syn, m, 0, (8, 13), right) / _mean_band_power(syn, m, 0, (8, 13), left)
    ratio_a3 = _mean_band_power(syn, m, 3, (8, 13), right) / _mean_band_power(syn, m, 3, (8, 13), left)
    assert 0.7 < ratio_ref < 1.4 and ratio_a3 > 1.6, (ratio_ref, ratio_a3)


def test_archetype_4_coupling_raises_frontal_parietal_alpha_correlation(syn: SyntheticConfig) -> None:
    """A lagged shared alpha source should make frontal/parietal alpha envelopes co-vary."""
    m = load_montage("std19_1020")

    def fp_corr(a_idx: int) -> float:
        data, _ = generate_subject(syn, m, syn.archetypes[a_idx], subject_seed(3, a_idx, 0), duration_s=20.0)
        raw = to_raw(data, m, syn.fs_hz, syn.meas_date).filter(8, 13, verbose="ERROR")
        x = raw.get_data(picks=[m.index("Fz")])[0]
        y = raw.get_data(picks=[m.index("Pz")])[0]
        lag = int(round(12e-3 * syn.fs_hz))
        return float(np.corrcoef(x[:-lag], y[lag:])[0, 1])

    assert fp_corr(4) > fp_corr(0) + 0.2, (fp_corr(0), fp_corr(4))


def test_default_spatial_profile_posterior_alpha(syn: SyntheticConfig) -> None:
    m = load_montage("std19_1020")
    occ = _mean_band_power(syn, m, 0, (8, 13), region_idx(m, "occipital"))
    fro = _mean_band_power(syn, m, 0, (8, 13), region_idx(m, "frontal"))
    assert occ > 2.0 * fro


def test_artifacts_are_injected_and_recorded(syn: SyntheticConfig) -> None:
    m = load_montage("std19_1020")
    loud = syn.model_copy(update={"artifacts": syn.artifacts.model_copy(update={
        "blink_rate_per_min": 30.0, "muscle_rate_per_min": 10.0, "bad_channel_prob": 1.0, "line_noise_uv": 5.0})})
    data, inj = generate_subject(loud, m, syn.archetypes[0], seed=5, duration_s=20.0)
    assert len(inj.blink_times_s) > 3
    assert len(inj.muscle_windows_s) >= 1 and inj.bad_channel in m.channels
    # blinks: Fp1 peak-to-peak far exceeds a non-frontal channel's
    assert np.ptp(data[m.index("Fp1")]) > 2.0 * np.ptp(data[m.index("Pz")])
    # mains: a sharp 50 Hz line
    f, p = welch(data[m.index("Cz")], fs=syn.fs_hz, nperseg=int(4 * syn.fs_hz))
    assert p[np.argmin(abs(f - 50))] > 10 * p[np.argmin(abs(f - 47))]
    bad = data[m.index(inj.bad_channel)]
    if inj.bad_channel_kind == "flat":
        assert bad.std() < 0.1
    else:
        assert bad.std() > 3 * np.median(data.std(axis=1))


@pytest.mark.parametrize("mname", MONTAGES)
def test_cohort_files_load_with_mne_and_are_deterministic(syn: SyntheticConfig, mname: str, tmp_path: Path) -> None:
    m = load_montage(mname)
    meta = generate_cohort(syn, m, tmp_path / "a", duration_s=4.0, subjects_per_archetype=1)
    assert len(meta) == len(syn.archetypes) and (tmp_path / "a" / "metadata.csv").exists()
    assert set(meta["archetype"]) == {a.name for a in syn.archetypes}
    for _, row in meta.iterrows():
        raw = mne.io.read_raw(tmp_path / "a" / row["path"], preload=True, verbose="ERROR")
        assert raw.info["sfreq"] == syn.fs_hz
        assert raw.ch_names == list(m.channels)
        assert abs(raw.n_times / raw.info["sfreq"] - 4.0) < 1.0 / raw.info["sfreq"] + 1e-9
        data_uv = raw.get_data() * 1e6
        assert 1.0 < np.median(data_uv.std(axis=1)) < 200.0   # survived the int16 round trip in microvolts
    # byte-identical re-run
    generate_cohort(syn, m, tmp_path / "b", duration_s=4.0, subjects_per_archetype=1)
    for _, row in meta.iterrows():
        ha = hashlib.md5((tmp_path / "a" / row["path"]).read_bytes()).hexdigest()
        hb = hashlib.md5((tmp_path / "b" / row["path"]).read_bytes()).hexdigest()
        assert ha == hb, row["path"]
    assert (tmp_path / "a" / "metadata.csv").read_text() == (tmp_path / "b" / "metadata.csv").read_text()


def test_no_two_subjects_identical(syn: SyntheticConfig, tmp_path: Path) -> None:
    m = load_montage("test8")
    meta = generate_cohort(syn, m, tmp_path, duration_s=3.0, subjects_per_archetype=2)
    hashes = [hashlib.md5((tmp_path / p).read_bytes()).hexdigest() for p in meta["path"]]
    assert len(set(hashes)) == len(hashes) == 12
    assert meta["seed"].nunique() == 12


def test_fif_fallback_writer(syn: SyntheticConfig, tmp_path: Path) -> None:
    m = load_montage("test8")
    data, _ = generate_subject(syn, m, syn.archetypes[0], seed=1, duration_s=3.0)
    raw = to_raw(data, m, syn.fs_hz, syn.meas_date)
    p = write_recording(raw, tmp_path / "x", "fif")
    assert p.name == "x_raw.fif"
    back = mne.io.read_raw_fif(p, preload=True, verbose="ERROR").get_data() * 1e6
    assert np.allclose(back, data, atol=1e-3)  # float32 storage
    with pytest.raises(ValueError, match="unsupported"):
        write_recording(raw, tmp_path / "y", "csv")


def test_metadata_columns(syn: SyntheticConfig, tmp_path: Path) -> None:
    meta = generate_cohort(syn, load_montage("test8"), tmp_path, duration_s=3.0, subjects_per_archetype=1)
    required = {"subject_id", "archetype", "archetype_index", "seed", "path", "fs_hz", "duration_s",
                "n_channels", "montage", "channel_hash", "synthetic", "n_blinks", "n_muscle_bursts",
                "bad_channel", "bad_channel_kind"}
    assert required <= set(meta.columns)
    assert pd.read_csv(tmp_path / "metadata.csv")["synthetic"].all()
