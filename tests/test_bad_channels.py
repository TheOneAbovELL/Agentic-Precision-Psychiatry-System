"""WU-08: injected bad channels are found with the right reason and repaired; clean channels are rarely
flagged; too many bad channels rejects the recording; input is not mutated."""
from __future__ import annotations

import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.bad_channels import detect_bad_channels, interpolate_bad_channels, nearest_neighbours
from qeeg_pipeline.preprocessing.base import PreprocessingError
from qeeg_pipeline.preprocessing.filtering import filter_and_resample

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


def clean_raw(cfg, mname: str, seed: int = 0, dur: float = 20.0):
    syn = cfg.synthetic.model_copy(update={"artifacts": cfg.synthetic.artifacts.model_copy(update={
        "blink_rate_per_min": 0.0, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    m = load_montage(mname)
    data, _ = generate_subject(syn, m, reference_archetype(syn), subject_seed(11, 0, seed), duration_s=dur)
    raw, _ = filter_and_resample(to_raw(data, m, syn.fs_hz, syn.meas_date), cfg.preprocess)
    return raw, m


@pytest.mark.parametrize("mname", MONTAGES)
def test_neighbours_come_from_positions(cfg, mname: str) -> None:
    raw, m = clean_raw(cfg, mname, dur=4.0)
    nb = nearest_neighbours(raw, 4)
    assert set(nb) == set(m.channels) and all(len(v) == min(4, m.n_channels - 1) for v in nb.values())
    if mname == "std19_1020":
        assert "O2" in nb["O1"] and "Fp2" in nb["Fp1"]


@pytest.mark.parametrize("mname", MONTAGES)
def test_injected_bad_channels_found_and_repaired(cfg, mname: str) -> None:
    raw, m = clean_raw(cfg, mname)
    original = raw.get_data().copy()
    bad = raw.copy()
    flat_ch, noisy_ch, uncorr_ch = m.channels[0], m.channels[-1], m.channels[len(m.channels) // 2]
    rng = np.random.default_rng(1)
    bad._data[m.index(flat_ch)] = 0.0
    bad._data[m.index(noisy_ch)] += rng.normal(0, 10 * original.std(), bad.n_times)
    bad._data[m.index(uncorr_ch)] = rng.normal(0, original.std(), bad.n_times)   # same scale, unrelated content
    snapshot = bad.get_data().copy()
    rep = detect_bad_channels(bad, cfg.preprocess.bad_channels, m)
    assert np.array_equal(bad.get_data(), snapshot), "detect_bad_channels mutated its input"
    assert any(r.startswith("flat") for r in rep.bads.get(flat_ch, [])), rep.bads
    assert any(r.startswith(("noisy", "hf_noise")) for r in rep.bads.get(noisy_ch, [])), rep.bads
    assert any(r.startswith("uncorrelated") for r in rep.bads.get(uncorr_ch, [])), rep.bads
    assert len(rep.bads) <= 3 + 1, rep.bads  # at most one false positive

    lenient = cfg.preprocess.bad_channels.model_copy(update={"max_interpolate": 4})
    before = bad.get_data().copy()
    fixed, log = interpolate_bad_channels(bad, rep, lenient)
    assert np.array_equal(bad.get_data(), before), "input mutated"
    assert set(log.details["interpolated"]) >= {flat_ch, noisy_ch, uncorr_ch} and fixed.info["bads"] == []
    # The repaired channel should resemble the true clean signal about as well as its neighbours do
    # (interpolation is a weighted neighbour average; synthetic channels share only ~30 % variance,
    # so an absolute threshold like r > 0.5 is unreachable by construction, not a defect).
    for ch in (flat_ch, noisy_ch, uncorr_ch):
        truth = original[m.index(ch)]
        r_fixed = np.corrcoef(fixed.get_data()[m.index(ch)], truth)[0, 1]
        r_bad = abs(np.corrcoef(bad.get_data()[m.index(ch)], truth)[0, 1]) if bad.get_data()[m.index(ch)].std() > 0 else 0.0
        r_neigh = np.median([np.corrcoef(original[m.index(n)], truth)[0, 1] for n in rep.neighbours[ch]])
        assert r_fixed > 0.15 and r_fixed >= 0.6 * r_neigh, (ch, r_fixed, r_neigh)
        if ch != noisy_ch:  # the noisy channel still contains the truth, so it may correlate better than the repair
            assert r_fixed > r_bad + 0.1, (ch, r_fixed, r_bad)


def test_false_positive_rate_on_clean_subjects(cfg) -> None:
    m = load_montage("std19_1020")
    flagged, total = 0, 0
    for seed in range(5):
        raw, _ = clean_raw(cfg, "std19_1020", seed=seed, dur=20.0)
        rep = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
        flagged += len(rep.bads)
        total += m.n_channels
    assert flagged / total <= 0.02, f"{flagged}/{total} clean channels flagged"


def test_transient_burst_does_not_flag_a_channel(cfg) -> None:
    """D-011: a few seconds of 20-45 Hz muscle on a healthy channel is an epoch problem, not a bad channel."""
    from qeeg_pipeline.data.synthetic import band_noise
    raw, m = clean_raw(cfg, "std19_1020", dur=40.0)
    sfreq = raw.info["sfreq"]
    rng = np.random.default_rng(3)
    for ch in ("T3", "T4", "T5", "T6"):
        for t0 in (5.0, 17.0, 29.0):                              # three 1.5 s bursts in 40 s
            a, b = int(t0 * sfreq), int((t0 + 1.5) * sfreq)
            raw._data[m.index(ch), a:b] += band_noise(rng, b - a, sfreq, 32.5, 25.0) * 40e-6   # 40 µV rms
    rep = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
    assert not {"T3", "T4", "T5", "T6"} & set(rep.bads), rep.bads
    # ...but a channel that is noisy in MOST windows is still caught
    raw._data[m.index("T3")] += rng.normal(0, 60e-6, raw.n_times)
    rep2 = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
    assert "T3" in rep2.bads


def test_too_short_recording_is_a_clear_error(cfg) -> None:
    raw, m = clean_raw(cfg, "test8", dur=3.0)
    short = raw.copy().crop(0, 1.0)
    with pytest.raises(PreprocessingError, match="shorter than bad_channels.metric_window_s"):
        detect_bad_channels(short, cfg.preprocess.bad_channels, m)


def test_too_many_bad_channels_rejects(cfg) -> None:
    raw, m = clean_raw(cfg, "std19_1020", dur=5.0)
    for ch in m.channels[:4]:
        raw._data[m.index(ch)] = 0.0
    rep = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
    assert len(rep.bads) >= 4
    with pytest.raises(PreprocessingError, match="exceed max_interpolate=3"):
        interpolate_bad_channels(raw, rep, cfg.preprocess.bad_channels)


def test_channels_marked_bad_on_load_are_interpolated(cfg) -> None:
    raw, m = clean_raw(cfg, "std19_1020", dur=5.0)
    raw._data[m.index("Cz")] = 0.0
    raw.info["bads"] = ["Cz"]
    rep = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
    assert "marked_bad_on_load" in rep.bads["Cz"]
    fixed, log = interpolate_bad_channels(raw, rep, cfg.preprocess.bad_channels)
    assert log.details["interpolated"] == ["Cz"] and fixed.get_data()[m.index("Cz")].std() > 1e-7


def test_unknown_method_rejected(cfg) -> None:
    raw, m = clean_raw(cfg, "test8", dur=3.0)
    with pytest.raises(PreprocessingError, match="unknown bad_channels.method"):
        detect_bad_channels(raw, cfg.preprocess.bad_channels.model_copy(update={"method": "magic"}), m)


@pytest.mark.parametrize("mname", MONTAGES)
def test_interpolation_mechanism_on_smooth_field(cfg, mname: str) -> None:
    """On a spatially smooth signal (what interpolation assumes) a zeroed channel is recovered almost
    exactly. This isolates the mechanism from the synthetic cohort's independent per-channel noise."""
    from qeeg_pipeline.data.synthetic import to_raw
    from qeeg_pipeline.montage import dig_montage
    m = load_montage(mname)
    pos = dig_montage(m).get_positions()["ch_pos"]
    xyz = np.array([pos[c] for c in m.channels])
    rng = np.random.default_rng(0)
    t = np.arange(int(250 * 10)) / 250.0
    sources = rng.normal(0, 1, (3, t.size))
    weights = np.stack([np.exp(-np.linalg.norm(xyz - xyz[k], axis=1) / 0.08) for k in (0, len(m.channels) // 2, -1)], 1)
    data = (weights @ sources) * 10 + rng.normal(0, 0.5, (m.n_channels, t.size))
    raw = to_raw(data.astype(np.float32), m, 250.0, "2000-01-01T00:00:00")
    truth = raw.get_data().copy()
    target = m.channels[1]
    raw._data[m.index(target)] = 0.0
    rep = detect_bad_channels(raw, cfg.preprocess.bad_channels, m)
    assert target in rep.bads
    fixed, _ = interpolate_bad_channels(raw, rep, cfg.preprocess.bad_channels.model_copy(update={"max_interpolate": 5}))
    r = np.corrcoef(fixed.get_data()[m.index(target)], truth[m.index(target)])[0, 1]
    assert r > 0.95, (target, r)
