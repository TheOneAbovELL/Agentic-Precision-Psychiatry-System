"""WU-09: injected blinks are removed, neural alpha is retained, every component is logged with a
reason, the run is deterministic, the cap is respected and the rank is honoured."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import welch

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.epoching import rereference
from qeeg_pipeline.preprocessing.filtering import filter_and_resample
from qeeg_pipeline.preprocessing.ica import estimate_rank, run_ica

# 32 channels is marked slow: the default suite covers 8 and 19 channels; gates run `-m "slow or not slow"`
MONTAGES = ["test8", "std19_1020", pytest.param("std32_1010", marks=pytest.mark.slow)]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


def blinky_raw(cfg, mname: str, seed: int = 0, dur: float = 40.0, blink_rate: float = 30.0):
    syn = cfg.synthetic.model_copy(update={"artifacts": cfg.synthetic.artifacts.model_copy(update={
        "blink_rate_per_min": blink_rate, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    m = load_montage(mname)
    data, inj = generate_subject(syn, m, reference_archetype(syn), subject_seed(21, 0, seed), duration_s=dur)
    raw, _ = filter_and_resample(to_raw(data, m, syn.fs_hz, syn.meas_date), cfg.preprocess)
    raw, _ = rereference(raw, "average")
    return raw, m, inj


def bp(raw, ch: str, lo: float, hi: float) -> float:
    x = raw.get_data(picks=[ch])[0] * 1e6
    f, p = welch(x, fs=raw.info["sfreq"], nperseg=int(2 * raw.info["sfreq"]))
    return float(p[(f >= lo) & (f < hi)].mean())


@pytest.mark.parametrize("mname", MONTAGES)
def test_blinks_removed_alpha_kept_and_everything_logged(cfg, mname: str) -> None:
    raw, m, inj = blinky_raw(cfg, mname)
    assert len(inj.blink_times_s) > 10
    before = raw.get_data().copy()
    clean, log, dec = run_ica(raw, cfg.preprocess.ica, seed=42, n_interpolated=0, average_reference=True)
    assert np.array_equal(raw.get_data(), before), "input mutated"
    assert dec is not None and len(dec.decisions) == dec.n_components == log.details["n_components_fitted"]
    assert 1 <= len(dec.removed) <= cfg.preprocess.ica.max_components_removed
    for d in dec.decisions:
        assert d.reason.startswith(("removed:", "kept")) and 0 <= d.eog_corr <= 1
    # blink energy (< 4 Hz) on Fp1 drops a lot; posterior alpha survives
    fp = m.channels[0]
    occ = "O1" if "O1" in m.channels else m.channels[-1]
    assert bp(clean, fp, 0.5, 4) < 0.5 * bp(raw, fp, 0.5, 4), (bp(raw, fp, 0.5, 4), bp(clean, fp, 0.5, 4))
    assert abs(bp(clean, occ, 8, 13) - bp(raw, occ, 8, 13)) / bp(raw, occ, 8, 13) < 0.25


def test_deterministic_with_fixed_seed(cfg) -> None:
    raw, m, _ = blinky_raw(cfg, "std19_1020", dur=30.0)
    a, _, da = run_ica(raw, cfg.preprocess.ica, seed=7)
    b, _, db = run_ica(raw, cfg.preprocess.ica, seed=7)
    assert da.removed == db.removed and np.allclose(a.get_data(), b.get_data(), atol=1e-12)


def test_cap_and_disable(cfg) -> None:
    raw, m, _ = blinky_raw(cfg, "std19_1020", dur=30.0)
    capped = cfg.preprocess.ica.model_copy(update={"max_components_removed": 1, "eog_corr_threshold": 0.1})
    _, log, dec = run_ica(raw, capped, seed=1)
    assert len(dec.removed) <= 1 and log.details["n_flagged"] >= 1
    assert any("cap" in d.reason for d in dec.decisions) or log.details["n_flagged"] == 1
    off, log_off, dec_off = run_ica(raw, cfg.preprocess.ica.model_copy(update={"enabled": False}), seed=1)
    assert dec_off is None and log_off.details["skipped"] and np.array_equal(off.get_data(), raw.get_data())


def test_rank_respects_interpolation_and_reference(cfg) -> None:
    raw, m, _ = blinky_raw(cfg, "std19_1020", dur=20.0)
    assert estimate_rank(raw, 0, True) == m.n_channels - 1          # average reference removes one dimension
    raw2 = raw.copy()
    raw2._data[m.index("Cz")] = raw2._data[[m.index("C3"), m.index("C4")]].mean(axis=0)  # a linear combination
    assert estimate_rank(raw2, 1, True) <= m.n_channels - 2
    _, log, dec = run_ica(raw2, cfg.preprocess.ica, seed=3, n_interpolated=1, average_reference=True)
    assert dec.n_components <= m.n_channels - 2 and log.details["rank_estimate"] == dec.rank_estimate


def test_no_frontal_channel_disables_eog_rule_loudly(cfg, caplog: pytest.LogCaptureFixture) -> None:
    raw, m, _ = blinky_raw(cfg, "std19_1020", dur=20.0)
    sub = raw.copy().pick(["C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"])
    no_icl = cfg.preprocess.ica.model_copy(update={"icalabel_reject_labels": None})
    with caplog.at_level("WARNING"):
        _, log, dec = run_ica(sub, no_icl, seed=1)
    assert "DISABLED" in caplog.text and "no active removal criterion" in caplog.text
    assert dec.eog_proxy == [] and dec.removed == []          # nothing removed on an arbitrary electrode
    assert all(d.eog_corr == 0.0 for d in dec.decisions)
    # an explicit proxy channel re-enables the rule
    explicit = cfg.preprocess.ica.model_copy(update={"eog_proxy_channels": ["Pz"], "icalabel_reject_labels": None})
    _, _, dec2 = run_ica(sub, explicit, seed=1)
    assert dec2.eog_proxy == ["Pz"]
