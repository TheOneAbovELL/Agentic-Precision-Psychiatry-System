"""WU-10: reference applied as configured, epoch counts match the arithmetic, rejected epochs contain
the injected artifacts, short subjects are excluded with a clear message."""
from __future__ import annotations

import mne
import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.config.schema import EpochConfig
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.base import PreprocessingError
from qeeg_pipeline.preprocessing.epoching import epochs_to_array_uv, expected_epoch_count, make_epochs, rereference
from qeeg_pipeline.preprocessing.filtering import filter_and_resample

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


def raw_with(cfg, mname: str, dur: float, blink_rate: float, seed: int = 0):
    syn = cfg.synthetic.model_copy(update={"artifacts": cfg.synthetic.artifacts.model_copy(update={
        "blink_rate_per_min": blink_rate, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    m = load_montage(mname)
    data, inj = generate_subject(syn, m, reference_archetype(syn), subject_seed(31, 0, seed), duration_s=dur)
    raw, _ = filter_and_resample(to_raw(data, m, syn.fs_hz, syn.meas_date), cfg.preprocess)
    return raw, m, inj


@pytest.mark.parametrize("mname", MONTAGES)
def test_reference_options(cfg, mname: str) -> None:
    raw, m, _ = raw_with(cfg, mname, 10.0, 0.0)
    before = raw.get_data().copy()
    avg, log = rereference(raw, "average")
    assert np.array_equal(raw.get_data(), before) and log.details["applied"] == "average"
    assert np.abs(avg.get_data().mean(axis=0)).max() < 1e-12          # channel mean is zero at every sample
    cz, _ = rereference(raw, "Cz")
    assert np.abs(cz.get_data()[m.index("Cz")]).max() < 1e-12
    same, _ = rereference(raw, "none")
    assert np.array_equal(same.get_data(), before)
    with pytest.raises(PreprocessingError, match="unknown reference"):
        rereference(raw, "Mastoids")


@pytest.mark.parametrize("dur, length, overlap, expected", [(60, 2.0, 0.0, 30), (60, 2.0, 1.0, 59),
                                                             (61, 2.0, 0.0, 30), (10, 4.0, 2.0, 4), (1, 2.0, 0.0, 0)])
def test_epoch_count_arithmetic(dur, length, overlap, expected) -> None:
    assert expected_epoch_count(dur, length, overlap, 250.0) == expected


@pytest.mark.parametrize("mname", MONTAGES)
def test_epoch_counts_match_and_shapes(cfg, mname: str) -> None:
    raw, m, _ = raw_with(cfg, mname, 40.0, 0.0)
    ep_cfg = cfg.preprocess.epoch.model_copy(update={"reject_peak_to_peak_uv": None, "flat_uv": None})
    epochs, log = make_epochs(raw, ep_cfg, None)
    n = expected_epoch_count(40.0, 2.0, 0.0, raw.info["sfreq"])
    assert log.details["n_total"] == n == 20 and log.details["n_kept"] == n
    arr = epochs_to_array_uv(epochs)
    assert arr.shape == (n, m.n_channels, int(2.0 * raw.info["sfreq"])) and arr.dtype == np.float32
    epochs2, log2 = make_epochs(raw, ep_cfg.model_copy(update={"overlap_s": 1.0}), None)
    assert log2.details["n_total"] == expected_epoch_count(40.0, 2.0, 1.0, raw.info["sfreq"]) == 39


def test_rejected_epochs_contain_the_blinks(cfg) -> None:
    raw, m, inj = raw_with(cfg, "std19_1020", 40.0, 12.0)
    assert inj.blink_times_s
    ep_cfg = cfg.preprocess.epoch.model_copy(update={"reject_peak_to_peak_uv": 120.0})   # blinks reach 130-160 µV on Fp; clean occipital alpha ~100 µV
    epochs, log = make_epochs(raw, ep_cfg, None)
    dropped = set(log.details["dropped"])
    blink_epochs = {int(t // 2.0) for t in inj.blink_times_s if t < 40.0}
    assert blink_epochs <= dropped, (sorted(blink_epochs - dropped))
    assert all(any(ch.startswith("F") for ch in r) for r in log.details["dropped"].values())  # frontal channels trip it
    assert len(dropped - blink_epochs) <= 2                              # almost nothing else is dropped
    assert log.details["n_kept"] == 20 - len(dropped) and len(dropped) < 20


def test_flat_epochs_rejected(cfg) -> None:
    raw, m, _ = raw_with(cfg, "test8", 20.0, 0.0)
    raw._data[0, 2500:3500] = 0.0    # 10-14 s flat on channel 0 -> epochs 5 and 6
    epochs, log = make_epochs(raw, cfg.preprocess.epoch.model_copy(update={"reject_peak_to_peak_uv": None}), None)
    assert {5, 6} <= set(log.details["dropped"])


def test_short_subject_is_excluded(cfg) -> None:
    raw, m, _ = raw_with(cfg, "test8", 15.0, 0.0)   # 7 epochs < min 10
    with pytest.raises(PreprocessingError, match="only 7 clean epochs"):
        make_epochs(raw, cfg.preprocess.epoch, cfg.preprocess.min_clean_epochs_per_subject)


def test_a_join_between_two_segments_drops_the_window_across_it_without_crashing():
    """Segments cut from one recording and concatenated carry a BAD boundary; windows crossing it are dropped and counted."""
    rng = np.random.default_rng(0)
    info = mne.create_info(["Fz", "Cz"], 100.0, "eeg")
    parts = [mne.io.RawArray(rng.normal(0, 1e-5, (2, 500)), info, verbose="ERROR") for _ in range(2)]
    raw = mne.concatenate_raws(parts, verbose="ERROR")          # 10 s, the join at 5 s falls inside the third window
    epochs, log = make_epochs(raw, EpochConfig(length_s=2.0, overlap_s=0.0), None)
    assert len(epochs) == 4 and log.details["n_total"] == 5 and log.details["n_dropped"] == 1
    assert log.details["dropped_start_times_s"] == [4.0]
