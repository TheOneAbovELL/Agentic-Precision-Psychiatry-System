"""WU-07: notch removes the mains tone, band-pass preserves in-band alpha, output rate == target_fs,
input is never mutated, works for 8/19/32 channels."""
from __future__ import annotations

import mne
import numpy as np
import pytest
from scipy.signal import welch

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.base import PreprocessingError
from qeeg_pipeline.preprocessing.filtering import filter_and_resample, fir_transition_bandwidths, notch_frequencies

MONTAGES = ["test8", "std19_1020", "std32_1010"]


def tone_raw(mname: str, fs: float = 250.0, dur: float = 20.0, seed: int = 0) -> mne.io.RawArray:
    """Noise + 10 Hz alpha (5 µV rms) + 50 Hz mains (3 µV rms) on every channel."""
    m = load_montage(mname)
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    data = rng.normal(0, 2.0, (m.n_channels, t.size))
    data += 5 * np.sqrt(2) * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28, (m.n_channels, 1)))
    data += 3 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)
    return to_raw(data.astype(np.float32), m, fs, "2000-01-01T00:00:00")


def bp(raw: mne.io.BaseRaw, lo: float, hi: float) -> float:
    f, p = welch(raw.get_data() * 1e6, fs=raw.info["sfreq"], nperseg=int(2 * raw.info["sfreq"]), axis=-1)
    return float(p[:, (f >= lo) & (f < hi)].mean())


@pytest.fixture()
def pre():
    return load_config(profile="synthetic_dev").preprocess   # 1-45 Hz, notch 50, target 250


def test_notch_frequencies_rule() -> None:
    assert notch_frequencies(50.0, 250.0, True) == [50.0, 100.0]
    assert notch_frequencies(50.0, 250.0, False) == [50.0]
    assert notch_frequencies(60.0, 500.0, True) == [60.0, 120.0, 180.0, 240.0]
    assert notch_frequencies(None, 250.0, True) == [] and notch_frequencies(50.0, 100.0, True) == []


def test_transition_bandwidths_match_mne_auto() -> None:
    assert fir_transition_bandwidths(1.0, 45.0, 250.0) == (1.0, 11.25)
    assert fir_transition_bandwidths(0.5, 40.0, 100.0) == (0.5, 10.0)


@pytest.mark.parametrize("mname", MONTAGES)
def test_mains_tone_removed_and_alpha_kept(pre, mname: str) -> None:
    raw = tone_raw(mname)
    before = raw.get_data().copy()
    # notch only (wide band-pass) to isolate the notch's effect
    cfg = pre.model_copy(update={"bandpass_hz": [0.5, 110.0], "target_fs": None})
    out, log = filter_and_resample(raw, cfg)
    assert np.array_equal(raw.get_data(), before), "input was mutated"
    assert bp(out, 49, 51) < 0.02 * bp(raw, 49, 51)
    assert abs(bp(out, 8, 12) - bp(raw, 8, 12)) / bp(raw, 8, 12) < 0.15
    assert log.details["notch_frequencies_applied"] == [50.0, 100.0]
    # full default: 1-45 band-pass also kills 50 Hz, alpha still within 15 %
    out2, log2 = filter_and_resample(raw, pre)
    assert bp(out2, 49, 51) < 0.02 * bp(raw, 49, 51)
    assert abs(bp(out2, 8, 12) - bp(raw, 8, 12)) / bp(raw, 8, 12) < 0.15
    assert log2.details["fir_length_samples"] > 100 and log2.params["phase"] == "zero"


@pytest.mark.parametrize("fs_in, target", [(250.0, 200.0), (500.0, 250.0), (250.0, 250.0)])
def test_output_rate_equals_target(pre, fs_in: float, target: float) -> None:
    raw = tone_raw("test8", fs=fs_in, dur=10.0)
    out, log = filter_and_resample(raw, pre.model_copy(update={"target_fs": target}))
    assert out.info["sfreq"] == target and log.details["sfreq_out"] == target
    assert log.details["resampled"] == (fs_in != target)
    assert abs(out.n_times / target - 10.0) < 0.01


def test_bandpass_above_nyquist_is_rejected(pre) -> None:
    with pytest.raises(PreprocessingError, match="Nyquist"):
        filter_and_resample(tone_raw("test8", fs=80.0, dur=5.0), pre)
    with pytest.raises(PreprocessingError, match="Nyquist of target_fs"):
        filter_and_resample(tone_raw("test8", fs=500.0, dur=5.0), pre.model_copy(update={"target_fs": 80.0}))
