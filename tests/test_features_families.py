"""WU-12/13/14: spectral, connectivity and nonlinear features behave as physics says they should, on
8/19/32-channel montages, and every produced feature name is in the registry."""
from __future__ import annotations

import re

import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.config.schema import NonlinearConfig
from qeeg_pipeline.features.connectivity import compute_connectivity
from qeeg_pipeline.features.nonlinear import compute_nonlinear, hjorth
from qeeg_pipeline.features.registry import REGISTRY, feature_dictionary_markdown
from qeeg_pipeline.features.spectral import compute_spectral
from qeeg_pipeline.montage import Montage, load_montage

MONTAGES = ["test8", "std19_1020", "std32_1010"]
FS = 250.0


@pytest.fixture(scope="module")
def fcfg():
    return load_config(profile="synthetic_dev").features


def sine_epochs(m: Montage, n_ep: int = 4, dur: float = 2.0, f: float = 10.0, amp: float = 10.0, noise: float = 1.0,
                seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * FS)) / FS
    x = amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28, (n_ep, m.n_channels, 1)))
    return (x + rng.normal(0, noise, x.shape)).astype(np.float32)


def registry_match(name: str) -> bool:
    for pattern in REGISTRY:
        rx = "^" + re.sub(r"<[^>]+>", r"[A-Za-z0-9]+", re.escape(pattern).replace(r"\<", "<").replace(r"\>", ">")) + "$"
        if re.match(rx, name):
            return True
    return False


# ---- spectral ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mname", MONTAGES)
def test_spectral_shapes_and_registry(fcfg, mname: str) -> None:
    m = load_montage(mname)
    x = sine_epochs(m, n_ep=5)
    sf = compute_spectral(x, FS, m, fcfg)
    n_bands = len(fcfg.bands_hz)
    assert sf.per_channel.shape == (5, m.n_channels, 2 * n_bands + 1 + len(fcfg.spectral.ratios))
    assert sf.pairs.shape == (5, len(m.pairs_present()) * len(fcfg.spectral.asymmetry_bands))
    assert sf.regional.shape == (5, len(m.regions) * n_bands)
    assert np.isfinite(sf.per_channel).all() and np.isfinite(sf.pairs).all() and np.isfinite(sf.regional).all()
    for name in sf.per_channel_names + sf.pair_names + sf.regional_names:
        assert registry_match(name), name


def test_peak_frequency_and_relative_power(fcfg) -> None:
    m = load_montage("test8")
    sf = compute_spectral(sine_epochs(m, f=10.0), FS, m, fcfg)
    peak = sf.per_channel[..., sf.per_channel_names.index("peak_freq_alpha")]
    assert np.all(np.abs(peak - 10.0) <= 1.0), peak            # 1 Hz resolution with 1 s Welch windows
    rel = sf.per_channel[..., [sf.per_channel_names.index(f"rel_{b}") for b in fcfg.bands_hz]]
    assert np.allclose(rel.sum(axis=-1), 1.0, atol=1e-5)
    assert (rel[..., list(fcfg.bands_hz).index("alpha")] > 0.8).all()   # a 10 Hz sine is mostly alpha
    sf6 = compute_spectral(sine_epochs(m, f=6.0), FS, m, fcfg)
    ratio = sf6.per_channel[..., sf6.per_channel_names.index("ratio_theta_beta")]
    assert (ratio > 5).all()                                      # 6 Hz sine: theta >> beta


def test_asymmetry_sign_and_zero(fcfg) -> None:
    m = load_montage("std19_1020")
    x = sine_epochs(m, noise=0.0)
    x[:, m.index("O2")] = x[:, m.index("O1")]                      # identical L/R -> zero asymmetry
    sf = compute_spectral(x, FS, m, fcfg)
    i = sf.pair_names.index("asym_alpha_O1_O2")
    assert np.allclose(sf.pairs[:, i], 0.0, atol=1e-5)
    x[:, m.index("O2")] *= 2.0                                     # right twice the amplitude -> log(4) in power
    sf2 = compute_spectral(x, FS, m, fcfg)
    assert np.allclose(sf2.pairs[:, i], np.log(4.0), atol=0.05)


def test_missing_pairs_and_regions_are_skipped_with_warning(fcfg, caplog) -> None:
    bare = Montage(name="bare", channels=("A1x", "B2x", "C3x"), status="TEST")
    with caplog.at_level("WARNING"):
        sf = compute_spectral(np.random.default_rng(0).normal(0, 1, (3, 3, 500)).astype(np.float32), FS, bare, fcfg)
    assert sf.pairs.shape == (3, 0) and sf.regional.shape == (3, 0)
    assert "asymmetry skipped" in caplog.text and "regional features skipped" in caplog.text
    assert len(sf.notes) == 2


def test_explicit_pairs_and_wrong_shape(fcfg) -> None:
    m = load_montage("std19_1020")
    cfg = fcfg.model_copy(update={"spectral": fcfg.spectral.model_copy(update={"asymmetry_pairs": [["F3", "F4"]]})})
    sf = compute_spectral(sine_epochs(m), FS, m, cfg)
    assert sf.pair_names == ["asym_alpha_F3_F4"]
    with pytest.raises(ValueError, match="expected"):
        compute_spectral(sine_epochs(load_montage("test8")), FS, m, cfg)


# ---- connectivity ------------------------------------------------------------------------------------
@pytest.mark.parametrize("mname", MONTAGES)
def test_connectivity_shapes_symmetry_range(fcfg, mname: str) -> None:
    m = load_montage(mname)
    x = np.random.default_rng(1).normal(0, 1, (3, m.n_channels, 500)).astype(np.float32)
    conn, bands, info = compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity)
    assert conn.shape == (3, len(fcfg.bands_hz), m.n_channels, m.n_channels) and bands == list(fcfg.bands_hz)
    assert np.allclose(conn, np.transpose(conn, (0, 1, 3, 2)))
    assert (conn >= 0).all() and (conn <= 1).all() and np.isfinite(conn).all()
    idx = np.arange(m.n_channels)
    assert (conn[:, :, idx, idx] == fcfg.connectivity.diagonal).all()
    assert info["measure"] == "wpli" and info["seconds_per_epoch"] > 0


@pytest.mark.parametrize("measure", ["wpli", "coh", "plv"])
def test_shared_lagged_alpha_gives_high_connectivity(fcfg, measure: str) -> None:
    m = load_montage("test8")
    rng = np.random.default_rng(2)
    n_ep, n_t = 6, 500
    t = np.arange(n_t) / FS
    x = rng.normal(0, 1, (n_ep, m.n_channels, n_t))
    for e in range(n_ep):
        ph = rng.uniform(0, 6.28)
        shared = 8 * np.sin(2 * np.pi * 10 * t + ph)
        x[e, 0] += shared                                               # channel 0 and 1 share alpha, 1 lags 15 ms
        x[e, 1] += np.roll(shared, int(0.015 * FS))
    cfg = fcfg.connectivity.model_copy(update={"measure": measure})
    conn, bands, _ = compute_connectivity(x.astype(np.float32), FS, m, fcfg.bands_hz, cfg)
    a = bands.index("alpha")
    coupled = conn[:, a, 0, 1].mean()
    independent = conn[:, a, 2, 3].mean()
    # Phase-based measures (wpli, plv) are biased upward on short data (2 s epochs, 0.5 s windows): the
    # independent-pair baseline is ~0.4-0.5, so the honest check is the contrast, not an absolute floor.
    assert coupled > 0.6 and coupled > independent + 0.3, (measure, coupled, independent)
    if measure == "coh":
        assert independent < 0.35, independent


def test_unknown_or_disabled_measure(fcfg) -> None:
    m = load_montage("test8")
    x = np.zeros((1, m.n_channels, 500), np.float32)
    with pytest.raises(ValueError, match="unknown connectivity measure"):
        compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"measure": "magic"}))
    with pytest.raises(ValueError, match="null"):
        compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"measure": None}))


# ---- nonlinear ---------------------------------------------------------------------------------------
def test_hjorth_closed_forms() -> None:
    t = np.arange(2000) / FS
    sine = np.sin(2 * np.pi * 10 * t)[None, None, :]
    act, mob, comp = hjorth(sine)
    assert np.isclose(act, 0.5, atol=0.01) and np.isclose(comp, 1.0, atol=0.02)   # a sine has complexity 1
    assert np.isclose(mob * FS / (2 * np.pi), 10.0, rtol=0.05)                     # mobility ~ frequency
    const = np.ones((1, 1, 500))
    assert hjorth(const)[1] == 0 and hjorth(const)[2] == 0


@pytest.mark.parametrize("mname", MONTAGES)
def test_nonlinear_shapes_no_nan_and_physics(fcfg, mname: str) -> None:
    m = load_montage(mname)
    rng = np.random.default_rng(0)
    n_t = 500
    t = np.arange(n_t) / FS
    x = np.empty((2, m.n_channels, n_t), np.float32)
    x[0] = rng.normal(0, 1, (m.n_channels, n_t))                            # white noise
    x[1] = np.sin(2 * np.pi * 10 * t)[None, :] * np.linspace(1, 2, m.n_channels)[:, None]   # sines
    x[1, 0] = 5.0                                                            # a constant channel
    feats, names, info = compute_nonlinear(x, fcfg.nonlinear)
    assert feats.shape == (2, m.n_channels, 5) and names == ["hjorth_activity", "hjorth_mobility", "hjorth_complexity",
                                                             "sample_entropy", "higuchi_fd"]
    assert np.isfinite(feats).all()
    se, fd, comp = (feats[..., names.index(k)] for k in ("sample_entropy", "higuchi_fd", "hjorth_complexity"))
    assert (se[0, 1:] > se[1, 1:] + 0.5).all()       # noise is less predictable than a sine
    assert (fd[0, 1:] > fd[1, 1:] + 0.3).all()       # noise is rougher than a sine
    assert (comp[1, 1:] < 1.05).all() and (comp[0] > comp[1, 1:].max() + 0.15).all()   # sine ~1.0, white noise ~1.2-1.3
    assert se[1, 0] == 0 and fd[1, 0] == 1.0 and info["n_undefined_set_to_default"] >= 2
    assert info["seconds_per_epoch"] < 5.0, info     # generous; actual is ~tens of ms
    for name in names:
        assert registry_match(name), name


def test_short_epoch_does_not_crash(fcfg) -> None:
    feats, names, info = compute_nonlinear(np.random.default_rng(0).normal(0, 1, (2, 3, 15)).astype(np.float32), fcfg.nonlinear)
    assert np.isfinite(feats).all() and info["n_undefined_set_to_default"] >= 6   # higuchi needs > 2*kmax samples


def test_feature_dictionary_renders() -> None:
    md = feature_dictionary_markdown()
    assert "| `abs_<band>` |" in md and "conn_<measure>_<band>" in md and "Higuchi" in md


# ---- fft backend: parity with the mne reference and speed -------------------------------------------
@pytest.mark.parametrize("measure", ["wpli", "coh", "plv"])
def test_fft_backend_contrast(fcfg, measure: str) -> None:
    m = load_montage("test8")
    rng = np.random.default_rng(2)
    n_ep, n_t = 6, 500
    t = np.arange(n_t) / FS
    x = rng.normal(0, 1, (n_ep, m.n_channels, n_t))
    for e in range(n_ep):
        shared = 8 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))
        x[e, 0] += shared
        x[e, 1] += np.roll(shared, int(0.015 * FS))
    cfg = fcfg.connectivity.model_copy(update={"measure": measure, "backend": "fft"})
    conn, bands, info = compute_connectivity(x.astype(np.float32), FS, m, fcfg.bands_hz, cfg)
    a = bands.index("alpha")
    assert info["backend"] == "fft" and np.allclose(conn, np.transpose(conn, (0, 1, 3, 2)))
    assert (conn >= 0).all() and (conn <= 1).all()
    assert conn[:, a, 0, 1].mean() > 0.6 and conn[:, a, 0, 1].mean() > conn[:, a, 2, 3].mean() + 0.3


@pytest.mark.parametrize("measure", ["wpli", "coh"])
def test_fft_backend_agrees_with_mne_reference(fcfg, measure: str) -> None:
    """Different time-frequency decompositions, same definitions. On structured coupling (four pairs at
    graded strengths, lagged) both backends must rank the pairs the same way and agree on subject-mean
    matrices. (On unstructured noise, per-epoch wPLI is estimator noise under BOTH backends - D-012.)"""
    from scipy.stats import spearmanr
    m = load_montage("std19_1020")
    rng = np.random.default_rng(7)
    n_ep, n_t = 10, 500
    x = rng.normal(0, 1, (n_ep, m.n_channels, n_t))
    from qeeg_pipeline.data.synthetic import band_noise
    pairs = [(0, 1, 2.0), (2, 3, 4.0), (4, 5, 6.0), (6, 7, 8.0)]           # (i, j, amplitude of the shared alpha source)
    for e in range(n_ep):
        for i, j, amp in pairs:
            # band-limited NOISE, not a sinusoid: two same-frequency sines always have a consistent lag within
            # one epoch, which would make even cross-pair channels look coupled under any per-epoch phase measure
            shared = amp * band_noise(rng, n_t, FS, 10.0, 3.0)
            x[e, i] += shared
            x[e, j] += np.roll(shared, int(0.02 * FS))
    x = x.astype(np.float32)
    ref, bands, _ = compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"backend": "mne", "measure": measure}))
    fast, _, info = compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"backend": "fft", "measure": measure}))
    a = bands.index("alpha")
    iu = np.triu_indices(m.n_channels, 1)
    ref_m, fast_m = ref[:, a].mean(0)[iu], fast[:, a].mean(0)[iu]
    coupled_idx = [np.where((iu[0] == i) & (iu[1] == j))[0][0] for i, j, _ in pairs]
    uncoupled = np.setdiff1d(np.arange(len(ref_m)), coupled_idx)
    coupled_ref, coupled_fast = ref_m[coupled_idx], fast_m[coupled_idx]
    # 1) both backends separate real coupling from the (noisy) background
    assert coupled_ref.min() > np.percentile(ref_m[uncoupled], 95)
    assert coupled_fast.min() > np.percentile(fast_m[uncoupled], 95)
    # 2) graded strengths are ranked alike
    assert np.corrcoef(coupled_ref, coupled_fast)[0, 1] > 0.7   # 4 points; wPLI saturates near 1 for strong pairs
    # 3) whole-matrix rank agreement is only moderate because the uncoupled pairs are estimator noise in
    #    BOTH backends (D-012); it must still be clearly positive
    assert spearmanr(ref_m, fast_m).correlation > 0.3
    assert info["seconds_per_epoch"] < 0.05, info["seconds_per_epoch"]   # ~ms, vs ~0.8 s for the reference


def test_fft_backend_resolution_guard(fcfg) -> None:
    m = load_montage("test8")
    x = np.random.default_rng(0).normal(0, 1, (2, m.n_channels, 500)).astype(np.float32)
    with pytest.raises(ValueError, match="no frequency bin"):
        compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"backend": "fft", "segment_s": 0.2}))
    with pytest.raises(ValueError, match="unknown connectivity backend"):
        compute_connectivity(x, FS, m, fcfg.bands_hz, fcfg.connectivity.model_copy(update={"backend": "magic"}))


def test_parallel_nonlinear_kernels_are_bit_identical_to_antropy() -> None:
    """WU-41: the batched numba loop runs antropy's own kernel per series, so values must not change at all."""
    import antropy as ant

    from qeeg_pipeline.features.nonlinear import compute_nonlinear, higuchi_batch, sample_entropy_batch
    rng = np.random.default_rng(3)
    x = rng.normal(size=(6, 4, 400)).cumsum(-1) * 0.1 + rng.normal(size=(6, 4, 400))
    x[0, 0] = 1.5                                            # constant series: undefined, defaulted and counted
    series = x.reshape(-1, 400)
    se, ok = sample_entropy_batch(series, 2)
    fd, ok_fd = higuchi_batch(series, 10)
    assert not ok[0] and se[0] == 0.0 and not ok_fd[0] and fd[0] == 1.0
    for i in range(1, len(series)):
        assert se[i] == ant.sample_entropy(series[i], order=2)
        assert fd[i] == ant.higuchi_fd(series[i], kmax=10)
    cfg = NonlinearConfig()
    par, names, info = compute_nonlinear(x, cfg)
    seq, _, _ = compute_nonlinear(x, cfg, parallel=False)
    assert np.array_equal(par, seq) and names[-2:] == ["sample_entropy", "higuchi_fd"]
    assert info["n_undefined_set_to_default"] == 2
