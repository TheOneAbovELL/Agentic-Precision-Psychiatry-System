"""WU-15: assembled artifacts have the right shapes on 8/19/32 channels, no NaN/inf, carry hashes that
are checked, the scaler cannot be fitted on non-training subjects, and adjacency sparsification works."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.config.schema import GraphConfig
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.data.synthetic import generate_cohort
from qeeg_pipeline.features.assembly import (
    FeatureArtifactError,
    FeatureScaler,
    build_adjacency,
    check_compatible,
    extract_cohort_features,
    extract_subject_features,
    load_subject_features,
    save_subject_features,
    subject_table,
)
from qeeg_pipeline.features.registry import FEATURE_SET_VERSION
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort

# 32 channels is marked slow: the default suite covers 8 and 19 channels; gates run `-m "slow or not slow"`
MONTAGES = ["test8", "std19_1020", pytest.param("std32_1010", marks=pytest.mark.slow)]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


@pytest.fixture(scope="module")
def processed(cfg, tmp_path_factory):
    """Lazy per-montage builder: two archetypes x 1 subject, preprocessed once per montage when first requested."""
    cache: dict[str, Path] = {}

    def get(mname: str) -> Path:
        if mname not in cache:
            d = tmp_path_factory.mktemp(mname)
            syn = cfg.synthetic.model_copy(update={"subjects_per_archetype": 1, "archetypes": cfg.synthetic.archetypes[:2]})
            generate_cohort(syn, load_montage(mname), d, duration_s=36.0)
            build_subjects_table(d, load_montage(mname), cfg.data, subjects_csv=d / "subjects.csv")
            preprocess_cohort(d / "subjects.csv", d, cfg, load_montage(mname), d / "proc")
            cache[mname] = d
        return cache[mname]
    return get


@pytest.mark.parametrize("mname", MONTAGES)
def test_shapes_hashes_and_round_trip(cfg, processed, mname: str, tmp_path: Path) -> None:
    m = load_montage(mname)
    d = processed(mname)
    p = sorted((d / "proc").glob("*.npz"))[0]
    sf = extract_subject_features(p, cfg, m)
    n_bands = len(cfg.features.bands_hz)
    n_spec = 2 * n_bands + 1 + len(cfg.features.spectral.ratios)
    assert sf.node.shape == (sf.n_epochs, m.n_channels, n_spec + 5 + n_bands)
    assert sf.conn.shape == sf.adjacency.shape == (sf.n_epochs, n_bands, m.n_channels, m.n_channels)
    assert sf.pairs.shape[1] == len(m.pairs_present()) and sf.regional.shape[1] == len(m.regions) * n_bands
    assert sf.flat.shape == (sf.n_epochs, len(sf.flat_names))
    assert sf.flat.shape[1] == m.n_channels * sf.node.shape[-1] + sf.pairs.shape[1] + sf.regional.shape[1] + n_bands
    assert np.isfinite(sf.flat).all() and np.isfinite(sf.adjacency).all() and np.isfinite(sf.node).all()
    assert sf.channel_hash == m.channel_hash and sf.feature_set_version == FEATURE_SET_VERSION and sf.synthetic
    assert sf.preprocess_config_hash == cfg.preprocess_hash_for(m)   # the montage actually used (D-021)
    assert sf.load_epochs().shape == (sf.n_epochs, m.n_channels, int(2.0 * sf.sfreq))
    fp = save_subject_features(sf, tmp_path / "x.npz")
    back = load_subject_features(fp)
    assert back.node_names == sf.node_names and np.array_equal(back.flat, sf.flat) and back.info["timing_s"]
    assert np.allclose(back.conn, sf.conn, atol=1e-3) and np.allclose(back.adjacency, sf.adjacency, atol=1e-3)  # float16 on disk
    assert back.adjacency.shape == sf.adjacency.shape and (back.adjacency[..., np.arange(m.n_channels), np.arange(m.n_channels)] == 0).all()
    check_compatible(back, m, cfg.preprocess_hash_for(m), features_config_hash=cfg.features_hash_for(m))


def test_mismatched_montage_is_refused(cfg, processed) -> None:
    p = sorted((processed("std19_1020") / "proc").glob("*.npz"))[0]
    with pytest.raises(FeatureArtifactError, match="processed with montage 'std19_1020'"):
        extract_subject_features(p, cfg, load_montage("std32_1010"))
    sf = extract_subject_features(p, cfg, load_montage("std19_1020"))
    with pytest.raises(FeatureArtifactError, match="montage hash"):
        check_compatible(sf, load_montage("test8"))
    with pytest.raises(FeatureArtifactError, match="preprocess config hash"):
        check_compatible(sf, load_montage("std19_1020"), preprocess_config_hash="deadbeef")
    sf.feature_set_version = "9.9.9"
    with pytest.raises(FeatureArtifactError, match="feature set version"):
        check_compatible(sf, load_montage("std19_1020"))


def test_scaler_refuses_non_training_subjects() -> None:
    x = np.random.default_rng(0).normal(3, 2, (6, 4)).astype(np.float32)
    ids = ["s1", "s1", "s2", "s2", "s3", "s3"]
    sc = FeatureScaler().fit(x[:4], ids[:4], train_subjects=["s1", "s2"])
    z = sc.transform(x[:4])
    assert np.allclose(z.mean(axis=0), 0, atol=1e-5) and np.allclose(z.std(axis=0), 1, atol=1e-4)
    assert sc.fitted_on_subjects == ["s1", "s2"]
    with pytest.raises(FeatureArtifactError, match="not in the training set"):
        FeatureScaler().fit(x, ids, train_subjects=["s1", "s2"])        # s3 is a validation subject
    with pytest.raises(FeatureArtifactError, match="expects 4 features"):
        sc.transform(x[:, :3])
    again = FeatureScaler.from_dict(json.loads(json.dumps(sc.to_dict())))
    assert np.allclose(again.transform(x[:4]), z)


def test_adjacency_sparsification() -> None:
    rng = np.random.default_rng(0)
    n = 6
    c = rng.uniform(0, 1, (2, 1, n, n)).astype(np.float32)
    c = (c + np.swapaxes(c, -1, -2)) / 2
    c[..., np.arange(n), np.arange(n)] = 0
    full = build_adjacency(c, GraphConfig(sparsify="none"))
    assert np.allclose(full, c)
    thr = build_adjacency(c, GraphConfig(sparsify="threshold", threshold=0.5))
    assert ((thr == 0) | (thr >= 0.5)).all()
    top = build_adjacency(c, GraphConfig(sparsify="topk", top_k=2))
    assert np.allclose(top, np.swapaxes(top, -1, -2))
    assert ((top > 0).sum(axis=-1) >= 2).all() and ((top > 0).sum(axis=-1) <= 2 * 2).all()  # k kept, symmetrised with max
    loops = build_adjacency(c, GraphConfig(sparsify="none", self_loops=True))
    assert (loops[..., np.arange(n), np.arange(n)] == 1).all()
    with pytest.raises(ValueError, match="unknown graph.sparsify"):
        build_adjacency(c, GraphConfig.model_construct(sparsify="magic", threshold=0.0, top_k=5, self_loops=False))


@pytest.mark.parametrize("mname", MONTAGES)
def test_cohort_extraction_and_subject_table(cfg, processed, mname: str, tmp_path: Path) -> None:
    m = load_montage(mname)
    d = processed(mname)
    subjects = pd.read_csv(d / "subjects.csv")
    groups = dict(zip(subjects["subject_id"], subjects["group"]))
    index = extract_cohort_features(d / "proc", cfg, m, tmp_path, groups=groups)
    assert (index["status"] == "ok").all() and len(index) == 2
    summary = json.loads((tmp_path / "features_summary.json").read_text(encoding="utf-8"))
    assert summary["n_ok"] == 2 and summary["connectivity_measure"] == "wpli" and summary["synthetic"] is True
    table = pd.read_csv(tmp_path / "subject_table.csv")
    assert len(table) == 2 and set(table["group"]) == set(groups.values())
    assert table.drop(columns=["subject_id", "group", "synthetic"]).notna().all().all()
    feats = [load_subject_features(tmp_path / p) for p in index["path"]]
    assert subject_table(feats).shape[1] == 3 + feats[0].flat.shape[1]


def test_disabled_family_changes_shapes(cfg, processed) -> None:
    m = load_montage("test8")
    p = sorted((processed("test8") / "proc").glob("*.npz"))[0]
    only_spec = cfg.model_copy(update={"features": cfg.features.model_copy(update={"families_enabled": ["spectral"]})})
    sf = extract_subject_features(p, only_spec, m)
    assert sf.conn.shape[1] == 0 and sf.connectivity_measure is None and sf.families == ["spectral"]
    assert sf.node.shape[-1] == 2 * len(cfg.features.bands_hz) + 2
    assert sf.features_config_hash != cfg.features_hash_for(m)
