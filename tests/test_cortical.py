"""D-033: cortical nodes - the committed template operators, their invariances, a crude localisation check, feature
extraction on cortical regions, and biomarker targets that resolve on either node set."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import (
    DK_LOBES,
    CorticalError,
    base_name,
    build_operator,
    fsaverage_dir,
    get_operator,
    load_operator_file,
    node_space,
    operator_file,
)
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.features.assembly import extract_subject_features, load_subject_features, save_subject_features
from qeeg_pipeline.montage import Montage, load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording
from qeeg_pipeline.recommendation.biomarkers import resolve_biomarker
from qeeg_pipeline.recommendation.knowledge_base import Biomarker

SUBCORTICAL = ("amygdala", "thalamus", "caudate", "putamen", "pallidum", "hippocampus", "accumbens")


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_protocol32", overrides={
        "preprocess.min_clean_epochs_per_subject": 10, "data.min_duration_s": 20.0})


@pytest.mark.parametrize("mname", ["std32_1010", "std19_1020"])
def test_committed_operator_matches_its_montage(cfg, mname: str) -> None:
    m = load_montage(mname)
    op = get_operator(m, cfg.features.cortical, allow_build=False)            # committed, no anatomy needed
    assert op.matrix.shape == (op.n_labels, m.n_channels) and op.n_labels == 68
    assert list(op.channels) == list(m.channels) and op.channel_hash == m.channel_hash
    assert not any(s in lab for lab in op.labels for s in SUBCORTICAL)      # cortical nodes only
    assert np.linalg.matrix_rank(op.matrix) == m.n_channels - 1             # average reference folded in
    np.testing.assert_allclose(op.matrix.sum(axis=1), 0.0, atol=1e-3 * np.abs(op.matrix).max())
    assert op.meta["electrode_scalp_distance_mm"]["median"] < 5.0           # electrodes sit on the template scalp
    nm = op.node_montage()
    assert len(nm.homologous_pairs) == 34 and set(nm.regions) == set(DK_LOBES)
    assert sorted(lab for v in nm.regions.values() for lab in v) == sorted(op.labels)


def test_projection_is_reference_invariant_and_roughly_localises(cfg) -> None:
    m = load_montage("std32_1010")
    op = get_operator(m, cfg.features.cortical)
    rng = np.random.default_rng(0)
    t = np.arange(500) / 250.0
    x = rng.normal(0, 1.0, (4, m.n_channels, t.size))
    for ch in ("O1", "Oz", "O2", "PO9", "PO10"):                            # posterior alpha only
        x[:, m.index(ch)] += 20 * np.sin(2 * np.pi * 10 * t)
    y = op.project(x)
    np.testing.assert_allclose(op.project(x + 7.0), y, atol=1e-4 * np.abs(y).max())   # any common offset (reference)
    power = (y ** 2).mean(axis=(0, 2))
    lobe = {name: np.mean([power[op.labels.index(lab)] for lab in labs]) for name, labs in op.node_montage().regions.items()}
    assert lobe["occipital"] > 3 * lobe["frontal"], lobe


def test_stale_operator_is_refused_with_instructions(cfg, tmp_path: Path) -> None:
    m = load_montage("std19_1020")
    moved = Montage(name=m.name, channels=m.channels, status=m.status, position_template=m.position_template,
                    aliases=dict(m.aliases), position_names={**m.position_names, "Fz": "FCz"},
                    homologous_pairs=m.homologous_pairs, regions=m.regions)
    with pytest.raises(CorticalError, match="build_cortical_operator.py --montage std19_1020"):
        get_operator(moved, cfg.features.cortical, allow_build=False)


def test_features_live_on_cortical_regions(cfg, tmp_path: Path) -> None:
    m = load_montage("std32_1010")
    data, _ = generate_subject(cfg.synthetic, m, reference_archetype(cfg.synthetic), subject_seed(3, 0, 0),
                               fs=500.0, duration_s=30.0)
    path = tmp_path / "c01.fif"
    to_raw(data, m, 500.0, cfg.synthetic.meas_date).save(path, verbose="ERROR")
    qc = preprocess_recording(path, cfg, m, out_dir=tmp_path / "proc", subject_id="C01")
    assert qc.status == "ok", qc.reject_reason
    sf = extract_subject_features(qc.output_path, cfg, m)
    op = get_operator(m, cfg.features.cortical)
    assert sf.node_definition == "cortical" and sf.space_nodes == list(op.labels) == sf.graph_node_names
    assert sf.node.shape[1] == op.n_labels and sf.conn.shape[-1] == op.n_labels
    assert sf.load_epochs().shape[1] == m.n_channels                         # CNN / Transformer keep the sensors
    assert "rostralmiddlefrontal-lh__rel_alpha" in sf.flat_names
    assert "asym_alpha_rostralmiddlefrontal-lh_rostralmiddlefrontal-rh" in sf.pair_names
    assert "region_occipital_abs_alpha" in sf.regional_names
    assert sf.info["cortical"]["operator_hash"] == op.content_hash
    back = load_subject_features(save_subject_features(sf, tmp_path / "f.npz"))
    assert back.space_nodes == sf.space_nodes and np.array_equal(back.graph_adjacency, sf.graph_adjacency)


def test_biomarker_alternatives_resolve_on_either_node_set(cfg) -> None:
    m = load_montage("std32_1010")
    cortical = node_space(m, cfg.features)
    bm = Biomarker(feature="rel_theta", direction="increased", region_or_pair="caudalanteriorcingulate|Fz", band="theta")
    flat_c = {"caudalanteriorcingulate-lh__rel_theta": 0.2, "caudalanteriorcingulate-rh__rel_theta": 0.4}
    assert resolve_biomarker(bm, flat_c, cortical) == ("caudalanteriorcingulate:rel_theta", pytest.approx(0.3), "")
    assert resolve_biomarker(bm, {"Fz__rel_theta": 0.5}, m) == ("Fz:rel_theta", 0.5, "")
    asym = Biomarker(feature="asym_alpha", direction="increased", band="alpha",
                     region_or_pair="rostralmiddlefrontal-lh_rostralmiddlefrontal-rh|F3_F4")
    assert resolve_biomarker(asym, {"asym_alpha_F3_F4": 0.1}, m)[1] == 0.1
    name, value, reason = resolve_biomarker(asym, {}, cortical)
    assert value is None and name == "asym_alpha_rostralmiddlefrontal-lh_rostralmiddlefrontal-rh" and reason


def test_every_dk_label_has_a_lobe() -> None:
    op = load_operator_file(operator_file(load_montage("std32_1010"), load_config(profile="protocol_32ch").features.cortical))
    assert all(op.lobe_of(lab) for lab in op.labels)
    assert {base_name(lab) for lab in op.labels} == {b for names in DK_LOBES.values() for b in names}


@pytest.mark.slow
def test_build_reproduces_the_committed_operator(cfg) -> None:
    if fsaverage_dir() is None:
        pytest.skip("fsaverage template not on disk (python start.py --setup-anatomy)")
    pytest.importorskip("nibabel")
    m = load_montage("std19_1020")
    committed = get_operator(m, cfg.features.cortical, allow_build=False)
    fresh = build_operator(m, cfg.features.cortical)
    assert fresh.labels == committed.labels
    np.testing.assert_allclose(fresh.matrix, committed.matrix, rtol=1e-4, atol=1e-6 * np.abs(committed.matrix).max())
