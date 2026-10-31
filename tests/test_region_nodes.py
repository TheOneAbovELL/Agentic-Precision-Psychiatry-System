"""D-022: features.node_definition = electrode | region.

Region mode turns the GCN's graph into montage regions (a sensor-level proxy for cortical nodes): node features
are the mean over each region's electrodes and the edge weight between two regions is the mean connectivity
between their electrodes. Everything else (the flat feature table used by the baselines and the agent, the raw
epochs used by the CNN and the Transformer) stays at electrode level, so only the graph changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qeeg_pipeline.features.assembly import (
    extract_subject_features,
    load_subject_features,
    region_graph,
    save_subject_features,
)
from qeeg_pipeline.montage import load_montage


def test_region_graph_aggregates_by_membership() -> None:
    m = load_montage("test8")                     # frontal: Fp1 Fp2 | central: C3 Cz C4 | parietal: Pz | occipital: O1 O2
    n_ep, n_bands, n_feat = 3, 2, 4
    rng = np.random.default_rng(0)
    node = rng.normal(size=(n_ep, m.n_channels, n_feat)).astype(np.float32)
    conn = rng.uniform(size=(n_ep, n_bands, m.n_channels, m.n_channels)).astype(np.float32)
    conn = (conn + np.swapaxes(conn, -1, -2)) / 2
    idx = np.arange(m.n_channels)
    conn[..., idx, idx] = 0.0
    names, gnode, gconn = region_graph(node, conn, m)
    assert names == list(m.regions)
    assert gnode.shape == (n_ep, len(m.regions), n_feat) and gconn.shape == (n_ep, n_bands, len(m.regions), len(m.regions))
    fr = [m.index(c) for c in m.regions["frontal"]]
    ce = [m.index(c) for c in m.regions["central"]]
    np.testing.assert_allclose(gnode[:, 0], node[:, fr].mean(axis=1), rtol=1e-6)
    np.testing.assert_allclose(gconn[:, :, 0, 1], conn[:, :, fr][:, :, :, ce].mean(axis=(-1, -2)), rtol=1e-6)
    assert np.allclose(gconn, np.swapaxes(gconn, -1, -2))
    assert (gconn[..., np.arange(len(names)), np.arange(len(names))] == 0).all()     # self edges come from the GCN layer


def test_single_channel_region_has_no_within_region_edge() -> None:
    m = load_montage("test8")
    node = np.ones((1, m.n_channels, 2), np.float32)
    conn = np.ones((1, 1, m.n_channels, m.n_channels), np.float32)
    names, _, gconn = region_graph(node, conn, m)
    p = names.index("parietal")                   # Pz only
    assert gconn[0, 0, p, p] == 0.0


@pytest.mark.parametrize("definition", ["electrode", "region"])
def test_assembly_switch_changes_only_the_graph(tiny_cohort, tmp_path: Path, definition: str) -> None:
    cfg, m = tiny_cohort["cfg"], tiny_cohort["montage"]
    processed = sorted((tiny_cohort["dir"] / "proc").glob("*.npz"))[0]
    c = cfg.model_copy(update={"features": cfg.features.model_copy(update={"node_definition": definition})})
    sf = extract_subject_features(processed, c, m)
    n_graph = m.n_channels if definition == "electrode" else len(m.regions)
    assert sf.graph_node.shape[:2] == (sf.n_epochs, n_graph)
    assert sf.graph_adjacency.shape[-1] == n_graph
    assert sf.graph_node_names == (list(m.channels) if definition == "electrode" else list(m.regions))
    assert sf.node.shape[1] == m.n_channels           # electrode-level node features are unchanged
    back = load_subject_features(save_subject_features(sf, tmp_path / "f.npz"))
    assert back.graph_node_names == sf.graph_node_names
    np.testing.assert_allclose(back.graph_node, sf.graph_node, rtol=1e-6)
    np.testing.assert_allclose(back.graph_adjacency, sf.graph_adjacency, atol=2e-3)   # conn is float16 on disk
    other = "region" if definition == "electrode" else "electrode"
    flipped = cfg.model_copy(update={"features": cfg.features.model_copy(update={"node_definition": other})})
    assert c.features_hash_for(m) != flipped.features_hash_for(m)


def test_region_mode_trains_checkpoints_and_predicts(tiny_cohort, tmp_path: Path) -> None:
    """The GCN is sized by the region graph; the checkpoint records it and inference rebuilds the same graph."""
    import pandas as pd

    from qeeg_pipeline.features.assembly import extract_cohort_features
    from qeeg_pipeline.inference import predict_subject
    from qeeg_pipeline.training.splits import make_splits
    from qeeg_pipeline.training.trainer import load_checkpoint, run_cross_validation

    base, m = tiny_cohort["cfg"], tiny_cohort["montage"]
    cfg = base.model_copy(update={
        "features": base.features.model_copy(update={"node_definition": "region"}),
        "train": base.train.model_copy(update={"max_epochs": 1, "batch_size": 16}),
        "model": base.model.model_copy(update={"n_classes": 3, "class_names": tiny_cohort["class_names"]})})
    groups = dict(zip(tiny_cohort["subjects"]["subject_id"], tiny_cohort["subjects"]["group"]))
    feat = tmp_path / "features"
    extract_cohort_features(tiny_cohort["dir"] / "proc", cfg, m, feat, groups=groups)
    spec = make_splits(tiny_cohort["labels"], tiny_cohort["class_names"], test_fraction=0.25, n_folds=2, seed=0)
    res = run_cross_validation(cfg, m, feat, tiny_cohort["labels"], spec, tiny_cohort["class_names"],
                               branches=["gcn"], run_dir=tmp_path / "run", tag="r", seed=0)
    ckpt = tmp_path / "run" / "r_final_best.pt"
    model, meta, _ = load_checkpoint(ckpt, cfg, m)
    assert meta["node_definition"] == "region" and meta["n_nodes"] == len(m.regions)
    assert meta["graph_node_names"] == list(m.regions) and model.branches["gcn"].n_channels == len(m.regions)
    assert "test" in res
    raw = tiny_cohort["dir"] / pd.read_csv(tiny_cohort["dir"] / "metadata.csv")["path"][0]
    pred = predict_subject(raw, cfg, m, ckpt, work_dir=tmp_path / "infer")
    assert pred.predicted_subtype in tiny_cohort["class_names"]
    # an electrode-graph configuration is refused for a region-graph checkpoint (different features hash)
    from qeeg_pipeline.training.trainer import CheckpointError
    with pytest.raises(CheckpointError, match="features config hash"):
        load_checkpoint(ckpt, base, m)
