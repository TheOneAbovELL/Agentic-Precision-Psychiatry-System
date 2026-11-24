"""WU-45: the protocol's clustering (section 9): 1 - Pearson r, Ward linkage, fitted on training subjects only,
new subjects assigned by correlation to the cluster means, and the three validation procedures of section 9.2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import adjusted_rand_score

from qeeg_pipeline.training.clustering import (
    ClusteringError,
    HierarchicalClusterLabels,
    correlation_distance,
    evaluate_solutions,
    zscores,
)


def three_profiles(n_per: int = 12, n_feat: int = 20, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Three groups whose z-profiles have different SHAPES (what a correlation distance separates)."""
    rng = np.random.default_rng(seed)
    shapes = np.stack([np.sin(np.linspace(0, 3 * np.pi, n_feat) + ph) for ph in (0.0, 2.1, 4.2)])
    rows, truth = [], []
    for g, shape in enumerate(shapes):
        for i in range(n_per):
            rows.append({"subject_id": f"g{g}-{i:02d}", **{f"f{j}": float(v) for j, v in
                                                             enumerate(shape * 2 + rng.normal(0, 0.4, n_feat))}})
            truth.append(g)
    return pd.DataFrame(rows), np.array(truth)


def test_recovers_groups_and_assigns_new_subjects() -> None:
    table, truth = three_profiles()
    ids = table["subject_id"].tolist()
    train = [s for i, s in enumerate(ids) if i % 4 != 0]
    held = [s for i, s in enumerate(ids) if i % 4 == 0]
    prov = HierarchicalClusterLabels(k=3).fit(table, train)
    assert prov.fitted_on == sorted(train) and set(prov.fitted_on).isdisjoint(held)       # training subjects only
    assert prov.class_names == ["cluster_0", "cluster_1", "cluster_2"]
    lab = prov.labels(ids, table)
    ari = adjusted_rand_score(truth, lab.map(lambda s: int(s.split("_")[1])).to_numpy())
    assert ari == pytest.approx(1.0)


def test_reference_subjects_define_the_z_scores() -> None:
    table, _ = three_profiles()
    ids = table["subject_id"].tolist()
    prov = HierarchicalClusterLabels(k=3).fit(table, ids, reference_subjects=ids[:12])
    x = table.set_index("subject_id").loc[ids[:12]].to_numpy()
    assert np.allclose(prov._mu, x.mean(axis=0)) and prov.reference_on == sorted(ids[:12])
    with pytest.raises(ClusteringError, match="without feature rows"):
        HierarchicalClusterLabels(k=3).fit(table, ids, reference_subjects=["ghost"])
    with pytest.raises(ClusteringError, match="fit the clustering"):
        HierarchicalClusterLabels(k=3).labels(ids, table)


def test_section_9_2_validation_prefers_the_true_k() -> None:
    table, _ = three_profiles(n_per=10)
    x = table.drop(columns="subject_id").to_numpy()
    z, _, _ = zscores(x, x)
    res = {r["k"]: r for r in evaluate_solutions(z, [2, 3, 4, 5], n_null=20, seed=1)}
    assert max(res, key=lambda k: res[k]["silhouette"]) == 3
    assert res[3]["p_null"] < 0.1 and res[3]["split_half_r"] > 0.9
    assert res[2]["wcss"] > res[3]["wcss"] > res[4]["wcss"] >= res[5]["wcss"]          # the elbow input decreases
    assert sum(res[3]["cluster_sizes"]) == len(z)


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=3, max_value=12), st.integers(min_value=4, max_value=10), st.integers(0, 10_000))
def test_correlation_distance_is_a_valid_dissimilarity(n_subj: int, n_feat: int, seed: int) -> None:
    """Property: symmetric, zero diagonal, within [0, 2], for any data (constant rows included)."""
    z = np.random.default_rng(seed).normal(size=(n_subj, n_feat))
    z[0] = 1.0
    d = correlation_distance(z)
    assert d.shape == (n_subj, n_subj) and np.allclose(d, d.T) and np.all(np.diag(d) == 0)
    assert (d >= 0).all() and (d <= 2).all()


def test_the_null_test_is_reproducible_under_a_seed() -> None:
    """Regression: the SVD-based null gave different p-values on identical input (k = 6: 0.059 vs 0.030)."""
    rng = np.random.default_rng(3)
    z = rng.normal(size=(40, 300))
    a = evaluate_solutions(z, [2, 3], n_null=30, seed=5)
    b = evaluate_solutions(z, [2, 3], n_null=30, seed=5)
    assert [s["p_null"] for s in a] == [s["p_null"] for s in b] and all(0 < s["p_null"] <= 1 for s in a)
