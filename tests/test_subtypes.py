"""D-039: subtype discovery - the test set is drawn first, k is chosen only on valid structure, and the generated
registry and knowledge base pass the project's own validators (so the whole model -> report path accepts them)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
from qeeg_pipeline.training.splits import SplitError, make_splits
from qeeg_pipeline.training.subtypes import association_tests, choose_k, describe_clusters, registry_and_kb, split_test


def sol(k, sil, p, r):
    return {"k": k, "silhouette": sil, "p_null": p, "split_half_r": r}


def test_choose_k_requires_both_validity_checks_and_says_when_none_pass() -> None:
    assert choose_k([sol(2, .30, .20, .9), sol(3, .20, .01, .8), sol(4, .25, .01, .2)]) == (3, True)
    assert choose_k([sol(2, .30, .20, .9), sol(3, .35, .50, .1)]) == (3, False)         # none valid: best silhouette, flagged


def test_test_set_is_seeded_disjoint_and_drawn_before_fitting() -> None:
    ids = [f"s{i}" for i in range(40)]
    dev, test = split_test(ids, 0.25, 7)
    assert len(test) == 10 and not set(dev) & set(test) and sorted(dev + test) == sorted(ids)
    assert split_test(ids, 0.25, 7) == (dev, test) and split_test(ids, 0.25, 8)[1] != test


def test_fixed_test_set_is_respected_by_make_splits() -> None:
    labels = pd.Series({f"s{i}": f"cluster_{i % 2}" for i in range(24)})
    spec = make_splits(labels, ["cluster_0", "cluster_1"], test_fraction=0.25, n_folds=3, seed=1, fixed_test=["s0", "s1", "s2", "s3"])
    assert spec.test == ["s0", "s1", "s2", "s3"] and not set(spec.test) & set(spec.dev)
    with pytest.raises(SplitError, match="without a label"):
        make_splits(labels, ["cluster_0", "cluster_1"], test_fraction=0.25, n_folds=3, seed=1, fixed_test=["ghost"])


def test_generated_registry_and_kb_load_through_the_real_validators(tmp_path) -> None:
    feats = {"cluster_0": [{"column": "insula-lh__rel_alpha", "z": 1.2}], "cluster_1": []}
    reg, kb = registry_and_kb("ds_x", ["cluster_0", "cluster_1"], {"cluster_0": 20, "cluster_1": 15}, feats, 2, False,
                              ["delta", "theta", "alpha", "beta", "gamma"])
    import json

    import yaml
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(reg), encoding="utf-8")
    (tmp_path / "kb.json").write_text(json.dumps(kb), encoding="utf-8")
    registry = load_registry(tmp_path / "r.yaml")
    assert registry.ids == ["cluster_0", "cluster_1"] and not registry.get("cluster_0").task_dependent
    assert "did NOT pass" in registry.source["key_limitation"]
    loaded = load_knowledge_base(str(tmp_path / "kb.json"), "knowledge_base/subtype_profiles.schema.json", "development",
                                 registry=registry)
    p = loaded.get_profile("cluster_0")
    assert p.characteristic_biomarkers[0].region_or_pair == "insula-lh" and p.characteristic_biomarkers[0].band == "alpha"
    assert "UNVERIFIED" in p.pharmacotherapy_class and loaded.watermark                   # never verified, always watermarked


def test_cluster_description_and_independent_measure_tests() -> None:
    rng = np.random.default_rng(0)
    ids = [f"s{i}" for i in range(30)]
    t = pd.DataFrame({"subject_id": ids, "n1__rel_alpha": rng.normal(size=30), "n2__rel_beta": rng.normal(size=30)})
    t.loc[:14, "n1__rel_alpha"] += 3
    labels = pd.Series(["cluster_0"] * 15 + ["cluster_1"] * 15, index=ids)
    d = describe_clusters(t, labels, ["n1__rel_alpha", "n2__rel_beta"], ids)
    assert d["cluster_0"][0]["column"] == "n1__rel_alpha" and d["cluster_0"][0]["z"] > 0 > d["cluster_1"][0]["z"]
    clin = pd.DataFrame({"subject_id": ids, "stroop_interference_ms": [100 + 80 * (i < 15) + rng.normal(0, 10) for i in range(30)]})
    a = association_tests(labels, clin, ["stroop_interference_ms", "absent"])[0]
    assert a["measure"] == "stroop_interference_ms" and a["p_value"] < 0.001 and len(association_tests(labels, clin, ["absent"])) == 0


def test_an_all_nan_meta_column_cannot_collapse_every_subject_into_one_cluster() -> None:
    """Regression: the empty `group` column made every correlation NaN and every subject 'cluster_0'."""
    from qeeg_pipeline.training.clustering import HierarchicalClusterLabels
    rng = np.random.default_rng(1)
    ids = [f"s{i}" for i in range(40)]
    x = rng.normal(size=(40, 30))
    x[:20, :10] += 2.5
    t = pd.DataFrame(x, columns=[f"f{i}" for i in range(30)]).assign(subject_id=ids, group=np.nan)
    prov = HierarchicalClusterLabels(k=2).fit(t, ids, feature_columns=[f"f{i}" for i in range(30)])
    assert prov.labels(ids, t).nunique() == 2
