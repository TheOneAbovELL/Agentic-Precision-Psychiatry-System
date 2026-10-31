"""WU-16: label providers, subject-level splits, and the automated leakage test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.training.labels import (
    ClusterLabels,
    FileLabels,
    LabelError,
    Rule,
    RuleLabels,
    class_distribution,
    encode,
)
from qeeg_pipeline.training.splits import (
    LeakageError,
    SplitError,
    SplitSpec,
    check_no_leakage,
    load_splits,
    make_splits,
    save_splits,
    shuffle_labels,
)

CLASSES = ["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus", "ca_plus", "ntcc_ca_minus", "no_dysfunction"]   # registry order


def toy_labels(n_per: int = 10, n_classes: int = 6) -> pd.Series:
    ids = [f"sub-{i:03d}" for i in range(n_per * n_classes)]
    return pd.Series([CLASSES[i % n_classes] for i in range(len(ids))], index=ids, name="group")


# ---- labels ------------------------------------------------------------------------------------------
def test_file_labels_and_errors() -> None:
    table = pd.DataFrame({"subject_id": ["a", "b", "c"], "group": ["dc_sc_ac_plus", "ac_minus", "dc_sc_ac_plus"]})
    fl = FileLabels(table, CLASSES)
    assert fl.labels(["c", "a"]).tolist() == ["dc_sc_ac_plus", "dc_sc_ac_plus"]
    assert encode(fl.labels(["a", "b"]), CLASSES).tolist() == [0, 1]
    assert class_distribution(fl.labels(["a", "b", "c"]), CLASSES)["dc_sc_ac_plus"] == 2
    with pytest.raises(LabelError, match="no label row"):
        fl.labels(["zzz"])
    with pytest.raises(LabelError, match="not in class_names"):
        FileLabels(pd.DataFrame({"subject_id": ["a"], "group": ["unknown"]}), CLASSES).labels(["a"])
    with pytest.raises(LabelError, match="without a label"):
        FileLabels(pd.DataFrame({"subject_id": ["a"], "group": [None]}), CLASSES).labels(["a"])


def test_rule_labels_toy(tmp_path: Path) -> None:
    feats = pd.DataFrame({"subject_id": ["a", "b", "c"], "theta": [3.0, 0.5, 0.5], "alpha": [1.0, 1.0, 0.1]}).set_index("subject_id")
    rules = [Rule("ac_minus", [{"feature": "theta", "op": ">", "value": 2.0}]),
             Rule("nsa_pa_plus", [{"feature": "alpha", "op": "<", "value": 0.5}])]
    rl = RuleLabels(rules, CLASSES, default="dc_sc_ac_plus", features=feats)
    assert rl.labels(["a", "b", "c"]).tolist() == ["ac_minus", "dc_sc_ac_plus", "nsa_pa_plus"]
    assert rl.match_counts(["a", "b", "c"]) == {"a": 1, "b": 0, "c": 1}
    with pytest.raises(LabelError, match="matches no rule"):
        RuleLabels(rules, CLASSES, default=None, features=feats).labels(["b"])
    with pytest.raises(LabelError, match="no rules"):
        RuleLabels([], CLASSES, features=feats).labels(["a"])
    spec = {"status": "PLACEHOLDER", "default": "dc_sc_ac_plus", "rules": [{"name": "ac_minus", "conditions": rules[0].conditions}]}
    (tmp_path / "rules.json").write_text(json.dumps(spec), encoding="utf-8")
    from_file = RuleLabels.from_file(tmp_path / "rules.json", CLASSES, feats)
    assert from_file.labels(["a", "b"]).tolist() == ["ac_minus", "dc_sc_ac_plus"]


def test_cluster_labels_fit_on_training_only() -> None:
    rng = np.random.default_rng(0)
    ids = [f"s{i}" for i in range(30)]
    x = np.vstack([rng.normal(0, 0.1, (15, 2)), rng.normal(5, 0.1, (15, 2))])
    feats = pd.DataFrame({"subject_id": ids, "f1": x[:, 0], "f2": x[:, 1]})
    cl = ClusterLabels(k=2, seed=0)
    with pytest.raises(LabelError, match="fitted on training"):
        cl.labels(ids, feats)
    train = ids[:10] + ids[15:25]
    cl.fit(feats, train)
    assert cl.fitted_on == sorted(train) and cl.class_names == ["cluster_0", "cluster_1"]
    lab = cl.labels(ids, feats)
    assert lab.iloc[:15].nunique() == 1 and lab.iloc[15:].nunique() == 1 and lab.iloc[0] != lab.iloc[-1]


# ---- splits ------------------------------------------------------------------------------------------
def test_splits_are_subject_level_stratified_and_reproducible(tmp_path: Path) -> None:
    labels = toy_labels()
    spec = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=3, seed=7)
    assert spec.stratified and len(spec.test) == 6 * round(0.25 * 10) and spec.class_balance["test"]["ca_plus"] >= 2
    for f in spec.folds:
        assert set(f.train).isdisjoint(f.val) and set(f.train) | set(f.val) == set(spec.dev)
        assert all(spec.class_balance[f"fold{f.index}_val"][c] >= 2 for c in CLASSES)
    again = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=3, seed=7)
    assert again.to_dict() == spec.to_dict()
    other = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=3, seed=8)
    assert other.test != spec.test
    p = save_splits(spec, tmp_path / "splits.json")
    assert load_splits(p).to_dict() == spec.to_dict()


def test_tiny_class_rules() -> None:
    labels = toy_labels(n_per=3)                                         # 3 per class, 3 folds, test 25 % -> 1 held out
    spec = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=3, seed=0)
    assert not spec.stratified and any("plain KFold" in n for n in spec.notes)
    with pytest.raises(SplitError, match="fewer than 2 subjects"):
        make_splits(toy_labels(n_per=1), CLASSES, test_fraction=0.25, n_folds=2, seed=0)


def test_leakage_detector_catches_every_kind() -> None:
    labels = toy_labels()
    spec = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=3, seed=1)
    check_no_leakage(spec)
    bad = SplitSpec.from_dict(spec.to_dict())
    bad.folds[0].val.append(spec.test[0])                                 # a test subject inside a fold
    with pytest.raises(LeakageError):
        check_no_leakage(bad)
    bad2 = SplitSpec.from_dict(spec.to_dict())
    bad2.folds[1].train.append(bad2.folds[1].val[0])                       # same subject in train and val
    with pytest.raises(LeakageError, match="both train and val"):
        check_no_leakage(bad2)
    # epoch-level: an epoch from a subject that is in no split is refused
    epochs = [s for s in spec.test for _ in range(3)] + [s for s in spec.dev for _ in range(3)]
    check_no_leakage(spec, epoch_subjects=epochs)
    with pytest.raises(LeakageError, match="outside the split"):
        check_no_leakage(spec, epoch_subjects=epochs + ["ghost"])
    # duplicate recording content across the test/dev boundary
    hashes = pd.Series({s: f"h{i}" for i, s in enumerate(labels.index)})
    check_no_leakage(spec, content_hashes=hashes)
    hashes[spec.test[0]] = hashes[spec.dev[0]]
    with pytest.raises(LeakageError, match="duplicate recording content"):
        check_no_leakage(spec, content_hashes=hashes)


def test_shuffle_control_keeps_multiset() -> None:
    labels = toy_labels()
    sh = shuffle_labels(labels, seed=3)
    assert sorted(sh) == sorted(labels) and (sh != labels).sum() > 10
    assert shuffle_labels(labels, seed=3).equals(sh)


def test_small_class_policy_refuse_drop_merge() -> None:
    """D-024: a class below min_subjects is refused, dropped or merged - and the action is reported."""
    from qeeg_pipeline.training.splits import SplitError, apply_small_class_policy
    ids = [f"s{i:02d}" for i in range(23)]
    groups = ["ca_plus"] * 10 + ["dc_sc_ac_plus"] * 10 + ["ntcc_ca_minus"] * 3       # NTCC-CA- is the small source class
    labels = pd.Series(groups, index=ids)
    names = ["dc_sc_ac_plus", "ca_plus", "ntcc_ca_minus"]
    with pytest.raises(SplitError, match="small_class_policy"):
        apply_small_class_policy(labels, names, min_subjects=5, policy="refuse")
    dropped = apply_small_class_policy(labels, names, min_subjects=5, policy="drop")
    assert dropped.class_names == ["dc_sc_ac_plus", "ca_plus"] and len(dropped.labels) == 20
    assert dropped.actions == [{"action": "dropped", "class": "ntcc_ca_minus", "n_subjects": 3, "reason": "fewer than 5 subjects"}]
    merged = apply_small_class_policy(labels, names, min_subjects=5, policy="merge:ca_plus")
    assert merged.class_names == ["dc_sc_ac_plus", "ca_plus"] and (merged.labels == "ca_plus").sum() == 13
    assert merged.actions[0]["into"] == "ca_plus"
    with pytest.raises(SplitError, match="merge target"):
        apply_small_class_policy(labels, names, min_subjects=5, policy="merge:no_dysfunction")
    unchanged = apply_small_class_policy(labels, names, min_subjects=2, policy="refuse")
    assert unchanged.actions == [] and unchanged.class_names == names
    from qeeg_pipeline.config import load_config
    with pytest.raises(Exception, match="small_class_policy"):
        load_config(profile="synthetic_dev", overrides={"train.split.small_class_policy": "merge:"})
