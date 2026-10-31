"""WU-23 metrics against hand-computed values; WU-17 baselines above chance on separable toy features,
at chance on shuffled labels, scaler fitted inside each fold."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from qeeg_pipeline.evaluation.metrics import (
    TemperatureScaler,
    aggregate_epochs,
    bootstrap_ci,
    chance_macro_f1,
    expected_calibration_error,
    fold_summary,
    macro_f1_metric,
    reliability_curve,
    softmax,
    subject_metrics,
)
from qeeg_pipeline.training.baselines import run_baselines
from qeeg_pipeline.training.splits import make_splits, shuffle_labels

CLASSES = ["a", "b", "c"]


def test_metrics_match_hand_computation() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    prob = np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.4, 0.1], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]])
    m = subject_metrics(y, prob, CLASSES)
    # predictions: 0,0,1,0,2,2 -> acc 5/6 ; class a: P=2/3 R=1 F1=0.8 ; b: P=1 R=0.5 F1=2/3 ; c: 1,1,1
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert m["per_class"]["a"]["f1"] == pytest.approx(0.8) and m["per_class"]["b"]["f1"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1.0) / 3)
    assert np.array(m["confusion"]).sum() == 6 and m["confusion"] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]
    assert m["roc_auc_ovr_macro"] is not None and 0.5 < m["roc_auc_ovr_macro"] <= 1.0
    assert m["mean_model_confidence"] == pytest.approx(np.mean([0.8, 0.6, 0.7, 0.5, 0.7, 0.8]))
    absent = subject_metrics(np.array([0, 0, 1]), prob[:3], CLASSES)
    assert absent["roc_auc_ovr_macro"] is None                      # class c absent -> reported as undefined


def test_calibration_zero_for_perfect_toy_and_ece_for_overconfident() -> None:
    # 10 cases at 70 % confidence of which exactly 7 are right -> ECE 0 in that bin
    y = np.array([0] * 7 + [1] * 3)
    prob = np.array([[0.7, 0.3]] * 10)
    assert expected_calibration_error(y, prob, n_bins=10) == pytest.approx(0.0, abs=1e-9)
    curve = reliability_curve(y, prob)
    assert curve["count"] == [10] and curve["accuracy"] == [pytest.approx(0.7)]
    over = np.array([[0.99, 0.01]] * 10)                               # 99 % confident, 70 % right
    assert expected_calibration_error(y, over) == pytest.approx(0.29, abs=1e-9)


def test_temperature_scaling_fits_on_validation_and_reduces_nll() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    y_model = np.where(rng.uniform(size=300) < 0.3, rng.integers(0, 3, 300), y)   # the model is wrong ~20 % of the time...
    logits = np.eye(3)[y_model] * 8 + rng.normal(0, 0.5, (300, 3))              # ...but ~99.9 % confident: over-confident
    ts = TemperatureScaler().fit(logits, y)
    assert ts.temperature > 1.0 and ts.fitted_on_n == 300
    from sklearn.metrics import log_loss
    assert log_loss(y, ts.transform(logits)) < log_loss(y, softmax(logits))
    assert (ts.transform(logits).argmax(1) == softmax(logits).argmax(1)).all()   # argmax unchanged


def test_aggregation_rules() -> None:
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.4, 0.6], [0.2, 0.8]])
    subj = ["s1", "s1", "s1", "s2"]
    ids, mean = aggregate_epochs(probs, subj, "mean_probability")
    assert ids == ["s1", "s2"] and np.allclose(mean[0], [1.7 / 3, 1.3 / 3])
    _, vote = aggregate_epochs(probs, subj, "majority_vote")
    assert np.allclose(vote[0], [1 / 3, 2 / 3]) and vote[1].tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="unknown aggregation"):
        aggregate_epochs(probs, subj, "median")


def test_fold_summary_and_bootstrap() -> None:
    y = np.array([0, 1, 2] * 10)
    prob = np.eye(3)[y] * 0.7 + 0.1                                   # rows sum to 1
    m = subject_metrics(y, prob, CLASSES)
    s = fold_summary([m, m, m])
    assert s["macro_f1"]["mean"] == 1.0 and s["macro_f1"]["sd"] == 0.0 and np.array(s["confusion_sum"]).sum() == 90
    ci = bootstrap_ci(y, prob, macro_f1_metric, n_boot=200, seed=0)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"] and ci["n_boot"] > 100
    assert chance_macro_f1({"a": 10, "b": 10, "c": 10}) == pytest.approx(1 / 3)


# ---- baselines -----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def toy_table():
    x, y = make_blobs(n_samples=90, centers=6, n_features=8, cluster_std=1.5, random_state=0)
    ids = [f"sub-{i:03d}" for i in range(90)]
    table = pd.DataFrame(x, columns=[f"f{i}" for i in range(8)])
    table.insert(0, "subject_id", ids)
    labels = pd.Series([f"archetype_{v}" for v in y], index=ids, name="group")
    return table, labels


def test_baselines_above_chance_and_shuffle_at_chance(toy_table, tmp_path: Path) -> None:
    table, labels = toy_table
    classes = [f"archetype_{i}" for i in range(6)]
    spec = make_splits(labels, classes, test_fraction=0.25, n_folds=3, seed=0)
    res = run_baselines(table, labels, spec, classes, seed=0, out_dir=tmp_path, tag="real")
    for name, entry in res["models"].items():
        assert entry["cv"]["macro_f1"]["mean"] > 0.8, (name, entry["cv"]["macro_f1"])
        assert entry["test"]["macro_f1"] > 0.7 and entry["test_macro_f1_ci"]["ci_low"] <= entry["test"]["macro_f1"]
        assert len(entry["test_probabilities"]) == len(spec.test)
    assert (tmp_path / "baselines_cv_real.csv").exists() and (tmp_path / "baselines_real.json").exists()
    shuffled = shuffle_labels(labels, seed=5)
    res_sh = run_baselines(table, shuffled, spec, classes, seed=0, models=("logreg",), evaluate_test=False, tag="shuffled")
    chance = chance_macro_f1(labels.value_counts().to_dict())
    assert abs(res_sh["models"]["logreg"]["cv"]["macro_f1"]["mean"] - chance) < 0.15, (res_sh["models"]["logreg"]["cv"]["macro_f1"], chance)


def test_scaler_is_fitted_on_training_subjects_only(toy_table, monkeypatch) -> None:
    """Instrument FeatureScaler.fit: every call must receive exactly the fold's training subjects."""
    import qeeg_pipeline.training.baselines as bl
    table, labels = toy_table
    classes = [f"archetype_{i}" for i in range(6)]
    spec = make_splits(labels, classes, test_fraction=0.25, n_folds=3, seed=0)
    seen = []
    original = bl.FeatureScaler.fit

    def spy(self, x, subject_ids, train_subjects):
        seen.append((sorted(subject_ids), sorted(train_subjects)))
        return original(self, x, subject_ids, train_subjects)
    monkeypatch.setattr(bl.FeatureScaler, "fit", spy)
    run_baselines(table, labels, spec, classes, seed=0, models=("logreg",))
    assert len(seen) == len(spec.folds) + 1
    for (ids, allowed), f in zip(seen[:-1], spec.folds):
        assert ids == allowed == sorted(f.train) and not set(ids) & set(f.val) and not set(ids) & set(spec.test)
    assert seen[-1][0] == sorted(spec.dev) and not set(seen[-1][0]) & set(spec.test)
