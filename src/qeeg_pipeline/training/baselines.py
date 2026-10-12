"""WU-17: classical baselines on the subject-level feature table.

Logistic regression, random forest and (histogram) gradient boosting, each with the scaler fitted
inside the fold on training subjects only, balanced class weights, and the full WU-23 metric set at
the subject level. The label-shuffle control runs the same code with shuffled labels and must land at
chance. The held-out test set is evaluated ONCE per model after cross-validation, with a bootstrap CI.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from qeeg_pipeline.evaluation.metrics import bootstrap_ci, fold_summary, macro_f1_metric, subject_metrics
from qeeg_pipeline.features.assembly import FeatureScaler
from qeeg_pipeline.training.labels import encode
from qeeg_pipeline.training.splits import SplitSpec, check_no_leakage

logger = logging.getLogger(__name__)

BASELINES = ("logreg", "rf", "gb")
META_COLUMNS = ("subject_id", "group", "n_epochs", "synthetic", "label")


def make_model(name: str, seed: int, n_classes: int):
    if name == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "gb":
        # small cohorts: the sklearn default min_samples_leaf=20 cannot split ~30 training subjects and the
        # model degenerates to a constant prediction (seen on the synthetic std19 cohort), hence 2 / depth 3
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=2,
                                              l2_regularization=1.0, class_weight="balanced", random_state=seed)
    raise ValueError(f"unknown baseline '{name}' (use {BASELINES})")


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in META_COLUMNS]


def _xy(table: pd.DataFrame, ids: list[str], labels: pd.Series, class_names: list[str], cols: list[str]):
    sub = table.set_index("subject_id").loc[ids]
    return sub[cols].to_numpy(dtype=np.float32), encode(labels.loc[ids], class_names)


def run_baselines(table: pd.DataFrame, labels: pd.Series, spec: SplitSpec, class_names: list[str], *, seed: int,
                  models: tuple[str, ...] = BASELINES, out_dir: str | Path | None = None,
                  evaluate_test: bool = True, tag: str = "") -> dict[str, Any]:
    """Cross-validate every baseline on the folds, then (optionally) one held-out test evaluation each."""
    check_no_leakage(spec)
    cols = feature_columns(table)
    results: dict[str, Any] = {"models": {}, "n_features": len(cols), "class_names": list(class_names), "tag": tag}
    rows = []
    for name in models:
        fold_metrics = []
        t0 = time.perf_counter()
        for f in spec.folds:
            x_tr, y_tr = _xy(table, f.train, labels, class_names, cols)
            x_va, y_va = _xy(table, f.val, labels, class_names, cols)
            scaler = FeatureScaler().fit(x_tr, f.train, train_subjects=f.train)   # training subjects only
            model = make_model(name, seed, len(class_names)).fit(scaler.transform(x_tr), y_tr)
            prob = _proba(model, scaler.transform(x_va), len(class_names))
            m = subject_metrics(y_va, prob, class_names)
            fold_metrics.append(m)
            rows.append({"tag": tag, "model": name, "fold": f.index, "n_val": len(f.val),
                         **{k: m[k] for k in ("accuracy", "macro_f1", "log_loss", "ece", "roc_auc_ovr_macro")}})
        summary = fold_summary(fold_metrics)
        entry: dict[str, Any] = {"cv": summary, "folds": fold_metrics, "cv_seconds": round(time.perf_counter() - t0, 2)}
        if evaluate_test and spec.test:
            dev = spec.dev
            x_dev, y_dev = _xy(table, dev, labels, class_names, cols)
            x_te, y_te = _xy(table, spec.test, labels, class_names, cols)
            scaler = FeatureScaler().fit(x_dev, dev, train_subjects=dev)
            model = make_model(name, seed, len(class_names)).fit(scaler.transform(x_dev), y_dev)
            prob = _proba(model, scaler.transform(x_te), len(class_names))
            entry["test"] = subject_metrics(y_te, prob, class_names)
            entry["test_macro_f1_ci"] = bootstrap_ci(y_te, prob, macro_f1_metric, n_boot=500, seed=seed)
            entry["test_probabilities"] = {s: prob[i].round(4).tolist() for i, s in enumerate(spec.test)}
        results["models"][name] = entry
        logger.info("%s%s: CV macro-F1 %.3f ± %.3f, acc %.3f%s", tag + " " if tag else "", name,
                    summary["macro_f1"]["mean"], summary["macro_f1"]["sd"], summary["accuracy"]["mean"],
                    f", test macro-F1 {entry['test']['macro_f1']:.3f}" if "test" in entry else "")
    results["table"] = rows
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / f"baselines_cv{('_' + tag) if tag else ''}.csv", index=False)
        (out / f"baselines{('_' + tag) if tag else ''}.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return results


def _proba(model, x: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba padded to every class (a fold may lack a class in training)."""
    p = model.predict_proba(x)
    out = np.full((len(x), n_classes), 1e-6)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out / out.sum(axis=1, keepdims=True)
