"""WU-49: paired model comparisons and the multi-seed label-shuffle control.

Paired comparisons (D-023) use the SAME subjects for both models:

* ``mcnemar_exact`` - exact (binomial) McNemar test on subject-level correctness: only the subjects one model gets
  right and the other wrong carry information. Two-sided.
* ``paired_bootstrap_diff`` - bootstrap over subjects of macro-F1(A) - macro-F1(B), resampling the same subject
  indices for both models; percentile CI and a two-sided bootstrap p-value.

Where they are applied: fusion vs the best single branch on the out-of-fold predictions of the development
subjects (every development subject is predicted exactly once across the folds; the test set is not touched),
and fusion vs the best baseline on the held-out test set (both are pre-registered to touch it once). With a
small test set the tests have little power; the bundle says so next to every p-value.

``shuffle_summary`` turns the label-shuffle controls (several seeds, I-013) into mean, sd and a hard check: a
control whose mean macro-F1 minus two sd is above chance suggests leakage.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from qeeg_pipeline.evaluation.metrics import macro_f1_metric


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Exact McNemar test on paired correctness. ``b`` = A right & B wrong, ``c`` = A wrong & B right."""
    y, a, b_ = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    a_ok, b_ok = a == y, b_ == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return {"n": int(len(y)), "a_correct_b_wrong": b, "a_wrong_b_correct": c, "discordant": b + c,
            "p_value": min(1.0, p), "accuracy_a": float(a_ok.mean()) if len(y) else None,
            "accuracy_b": float(b_ok.mean()) if len(y) else None}


def paired_bootstrap_diff(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, *, n_boot: int = 2000,
                          seed: int = 0, alpha: float = 0.05) -> dict[str, Any]:
    """Bootstrap of macro-F1(A) - macro-F1(B) over subjects (the same resample for both models)."""
    y = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    point = macro_f1_metric(y, prob_a) - macro_f1_metric(y, prob_b)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(macro_f1_metric(y[idx], prob_a[idx]) - macro_f1_metric(y[idx], prob_b[idx]))
    d = np.asarray(diffs)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"n": int(n), "diff_macro_f1": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_value": p,
            "n_boot": int(n_boot)}


def compare_pair(name_a: str, name_b: str, y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, *,
                 where: str, seed: int = 0) -> dict[str, Any]:
    out = {"a": name_a, "b": name_b, "where": where,
           "mcnemar": mcnemar_exact(y_true, prob_a.argmax(1), prob_b.argmax(1)),
           "bootstrap": paired_bootstrap_diff(y_true, prob_a, prob_b, seed=seed)}
    out["caveat"] = (f"{len(y_true)} subjects: a non-significant result means 'not shown', not 'equal'; "
                     "synthetic data - plumbing evidence only")
    return out


def per_class_auc(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict[str, float | None]:
    """One-vs-rest ROC AUC per class (None when the class is absent or the only class present)."""
    out: dict[str, float | None] = {}
    y = np.asarray(y_true)
    for i, c in enumerate(class_names):
        pos = y == i
        out[c] = float(roc_auc_score(pos.astype(int), y_prob[:, i])) if 0 < pos.sum() < len(y) else None
    return out


def shuffle_summary(values: list[float], chance: float) -> dict[str, Any]:
    """Mean/sd of the shuffled-label macro-F1 over seeds and the leakage check (mean - 2 sd above chance)."""
    v = np.asarray(values, dtype=float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    mean = float(v.mean()) if len(v) else float("nan")
    return {"n_seeds": int(len(v)), "values": [float(x) for x in v], "mean": mean, "sd": sd, "chance": float(chance),
            "leakage_suspected": bool(len(v) > 1 and mean - 2 * sd > chance)}
