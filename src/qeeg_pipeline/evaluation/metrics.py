"""WU-23: subject-level evaluation - classification metrics, calibration, epoch-to-subject aggregation,
fold summaries and bootstrap confidence intervals.

Vocabulary used everywhere in outputs: **model confidence** = the model's predicted probability of its
chosen class. It is a property of the model, not a clinical certainty, and the two words are kept
apart in every table and plot (Master Prompt §3).

Plain-language note on calibration: a model is calibrated when, among all the cases it calls "70 %",
about 70 % really belong to that class. The expected calibration error (ECE) bins predictions by
confidence and averages |accuracy − confidence| over the bins; 0 is perfect. Temperature scaling
divides the logits by one number fitted on validation data to fix over- or under-confidence without
changing which class wins.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ---- aggregation -------------------------------------------------------------------------------------
def aggregate_epochs(epoch_probs: np.ndarray, epoch_subjects: np.ndarray | list[str], rule: str = "mean_probability",
                     ) -> tuple[list[str], np.ndarray]:
    """(n_epochs, C) probabilities + subject per epoch -> one probability vector per subject.

    ``mean_probability`` averages the epoch probabilities; ``majority_vote`` returns the vote fractions
    (so the arg-max is the majority class and the vector still sums to 1).
    """
    subj = np.asarray(epoch_subjects)
    ids = sorted(set(subj.tolist()))
    out = np.zeros((len(ids), epoch_probs.shape[1]), dtype=np.float64)
    for i, s in enumerate(ids):
        p = epoch_probs[subj == s]
        if rule == "mean_probability":
            out[i] = p.mean(axis=0)
        elif rule == "majority_vote":
            votes = np.bincount(p.argmax(axis=1), minlength=epoch_probs.shape[1])
            out[i] = votes / votes.sum()
        else:
            raise ValueError(f"unknown aggregation rule '{rule}' (mean_probability | majority_vote)")
    return ids, out


# ---- calibration -------------------------------------------------------------------------------------
def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]:
    """Bin the top-class confidence; return per-bin mean confidence, accuracy and count (empty bins skipped)."""
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: dict[str, list[float]] = {"bin_lower": [], "confidence": [], "accuracy": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if sel.sum() == 0:
            continue
        out["bin_lower"].append(float(lo))
        out["confidence"].append(float(conf[sel].mean()))
        out["accuracy"].append(float((pred[sel] == y_true[sel]).mean()))
        out["count"].append(int(sel.sum()))
    return out


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    curve = reliability_curve(y_true, y_prob, n_bins)
    n = len(y_true)
    return float(sum(c / n * abs(a - p) for a, p, c in zip(curve["accuracy"], curve["confidence"], curve["count"])))


def multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    onehot = np.eye(y_prob.shape[1])[y_true]
    return float(((y_prob - onehot) ** 2).sum(axis=1).mean())


@dataclass
class TemperatureScaler:
    """Single temperature fitted on VALIDATION logits by minimising NLL (never on test data)."""
    temperature: float = 1.0
    fitted_on_n: int = 0

    def fit(self, logits: np.ndarray, y_true: np.ndarray, grid: np.ndarray | None = None) -> TemperatureScaler:
        grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400)) if grid is None else grid
        best_t, best_nll = 1.0, np.inf
        for t in grid:
            nll = log_loss(y_true, softmax(logits / t), labels=list(range(logits.shape[1])))
            if nll < best_nll:
                best_t, best_nll = float(t), float(nll)
        self.temperature, self.fitted_on_n = best_t, int(len(y_true))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.temperature)


def _renormalised(p: np.ndarray) -> np.ndarray:
    """Clip away exact zeros (log loss of 0 is infinite) and restore rows that sum to one."""
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return q / q.sum(axis=1, keepdims=True)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---- metrics -----------------------------------------------------------------------------------------
def subject_metrics(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], n_bins: int = 10) -> dict[str, Any]:
    """Full metric set at the subject level. ``y_true``: int indices; ``y_prob``: (N, C)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    labels = list(range(len(class_names)))
    y_pred = y_prob.argmax(axis=1)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, _renormalised(y_prob), labels=labels)),
        "brier": multiclass_brier(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob, n_bins),
        "mean_model_confidence": float(y_prob.max(axis=1).mean()),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": list(class_names),
        "reliability": reliability_curve(y_true, y_prob, n_bins),
    }
    per_class = {}
    p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for i, c in enumerate(class_names):
        per_class[c] = {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int((y_true == i).sum())}
    out["per_class"] = per_class
    present = np.unique(y_true)
    if len(present) == len(class_names) and len(class_names) > 2:
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
    elif len(class_names) == 2 and len(present) == 2:
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        out["roc_auc_ovr_macro"] = None   # a class is absent from this split: AUC undefined, reported as such
    return out


SCALAR_KEYS = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "log_loss", "brier", "ece",
               "mean_model_confidence", "roc_auc_ovr_macro")


def fold_summary(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """mean ± sd of every scalar metric across folds (None values skipped and counted)."""
    out: dict[str, Any] = {"n_folds": len(fold_metrics)}
    for k in SCALAR_KEYS:
        vals = [m[k] for m in fold_metrics if m.get(k) is not None]
        out[k] = {"mean": float(np.mean(vals)) if vals else None, "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                  "n": len(vals)}
    per_class: dict[str, dict[str, float]] = {}
    for c in fold_metrics[0]["class_names"]:
        per_class[c] = {m: float(np.mean([fm["per_class"][c][m] for fm in fold_metrics])) for m in ("precision", "recall", "f1")}
    out["per_class_mean"] = per_class
    out["confusion_sum"] = np.sum([np.array(m["confusion"]) for m in fold_metrics], axis=0).tolist()
    return out


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Percentile bootstrap over subjects for one scalar metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric(y_true, y_prob))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(float(metric(y_true[idx], y_prob[idx])))
        except ValueError:   # a resample without some class
            continue
    lo, hi = (np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan))
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": len(vals)}


def macro_f1_metric(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(f1_score(y_true, y_prob.argmax(axis=1), labels=list(range(y_prob.shape[1])), average="macro", zero_division=0))


def chance_macro_f1(class_counts: dict[str, int]) -> float:
    """Expected macro-F1 of a classifier that guesses uniformly at random (the shuffle-control reference)."""
    total = sum(class_counts.values())
    k = len(class_counts)
    f1s = []
    for n in class_counts.values():
        prec, rec = n / total, 1.0 / k
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))
