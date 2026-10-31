"""Relating model output to clinical presentation (problem statement: HAM-A and MADRS "for characterising
subtypes and relating model output to clinical presentation").

For each scale present in the participant sheet, on subjects that have both a score and a model prediction:

* scores by **predicted** subtype (n, median, IQR, mean) and a Kruskal-Wallis test across predicted subtypes
  with at least ``min_group`` scored subjects (epsilon-squared effect size);
* the same by **reference label** (the labels the model was trained on), so the two can be compared;
* Spearman correlation between each class probability and the score.

Predictions are out-of-sample only: out-of-fold for development subjects, the final model for held-out test
subjects (the caller passes them). These are exploratory associations without correction for multiple testing;
on synthetic data the scales are random and no association is expected - the output is then a software check.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from qeeg_pipeline.data.participants import SCALES

CAVEAT = ("Exploratory associations on out-of-sample predictions, no correction for multiple testing; an association "
          "is not evidence that a subtype explains symptom severity, and no association does not show its absence.")


def _describe(x: np.ndarray) -> dict[str, float | int]:
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "median": float(med), "q1": float(q1), "q3": float(q3), "mean": float(x.mean())}


def _by_group(scores: pd.Series, groups: pd.Series, class_names: Sequence[str], min_group: int) -> dict[str, Any]:
    out: dict[str, Any] = {"groups": {}, "kruskal_wallis": None}
    samples = []
    for c in class_names:
        x = scores[groups == c].to_numpy(dtype=float)
        if len(x):
            out["groups"][c] = _describe(x)
        if len(x) >= min_group:
            samples.append(x)
    if len(samples) >= 2 and len({float(v) for s in samples for v in s}) > 1:
        h, p = stats.kruskal(*samples)
        n, k = sum(len(s) for s in samples), len(samples)
        out["kruskal_wallis"] = {"H": float(h), "p_value": float(p), "k_groups": k, "n": n,
                                 "epsilon_squared": float(max(h - k + 1, 0.0) / (n - k)) if n > k else None}
    return out


def scale_associations(predictions: Mapping[str, Sequence[float]], class_names: Sequence[str], clinical: pd.DataFrame,
                       labels: Mapping[str, str] | None = None, *, synthetic: bool = False, min_group: int = 3,
                       ) -> dict[str, Any]:
    """``predictions``: subject id -> class probabilities (out-of-sample); ``clinical``: one row per subject with
    ``subject_id`` and any of the scale columns. Returns a JSON-ready dict (``available: false`` if no scores)."""
    out: dict[str, Any] = {"available": False, "synthetic": synthetic, "caveat": CAVEAT, "scales": {}}
    if clinical is None or clinical.empty or "subject_id" not in clinical:
        out["reason"] = "no participant sheet with rating scales"
        return out
    clin = clinical.drop_duplicates("subject_id").set_index("subject_id")
    subs = [s for s in predictions if s in clin.index]
    if not subs:
        out["reason"] = "no predicted subject has a row in the participant sheet"
        return out
    probs = pd.DataFrame([list(predictions[s]) for s in subs], index=subs, columns=list(class_names))
    predicted = probs.idxmax(axis=1)
    for col, (title, lo, hi) in SCALES.items():
        if col not in clin:
            continue
        sc = pd.to_numeric(clin.loc[subs, col], errors="coerce").dropna()
        if len(sc) < max(min_group, 3):
            out["scales"][col] = {"title": title, "range": [lo, hi], "n": int(len(sc)), "reason": "too few scored subjects"}
            continue
        idx = sc.index
        entry: dict[str, Any] = {"title": title, "range": [lo, hi], "n": int(len(sc)), "overall": _describe(sc.to_numpy(float)),
                                 "by_predicted": _by_group(sc, predicted.loc[idx], class_names, min_group)}
        if labels:
            lab = pd.Series({s: labels.get(s) for s in idx})
            entry["by_reference_label"] = _by_group(sc, lab, class_names, min_group)
        corr = {}
        for c in class_names:
            p = probs.loc[idx, c].to_numpy(float)
            if np.ptp(p) > 0 and np.ptp(sc.to_numpy(float)) > 0:
                rho, pv = stats.spearmanr(p, sc.to_numpy(float))
                corr[c] = {"rho": float(rho), "p_value": float(pv)}
        entry["spearman_probability"] = corr
        out["scales"][col] = entry
    out["available"] = any("overall" in v for v in out["scales"].values())
    if not out["available"]:
        out.setdefault("reason", "no rating-scale column with enough scored subjects")
    return out


def associations_markdown(res: Mapping[str, Any], class_labels: Mapping[str, str] | None = None) -> list[str]:
    """Lines for RESULTS.md."""
    lab = dict(class_labels or {})
    lines = ["## Clinical rating scales vs model output", ""]
    if not res.get("available"):
        return lines + [f"Not available: {res.get('reason', 'no scores')}.", ""]
    if res.get("synthetic"):
        lines += ["SYNTHETIC: the scale values were drawn at random by the generator, so no association is expected; "
                  "this section checks the software path only.", ""]
    for e in res["scales"].values():
        if "overall" not in e:
            lines += [f"**{e['title']}**: {e.get('reason')} (n = {e['n']}).", ""]
            continue
        o = e["overall"]
        lines += [f"**{e['title']}** (range {e['range'][0]}-{e['range'][1]}), n = {e['n']}: median {o['median']:.1f} "
                  f"[IQR {o['q1']:.1f}-{o['q3']:.1f}]", "", "| predicted subtype | n | median [IQR] | Spearman rho with P(class) (p) |",
                  "|---|---|---|---|"]
        for c, g in e["by_predicted"]["groups"].items():
            sp = e["spearman_probability"].get(c)
            lines.append(f"| {lab.get(c, c)} | {g['n']} | {g['median']:.1f} [{g['q1']:.1f}-{g['q3']:.1f}] | "
                         + (f"{sp['rho']:.2f} ({sp['p_value']:.4f})" if sp else "–") + " |")
        kw = e["by_predicted"]["kruskal_wallis"]
        lines += ["", "Kruskal-Wallis across predicted subtypes: " + (
            f"H = {kw['H']:.2f}, p = {kw['p_value']:.4f}, epsilon² = {kw['epsilon_squared']:.3f} ({kw['k_groups']} groups, n = {kw['n']})"
            if kw else "not computed (fewer than two groups with enough scored subjects)") + ".", ""]
    lines += [res["caveat"], ""]
    return lines
