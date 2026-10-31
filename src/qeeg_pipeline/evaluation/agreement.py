"""WU-51: rater agreement for the automated-vs-manual benchmark (protocol: time and consistency of subtyping).

* ``cohens_kappa`` - two raters on the same items (chance-corrected agreement).
* ``fleiss_kappa`` - three or more raters, every item rated by the same number of raters.
* ``rater_summary`` - per rater: items rated, time per item, agreement with the automated output and (when a
  reference label exists) with it.

This is machinery for when real raters exist. The simulated-rater demo mode in ``scripts/manual_rating.py``
only proves that the machinery runs; its numbers are watermarked and are never findings.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def cohens_kappa(a: list[str] | np.ndarray, b: list[str] | np.ndarray, labels: list[str] | None = None) -> float:
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Cohen's kappa needs two equal-length, non-empty rating lists")
    if len(set(a) | set(b)) == 1:
        return 1.0                       # perfect agreement on a single category (sklearn would return nan)
    return float(cohen_kappa_score(list(a), list(b), labels=labels))


def fleiss_kappa(ratings: pd.DataFrame, categories: list[str]) -> float:
    """``ratings``: one row per item, one column per rater, values = category. Every cell must be filled."""
    if ratings.isna().any().any():
        raise ValueError("Fleiss' kappa needs every item rated by every rater")
    n_items, n_raters = ratings.shape
    if n_raters < 2 or n_items == 0:
        raise ValueError("Fleiss' kappa needs at least two raters and one item")
    counts = np.stack([(ratings == c).sum(axis=1).to_numpy() for c in categories], axis=1).astype(float)  # (items, k)
    p_i = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_i.mean()
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_e = float((p_j ** 2).sum())
    return 1.0 if p_e == 1.0 else float((p_bar - p_e) / (1.0 - p_e))


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) descriptive bands, as commonly used; descriptive only."""
    if k < 0:
        return "poor"
    for limit, word in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if k <= limit:
            return word
    return "almost perfect"


def rater_summary(sheets: pd.DataFrame, key: pd.DataFrame, categories: list[str]) -> dict[str, Any]:
    """``sheets``: item_id, rater_id, chosen_class, seconds. ``key``: item_id, automated_class[, reference_class]."""
    merged = sheets.merge(key, on="item_id", how="left")
    raters = sorted(merged["rater_id"].unique())
    per_rater = {}
    for r in raters:
        d = merged[merged["rater_id"] == r].dropna(subset=["chosen_class"])
        row: dict[str, Any] = {"items": int(len(d)),
                               "median_seconds_per_item": float(d["seconds"].median()) if len(d) else None,
                               "agreement_with_automated": float((d["chosen_class"] == d["automated_class"]).mean()) if len(d) else None,
                               "kappa_with_automated": cohens_kappa(d["chosen_class"].tolist(), d["automated_class"].tolist(), categories)
                               if len(d) else None}
        if "reference_class" in d and d["reference_class"].notna().any():
            ref = d.dropna(subset=["reference_class"])
            row["accuracy_vs_reference"] = float((ref["chosen_class"] == ref["reference_class"]).mean())
        per_rater[r] = row
    wide = merged.pivot_table(index="item_id", columns="rater_id", values="chosen_class", aggfunc="first")
    complete = wide.dropna()
    inter: dict[str, Any] = {"n_items_rated_by_all": int(len(complete)), "n_raters": len(raters)}
    if len(raters) == 2 and len(complete):
        k = cohens_kappa(complete[raters[0]].tolist(), complete[raters[1]].tolist(), categories)
        inter.update({"statistic": "cohen", "kappa": k, "band": interpret_kappa(k)})
    elif len(raters) > 2 and len(complete):
        k = fleiss_kappa(complete, categories)
        inter.update({"statistic": "fleiss", "kappa": k, "band": interpret_kappa(k)})
    auto = key.set_index("item_id")
    out: dict[str, Any] = {"per_rater": per_rater, "inter_rater": inter}
    if "reference_class" in auto and auto["reference_class"].notna().any():
        ref = auto.dropna(subset=["reference_class"])
        out["automated_accuracy_vs_reference"] = float((ref["automated_class"] == ref["reference_class"]).mean())
    return out
