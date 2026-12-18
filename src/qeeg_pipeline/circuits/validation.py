"""The validation gates of the biotype protocol (G1 to G5), as pure functions on tables.

Each gate reports a number, its uncertainty and whether the pre-specified threshold is met; none of them tunes anything.
G2 is descriptive only: biotypes are selected on the same circuit scores, so a patient-versus-control difference there is
partly by construction and is never presented as a pass.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score


@dataclass
class GateResult:
    gate: str
    value: float | None
    ci: tuple[float, float] | None
    threshold: float | None
    passed: bool | None
    detail: str

    def as_dict(self) -> dict:
        return {
            "gate": self.gate,
            "value": self.value,
            "ci": list(self.ci) if self.ci else None,
            "threshold": self.threshold,
            "passed": self.passed,
            "detail": self.detail,
        }


# ------------------------------------------------------------------------------------------------- G1 reliability
def icc_2_1(data: np.ndarray) -> float:
    """Two-way random, single-measure, absolute-agreement intraclass correlation (Shrout & Fleiss ICC(2,1)).
    ``data`` is (subjects, raters); here a rater is a condition (eyes open, eyes closed) or a half of the recording."""
    x = np.asarray(data, float)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2:
        raise ValueError("ICC needs at least 3 subjects and 2 raters")
    n, k = x.shape
    grand = x.mean()
    ms_r = k * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_c = n * ((x.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + grand
    ms_e = (resid**2).sum() / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / denom) if denom > 0 else float("nan")


def g1_reliability(
    score_a: pd.Series, score_b: pd.Series, *, name: str, threshold: float = 0.5, n_boot: int = 500, seed: int = 0
) -> GateResult:
    """ICC(2,1) between two measurements of the same circuit score on the same people, with a bootstrap interval."""
    both = pd.concat([score_a, score_b], axis=1).dropna()
    if len(both) < 10:
        return GateResult(f"G1 {name}", None, None, threshold, None, f"only {len(both)} people with both measurements")
    arr = both.to_numpy()
    point = icc_2_1(arr)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = arr[rng.integers(0, len(arr), len(arr))]
        v = icc_2_1(s) if np.ptp(s[:, 0]) > 0 else float("nan")
        if np.isfinite(v):
            boots.append(v)
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else None
    return GateResult(f"G1 {name}", point, ci, threshold, bool(point >= threshold), f"n = {len(both)}")


# --------------------------------------------------------------------------------------------- G2 descriptive
def hedges_g(patients: np.ndarray, controls: np.ndarray) -> float:
    a, b = np.asarray(patients, float), np.asarray(controls, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))) if sp > 0 else float("nan")


def g2_descriptive(z: pd.DataFrame, is_patient: pd.Series, *, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Patient-versus-control effect size per circuit with a bootstrap 95% interval. Reported, never gated."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in z.columns:
        p = z.loc[is_patient.astype(bool), c].dropna().to_numpy()
        h = z.loc[~is_patient.astype(bool), c].dropna().to_numpy()
        if len(p) < 5 or len(h) < 5:
            rows.append({"circuit": c, "g": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_patients": len(p), "n_controls": len(h)})
            continue
        g = hedges_g(p, h)
        boots = [hedges_g(p[rng.integers(0, len(p), len(p))], h[rng.integers(0, len(h), len(h))]) for _ in range(n_boot)]
        rows.append(
            {
                "circuit": c,
                "g": g,
                "ci_low": float(np.nanpercentile(boots, 2.5)),
                "ci_high": float(np.nanpercentile(boots, 97.5)),
                "n_patients": len(p),
                "n_controls": len(h),
            }
        )
    return pd.DataFrame(rows).set_index("circuit")


# --------------------------------------------------------------------------------------------------- G3 stability
def agreement(labels_a: pd.Series, labels_b: pd.Series) -> dict[str, float]:
    """Adjusted Rand index and Cohen's kappa between two labellings of the same people (missing = 'unresolved')."""
    a = labels_a.fillna("unresolved").astype(str)
    b = labels_b.reindex(a.index).fillna("unresolved").astype(str)
    return {
        "ari": float(adjusted_rand_score(a, b)),
        "kappa": float(cohen_kappa_score(a, b)) if a.nunique() > 1 or b.nunique() > 1 else 1.0,
        "n": int(len(a)),
    }


def g3_stability(
    values: pd.DataFrame,
    site: pd.Series,
    is_control: pd.Series,
    assign_from_z: Callable[[pd.DataFrame], pd.Series],
    z_fn: Callable[[pd.DataFrame, pd.Series, pd.Series], pd.DataFrame],
    *,
    n_boot: int = 100,
    threshold: float = 0.6,
    seed: int = 0,
) -> GateResult:
    """Do assignments survive resampling the CONTROL reference? Controls are resampled with replacement, circuit z-scores
    recomputed against the resampled reference, people re-assigned, and each run compared with the original labels (ARI)."""
    z0 = z_fn(values, site, is_control)
    base = assign_from_z(z0)
    rng = np.random.default_rng(seed)
    ctrl_idx = np.flatnonzero(is_control.to_numpy())
    if len(ctrl_idx) < 5:
        return GateResult("G3 stability", None, None, threshold, None, "fewer than 5 controls to resample")
    aris = []
    for _ in range(n_boot):
        boot_ctrl = rng.choice(ctrl_idx, len(ctrl_idx), replace=True)
        keep = np.ones(len(values), bool)
        keep[ctrl_idx] = False
        order = np.concatenate([np.flatnonzero(keep), boot_ctrl])
        vals = values.iloc[order]
        vals.index = pd.RangeIndex(len(vals))
        flag = pd.Series(np.r_[np.zeros(keep.sum(), bool), np.ones(len(boot_ctrl), bool)], index=vals.index)
        z1 = z_fn(vals, site.iloc[order].set_axis(vals.index), flag)
        lab = assign_from_z(z1.iloc[: keep.sum()].set_axis(values.index[np.flatnonzero(keep)]))
        aris.append(agreement(base.loc[lab.index], lab)["ari"])
    value = float(np.mean(aris))
    return GateResult(
        "G3 stability",
        value,
        (float(np.percentile(aris, 2.5)), float(np.percentile(aris, 97.5))),
        threshold,
        bool(value >= threshold),
        f"{n_boot} control resamples",
    )


# ------------------------------------------------------------------------------------------------ G4 cross-dataset
def g4_cross_dataset(
    profile_a: pd.DataFrame, profile_b: pd.DataFrame, defining: Mapping[str, Mapping[str, int]], *, min_share: float = 2 / 3
) -> pd.DataFrame:
    """For each biotype: do its members' mean circuit z-scores have the defining sign in BOTH datasets?
    ``profile_*`` are (biotype x circuit) tables of member means."""
    rows = []
    for bid, dirs in defining.items():
        if not dirs:
            continue
        ok = []
        for c, d in dirs.items():
            both = [p.loc[bid, c] for p in (profile_a, profile_b) if bid in p.index and c in p.columns and np.isfinite(p.loc[bid, c])]
            ok.append(len(both) == 2 and all(np.sign(v) == d for v in both))
        rows.append(
            {"biotype": bid, "circuits_checked": len(ok), "same_sign": int(sum(ok)), "passed": bool(sum(ok) / len(ok) >= min_share)}
        )
    return pd.DataFrame(rows).set_index("biotype")


# ----------------------------------------------------------------------------------------------------- G5 clinical
def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(q, 0, 1)
    return out


def g5_clinical(biotype: pd.Series, measures: pd.DataFrame, *, min_group: int = 5) -> pd.DataFrame:
    """Each biotype versus everyone else on each clinical measure: Mann-Whitney U, effect size r = z / sqrt(N),
    Benjamini-Hochberg q across all tests. Exploratory by design."""
    rows = []
    for bid in sorted(biotype.dropna().unique()):
        in_group = biotype == bid
        for m in measures.columns:
            a, b = measures.loc[in_group, m].dropna(), measures.loc[~in_group, m].dropna()
            if len(a) < min_group or len(b) < min_group:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            n1, n2 = len(a), len(b)
            z = (u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
            rows.append({"biotype": bid, "measure": m, "n_in": n1, "n_rest": n2, "r": float(z / np.sqrt(n1 + n2)), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = bh_fdr(out["p"].to_numpy())
    return out
