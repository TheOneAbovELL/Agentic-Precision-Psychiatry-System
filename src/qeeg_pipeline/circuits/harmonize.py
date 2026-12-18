"""Putting scores from different recording sites on one scale.

MODMA (128-channel EGI net, 250 Hz, Cz reference), TDBRAIN (26 channels, 500 Hz, mastoid reference) and ICMR (31 channels,
1000 Hz) differ in hardware, so a "site" effect is mixed into every score. The fMRI paper removed scanner effects with
ComBat (empirical Bayes); ``combat`` below is a from-scratch implementation of Johnson, Li & Rabinovic (2007) for
a samples x features table, so the same idea is used here without a new dependency.

Reference values: a circuit score is z-scored against the HEALTHY CONTROLS of its own site when that site has enough
(``min_controls``). A site without enough controls (ICMR has none) is standardised on all of its participants and is
flagged ``within_site_all_participants``: its z-scores say where a person sits among that site's people, not against a
healthy norm, and every report that uses them says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class HarmonizeError(ValueError):
    """The table cannot be harmonised (a site with one participant, missing values, shape mismatch)."""


@dataclass
class CombatFit:
    batches: list[str]
    gamma_star: np.ndarray  # (batches, features) additive site effect (standardised units)
    delta_star: np.ndarray  # (batches, features) multiplicative site effect
    grand_mean: np.ndarray
    pooled_var: np.ndarray
    eb: bool


def combat(
    data: np.ndarray,
    batch: np.ndarray | pd.Series,
    covariates: np.ndarray | None = None,
    *,
    eb: bool = True,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, CombatFit]:
    """Remove additive and multiplicative site effects. ``data`` is ``(samples, features)``; ``covariates`` (samples, k)
    are biological variables (e.g. diagnosis) whose effect is protected. Returns the adjusted table and the fit."""
    y = np.asarray(data, dtype=np.float64)
    if y.ndim != 2 or not np.isfinite(y).all():
        raise HarmonizeError("data must be a finite 2-D (samples, features) array")
    b = np.asarray(batch).astype(str)
    if len(b) != y.shape[0]:
        raise HarmonizeError("one batch label per sample is required")
    batches = sorted(set(b))
    n_b = np.array([(b == k).sum() for k in batches])
    if (n_b < 2).any():
        raise HarmonizeError(f"every site needs at least 2 participants; got {dict(zip(batches, n_b.tolist(), strict=True))}")
    n, p = y.shape
    onehot = np.stack([(b == k).astype(float) for k in batches], axis=1)  # (n, B)
    cov = np.zeros((n, 0)) if covariates is None else np.asarray(covariates, float).reshape(n, -1)
    design = np.concatenate([onehot, cov], axis=1)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]  # (B + k, p)
    grand_mean = (n_b / n) @ beta[: len(batches)]  # (p,)
    resid = y - design @ beta
    pooled_var = np.maximum((resid**2).mean(axis=0), 1e-12)
    stand_mean = np.tile(grand_mean, (n, 1)) + cov @ beta[len(batches) :]
    s = (y - stand_mean) / np.sqrt(pooled_var)
    gamma_hat = np.stack([s[b == k].mean(axis=0) for k in batches])
    delta_hat = np.stack([s[b == k].var(axis=0, ddof=1) for k in batches])
    if not eb:
        gamma_star, delta_star = gamma_hat.copy(), np.maximum(delta_hat, 1e-12)
    else:
        gamma_bar = gamma_hat.mean(axis=1)
        t2 = np.maximum(gamma_hat.var(axis=1, ddof=1), 1e-12)
        m, s2 = delta_hat.mean(axis=1), np.maximum(delta_hat.var(axis=1, ddof=1), 1e-12)
        a_prior = (2 * s2 + m**2) / s2
        b_prior = (m * s2 + m**3) / s2
        gamma_star = np.zeros_like(gamma_hat)
        delta_star = np.zeros_like(delta_hat)
        for i, k in enumerate(batches):
            sb = s[b == k]
            g, d = gamma_hat[i].copy(), np.maximum(delta_hat[i], 1e-12)
            for _ in range(max_iter):
                g_new = (n_b[i] * t2[i] * gamma_hat[i] + d * gamma_bar[i]) / (n_b[i] * t2[i] + d)
                d_new = (0.5 * ((sb - g_new) ** 2).sum(axis=0) + b_prior[i]) / (n_b[i] / 2.0 + a_prior[i] - 1.0)
                change = max(np.abs(g_new - g).max(), np.abs(d_new - d).max())
                g, d = g_new, np.maximum(d_new, 1e-12)
                if change < tol:
                    break
            gamma_star[i], delta_star[i] = g, d
    out = np.empty_like(y)
    for i, k in enumerate(batches):
        rows = b == k
        out[rows] = (s[rows] - gamma_star[i]) / np.sqrt(delta_star[i]) * np.sqrt(pooled_var) + stand_mean[rows]
    return out, CombatFit(batches, gamma_star, delta_star, grand_mean, pooled_var, eb)


def site_variance_fraction(values: np.ndarray, site: np.ndarray | pd.Series) -> np.ndarray:
    """eta-squared of site for every feature: the share of a feature's variance that is between sites (0 to 1)."""
    x = np.asarray(values, float)
    s = np.asarray(site).astype(str)
    total = ((x - x.mean(axis=0)) ** 2).sum(axis=0)
    between = np.zeros(x.shape[1])
    for k in set(s):
        rows = s == k
        between += rows.sum() * (x[rows].mean(axis=0) - x.mean(axis=0)) ** 2
    return np.where(total > 0, between / np.maximum(total, 1e-30), 0.0)


def z_by_site(values: pd.DataFrame, site: pd.Series, is_control: pd.Series, *, min_controls: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """z-score each site's participants against that site's healthy controls, or - when the site has fewer than
    ``min_controls`` - against all of its participants. Returns ``(z, norms)``; ``norms`` records, per site, the type of
    reference and its size, so the caveat travels with the numbers."""
    if not (values.index.equals(site.index) and values.index.equals(is_control.index)):
        raise HarmonizeError("values, site and is_control must share one index")
    z = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    norms = []
    for k in sorted(site.astype(str).unique()):
        rows = site.astype(str) == k
        ctrl = rows & is_control.astype(bool)
        if ctrl.sum() >= min_controls:
            ref, kind = values[ctrl], "healthy_controls"
        else:
            ref, kind = values[rows], "within_site_all_participants"
        sd = ref.std(ddof=1).replace(0, np.nan)
        z.loc[rows] = (values[rows] - ref.mean()) / sd
        norms.append({"site": k, "reference": kind, "n_reference": int(len(ref)), "n_site": int(rows.sum())})
    return z, pd.DataFrame(norms)
