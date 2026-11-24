"""WU-45: the AIIMS Patna protocol's biotyping method as a label provider (D-001 option C, protocol section 9).

Protocol section 9.1: hierarchical clustering of the subjects' z-score profiles, dissimilarity between two
subjects = 1 - Pearson correlation of their z-score vectors, Ward linkage, solutions with 2-10 clusters.
Section 9.2 validates a solution three ways: the elbow of the within-cluster sum of squares, the silhouette
index compared with a multivariate-normal null, and split-half reliability of the cluster-averaged profiles.
Tozzi et al. (Nat Med 2024) used the same 1 - r distance with hierarchical clustering on fMRI circuit scores.

``HierarchicalClusterLabels`` fits on TRAINING subjects only. z-scores are computed against a reference set
(the protocol's healthy-control norm; until that exists, the training subjects themselves) and the new subjects
are assigned to the cluster whose mean z-profile they correlate with most. Cluster ids are ``cluster_k``: naming
a cluster after a biotype is a scientific decision for the owner and the clinical guide, never automatic.

Circularity caveat (D-001): labels derived from qEEG features and a classifier trained on the same qEEG
features measure the classifier's ability to re-learn the clustering, not a clinical truth.

Note on Ward linkage: Ward's criterion assumes Euclidean distances; the protocol (and the source study) apply it
to 1 - r. ``scipy`` accepts the precomputed distances; the combination is implemented as specified and stated
here, not silently changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform


class ClusteringError(ValueError):
    pass


def zscores(x: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z = (x - mean_ref) / sd_ref per feature; zero-variance features get sd 1."""
    mu = reference.mean(axis=0)
    sd = reference.std(axis=0, ddof=1) if len(reference) > 1 else np.ones(reference.shape[1])
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (x - mu) / sd, mu, sd


def correlation_distance(z: np.ndarray) -> np.ndarray:
    """Square matrix of 1 - Pearson r between subject profiles (rows)."""
    r = np.corrcoef(z)
    r = np.nan_to_num(r, nan=0.0)
    d = 1.0 - r
    np.fill_diagonal(d, 0.0)
    return np.clip((d + d.T) / 2.0, 0.0, 2.0)


def ward_clusters(z: np.ndarray, k: int) -> np.ndarray:
    """Cluster ids 0..k-1 from hierarchical clustering (1 - r, Ward)."""
    if len(z) < k:
        raise ClusteringError(f"{len(z)} subjects cannot form {k} clusters")
    tree = linkage(squareform(correlation_distance(z), checks=False), method="ward")
    return fcluster(tree, t=k, criterion="maxclust") - 1


def centroids(z: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    return np.stack([z[ids == c].mean(axis=0) if (ids == c).any() else np.zeros(z.shape[1]) for c in range(k)])


def assign(z: np.ndarray, cents: np.ndarray) -> np.ndarray:
    """Nearest centroid by Pearson correlation (the same metric the clustering used)."""
    zc = z - z.mean(axis=1, keepdims=True)
    cc = cents - cents.mean(axis=1, keepdims=True)
    num = zc @ cc.T
    den = np.linalg.norm(zc, axis=1, keepdims=True) * np.linalg.norm(cc, axis=1)[None, :]
    return np.argmax(num / np.where(den > 0, den, 1.0), axis=1)


def silhouette(d: np.ndarray, ids: np.ndarray) -> float:
    """Mean silhouette on a precomputed distance matrix (0 for singletons, as in scikit-learn)."""
    from sklearn.metrics import silhouette_score
    if len(set(ids.tolist())) < 2:
        return 0.0
    return float(silhouette_score(d, ids, metric="precomputed"))


@dataclass
class HierarchicalClusterLabels:
    """Protocol section 9.1 label provider, fitted on training subjects only."""
    k: int
    source: str = "cluster"
    method: str = "hierarchical_1-r_ward"
    class_names: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    fitted_on: list[str] = field(default_factory=list)
    reference_on: list[str] = field(default_factory=list)
    _mu: np.ndarray | None = None
    _sd: np.ndarray | None = None
    _centroids: np.ndarray | None = None

    def fit(self, features: pd.DataFrame, train_subjects: list[str], feature_columns: list[str] | None = None,
            reference_subjects: list[str] | None = None) -> HierarchicalClusterLabels:
        table = features.set_index("subject_id")
        cols = feature_columns or [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]
        ref_ids = reference_subjects or train_subjects
        leaked = sorted(set(ref_ids) - set(table.index))
        if leaked:
            raise ClusteringError(f"reference subjects without feature rows: {leaked[:5]}")
        x = table.loc[list(train_subjects), cols].to_numpy(np.float64)
        z, self._mu, self._sd = zscores(x, table.loc[list(ref_ids), cols].to_numpy(np.float64))
        ids = ward_clusters(z, self.k)
        self._centroids = centroids(z, ids, self.k)
        self.class_names = [f"cluster_{i}" for i in range(self.k)]
        self.feature_columns, self.fitted_on, self.reference_on = cols, sorted(train_subjects), sorted(ref_ids)
        return self

    def labels(self, subject_ids: list[str], features: pd.DataFrame) -> pd.Series:
        if self._centroids is None or self._mu is None or self._sd is None:
            raise ClusteringError("fit the clustering on training subjects first")
        x = features.set_index("subject_id").loc[list(subject_ids), self.feature_columns].to_numpy(np.float64)
        ids = assign((x - self._mu) / self._sd, self._centroids)
        return pd.Series([f"cluster_{i}" for i in ids], index=list(subject_ids), name="label")


def evaluate_solutions(z: np.ndarray, ks: list[int], *, n_null: int = 100, seed: int = 0, n_splits: int = 50) -> list[dict[str, Any]]:
    """Protocol section 9.2 for each k: within-cluster sum of squares (elbow), silhouette vs a multivariate-normal
    null with the data's covariance (p = share of null silhouettes >= observed; reproducible under ``seed``), and split-half reliability
    (mean Pearson r of matched cluster-mean profiles from two random halves)."""
    rng = np.random.default_rng(seed)
    d = correlation_distance(z)
    mean = z.mean(axis=0)
    centred = (z - mean) / np.sqrt(max(len(z) - 1, 1))
    out = []
    for k in ks:
        ids = ward_clusters(z, k)
        cents = centroids(z, ids, k)
        wcss = float(sum(((z[ids == c] - cents[c]) ** 2).sum() for c in range(k)))
        sil = silhouette(d, ids)
        null = []
        for _ in range(n_null):
            # a draw from N(mean, Σ) with Σ = centred' centred, built from the data rows (exact, rank <= n - 1): no SVD of a
            # d x d covariance, so it is deterministic under the seed (the SVD route was not reproducible run to run)
            sim = mean + rng.standard_normal((len(z), len(z))) @ centred
            null.append(silhouette(correlation_distance(sim), ward_clusters(sim, k)))
        p_null = (1 + sum(v >= sil for v in null)) / (1 + n_null) if n_null else None
        split_r = None
        rs = []
        for _ in range(n_splits):                       # one random split is very noisy: average many (seeded)
            perm = rng.permutation(len(z))
            a, b = perm[: len(z) // 2], perm[len(z) // 2:]
            if len(a) < k or len(b) < k:
                break
            ca = centroids(z[a], ward_clusters(z[a], k), k)
            cb = centroids(z[b], ward_clusters(z[b], k), k)
            r = np.nan_to_num(np.corrcoef(ca, cb)[:k, k:])
            rows, cols_ = linear_sum_assignment(-r)
            rs.append(float(r[rows, cols_].mean()))
        if rs:
            split_r = float(np.mean(rs))
        out.append({"k": k, "wcss": wcss, "silhouette": sil, "silhouette_null_mean": float(np.mean(null)) if null else None,
                    "p_null": p_null, "split_half_r": split_r, "cluster_sizes": np.bincount(ids, minlength=k).tolist()})
    return out
