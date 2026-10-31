"""WU-22: epoch-level datasets for the deep models, with standardisation fitted on training subjects only.

Each epoch is one sample: raw epoch (channels, time) for the CNN/Transformer, node features
(channels, F) and adjacency (bands, channels, channels) for the GCN, and the subject's label.
``Standardiser`` z-scores the raw epochs per channel and the node features per feature using
statistics from the training subjects' epochs; like ``FeatureScaler`` it refuses to be fitted on
anything else and records which subjects it saw.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from qeeg_pipeline.features.assembly import FeatureArtifactError, SubjectFeatures, load_subject_features

logger = logging.getLogger(__name__)


@dataclass
class SubjectArrays:
    subject_id: str
    epochs: np.ndarray      # (n, C, T) µV
    node: np.ndarray        # (n, G, F) graph node features (G = channels, or regions with node_definition=region)
    adj: np.ndarray         # (n, bands, G, G)
    features: SubjectFeatures


def epoch_subset(n_epochs: int, max_epochs: int | None, subject_id: str, seed: int) -> np.ndarray:
    """Indices of at most ``max_epochs`` epochs of one subject, chosen at random but reproducibly (seed + subject id),
    kept in time order. ``None`` or enough epochs -> all of them."""
    if not max_epochs or n_epochs <= max_epochs:
        return np.arange(n_epochs)
    key = int.from_bytes(hashlib.sha256(f"{seed}|{subject_id}".encode()).digest()[:8], "little")
    return np.sort(np.random.default_rng(key).choice(n_epochs, size=max_epochs, replace=False))


def reduce_bands(adj: np.ndarray, band_mode: str | None) -> np.ndarray:
    """(n, bands, G, G) -> (n, 1, G, G) as the GCN would combine them anyway (``mean`` / ``first``): the same model
    input at a fraction of the memory. ``None`` keeps every band."""
    if band_mode is None or adj.shape[1] <= 1:
        return adj
    if band_mode == "mean":
        return adj.mean(axis=1, keepdims=True, dtype=np.float32)
    if band_mode == "first":
        return adj[:, :1]
    raise ValueError(f"unknown band_mode '{band_mode}'")


def load_subject_arrays(features_dir: str | Path, subject_ids: Iterable[str], *, max_epochs: int | None = None,
                        seed: int = 0, band_mode: str | None = None) -> dict[str, SubjectArrays]:
    """Arrays per subject; ``max_epochs`` caps the epochs per subject (training only, D-035) and ``band_mode``
    pre-combines the per-band adjacency, both applied while loading so the full arrays are never all in memory."""
    out = {}
    for sid in subject_ids:
        p = Path(features_dir) / f"{sid}_features.npz"
        if not p.exists():
            raise FeatureArtifactError(f"no feature file for subject {sid} in {features_dir}")
        sf = load_subject_features(p)
        assert sf.graph_node is not None and sf.graph_adjacency is not None
        idx = epoch_subset(sf.n_epochs, max_epochs, sid, seed)
        out[sid] = SubjectArrays(sid, sf.load_epochs()[idx], sf.graph_node[idx],
                                 np.ascontiguousarray(reduce_bands(sf.graph_adjacency, band_mode)[idx], dtype=np.float32), sf)
        sf.conn = sf.adjacency = sf.graph_adjacency = np.zeros((0,), np.float32)     # free the full-size copies
    return out


@dataclass
class Standardiser:
    epoch_mean: np.ndarray | None = None     # (C,)
    epoch_std: np.ndarray | None = None
    node_mean: np.ndarray | None = None      # (F,)
    node_std: np.ndarray | None = None
    fitted_on_subjects: list[str] = field(default_factory=list)

    def fit(self, arrays: dict[str, SubjectArrays], train_subjects: Iterable[str]) -> Standardiser:
        allowed = set(train_subjects)
        offenders = sorted(set(arrays) - allowed)
        if offenders:
            raise FeatureArtifactError(f"standardiser fit refused: subjects {offenders} are not in the training set")
        ep = np.concatenate([a.epochs for a in arrays.values()], axis=0)        # (N, C, T)
        nd = np.concatenate([a.node for a in arrays.values()], axis=0)          # (N, C, F)
        self.epoch_mean = ep.mean(axis=(0, 2))
        self.epoch_std = np.where(ep.std(axis=(0, 2)) > 1e-12, ep.std(axis=(0, 2)), 1.0)
        self.node_mean = nd.mean(axis=(0, 1))
        self.node_std = np.where(nd.std(axis=(0, 1)) > 1e-12, nd.std(axis=(0, 1)), 1.0)
        self.fitted_on_subjects = sorted(arrays)
        return self

    def transform(self, a: SubjectArrays) -> tuple[np.ndarray, np.ndarray]:
        if self.epoch_mean is None or self.epoch_std is None or self.node_mean is None or self.node_std is None:
            raise FeatureArtifactError("standardiser is not fitted")
        ep = (a.epochs - self.epoch_mean[None, :, None]) / self.epoch_std[None, :, None]
        nd = (a.node - self.node_mean) / self.node_std
        return ep.astype(np.float32), nd.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {k: (None if v is None else np.asarray(v).tolist()) for k, v in
                (("epoch_mean", self.epoch_mean), ("epoch_std", self.epoch_std), ("node_mean", self.node_mean),
                 ("node_std", self.node_std))} | {"fitted_on_subjects": self.fitted_on_subjects}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Standardiser:
        return cls(**{k: (None if d[k] is None else np.asarray(d[k], np.float32)) for k in
                      ("epoch_mean", "epoch_std", "node_mean", "node_std")}, fitted_on_subjects=list(d["fitted_on_subjects"]))


class EpochDataset(Dataset):
    """Epoch-level samples from a list of subjects, standardised with a fitted ``Standardiser``."""

    def __init__(self, arrays: dict[str, SubjectArrays], labels: dict[str, int], standardiser: Standardiser,
                 subject_order: list[str] | None = None) -> None:
        eps, nodes, adjs, ys, sids = [], [], [], [], []
        for sid in subject_order or sorted(arrays):
            a = arrays[sid]
            ep, nd = standardiser.transform(a)
            eps.append(ep)
            nodes.append(nd)
            adjs.append(a.adj.astype(np.float32))
            ys.append(np.full(len(ep), labels[sid], dtype=np.int64))
            sids.extend([sid] * len(ep))
        self.epochs = torch.from_numpy(np.concatenate(eps))
        self.node = torch.from_numpy(np.concatenate(nodes))
        self.adj = torch.from_numpy(np.concatenate(adjs))
        self.y = torch.from_numpy(np.concatenate(ys))
        self.subjects = np.array(sids)
        self.n_channels, self.n_times = self.epochs.shape[1], self.epochs.shape[2]
        self.n_nodes, self.n_node_features = self.node.shape[1], self.node.shape[2]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"epochs": self.epochs[i], "node": self.node[i], "adj": self.adj[i], "y": self.y[i], "index": torch.tensor(i)}

    def class_counts(self, n_classes: int) -> np.ndarray:
        """Subject-level class counts (for class weights)."""
        subj_label = {s: int(self.y[i]) for i, s in enumerate(self.subjects)}
        return np.bincount(np.array(list(subj_label.values())), minlength=n_classes)
