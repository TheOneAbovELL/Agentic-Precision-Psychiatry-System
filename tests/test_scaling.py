"""D-035: real recordings (10 min, ~300 epochs, 68 cortical nodes) must fit in laptop memory - the per-subject epoch
cap is seeded and training-only, and pre-combining adjacency bands does not change the GCN's output."""
from __future__ import annotations

import numpy as np
import torch

from qeeg_pipeline.models.gcn import GCNBranch
from qeeg_pipeline.training.data import epoch_subset, reduce_bands


def test_epoch_subset_is_reproducible_ordered_and_per_subject() -> None:
    a = epoch_subset(300, 60, "P001", 42)
    assert len(a) == 60 and np.all(np.diff(a) > 0) and a.max() < 300
    assert np.array_equal(a, epoch_subset(300, 60, "P001", 42))                 # same seed + subject -> same epochs
    assert not np.array_equal(a, epoch_subset(300, 60, "P002", 42))             # another subject -> other epochs
    assert not np.array_equal(a, epoch_subset(300, 60, "P001", 43))
    assert np.array_equal(epoch_subset(50, 60, "P001", 42), np.arange(50))      # fewer than the cap: all
    assert np.array_equal(epoch_subset(50, None, "P001", 42), np.arange(50))


def test_band_reduction_gives_the_same_gcn_output() -> None:
    rng = np.random.default_rng(0)
    n, bands, g, f = 6, 5, 68, 9
    adj = rng.uniform(size=(n, bands, g, g)).astype(np.float32)
    adj = 0.5 * (adj + adj.transpose(0, 1, 3, 2))
    node = torch.from_numpy(rng.normal(size=(n, g, f)).astype(np.float32))
    torch.manual_seed(0)
    gcn = GCNBranch(n_channels=g, n_node_features=f, band_mode="mean").eval()
    with torch.no_grad():
        full = gcn(node, torch.from_numpy(adj))
        reduced = gcn(node, torch.from_numpy(reduce_bands(adj, "mean")))
    out_full = full[0] if isinstance(full, tuple) else full
    out_red = reduced[0] if isinstance(reduced, tuple) else reduced
    assert torch.allclose(out_full, out_red, atol=1e-5)
    assert reduce_bands(adj, "mean").shape == (n, 1, g, g) and reduce_bands(adj, None) is adj
    assert np.array_equal(reduce_bands(adj, "first")[:, 0], adj[:, 0])

