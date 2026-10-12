"""Phase 0 exit gate: the core scientific stack imports and seeding is reproducible."""
import importlib

import numpy as np
import pytest
import torch

from qeeg_pipeline.utils.seeding import set_seed

CORE_PACKAGES = [
    "mne", "mne_icalabel", "mne_connectivity", "numpy", "scipy", "pandas",
    "antropy", "matplotlib", "sklearn", "torch", "torch_geometric",
    "fastapi", "uvicorn", "pydantic", "jinja2", "yaml", "jsonschema",
]


@pytest.mark.parametrize("name", CORE_PACKAGES)
def test_core_import(name: str) -> None:
    importlib.import_module(name)


def test_seed_reproducible() -> None:
    set_seed(123)
    a = (np.random.rand(3), torch.rand(3))
    set_seed(123)
    b = (np.random.rand(3), torch.rand(3))
    assert np.allclose(a[0], b[0]) and torch.equal(a[1], b[1])


def test_pyg_gcn_forward() -> None:
    """A tiny GCNConv forward pass proves PyG matches the installed torch build."""
    from torch_geometric.nn import GCNConv

    from qeeg_pipeline.montage import load_montage

    n = load_montage("test8").n_channels          # electrodes come from a montage, never a literal
    x = torch.randn(n, 4)                         # n electrodes, 4 node features
    edge_index = torch.tensor([[0, 1], [1, 0]])   # one undirected edge
    out = GCNConv(4, 8)(x, edge_index)
    assert out.shape == (n, 8)
