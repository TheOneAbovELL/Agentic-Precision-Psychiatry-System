"""WU-19: GCN branch - electrodes as nodes, connectivity as edges, channel-level qEEG features as node
features. Dense pure-PyTorch implementation (graphs of 8-64 nodes batch cleanly as (B, N, N) tensors
and need no compiled extensions); an optional PyTorch Geometric variant is available for a parity check.

Plain-language note: a graph convolution updates every electrode's feature vector with a weighted
average of its neighbours' vectors, where the weights come from the connectivity matrix. After a
couple of layers each node "knows" about its neighbourhood; the pooling step then summarises the
whole head into one vector. With attention pooling the network learns which electrodes matter most,
and those weights are exposed as node importance for the future Explanation Agent.

Normalisation: A_hat = A + I (self-loops), D = row sums of A_hat, propagation = D^-1/2 A_hat D^-1/2
(Kipf & Welling 2017). Per-band adjacencies are combined by ``band_mode`` (mean by default).
"""
from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)
IMPLEMENTATIONS = ("dense", "pyg")


def normalise_adjacency(adj: torch.Tensor, add_self_loops: bool = True) -> torch.Tensor:
    """(B, N, N) -> D^-1/2 (A + I) D^-1/2."""
    if add_self_loops:
        eye = torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye
    deg = adj.sum(dim=-1).clamp(min=1e-12)
    d = deg.pow(-0.5)
    return d.unsqueeze(-1) * adj * d.unsqueeze(-2)


class DenseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return torch.bmm(adj_norm, self.lin(x)) + self.bias


class GCNBranch(nn.Module):
    def __init__(self, n_channels: int, n_node_features: int, *, hidden: int = 32, n_layers: int = 2,  # not-a-channel-count
                 embedding_dim: int = 32, dropout: float = 0.2, pooling: str = "attention", band_mode: str = "mean",  # not-a-channel-count
                 n_classes: int | None = None, implementation: str = "dense") -> None:
        super().__init__()
        if pooling not in ("mean", "attention"):
            raise ValueError(f"unknown pooling '{pooling}' (mean | attention)")
        if band_mode not in ("mean", "first"):
            raise ValueError(f"unknown band_mode '{band_mode}' (mean | first)")
        if implementation not in IMPLEMENTATIONS:
            raise ValueError(f"unknown GCN implementation '{implementation}' ({' | '.join(IMPLEMENTATIONS)})")
        if implementation == "pyg" and not pyg_available():
            logger.warning("model.branches.gcn.implementation=pyg but torch_geometric is not importable: "
                           "using the dense layer (identical maths, D-013)")
            implementation = "dense"
        self.n_channels, self.n_node_features, self.embedding_dim = n_channels, n_node_features, embedding_dim
        self.pooling, self.band_mode, self.implementation = pooling, band_mode, implementation
        dims = [n_node_features] + [hidden] * n_layers
        layer_cls = PyGGCNLayer if implementation == "pyg" else DenseGCNLayer
        self.layers = nn.ModuleList(layer_cls(dims[i], dims[i + 1]) for i in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(n_layers))
        self.dropout = nn.Dropout(dropout)
        self.att = nn.Linear(hidden, 1) if pooling == "attention" else None
        self.proj = nn.Linear(hidden, embedding_dim)
        self.head = nn.Linear(embedding_dim, n_classes) if n_classes else None

    def combine_bands(self, adj: torch.Tensor) -> torch.Tensor:
        """(B, bands, N, N) or (B, N, N) -> (B, N, N)."""
        if adj.ndim == 3:
            return adj
        if adj.ndim != 4:
            raise ValueError(f"adjacency must be (batch, bands, N, N) or (batch, N, N), got {tuple(adj.shape)}")
        return adj.mean(dim=1) if self.band_mode == "mean" else adj[:, 0]

    def embed(self, x: torch.Tensor, adj: torch.Tensor, return_importance: bool = False):
        if x.ndim != 3 or x.shape[1] != self.n_channels or x.shape[2] != self.n_node_features:
            raise ValueError(f"expected node features (batch, {self.n_channels}, {self.n_node_features}), got {tuple(x.shape)}")
        combined = self.combine_bands(adj)
        # the dense layer takes the normalised adjacency; GCNConv adds self-loops and normalises itself
        a = normalise_adjacency(combined) if self.implementation == "dense" else combined
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = self.dropout(torch.relu(norm(layer(h, a))))
        if self.att is not None:
            scores = torch.softmax(self.att(h).squeeze(-1), dim=-1)          # (B, N) node importance
            pooled = torch.bmm(scores.unsqueeze(1), h).squeeze(1)
        else:
            scores = torch.full(h.shape[:2], 1.0 / h.shape[1], device=h.device, dtype=h.dtype)
            pooled = h.mean(dim=1)
        e = self.proj(pooled)
        return (e, scores) if return_importance else e

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        e = self.embed(x, adj)
        return self.head(e) if self.head is not None else e

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def pyg_available() -> bool:
    try:
        import torch_geometric  # noqa: F401
        return True
    except ImportError:
        return False


class PyGGCNLayer(nn.Module):
    """Optional parity variant using torch_geometric.nn.GCNConv on the same dense batch (D-013)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.conv = GCNConv(in_dim, out_dim, add_self_loops=True, normalize=True, bias=True)

    def load_from_dense(self, dense: DenseGCNLayer) -> None:
        with torch.no_grad():
            self.conv.lin.weight.copy_(dense.lin.weight)
            self.conv.bias.copy_(dense.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        from torch_geometric.utils import dense_to_sparse
        b, n, _ = x.shape
        outs = []
        for i in range(b):   # small graphs: a loop over the batch is fine for a parity check
            edge_index, edge_weight = dense_to_sparse(adj[i])
            outs.append(self.conv(x[i], edge_index, edge_weight))
        return torch.stack(outs)
