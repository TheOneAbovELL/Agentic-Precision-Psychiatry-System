"""WU-21: fusion of the CNN, GCN and Transformer embeddings -> MLP -> n_classes logits.

Any non-empty subset of branches can be built (ablations); optional branch dropout zeroes a whole
branch embedding per sample during training so the classifier cannot lean on one branch. Per-branch
embeddings, GCN node importance and Transformer attention are exposed in the output dict for the
future Explanation Agent. ``build_model`` sizes everything from the data (n_channels, n_times,
n_node_features) and the config; ``n_classes`` comes from config.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from qeeg_pipeline.config.schema import ModelConfig
from qeeg_pipeline.models.cnn import CNNBranch
from qeeg_pipeline.models.gcn import GCNBranch
from qeeg_pipeline.models.transformer import TransformerBranch

BRANCHES = ("cnn", "gcn", "transformer")


class FusionModel(nn.Module):
    def __init__(self, branches: dict[str, nn.Module], n_classes: int, *, hidden: int = 64, dropout: float = 0.3,
                 branch_dropout: float = 0.0) -> None:
        super().__init__()
        if not branches:
            raise ValueError("at least one branch is required")
        unknown = set(branches) - set(BRANCHES)
        if unknown:
            raise ValueError(f"unknown branches {sorted(unknown)}")
        self.branches = nn.ModuleDict(branches)
        self.branch_names = [b for b in BRANCHES if b in branches]
        self.n_classes, self.branch_dropout = n_classes, branch_dropout
        total = sum(int(getattr(branches[b], "embedding_dim")) for b in self.branch_names)  # noqa: B009 - typed access
        self.mlp = nn.Sequential(nn.Linear(total, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, batch: dict[str, torch.Tensor], return_extras: bool = False) -> dict[str, Any]:
        embeddings: dict[str, torch.Tensor] = {}
        extras: dict[str, Any] = {}
        for name in self.branch_names:
            m: Any = self.branches[name]          # CNNBranch | GCNBranch | TransformerBranch, each with .embed()
            if name == "cnn":
                embeddings[name] = m.embed(batch["epochs"])
            elif name == "gcn":
                if return_extras:
                    e, imp = m.embed(batch["node"], batch["adj"], return_importance=True)
                    extras["gcn_node_importance"] = imp
                else:
                    e = m.embed(batch["node"], batch["adj"])
                embeddings[name] = e
            else:
                if return_extras:
                    e, att = m.embed(batch["epochs"], return_attention=True)
                    extras["transformer_attention"] = att
                else:
                    e = m.embed(batch["epochs"])
                embeddings[name] = e
        if self.training and self.branch_dropout > 0 and len(self.branch_names) > 1:
            b = next(iter(embeddings.values())).shape[0]
            keep = torch.rand(b, len(self.branch_names), device=next(iter(embeddings.values())).device) >= self.branch_dropout
            none_kept = ~keep.any(dim=1)
            if none_kept.any():                                        # keep at least one branch per sample
                keep[none_kept, torch.randint(len(self.branch_names), (int(none_kept.sum()),))] = True
            for i, name in enumerate(self.branch_names):
                embeddings[name] = embeddings[name] * keep[:, i : i + 1].to(embeddings[name].dtype)
        fused = torch.cat([embeddings[n] for n in self.branch_names], dim=-1)
        out: dict[str, Any] = {"logits": self.mlp(fused), "embeddings": embeddings}
        if return_extras:
            out.update(extras)
        return out

    def n_parameters(self) -> dict[str, int]:
        counts = {n: sum(p.numel() for p in self.branches[n].parameters()) for n in self.branch_names}
        counts["fusion_mlp"] = sum(p.numel() for p in self.mlp.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts


def build_model(cfg: ModelConfig, *, n_channels: int, n_times: int, n_node_features: int,
                branches: list[str] | None = None, n_nodes: int | None = None) -> FusionModel:
    """Instantiate the fusion model from config for the given data dimensions.

    ``branches`` overrides the enabled set (ablations); each named branch must exist in the config. ``n_nodes`` is
    the GCN graph size (defaults to ``n_channels``; the number of regions with node_definition=region, D-022).
    """
    enabled = branches if branches is not None else [b for b in BRANCHES if b in cfg.branches and cfg.branches[b].enabled]
    if not enabled:
        raise ValueError("no branch enabled")
    mods: dict[str, nn.Module] = {}
    for name in enabled:
        if name not in cfg.branches:
            raise ValueError(f"branch '{name}' is not in model.branches")
        bc = cfg.branches[name]
        emb = bc.embedding_dim or 32  # not-a-channel-count (embedding width)
        if name == "cnn":
            mods[name] = CNNBranch(n_channels, n_times, embedding_dim=emb, n_blocks=bc.n_blocks, base_filters=bc.base_filters,
                                   kernel_size=bc.kernel_size, pool=bc.pool, dropout=bc.dropout, channel_mix=bc.channel_mix)
        elif name == "gcn":
            mods[name] = GCNBranch(n_nodes or n_channels, n_node_features, hidden=bc.hidden, n_layers=bc.n_layers, embedding_dim=emb,
                                   dropout=bc.dropout, pooling=bc.pooling, band_mode=bc.band_mode,
                                   implementation=bc.implementation)
        elif name == "transformer":
            mods[name] = TransformerBranch(n_channels, n_times, token_type=bc.token_type or "patch", patch_len=bc.patch_len,
                                           d_model=bc.d_model, n_heads=bc.heads or 2, depth=bc.depth or 2, dropout=bc.dropout,
                                           positional=bc.positional, embedding_dim=emb)
        else:
            raise ValueError(f"unknown branch '{name}'")
    return FusionModel(mods, cfg.n_classes, hidden=cfg.fusion.hidden, dropout=cfg.fusion.dropout,
                       branch_dropout=cfg.fusion.branch_dropout or 0.0)
