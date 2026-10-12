"""WU-18: 1D-CNN branch - local temporal patterns in (channels x time) epochs.

Plain-language note: a 1-D convolution slides a short filter along time and responds to local
waveforms (a spindle, a sharp transient, a rhythm). Stacking a few blocks with pooling lets the
network see progressively longer patterns. The first block is a depthwise temporal convolution (one
filter set per channel), optionally followed by a 1x1 "channel-mixing" convolution that combines
channels - the EEGNet idea. Everything is sized from ``n_channels`` and ``n_times`` at construction.
"""
from __future__ import annotations

import torch
from torch import nn


class CNNBranch(nn.Module):
    def __init__(self, n_channels: int, n_times: int, *, embedding_dim: int = 32, n_blocks: int = 3,  # not-a-channel-count
                 base_filters: int = 16, kernel_size: int = 7, pool: int = 2, dropout: float = 0.25,
                 channel_mix: bool = True, n_classes: int | None = None) -> None:
        super().__init__()
        self.n_channels, self.n_times, self.embedding_dim = n_channels, n_times, embedding_dim
        blocks: list[nn.Module] = []
        # block 1: depthwise temporal conv (per channel), then optional 1x1 mixing across channels
        depth_mult = max(1, base_filters // n_channels) if not channel_mix else 1
        blocks += [nn.Conv1d(n_channels, n_channels * depth_mult, kernel_size, padding=kernel_size // 2, groups=n_channels),
                   nn.BatchNorm1d(n_channels * depth_mult), nn.GELU()]
        in_ch = n_channels * depth_mult
        if channel_mix:
            blocks += [nn.Conv1d(in_ch, base_filters, kernel_size=1), nn.BatchNorm1d(base_filters), nn.GELU()]
            in_ch = base_filters
        blocks += [nn.MaxPool1d(pool), nn.Dropout(dropout)]
        t = n_times // pool
        for b in range(1, n_blocks):
            out_ch = base_filters * (2 ** b)
            blocks += [nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2), nn.BatchNorm1d(out_ch), nn.GELU(),
                       nn.MaxPool1d(pool), nn.Dropout(dropout)]
            in_ch, t = out_ch, t // pool
        if t < 1:
            raise ValueError(f"n_times={n_times} too short for {n_blocks} blocks with pool={pool}")
        self.blocks = nn.Sequential(*blocks)
        self.out_time_steps = t
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(in_ch, embedding_dim)
        self.head = nn.Linear(embedding_dim, n_classes) if n_classes else None

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(f"expected (batch, {self.n_channels}, time), got {tuple(x.shape)}")
        h = self.blocks(x)
        return self.proj(self.pool(h).squeeze(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        return self.head(e) if self.head is not None else e

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
