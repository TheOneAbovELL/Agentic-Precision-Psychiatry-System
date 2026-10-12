"""WU-20: Transformer branch - longer-range, contextual dependencies across time patches or channels.

Plain-language note: self-attention lets every token (a short time patch, or one channel's whole
trace) look at every other token and decide how much to borrow from it, so relationships that are
far apart in time or space can be modelled without stacking many convolutions. Position information
is added because attention itself is order-blind. Attention weights are exposed (``return_attention``)
for the future Explanation Agent. Depth, width and heads are deliberately small and configurable;
the sequence length is derived from the input, never fixed.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_positions(n_tokens: int, d_model: int, device: torch.device | None = None) -> torch.Tensor:
    pos = torch.arange(n_tokens, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(n_tokens, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : d_model // 2]
    return pe


class EncoderLayer(nn.Module):
    """Pre-norm transformer block that can return its (head-averaged) attention weights."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, w


class TransformerBranch(nn.Module):
    def __init__(self, n_channels: int, n_times: int, *, token_type: str = "patch", patch_len: int = 25,
                 d_model: int = 32, n_heads: int = 2, depth: int = 2, dropout: float = 0.1,  # not-a-channel-count
                 positional: str = "sinusoidal", embedding_dim: int = 32, n_classes: int | None = None) -> None:  # not-a-channel-count
        super().__init__()
        if token_type not in ("patch", "channel"):
            raise ValueError(f"unknown token_type '{token_type}' (patch | channel)")
        if positional not in ("sinusoidal", "learned"):
            raise ValueError(f"unknown positional '{positional}' (sinusoidal | learned)")
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_channels, self.n_times, self.token_type, self.patch_len = n_channels, n_times, token_type, patch_len
        self.d_model, self.positional, self.embedding_dim = d_model, positional, embedding_dim
        if token_type == "patch":
            if n_times < patch_len:
                raise ValueError(f"n_times={n_times} shorter than patch_len={patch_len}")
            self.n_tokens = n_times // patch_len
            self.tokenise = nn.Linear(n_channels * patch_len, d_model)
        else:
            self.n_tokens = n_channels
            self.tokenise = nn.Linear(n_times, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, d_model)) if positional == "learned" else None
        if self.pos is not None:
            nn.init.normal_(self.pos, std=0.02)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, embedding_dim)
        self.head = nn.Linear(embedding_dim, n_classes) if n_classes else None

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(f"expected (batch, {self.n_channels}, time), got {tuple(x.shape)}")
        b, c, t = x.shape
        if self.token_type == "patch":
            n = t // self.patch_len
            if n < 1:
                raise ValueError(f"time length {t} shorter than patch_len {self.patch_len}")
            x = x[:, :, : n * self.patch_len].reshape(b, c, n, self.patch_len).permute(0, 2, 1, 3).reshape(b, n, c * self.patch_len)
            return self.tokenise(x)
        if t != self.n_times:
            raise ValueError(f"channel tokens need time length {self.n_times}, got {t}")
        return self.tokenise(x)                              # (B, C, d_model)

    def embed(self, x: torch.Tensor, return_attention: bool = False):
        h = self.tokens(x)
        n = h.shape[1]
        if self.pos is not None:
            if n != self.n_tokens:
                raise ValueError(f"learned positions were sized for {self.n_tokens} tokens, got {n}")
            h = h + self.pos
        else:
            h = h + sinusoidal_positions(n, self.d_model, h.device).unsqueeze(0)
        attn = None
        for i, layer in enumerate(self.layers):
            h, w = layer(h, need_weights=return_attention and i == len(self.layers) - 1)
            if w is not None:
                attn = w                                      # (B, tokens, tokens) from the last layer
        e = self.proj(self.norm(h).mean(dim=1))
        return (e, attn) if return_attention else e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        return self.head(e) if self.head is not None else e

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
