"""encoders on the raw variable-length curve, one token per measured point."""

from __future__ import annotations

import torch
from torch import nn

from ..data.features import CONTEXT_FEATURES, POINT_FEATURES
from .layers import FourierFeatures, mlp


class PointEmbedding(nn.Module):
    # point features plus fourier features of log r, so radius enters as a continuous position
    def __init__(self, d_model: int):
        super().__init__()
        self.fourier = FourierFeatures()
        self.proj = mlp([len(POINT_FEATURES) + self.fourier.dim, d_model, d_model])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([tokens, self.fourier(tokens[..., 0])], dim=-1))


class SetTransformerEncoder(nn.Module):
    """self-attention over points, then attention pooling with learned seeds (lee et al. 2019)."""

    def __init__(self, summary_dim: int = 64, d_model: int = 128, layers: int = 3, heads: int = 4,
                 seeds: int = 4, dropout: float = 0.0):
        super().__init__()
        self.embed = PointEmbedding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.seeds = nn.Parameter(torch.randn(1, seeds, d_model) / d_model ** 0.5)
        self.pool = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.norm = nn.LayerNorm(seeds * d_model)
        self.head = mlp([seeds * d_model + len(CONTEXT_FEATURES), 256, summary_dim])

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pad = ~batch["mask"]
        h = self.blocks(self.embed(batch["tokens"]), src_key_padding_mask=pad)
        pooled, _ = self.pool(self.seeds.expand(h.shape[0], -1, -1), h, h, key_padding_mask=pad)
        pooled = self.norm(pooled.flatten(1))
        return self.head(torch.cat([pooled, batch["context_std"]], dim=-1))


class DeepSetEncoder(nn.Module):
    """per-point mlp with masked mean and max pooling, the attention-free ablation."""

    def __init__(self, summary_dim: int = 64, d_model: int = 128):
        super().__init__()
        self.embed = PointEmbedding(d_model)
        self.phi = mlp([d_model, d_model, d_model])
        self.head = mlp([2 * d_model + len(CONTEXT_FEATURES), 256, summary_dim])

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        m = batch["mask"][..., None].float()
        h = self.phi(self.embed(batch["tokens"]))
        mean = (h * m).sum(1) / m.sum(1)
        top = h.masked_fill(m == 0, float("-inf")).amax(1)
        return self.head(torch.cat([mean, top, batch["context_std"]], dim=-1))
