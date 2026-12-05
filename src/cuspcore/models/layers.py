"""small building blocks shared by the encoders and heads."""

from __future__ import annotations

import math

import torch
from torch import nn


def mlp(sizes: list[int], act: type[nn.Module] = nn.GELU, final_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or final_act:
            layers.append(act())
    return nn.Sequential(*layers)


class FourierFeatures(nn.Module):
    """sin / cos of a scalar at fixed log-spaced frequencies, lets a network resolve fine structure."""

    def __init__(self, n_freq: int = 8, max_freq: float = 16.0):
        super().__init__()
        self.register_buffer("freq", math.pi * torch.logspace(0, math.log10(max_freq), n_freq))

    @property
    def dim(self) -> int:
        return 2 * self.freq.numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x[..., None] * self.freq
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ResidualConv(nn.Module):
    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)
