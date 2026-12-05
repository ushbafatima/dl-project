"""encoders on the fixed radial grid (see data.grid)."""

from __future__ import annotations

import torch
from torch import nn

from ..data.features import CONTEXT_FEATURES
from ..data.grid import GRID_BINS, GRID_CHANNELS, to_grid
from .layers import ResidualConv, mlp


class MLPEncoder(nn.Module):
    def __init__(self, summary_dim: int = 64, hidden: int = 256, layers: int = 3):
        super().__init__()
        sizes = [len(GRID_CHANNELS) * GRID_BINS + len(CONTEXT_FEATURES)] + [hidden] * layers + [summary_dim]
        self.net = mlp(sizes)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        grid = to_grid(batch["tokens"], batch["mask"]).flatten(1)
        return self.net(torch.cat([grid, batch["context_std"]], dim=-1))


class CNNEncoder(nn.Module):
    """residual 1d cnn, two stride-2 stages take 32 bins down to 8."""

    def __init__(self, summary_dim: int = 64, channels: int = 64, blocks_per_stage: int = 2):
        super().__init__()
        stages: list[nn.Module] = [nn.Conv1d(len(GRID_CHANNELS), channels, 5, padding=2)]
        for i in range(3):
            stages += [ResidualConv(channels) for _ in range(blocks_per_stage)]
            if i < 2:
                stages.append(nn.Conv1d(channels, channels, 4, stride=2, padding=1))
        self.conv = nn.Sequential(*stages, nn.GELU())
        self.head = mlp([channels * GRID_BINS // 4 + len(CONTEXT_FEATURES), 256, summary_dim])

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.conv(to_grid(batch["tokens"], batch["mask"])).flatten(1)
        return self.head(torch.cat([h, batch["context_std"]], dim=-1))
