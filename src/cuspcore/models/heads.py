"""conditional density heads on standardized theta. all share loss / sample / log_prob."""

from __future__ import annotations

import torch
import zuko
from torch import nn


class ZukoHead(nn.Module):
    """maximum likelihood heads: neural spline flow, affine coupling, gaussian mixture (mdn)."""

    FLOWS = {"nsf": zuko.flows.NSF, "realnvp": zuko.flows.RealNVP, "mdn": zuko.flows.GMM}

    def __init__(self, kind: str, features: int, context: int, **kwargs):
        super().__init__()
        defaults = {
            # passes=2 is the coupling variant: one pass to sample instead of one per feature
            # (8x faster here), as in durkan et al. 2019 and sbi. passes=None is autoregressive
            "nsf": {"transforms": 5, "bins": 8, "hidden_features": (256, 256), "passes": 2},
            "realnvp": {"transforms": 8, "hidden_features": (256, 256)},
            "mdn": {"components": 8, "hidden_features": (256, 256)},
        }[kind]
        self.flow = self.FLOWS[kind](features, context=context, **(defaults | kwargs))

    def loss(self, theta: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        return -self.flow(summary).log_prob(theta)

    def log_prob(self, theta: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        return self.flow(summary).log_prob(theta)

    def sample(self, summary: torch.Tensor, n: int) -> torch.Tensor:
        return self.flow(summary).sample((n,))
