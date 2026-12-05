"""standardization of theta and context with stats fitted on the training split."""

from __future__ import annotations

import torch


class Normalizer:
    def __init__(self, stats: dict, device: torch.device | str = "cpu"):
        t = lambda key: torch.tensor(stats[key], dtype=torch.float32, device=device)
        self.theta_mean, self.theta_std = t("theta_mean"), t("theta_std")
        self.context_mean, self.context_std = t("context_mean"), t("context_std")

    def theta(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta - self.theta_mean) / self.theta_std

    def theta_inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.theta_std + self.theta_mean

    def context(self, ctx: torch.Tensor) -> torch.Tensor:
        return (ctx - self.context_mean) / self.context_std

    def log_det_jacobian(self) -> torch.Tensor:
        """add to a log density in standardized space to get it in theta space (negated)."""
        return torch.log(self.theta_std).sum()
