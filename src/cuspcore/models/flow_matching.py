"""flow matching posterior head (fmpe, wildberger et al. 2023).

a network learns the velocity field that carries a standard normal to the posterior along
straight paths. training is a regression, sampling integrates an ode, and the log density
follows from the instantaneous change of variables with an exact divergence.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.func import jacrev, vmap

from .layers import FourierFeatures, mlp


class FlowMatchingHead(nn.Module):
    def __init__(self, features: int, context: int, hidden: int = 256, layers: int = 4,
                 sigma_min: float = 1e-4, steps: int = 50):
        super().__init__()
        self.time = FourierFeatures(n_freq=8, max_freq=8.0)
        self.net = mlp([features + self.time.dim + context] + [hidden] * layers + [features], act=nn.SiLU)
        self.features, self.sigma_min, self.steps = features, sigma_min, steps

    def velocity(self, theta_t, t, summary):
        return self.net(torch.cat([theta_t, self.time(t), summary], dim=-1))

    def loss(self, theta: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        t = torch.rand(theta.shape[0], device=theta.device)
        noise = torch.randn_like(theta)
        theta_t = (1 - (1 - self.sigma_min) * t[:, None]) * noise + t[:, None] * theta
        target = theta - (1 - self.sigma_min) * noise
        return ((self.velocity(theta_t, t, summary) - target) ** 2).sum(-1)

    def _rk4(self, x, summary, t0: float, t1: float, field):
        h = (t1 - t0) / self.steps
        for k in range(self.steps):
            t = torch.full(x.shape[:1], t0 + k * h, device=x.device)
            k1 = field(x, t, summary)
            k2 = field(x + h / 2 * k1, t + h / 2, summary)
            k3 = field(x + h / 2 * k2, t + h / 2, summary)
            k4 = field(x + h * k3, t + h, summary)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    @torch.no_grad()
    def sample(self, summary: torch.Tensor, n: int) -> torch.Tensor:
        s = summary.repeat(n, 1)
        x = torch.randn(s.shape[0], self.features, device=summary.device)
        return self._rk4(x, s, 0.0, 1.0, self.velocity).view(n, *summary.shape[:1], self.features)

    def log_prob(self, theta: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        """integrate backwards from t = 1 with the log density as an extra state."""
        d = self.features

        def single(x, t, s):
            return self.velocity(x[None], t[None], s[None])[0]

        def augmented(state, t, s):
            x = state[:, :d]
            with torch.enable_grad():
                v = self.velocity(x, t, s)
                jac = vmap(jacrev(single))(x, t, s)
            return torch.cat([v, jac.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)], dim=-1)

        state = torch.cat([theta, torch.zeros_like(theta[:, :1])], dim=-1)
        state = self._rk4(state, summary, 1.0, 0.0, augmented)
        # the extra state ends at -integral of div v from 0 to 1
        x0, neg_div_integral = state[:, :d], state[:, d]
        base = torch.distributions.Normal(0.0, 1.0).log_prob(x0).sum(-1)
        return (base + neg_div_integral).detach()
