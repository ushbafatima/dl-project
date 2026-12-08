"""reference posterior of the exact-posterior check (protocol 13), over the network's own 13-d theta.

    log p(theta | data) = log q(theta | data without v_obs) + log N(v_obs; model_curve(theta), e_v_obs) + const

this is bayes' rule for the simulator: v_obs is drawn last, the noiseless curve plus gaussian noise with the
quoted errors, so given theta and the rest it only enters through this likelihood. q is a network trained
with v_obs hidden (input mode no_v_obs) and a spline-flow head, so its log density is exact and fast.
batched over galaxies and walkers like HaloPosterior, so the ensemble sampler of 5.2 runs it unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.loader import CurveLoader
from ..data.normalize import Normalizer
from ..evaluation.posterior_metrics import inner_slope
from ..models.npe import NPE
from ..simulator import torch_curve
from ..simulator.theta import THETA_NAMES

BOX_SIGMAS = 8.0  # support of the sampler: train mean +- this many train sds, far outside the prior


@torch.no_grad()
def summaries(model: NPE, data: dict, device, batch_size: int = 500) -> torch.Tensor:
    """encoder output per galaxy, (b, summary_dim), in the model's own input mode."""
    loader = CurveLoader(data, Normalizer(model.stats, device), batch_size, shuffle=False, device=device)
    return torch.cat([model.encoder(batch) for batch in loader])


@torch.no_grad()
def log_density(model: NPE, summary: torch.Tensor, theta: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """log q(theta | galaxy) for physical theta (b, w, 13), summary (b, s); every parameter must be free."""
    b, w, p = theta.shape
    x = torch.as_tensor(theta.reshape(b * w, p), dtype=torch.float32, device=summary.device)
    x = (x - model.theta_mean) / model.theta_std
    s = summary.repeat_interleave(w, dim=0)
    out = torch.cat([model.head.log_prob(x[i:i + chunk], s[i:i + chunk]) for i in range(0, b * w, chunk)])
    return (out - torch.log(model.theta_std).sum()).cpu().numpy().astype(float).reshape(b, w)


class ExactPosterior:
    """the reference posterior for b galaxies of a split (dict from load_split)."""

    profile_name = "exact"

    def __init__(self, q: NPE, data: dict, device):
        if len(q.free) != len(THETA_NAMES) or q.stats.get("inputs") != "no_v_obs":
            raise ValueError("q must model all of theta with v_obs hidden")
        self.q, self.device = q, device
        # curves live on the device in float64: the likelihood runs there (torch_curve, same as model_curve)
        f = lambda k: torch.as_tensor(np.asarray(data[k], dtype=float), dtype=torch.float64, device=device)
        self.arrays = {k: f(k) for k in ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")}
        self.mask = self.arrays["radius"] > 0
        self.inc_obs = f("context")[:, 0]
        self.summary = summaries(q, data, device)
        mean, sd = np.asarray(q.stats["theta_mean"]), np.asarray(q.stats["theta_std"])
        b = len(self.inc_obs)
        self.lower = np.tile(mean - BOX_SIGMAS * sd, (b, 1))
        self.upper = np.tile(mean + BOX_SIGMAS * sd, (b, 1))
        self.names, self.ndim, self.n_shape = tuple(THETA_NAMES), len(THETA_NAMES), 0

    @torch.no_grad()
    def log_likelihood(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        b, w, p = x.shape
        sel = torch.as_tensor(np.repeat(idx, w), device=self.device)
        a = {k: v[sel] for k, v in self.arrays.items()}
        mask = self.mask[sel]
        theta = torch.as_tensor(x.reshape(b * w, p), dtype=torch.float64, device=self.device)
        v = torch_curve.model_curve(theta, a["radius"], a["v_gas"], a["v_disk"], a["v_bulge"], self.inc_obs[sel], mask)
        e = torch.where(mask, a["e_v_obs"], torch.ones_like(a["e_v_obs"]))
        chi2 = torch.where(mask, ((a["v_obs"] - v) / e) ** 2, torch.zeros_like(v)).sum(1)
        return (-0.5 * chi2).reshape(b, w).cpu().numpy()  # far-out walkers can give inf or nan, set to -inf by the caller

    def __call__(self, x: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        idx = np.arange(len(self.inc_obs)) if idx is None else idx
        inside = np.all((x >= self.lower[idx][:, None]) & (x <= self.upper[idx][:, None]), axis=-1)
        safe = np.where(inside[..., None], x, 0.5 * (self.lower[idx] + self.upper[idx])[:, None])
        lp = log_density(self.q, self.summary[torch.as_tensor(idx, device=self.summary.device)], safe)
        lp = lp + self.log_likelihood(safe, idx)
        return np.where(inside & np.isfinite(lp), lp, -np.inf)

    def inner_slope(self, x: np.ndarray, idx: np.ndarray | None = None, rng=None) -> np.ndarray:
        return inner_slope(x)
