"""theta.model_curve in torch, so the exact-posterior sampler evaluates its likelihood on the gpu.

a line-by-line port of halo.py (spline slope, density on the grid, enclosed mass, interpolation) and
theta.model_curve, in float64. tests/test_exact.py checks it against the numpy version to round-off.
"""

from __future__ import annotations

import numpy as np
import torch

from ..constants import G, GAMMA_INNER_MAX, GAMMA_MAX
from . import halo
from .theta import IDX, SLOPES


def _grid(device) -> dict[str, torch.Tensor]:
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
    return {"ln_knots": t(halo.LN_KNOTS), "ln_grid": t(halo.LN_GRID), "r_grid": t(halo.R_GRID)}


def unconstrained_to_gamma(u: torch.Tensor) -> torch.Tensor:
    frac = torch.sigmoid(u)
    g = [GAMMA_INNER_MAX * frac[..., 0]]
    for k in range(1, frac.shape[-1]):
        g.append(g[-1] + (GAMMA_MAX - g[-1]) * frac[..., k])
    return torch.stack(g, dim=-1)


def _slope_on_grid(gamma_knots: torch.Tensor, grid: dict) -> torch.Tensor:
    step = float(halo.KNOT_STEP)
    delta = torch.diff(gamma_knots, dim=-1) / step
    a, b = delta[..., :-1], delta[..., 1:]
    same = a * b > 0
    d = torch.zeros_like(gamma_knots)
    d[..., 1:-1] = torch.where(same, 2 * a * b / torch.where(same, a + b, torch.ones_like(a)), torch.zeros_like(a))
    lk = grid["ln_knots"]
    x = torch.clamp(grid["ln_grid"], lk[0], lk[-1]).expand(gamma_knots.shape[0], -1)
    idx = torch.clamp(((x - lk[0]) / step).long(), 0, len(lk) - 2)
    t = (x - lk[idx]) / step
    y0, y1 = torch.gather(gamma_knots, -1, idx), torch.gather(gamma_knots, -1, idx + 1)
    d0, d1 = torch.gather(d, -1, idx), torch.gather(d, -1, idx + 1)
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * step * d0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * step * d1)


def _log_mass_grid(gamma_knots: torch.Tensor, log10_rho_norm: torch.Tensor, grid: dict) -> torch.Tensor:
    gamma = _slope_on_grid(gamma_knots, grid)
    steps = 0.5 * (gamma[:, 1:] + gamma[:, :-1]) * halo.GRID_STEP
    integral = torch.cat([torch.zeros_like(gamma[:, :1]), torch.cumsum(steps, dim=1)], dim=1)
    log_rho = np.log(10.0) * log10_rho_norm[:, None] - (integral - integral[:, halo.NORM_INDEX:halo.NORM_INDEX + 1])
    rho, r_grid = torch.exp(log_rho), grid["r_grid"]
    inner = torch.clamp(-(log_rho[:, 1] - log_rho[:, 0]) / halo.GRID_STEP, 0.0, 2.9)
    m_inner = 4 * np.pi * rho[:, 0] * r_grid[0] ** 3 / (3.0 - inner)
    integrand = 4 * np.pi * rho * r_grid ** 3
    msteps = 0.5 * (integrand[:, 1:] + integrand[:, :-1]) * halo.GRID_STEP
    mass = m_inner[:, None] + torch.cat([torch.zeros_like(rho[:, :1]), torch.cumsum(msteps, dim=1)], dim=1)
    return torch.log(mass)


def _interp(values: torch.Tensor, r: torch.Tensor, grid: dict) -> torch.Tensor:
    n = grid["ln_grid"].shape[0]
    x = torch.clamp((torch.log(r) - grid["ln_grid"][0]) / halo.GRID_STEP, 0, n - 1 - 1e-9)
    idx = x.long()
    w = x - idx
    lo = torch.gather(values, -1, idx)
    hi = torch.gather(values, -1, torch.clamp(idx + 1, max=n - 1))
    return (1 - w) * lo + w * hi


def model_curve(theta, radius, v_gas, v_disk, v_bulge, inc_obs, mask) -> torch.Tensor:
    """same as theta.model_curve: torch tensors (b, 13), (b, m) and (b,), float64, on one device."""
    grid = _grid(theta.device)
    f = 10 ** theta[:, IDX["log10_dist_factor"]][:, None]
    ml_d = 10 ** theta[:, IDX["log10_ml_disk"]][:, None]
    ml_b = 10 ** theta[:, IDX["log10_ml_bulge"]][:, None]
    inc_true = inc_obs + theta[:, IDX["delta_inc"]]
    log_mass = _log_mass_grid(unconstrained_to_gamma(theta[:, SLOPES]), theta[:, IDX["log10_rho_1kpc"]], grid)
    r = torch.where(mask, radius * f, torch.ones_like(radius))
    v2 = G * torch.exp(_interp(log_mass, r, grid)) / r
    sq = lambda v: v * torch.abs(v)
    v2 = v2 + f * (ml_d * sq(v_disk) + ml_b * sq(v_bulge) + sq(v_gas))
    sin_ratio = torch.sin(torch.deg2rad(inc_true)) / torch.sin(torch.deg2rad(inc_obs))
    return torch.where(mask, torch.sqrt(torch.clamp(v2, min=0)) * sin_ratio[:, None], torch.zeros_like(v2))
