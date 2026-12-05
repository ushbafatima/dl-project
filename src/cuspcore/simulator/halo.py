"""halo profiles on a fixed log-radius grid, vectorized over a leading batch axis.

a halo is the log slope gamma = -dln(rho)/dln(r) at the knots plus the density at 1 kpc.
the slope is a monotone pchip spline in ln(r), constant beyond the end knots.
"""

from __future__ import annotations

import numpy as np

from ..constants import G, GAMMA_INNER_MAX, GAMMA_MAX, KNOTS_KPC, R_NORM_KPC

LN_KNOTS = np.log(KNOTS_KPC)
KNOT_STEP = LN_KNOTS[1] - LN_KNOTS[0]

# uniform ln(r) grid from 0.01 to ~490 kpc with ln(r_norm) exactly on it
GRID_STEP = 0.02
LN_GRID = GRID_STEP * np.arange(-231, 311) + np.log(R_NORM_KPC)
R_GRID = np.exp(LN_GRID)
NORM_INDEX = 231

_EPS = 1e-4


def _pchip_derivatives(y: np.ndarray) -> np.ndarray:
    # fritsch-butland slopes, zero at the ends so the constant extension is smooth
    delta = np.diff(y, axis=-1) / KNOT_STEP
    a, b = delta[..., :-1], delta[..., 1:]
    same_sign = a * b > 0
    d = np.zeros_like(y)
    d[..., 1:-1] = np.where(same_sign, 2 * a * b / np.where(same_sign, a + b, 1.0), 0.0)
    return d


def slope_at(gamma_knots: np.ndarray, r: np.ndarray) -> np.ndarray:
    """gamma(r) for knots (b, k) at radii (b, m) or (m,)."""
    gamma_knots = np.atleast_2d(gamma_knots)
    x = np.clip(np.log(r), LN_KNOTS[0], LN_KNOTS[-1])
    x = np.broadcast_to(x, (gamma_knots.shape[0],) + x.shape[-1:])
    d = _pchip_derivatives(gamma_knots)

    idx = np.clip(((x - LN_KNOTS[0]) / KNOT_STEP).astype(int), 0, len(LN_KNOTS) - 2)
    t = (x - LN_KNOTS[idx]) / KNOT_STEP
    y0, y1 = np.take_along_axis(gamma_knots, idx, -1), np.take_along_axis(gamma_knots, idx + 1, -1)
    d0, d1 = np.take_along_axis(d, idx, -1), np.take_along_axis(d, idx + 1, -1)
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * KNOT_STEP * d0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * KNOT_STEP * d1)


def spline_log_density(gamma_knots: np.ndarray, log10_rho_norm: np.ndarray) -> np.ndarray:
    """ln(rho) on R_GRID, shape (b, g)."""
    gamma = slope_at(gamma_knots, R_GRID)
    steps = 0.5 * (gamma[:, 1:] + gamma[:, :-1]) * GRID_STEP
    integral = np.concatenate([np.zeros((gamma.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)
    integral -= integral[:, NORM_INDEX:NORM_INDEX + 1]
    return np.log(10.0) * np.asarray(log10_rho_norm)[:, None] - integral


def gamma_to_unconstrained(gamma_knots: np.ndarray) -> np.ndarray:
    """monotone bounded slopes to r^k via logits of the fraction of remaining room used per step.
    the flow works in this space so every sample decodes to a valid profile."""
    g = np.asarray(gamma_knots, dtype=float)
    frac = np.empty_like(g)
    frac[..., 0] = g[..., 0] / GAMMA_INNER_MAX
    frac[..., 1:] = (g[..., 1:] - g[..., :-1]) / (GAMMA_MAX - g[..., :-1])
    frac = np.clip(frac, _EPS, 1 - _EPS)
    return np.log(frac) - np.log1p(-frac)


def unconstrained_to_gamma(u: np.ndarray) -> np.ndarray:
    frac = 1.0 / (1.0 + np.exp(-np.asarray(u, dtype=float)))
    g = np.empty_like(frac)
    g[..., 0] = GAMMA_INNER_MAX * frac[..., 0]
    for k in range(1, frac.shape[-1]):
        g[..., k] = g[..., k - 1] + (GAMMA_MAX - g[..., k - 1]) * frac[..., k]
    return g


def project_to_valid(gamma_knots: np.ndarray) -> np.ndarray:
    """clip to bounds, force monotone, round trip through the bijection."""
    g = np.maximum.accumulate(np.clip(gamma_knots, 0.0, GAMMA_MAX - 1e-3), axis=-1)
    g[..., 0] = np.minimum(g[..., 0], GAMMA_INNER_MAX - 1e-3)
    return unconstrained_to_gamma(gamma_to_unconstrained(g))


def enclosed_mass_grid(log_rho: np.ndarray) -> np.ndarray:
    """m(<r) on R_GRID. inside the first grid point the profile continues as a power law."""
    rho = np.exp(log_rho)
    inner_slope = np.clip(-(log_rho[:, 1] - log_rho[:, 0]) / GRID_STEP, 0.0, 2.9)
    m_inner = 4 * np.pi * rho[:, 0] * R_GRID[0] ** 3 / (3.0 - inner_slope)
    integrand = 4 * np.pi * rho * R_GRID ** 3  # dm / dln(r)
    steps = 0.5 * (integrand[:, 1:] + integrand[:, :-1]) * GRID_STEP
    return m_inner[:, None] + np.concatenate([np.zeros((rho.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)


def interp_log_grid(values: np.ndarray, r: np.ndarray) -> np.ndarray:
    """linear interpolation in ln(r) of grid values (b, g) at radii (b, m)."""
    x = np.clip((np.log(r) - LN_GRID[0]) / GRID_STEP, 0, len(LN_GRID) - 1 - 1e-9)
    idx = x.astype(int)
    w = x - idx
    lo = np.take_along_axis(values, idx, -1)
    hi = np.take_along_axis(values, np.minimum(idx + 1, len(LN_GRID) - 1), -1)
    return (1 - w) * lo + w * hi


def _batch_radii(log_rho: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.broadcast_to(r, (log_rho.shape[0], np.shape(r)[-1]))


def enclosed_mass_at(log_rho: np.ndarray, r: np.ndarray) -> np.ndarray:
    log_mass = np.log(enclosed_mass_grid(log_rho))
    return np.exp(interp_log_grid(log_mass, _batch_radii(log_rho, r)))


def circular_velocity_sq(log_rho: np.ndarray, r: np.ndarray) -> np.ndarray:
    r = _batch_radii(log_rho, r)
    return G * enclosed_mass_at(log_rho, r) / r


def slopes_from_log_density(log_density_fn, r_knots: np.ndarray = KNOTS_KPC, h: float = 1e-3) -> np.ndarray:
    """numerical log slope of an analytic profile at the knots."""
    lo = log_density_fn(r_knots * np.exp(-h))
    hi = log_density_fn(r_knots * np.exp(h))
    return -(hi - lo) / (2 * h)
