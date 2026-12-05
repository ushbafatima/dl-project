"""layout of the inference target theta and the forward model from theta to a curve.

theta fully fixes the halo, the mass-to-light ratios and the distance / inclination nuisances.
"""

from __future__ import annotations

import numpy as np

from ..constants import N_KNOTS
from . import halo

THETA_NAMES = (["log10_rho_1kpc"] + [f"u_slope_{k}" for k in range(N_KNOTS)]
               + ["log10_ml_disk", "log10_ml_bulge", "log10_dist_factor", "delta_inc"])
CONTEXT_NAMES = ("inc_obs", "inc_err", "rel_dist_err")
IDX = {name: i for i, name in enumerate(THETA_NAMES)}
SLOPES = slice(1, 1 + N_KNOTS)


def halo_profile(theta: np.ndarray, r: np.ndarray) -> dict[str, np.ndarray]:
    """density, slope, enclosed mass and v_halo at true radii r."""
    theta = np.atleast_2d(theta)
    gamma = halo.unconstrained_to_gamma(theta[:, SLOPES])
    log_rho = halo.spline_log_density(gamma, theta[:, IDX["log10_rho_1kpc"]])
    r = np.broadcast_to(r, (theta.shape[0], np.shape(r)[-1]))
    return {
        "rho": np.exp(halo.interp_log_grid(log_rho, r)),
        "slope": halo.slope_at(gamma, r),
        "mass": halo.enclosed_mass_at(log_rho, r),
        "v_halo": np.sqrt(halo.circular_velocity_sq(log_rho, r)),
    }


def model_curve(theta, radius, v_gas, v_disk, v_bulge, inc_obs, mask=None) -> np.ndarray:
    """noiseless observed curve from theta and catalog-frame inputs, all (b, m) or (b,)."""
    theta = np.atleast_2d(theta)
    f = 10 ** theta[:, IDX["log10_dist_factor"]][:, None]
    ml_d = 10 ** theta[:, IDX["log10_ml_disk"]][:, None]
    ml_b = 10 ** theta[:, IDX["log10_ml_bulge"]][:, None]
    inc_obs = np.asarray(inc_obs, dtype=float)
    inc_true = inc_obs + theta[:, IDX["delta_inc"]]
    mask = radius > 0 if mask is None else mask

    sq = lambda v: v * np.abs(v)
    # catalog baryon v^2 scales with distance, so multiply back by d_true / d_catalog
    v2 = halo_profile(theta, np.where(mask, radius * f, 1.0))["v_halo"] ** 2
    v2 = v2 + f * (ml_d * sq(v_disk) + ml_b * sq(v_bulge) + sq(v_gas))
    sin_ratio = np.sin(np.radians(inc_true)) / np.sin(np.radians(inc_obs))
    return np.where(mask, np.sqrt(np.clip(v2, 0, None)) * np.reshape(sin_ratio, (-1, 1)), 0.0)
