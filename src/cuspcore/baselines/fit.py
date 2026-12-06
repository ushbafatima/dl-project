"""classic maximum-likelihood fit of one rotation curve, the way most cusp / core papers do it.

halo parameters and both m/l ratios are free with the same lognormal m/l prior as the simulator.
distance and inclination stay fixed at the catalog values. errors come from the laplace
approximation (inverse of j^t j at the best fit), so the slope intervals are what a paper would quote.
the slope is read at 0.5 kpc in catalog radii, as a paper would, while the truth is at 0.5 true kpc.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..constants import CLASSIFY_RADIUS_KPC
from ..simulator.simulate import SimConfig
from .profiles import PROFILES, Profile

RHO_BOUNDS = (3.0, 12.0)  # log10 msun / kpc^3
RS_BOUNDS = (-1.5, 2.7)  # log10 kpc
ML_BOUNDS = (-1.5, 1.0)
RS_STARTS = (0.0, 0.7, 1.4)
_ML_DISK, _ML_BULGE = SimConfig().ml_disk_prior, SimConfig().ml_bulge_prior


def _unpack(p: np.ndarray, profile: Profile):
    k = len(profile.shape_names)
    return p[0], p[1], p[2:2 + k], p[2 + k], p[3 + k]


def model_velocity(p, profile: Profile, r, v_gas, v_disk, v_bulge) -> np.ndarray:
    log_rho, log_rs, shape, ml_d, ml_b = _unpack(p, profile)
    sq = lambda v: v * np.abs(v)
    v2 = profile.v2(log_rho, log_rs, shape, r) + 10**ml_d * sq(v_disk) + 10**ml_b * sq(v_bulge) + sq(v_gas)
    return np.sqrt(np.clip(v2, 0, None))


def _residuals(p, profile, r, v, e, v_gas, v_disk, v_bulge):
    _, _, _, ml_d, ml_b = _unpack(p, profile)
    data = (model_velocity(p, profile, r, v_gas, v_disk, v_bulge) - v) / e
    prior = [(ml_d - _ML_DISK[0]) / _ML_DISK[1], (ml_b - _ML_BULGE[0]) / _ML_BULGE[1]]
    return np.concatenate([data, prior])


def _start(profile: Profile, log_rs: float, r, v) -> np.ndarray:
    # density that makes the halo alone match the outermost point
    shape = np.array(profile.shape_init)
    unit = profile.v2(0.0, log_rs, shape, r[-1:])[0]
    log_rho = np.clip(np.log10(max(v[-1], 5.0) ** 2 / unit), *RHO_BOUNDS)
    return np.concatenate([[log_rho, log_rs], shape, [_ML_DISK[0], _ML_BULGE[0]]])


def fit_curve(profile_name: str, r, v, e, v_gas, v_disk, v_bulge, rng: np.random.Generator,
              n_samples: int = 1000) -> dict:
    """best fit, chi2 and laplace samples of the slope at the cusp / core radius for one galaxy."""
    profile = PROFILES[profile_name]
    lower = np.array([RHO_BOUNDS[0], RS_BOUNDS[0], *[b[0] for b in profile.shape_bounds], ML_BOUNDS[0], ML_BOUNDS[0]])
    upper = np.array([RHO_BOUNDS[1], RS_BOUNDS[1], *[b[1] for b in profile.shape_bounds], ML_BOUNDS[1], ML_BOUNDS[1]])
    args = (profile, r, v, e, v_gas, v_disk, v_bulge)

    best = None
    for log_rs in RS_STARTS:
        x0 = np.clip(_start(profile, log_rs, r, v), lower + 1e-6, upper - 1e-6)
        res = least_squares(_residuals, x0, bounds=(lower, upper), args=args, x_scale=1.0)
        if best is None or res.cost < best.cost:
            best = res

    cov = np.linalg.pinv(best.jac.T @ best.jac)
    cov = 0.5 * (cov + cov.T)  # pinv round-off can leave tiny negative eigenvalues
    draws = rng.multivariate_normal(best.x, cov, n_samples, method="eigh", check_valid="ignore")
    draws = np.clip(draws, lower, upper)
    shape_draws = draws[:, 2:2 + len(profile.shape_names)].T
    slope = profile.slope(CLASSIFY_RADIUS_KPC / 10 ** draws[:, 1], *shape_draws)

    chi2 = float(np.sum(((model_velocity(best.x, profile, r, v_gas, v_disk, v_bulge) - v) / e) ** 2))
    n_free = len(best.x) - (0 if np.any(v_bulge != 0) else 1)  # bulge m/l is only free with a bulge
    return {"params": best.x, "std": np.sqrt(np.clip(np.diag(cov), 0, None)), "chi2": chi2,
            "dof": max(len(r) - n_free, 1), "slope_samples": slope, "success": bool(best.success)}
