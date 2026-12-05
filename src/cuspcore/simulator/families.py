"""halo families that generate realistic slope profiles.

each family is defined up to an amplitude, log_density returns ln(rho / amplitude).
the amplitude is set later by matching the enclosed mass at a reference radius.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from .cosmology import nfw_mass_shape, r200_from_m200


class Family(IntEnum):
    RANDOM_SPLINE = 0
    NFW = 1
    EINASTO = 2
    BURKERT = 3
    PSEUDO_ISOTHERMAL = 4
    CORE_NFW = 5
    DC14 = 6  # held out, never in training


TRAINING_FAMILIES = (Family.RANDOM_SPLINE, Family.NFW, Family.EINASTO, Family.BURKERT,
                     Family.PSEUDO_ISOTHERMAL, Family.CORE_NFW)

# smaller cores are unresolved by any rotation curve and act like cusps
MIN_CORE_KPC = 0.3


def log_density(family: Family, r: np.ndarray, p: dict) -> np.ndarray:
    """ln(rho / amplitude) at radii (b, m), params are (b,) arrays."""
    col = {k: np.asarray(v)[:, None] for k, v in p.items()}
    if family == Family.NFW:
        x = r / col["r_s"]
        return -np.log(x) - 2 * np.log1p(x)
    if family == Family.EINASTO:
        x = r / col["r_s"]
        return -(2 / col["alpha"]) * (x ** col["alpha"] - 1)
    if family == Family.BURKERT:
        x = r / col["r_core"]
        return -np.log1p(x) - np.log1p(x * x)
    if family == Family.PSEUDO_ISOTHERMAL:
        x = r / col["r_core"]
        return -np.log1p(x * x)
    if family == Family.CORE_NFW:
        return _core_nfw_log_density(r, col["r_s"], col["r_core"], col["n"])
    if family == Family.DC14:
        x = r / col["r_s"]
        a, b, g = col["alpha"], col["beta"], col["gamma"]
        return -g * np.log(x) - ((b - g) / a) * np.log1p(x ** a)
    raise ValueError(f"no analytic shape for {family!r}")


def _core_nfw_log_density(r, r_s, r_core, n):
    # read et al. 2016: m(<r) = m_nfw(<r) f^n with f = tanh(r / r_c)
    x = r / r_s
    rho_nfw = 1 / (x * (1 + x) ** 2)
    m_nfw = 4 * np.pi * r_s ** 3 * nfw_mass_shape(x)
    f = np.tanh(r / r_core)
    rho = f ** n * rho_nfw + n * f ** (n - 1) * (1 - f * f) * m_nfw / (4 * np.pi * r * r * r_core)
    return np.log(rho)


def dc14_shape(log_mstar_over_mhalo: np.ndarray):
    """alpha, beta, gamma (di cintio et al. 2014) and concentration boost (katz et al. 2017)."""
    x = np.clip(log_mstar_over_mhalo, -4.1, -1.3)
    alpha = 2.94 - np.log10((10 ** (x + 2.33)) ** -1.08 + (10 ** (x + 2.33)) ** 2.29)
    beta = 4.23 + 1.34 * x + 0.26 * x * x
    gamma = -0.06 + np.log10((10 ** (x + 2.56)) ** -0.68 + 10 ** (x + 2.56))
    c_boost = 1 + 0.00003 * np.exp(3.4 * (x + 4.5))
    return alpha, beta, gamma, c_boost


def sample_shape_params(family: Family, rng: np.random.Generator, m200, c200, r_disk, m_star) -> dict:
    n = len(m200)
    r_s = r200_from_m200(m200) / c200
    u = lambda lo, hi: rng.uniform(lo, hi, n)
    if family == Family.NFW:
        return {"r_s": r_s}
    if family == Family.EINASTO:
        return {"r_s": r_s, "alpha": u(0.10, 0.35)}
    if family == Family.BURKERT:
        return {"r_core": np.maximum(r_s * 10 ** u(-1.3, 0.2), MIN_CORE_KPC)}
    if family == Family.PSEUDO_ISOTHERMAL:
        return {"r_core": np.maximum(r_s * 10 ** u(-1.8, -0.3), MIN_CORE_KPC)}
    if family == Family.CORE_NFW:
        # r_c = eta r_half, eta = 1.75, r_half = 1.678 r_d for an exponential disk
        return {"r_s": r_s, "r_core": 1.75 * 1.678 * r_disk * 10 ** u(-0.3, 0.3), "n": u(0.0, 1.0)}
    if family == Family.DC14:
        alpha, beta, gamma, c_boost = dc14_shape(np.log10(m_star / m200))
        r_m2 = r200_from_m200(m200) / (c200 * c_boost)
        return {"r_s": r_m2 / ((2 - gamma) / (beta - 2)) ** (1 / alpha),
                "alpha": alpha, "beta": beta, "gamma": gamma}
    raise ValueError(f"no shape parameters for {family!r}")


def sample_random_spline_slopes(rng: np.random.Generator, n: int, n_knots: int) -> np.ndarray:
    """random monotone slopes, dirichlet increments set how gradual the transition is."""
    inner = rng.uniform(0.0, 1.6, n)
    outer = rng.uniform(np.maximum(inner + 0.2, 1.5), 3.5)
    concentration = 10 ** rng.uniform(-0.5, 0.5, n)
    weights = rng.gamma(concentration[:, None], size=(n, n_knots - 1))
    weights /= weights.sum(axis=1, keepdims=True)
    cumulative = np.concatenate([np.zeros((n, 1)), np.cumsum(weights, axis=1)], axis=1)
    return inner[:, None] + (outer - inner)[:, None] * cumulative
