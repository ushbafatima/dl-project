"""baryonic mass models: stellar disk, optional bulge, gas disk.

stellar velocities are for m/l = 1 (sparc convention), so the total is
v^2 = v_halo^2 + y_disk v_disk^2 + y_bulge v_bulge^2 + v_gas |v_gas|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import i0e, i1e, k0e, k1e

from ..constants import G, GAS_HELIUM_FACTOR

# fits to the sparc table: log10 y = a log10 l + b, scatter in dex
RDISK_FROM_L = (0.254, -2.145, 0.22)
MHI_FROM_L = (0.544, 3.903, 0.35)


def v2_exponential_disk(r: np.ndarray, mass: np.ndarray, r_d: np.ndarray) -> np.ndarray:
    """thin exponential disk (freeman 1970), scaled bessels keep i_n k_n finite."""
    y = r / (2 * r_d)
    bessel = i0e(y) * k0e(y) - i1e(y) * k1e(y)
    return 2 * G * mass / r_d * y * y * bessel


def v2_hernquist(r: np.ndarray, mass: np.ndarray, a: np.ndarray) -> np.ndarray:
    return G * mass * r / (r + a) ** 2


def signed_sqrt(v2: np.ndarray) -> np.ndarray:
    return np.sign(v2) * np.sqrt(np.abs(v2))


@dataclass
class Baryons:
    """per-galaxy parameters, arrays of shape (b,)."""
    l_disk: np.ndarray
    r_disk: np.ndarray
    l_disk2_frac: np.ndarray
    r_disk2: np.ndarray
    l_bulge: np.ndarray
    a_bulge: np.ndarray
    m_gas: np.ndarray
    r_gas: np.ndarray
    hole_depth: np.ndarray
    r_hole: np.ndarray

    @property
    def has_bulge(self) -> np.ndarray:
        return self.l_bulge > 0

    def velocities_sq(self, r: np.ndarray):
        """v^2 of disk, bulge (m/l = 1) and gas at radii (b, m), gas v^2 can be negative."""
        col = {k: v[:, None] for k, v in self.__dict__.items()}
        v2_disk = (v2_exponential_disk(r, col["l_disk"] * (1 - col["l_disk2_frac"]), col["r_disk"])
                   + v2_exponential_disk(r, col["l_disk"] * col["l_disk2_frac"], col["r_disk2"]))
        v2_bulge = np.where(col["l_bulge"] > 0, v2_hernquist(r, col["l_bulge"], col["a_bulge"]), 0.0)
        # gas = outer exponential minus a shorter inner one, the central hole pulls outward
        r_g, r_h, depth = col["r_gas"], col["r_hole"], col["hole_depth"]
        sigma1 = col["m_gas"] / (2 * np.pi * (r_g ** 2 - depth * r_h ** 2))
        v2_gas = (v2_exponential_disk(r, 2 * np.pi * sigma1 * r_g ** 2, r_g)
                  - v2_exponential_disk(r, 2 * np.pi * depth * sigma1 * r_h ** 2, r_h))
        return v2_disk, v2_bulge, v2_gas


def _gas_scale_length(m_hi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """scale length putting sigma_hi = 1 msun/pc^2 at r_hi from the hi size-mass relation (wang et al. 2016)."""
    r_hi = 0.5 * 10 ** (0.506 * np.log10(m_hi) - 3.293 + rng.normal(0, 0.06, m_hi.size))
    target = 1e6  # msun / kpc^2
    surface = lambda rg: m_hi / (2 * np.pi * rg ** 2) * np.exp(-r_hi / rg)
    # sigma(r_hi) rises with r_g up to r_hi / 2, so bisect below that
    lo, hi = 0.02 * r_hi, 0.5 * r_hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        too_low = surface(mid) < target
        lo, hi = np.where(too_low, mid, lo), np.where(too_low, hi, mid)
    return 0.5 * (lo + hi)


def sample_baryons(rng: np.random.Generator, n: int, log_l_range=(7.0, 11.7)) -> Baryons:
    log_l = rng.uniform(*log_l_range, n)
    l_total = 10 ** log_l

    a, b, s = RDISK_FROM_L
    r_disk = 10 ** (a * log_l + b + rng.normal(0, s, n))

    p_bulge = np.where(log_l >= 10.5, 0.55, np.where(log_l >= 10.0, 0.1, 0.0))
    bulge_frac = np.where(rng.random(n) < p_bulge, rng.uniform(0.05, 0.5, n), 0.0)
    r_eff_bulge = r_disk * 10 ** rng.uniform(-1.0, -0.3, n)

    two_component = rng.random(n) < 0.5
    l_disk2_frac = np.where(two_component, rng.uniform(0.0, 0.4, n), 0.0)
    r_disk2 = r_disk * 10 ** rng.uniform(-0.5, 0.3, n)

    a, b, s = MHI_FROM_L
    m_hi = 10 ** (a * log_l + b + rng.normal(0, s, n))
    r_gas = _gas_scale_length(m_hi, rng)
    hole_depth = np.where(rng.random(n) < 0.75, rng.uniform(0.0, 1.0, n), 0.0)

    return Baryons(
        l_disk=l_total * (1 - bulge_frac), r_disk=r_disk, l_disk2_frac=l_disk2_frac, r_disk2=r_disk2,
        l_bulge=l_total * bulge_frac, a_bulge=r_eff_bulge / 1.815,
        m_gas=GAS_HELIUM_FACTOR * m_hi, r_gas=r_gas, hole_depth=hole_depth,
        r_hole=r_gas * rng.uniform(0.2, 0.6, n),
    )
