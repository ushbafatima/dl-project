"""cosmological scaling relations for halos at z = 0."""

from __future__ import annotations

import numpy as np

from ..constants import DELTA_VIR, H, RHO_CRIT


def r200_from_m200(m200: np.ndarray) -> np.ndarray:
    return (3 * m200 / (4 * np.pi * DELTA_VIR * RHO_CRIT)) ** (1 / 3)


def concentration_dutton_maccio(m200: np.ndarray) -> np.ndarray:
    """median nfw c200 (dutton & maccio 2014, planck)."""
    return 10 ** (0.905 - 0.101 * np.log10(m200 / (1e12 / H)))


def stellar_mass_moster(m200: np.ndarray) -> np.ndarray:
    """median stellar mass at fixed halo mass (moster, naab & white 2013)."""
    n, log_m1, beta, gamma = 0.0351, 11.59, 1.376, 0.608
    x = m200 / 10 ** log_m1
    return m200 * 2 * n / (x ** -beta + x ** gamma)


_LOG_MH_TABLE = np.linspace(8.0, 15.5, 2000)
_LOG_MSTAR_TABLE = np.log10(stellar_mass_moster(10 ** _LOG_MH_TABLE))


def halo_mass_from_stellar(m_star: np.ndarray) -> np.ndarray:
    return 10 ** np.interp(np.log10(m_star), _LOG_MSTAR_TABLE, _LOG_MH_TABLE)


def nfw_mass_shape(x: np.ndarray) -> np.ndarray:
    return np.log1p(x) - x / (1 + x)
