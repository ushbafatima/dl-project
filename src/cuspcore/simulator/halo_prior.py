"""prior over halos: mass from abundance matching, shape from a family, mass-matched normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import KNOTS_KPC, N_KNOTS
from . import halo
from .cosmology import concentration_dutton_maccio, halo_mass_from_stellar, nfw_mass_shape, r200_from_m200
from .families import TRAINING_FAMILIES, Family, log_density, sample_random_spline_slopes, sample_shape_params


@dataclass
class HaloPrior:
    families: tuple[Family, ...] = TRAINING_FAMILIES
    family_weights: tuple[float, ...] = (0.35, 0.13, 0.13, 0.13, 0.13, 0.13)
    # true: analytic family profile instead of its spline fit, tests what the spline misses
    exact_family_profiles: bool = False
    # log m200 = moster(m*) + a + b (log m* - 10.5). moster overpredicts dwarf halo masses for
    # rotation curve disks (cf. posti et al. 2019), (a, b) set by a prior predictive check
    # on the sparc population baryon fraction at r_last
    mass_correction: tuple[float, float] = (0.1, 0.3)
    mass_scatter: float = 0.35  # dex
    concentration_scatter: float = 0.15  # dex
    normalization_scatter: float = 0.2  # dex in m(<r_match)


@dataclass
class Halos:
    family: np.ndarray
    gamma: np.ndarray  # (b, k) slope knots
    log_rho: np.ndarray  # (b, g) on halo.R_GRID
    m200: np.ndarray
    c200: np.ndarray

    @property
    def log10_rho_1kpc(self) -> np.ndarray:
        return self.log_rho[:, halo.NORM_INDEX] / np.log(10)


def sample_halos(rng: np.random.Generator, prior: HaloPrior, m_star, r_disk) -> Halos:
    n = m_star.size
    a, b = prior.mass_correction
    log_offset = a + b * (np.log10(m_star) - 10.5) + rng.normal(0, prior.mass_scatter, n)
    m200 = np.clip(halo_mass_from_stellar(m_star) * 10 ** log_offset, 10 ** 9.5, 10 ** 14)
    c200 = concentration_dutton_maccio(m200) * 10 ** rng.normal(0, prior.concentration_scatter, n)

    weights = np.asarray(prior.family_weights) / np.sum(prior.family_weights)
    family = np.asarray(prior.families)[rng.choice(len(prior.families), size=n, p=weights)]
    gamma, log_rho = _shapes(rng, prior, family, m200, c200, r_disk, m_star)

    # amplitude: m(<5 r_d) of the reference nfw halo, with scatter
    r_match = np.clip(5 * r_disk, 1.0, 50.0)
    m_target = m200 * nfw_mass_shape(r_match * c200 / r200_from_m200(m200)) / nfw_mass_shape(c200)
    m_target *= 10 ** rng.normal(0, prior.normalization_scatter, n)
    m_shape = halo.enclosed_mass_at(log_rho, r_match[:, None])[:, 0]
    log_rho = log_rho + np.log(m_target / m_shape)[:, None]
    return Halos(family, gamma, log_rho, m200, c200)


def _shapes(rng, prior: HaloPrior, family, m200, c200, r_disk, m_star):
    # slope knots and unnormalized ln(rho) on the grid, family by family
    n = family.size
    gamma = np.zeros((n, N_KNOTS))
    log_rho = np.zeros((n, halo.R_GRID.size))
    for fam in map(Family, np.unique(family)):
        idx = np.flatnonzero(family == fam)
        if fam == Family.RANDOM_SPLINE:
            gamma[idx] = halo.project_to_valid(sample_random_spline_slopes(rng, idx.size, N_KNOTS))
            log_rho[idx] = halo.spline_log_density(gamma[idx], np.zeros(idx.size))
            continue
        params = sample_shape_params(fam, rng, m200[idx], c200[idx], r_disk[idx], m_star[idx])
        shape = lambda r: log_density(fam, np.broadcast_to(r, (idx.size, r.shape[-1])), params)
        gamma[idx] = halo.project_to_valid(halo.slopes_from_log_density(shape, KNOTS_KPC))
        if prior.exact_family_profiles:
            log_rho[idx] = shape(halo.R_GRID)
        else:
            log_rho[idx] = halo.spline_log_density(gamma[idx], np.zeros(idx.size))
    return gamma, log_rho
