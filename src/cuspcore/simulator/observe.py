"""observation model: catalog nuisances, radial sampling, errors and noise.

distributions follow sparc summary statistics. catalog values (inclination, its error,
relative distance error) are uniform over the sparc range so all of it is covered evenly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# fitted to sparc: log10 n_points, log10(r_last / r_d), log10(error level / median v)
LOG_N_POINTS = (1.15, 0.29)
LOG_EXTENT = (0.757, 0.266)
LOG_ERROR_LEVEL = (-1.30, 0.32)
ERROR_POINT_SCATTER = 0.25  # dex
ERROR_FLOOR = 0.3  # km/s
FIRST_POINT_OFFSETS = np.array([0.5, 1.0, 1.5, 2.0])  # r_1 / spacing
FIRST_POINT_PROBS = np.array([0.3, 0.5, 0.1, 0.1])


@dataclass
class ObservationConfig:
    n_max: int = 120
    min_points: int = 4
    inclination_range: tuple[float, float] = (25.0, 89.0)
    inclination_error_range: tuple[float, float] = (1.0, 10.0)
    distance_error_range: tuple[float, float] = (0.02, 0.32)
    sampling_probs: tuple[float, float, float] = (0.55, 0.25, 0.20)  # uniform, hybrid, irregular
    # systematics: chance each one hits a galaxy, 0 means the clean simulator
    p_inner_bias: float = 0.0
    inner_bias_max: float = 0.3
    p_noncircular: float = 0.0
    noncircular_max_kms: float = 6.0
    error_misestimate_dex: float = 0.0


@dataclass
class Nuisance:
    inc_obs: np.ndarray  # deg, catalog
    inc_err: np.ndarray  # deg, catalog
    rel_dist_err: np.ndarray  # catalog e_d / d
    inc_true: np.ndarray
    log10_dist_factor: np.ndarray  # log10(d_true / d_catalog)

    @property
    def delta_inc(self) -> np.ndarray:
        return self.inc_true - self.inc_obs

    @property
    def dist_factor(self) -> np.ndarray:
        return 10 ** self.log10_dist_factor


def sample_nuisance(rng: np.random.Generator, n: int, cfg: ObservationConfig) -> Nuisance:
    """gaussian prior on the true value centred on the catalog value (as in published sparc fits)."""
    inc_obs = rng.uniform(*cfg.inclination_range, n)
    inc_err = rng.uniform(*cfg.inclination_error_range, n)
    rel_err = rng.uniform(*cfg.distance_error_range, n)
    inc_true = inc_obs + rng.normal(0, 1, n) * inc_err
    inc_true = np.where(inc_true > 90, 180 - inc_true, inc_true)  # sin(i) is symmetric about 90
    inc_true = np.clip(inc_true, 5.0, 90.0)
    log10_f = rng.normal(0, 1, n) * rel_err / np.log(10)
    return Nuisance(inc_obs, inc_err, rel_err, inc_true, log10_f)


def sample_radii(rng: np.random.Generator, r_disk_obs: np.ndarray, cfg: ObservationConfig):
    """catalog-frame radii (b, n_max), point counts and mask.
    layouts: uniform, hybrid (fine inner h-alpha plus coarse hi) and irregular."""
    n = r_disk_obs.size
    n_points = np.clip(np.round(10 ** rng.normal(*LOG_N_POINTS, n)), cfg.min_points, cfg.n_max).astype(int)
    r_last = r_disk_obs * 10 ** rng.normal(*LOG_EXTENT, n)

    layout = rng.choice(3, size=n, p=cfg.sampling_probs)
    k = np.arange(cfg.n_max)[None, :]
    spacing = 10 ** rng.normal(0, 0.003, (n, cfg.n_max))
    n_inner = np.round(n_points * rng.uniform(0.3, 0.7, n))[:, None]
    ratio = 10 ** rng.uniform(-1.0, -0.3, n)[:, None]
    spacing = np.where((layout[:, None] == 1) & (k < n_inner), spacing * ratio, spacing)
    spacing = np.where(layout[:, None] == 2, spacing * 10 ** rng.normal(0, 0.25, (n, cfg.n_max)), spacing)

    offset = rng.choice(FIRST_POINT_OFFSETS, size=n, p=FIRST_POINT_PROBS)
    positions = np.cumsum(spacing, axis=1) - spacing[:, :1] * (1 - offset[:, None])
    last = np.take_along_axis(positions, (n_points - 1)[:, None], 1)
    radii = positions * (r_last[:, None] / last)
    mask = k < n_points[:, None]
    return np.where(mask, radii, 0.0), n_points, mask


def sample_errors(rng: np.random.Generator, v_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """quoted errors, roughly constant in km/s within a galaxy like sparc."""
    n = v_obs.shape[0]
    v_ref = np.nanmedian(np.where(mask, np.abs(v_obs), np.nan), axis=1)
    level = v_ref * 10 ** rng.normal(*LOG_ERROR_LEVEL, n)
    errors = level[:, None] * 10 ** rng.normal(0, ERROR_POINT_SCATTER, v_obs.shape)
    return np.where(mask, np.maximum(errors, ERROR_FLOOR), 0.0)


def add_noise(rng: np.random.Generator, v: np.ndarray, errors: np.ndarray, mask: np.ndarray,
              cfg: ObservationConfig) -> np.ndarray:
    sigma = errors
    if cfg.error_misestimate_dex > 0:
        sigma = errors * 10 ** rng.normal(0, cfg.error_misestimate_dex, errors.shape)
    return np.where(mask, v + rng.normal(0, 1, v.shape) * sigma, 0.0)
