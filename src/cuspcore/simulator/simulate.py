"""end-to-end simulator: parameters to a noisy sparc-like rotation curve.

order: baryons and m/l, halo (mass, family shape, normalization), catalog nuisances,
radii, velocities, errors, noise and optional systematics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import halo
from .baryons import sample_baryons, signed_sqrt
from .halo_prior import HaloPrior, sample_halos
from .observe import ObservationConfig, add_noise, sample_errors, sample_nuisance, sample_radii
from .systematics import apply_systematics

V_OBS_MAX = 450.0  # km/s, fastest sparc rotator is 383


@dataclass
class SimConfig:
    log_l_range: tuple[float, float] = (7.0, 11.7)
    ml_disk_prior: tuple[float, float] = (np.log10(0.5), 0.2)  # log10 mean, dex
    ml_bulge_prior: tuple[float, float] = (np.log10(0.7), 0.2)
    halo: HaloPrior = field(default_factory=HaloPrior)
    observation: ObservationConfig = field(default_factory=ObservationConfig)


def simulate(n: int, rng: np.random.Generator, cfg: SimConfig | None = None) -> dict[str, np.ndarray]:
    """n valid galaxies, rare unphysical draws (v^2 <= 0 or too fast) are redrawn."""
    cfg = cfg or SimConfig()
    parts, have = [], 0
    while have < n:
        batch = _simulate_batch(int(1.2 * (n - have)) + 16, rng, cfg)
        parts.append(batch)
        have += len(batch["n_points"])
    return {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}


def _simulate_batch(n: int, rng: np.random.Generator, cfg: SimConfig) -> dict[str, np.ndarray]:
    bary = sample_baryons(rng, n, cfg.log_l_range)
    log_ml_disk = rng.normal(*cfg.ml_disk_prior, n)
    log_ml_bulge = rng.normal(*cfg.ml_bulge_prior, n)
    m_star = 10 ** log_ml_disk * bary.l_disk + 10 ** log_ml_bulge * bary.l_bulge
    halos = sample_halos(rng, cfg.halo, m_star, bary.r_disk)

    obs = cfg.observation
    nuis = sample_nuisance(rng, n, obs)
    f_dist = nuis.dist_factor[:, None]
    r_obs, n_points, mask = sample_radii(rng, bary.r_disk / nuis.dist_factor, obs)
    r_true = np.where(mask, r_obs * f_dist, 1.0)

    v2_disk, v2_bulge, v2_gas = bary.velocities_sq(r_true)
    v2_total = (halo.circular_velocity_sq(halos.log_rho, r_true) + 10 ** log_ml_disk[:, None] * v2_disk
                + 10 ** log_ml_bulge[:, None] * v2_bulge + v2_gas)

    sin_ratio = np.sin(np.radians(nuis.inc_true)) / np.sin(np.radians(nuis.inc_obs))
    v_model = np.sqrt(np.clip(v2_total, 0, None)) * sin_ratio[:, None]
    v_model = apply_systematics(rng, v_model, r_obs, mask, obs)
    errors = sample_errors(rng, v_model, mask)
    v_obs = add_noise(rng, v_model, errors, mask, obs)
    valid = np.all((v2_total > 1.0) | ~mask, axis=1) & (np.max(np.where(mask, v_obs, 0.0), axis=1) < V_OBS_MAX)

    # catalog-frame baryon curves: component v^2 scales as l / r, i.e. with distance
    to_catalog = lambda v2: np.where(mask, signed_sqrt(v2 / f_dist), 0.0)
    theta = np.column_stack([
        halos.log10_rho_1kpc, halo.gamma_to_unconstrained(halos.gamma), log_ml_disk, log_ml_bulge,
        nuis.log10_dist_factor, nuis.delta_inc,
    ])
    out = {
        "radius": r_obs, "v_obs": v_obs, "e_v_obs": errors, "v_model": v_model,
        "v_gas": to_catalog(v2_gas), "v_disk": to_catalog(v2_disk), "v_bulge": to_catalog(v2_bulge),
        "n_points": n_points.astype(np.int16),
        "context": np.column_stack([nuis.inc_obs, nuis.inc_err, nuis.rel_dist_err]),
        "theta": theta, "gamma": halos.gamma, "family": halos.family.astype(np.int8),
        "log10_m200": np.log10(halos.m200), "c200": halos.c200, "log10_mstar": np.log10(m_star),
        "r_disk": bary.r_disk, "has_bulge": bary.has_bulge,
    }
    return {k: (v[valid].astype(np.float32) if v.dtype == np.float64 else v[valid]) for k, v in out.items()}
