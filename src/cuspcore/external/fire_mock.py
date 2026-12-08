"""sparc-like mock rotation curves of a fire-2 galaxy, through the simulator's own observation model (protocol 9).

components come as enclosed masses on a radius grid (spherical: v^2 = G M(<r) / r). the steps mirror
simulator.simulate exactly: m/l from the prior, catalog nuisances, catalog radii from the disk scale length,
components at true radii, the sin(i) ratio, quoted errors, gaussian noise, and catalog-frame baryon curves
(v^2 / f, disk at m/l = 1). no systematics. tests/test_fire.py checks the frames against theta.model_curve.
"""

from __future__ import annotations

import numpy as np

from ..constants import G
from ..simulator.baryons import signed_sqrt
from ..simulator.observe import ObservationConfig, add_noise, sample_errors, sample_nuisance, sample_radii
from ..simulator.simulate import SimConfig
from ..simulator.theta import IDX, THETA_NAMES


def _v2(r_grid: np.ndarray, m_enc: np.ndarray, r: np.ndarray) -> np.ndarray:
    """G M(<r) / r, with ln M interpolated linearly in ln r (as halo.interp_log_grid does)."""
    log_m = np.interp(np.log(r), np.log(r_grid), np.log(np.maximum(m_enc, 1e-30)))
    return G * np.exp(log_m) / r


def mock_curves(r_grid: np.ndarray, m_dm: np.ndarray, m_star: np.ndarray, m_gas: np.ndarray, r_disk: float,
                n: int, rng: np.random.Generator, obs: ObservationConfig | None = None,
                sim: SimConfig | None = None) -> dict:
    """n noisy curves of one galaxy in the split layout. theta holds the true nuisances (m/l, distance factor,
    inclination offset); its halo entries are zero, since the fire halo is not one of our splines."""
    obs, sim = obs or ObservationConfig(), sim or SimConfig()
    log_ml_disk = rng.normal(*sim.ml_disk_prior, n)
    log_ml_bulge = rng.normal(*sim.ml_bulge_prior, n)
    nuis = sample_nuisance(rng, n, obs)
    f = nuis.dist_factor[:, None]
    r_obs, n_points, mask = sample_radii(rng, np.full(n, r_disk) / nuis.dist_factor, obs)
    r_true = np.where(mask, r_obs * f, 1.0)

    v2_dm, v2_star, v2_gas = (_v2(r_grid, m, r_true) for m in (m_dm, m_star, m_gas))
    v2_disk = v2_star / 10 ** log_ml_disk[:, None]  # light-based disk curve at m/l = 1, as sparc provides
    v2_total = v2_dm + v2_star + v2_gas
    sin_ratio = np.sin(np.radians(nuis.inc_true)) / np.sin(np.radians(nuis.inc_obs))
    v_model = np.where(mask, np.sqrt(np.clip(v2_total, 0, None)) * sin_ratio[:, None], 0.0)
    errors = sample_errors(rng, v_model, mask)
    v_obs = add_noise(rng, v_model, errors, mask, obs)

    to_catalog = lambda v2: np.where(mask, signed_sqrt(v2 / f), 0.0)
    theta = np.zeros((n, len(THETA_NAMES)))
    theta[:, IDX["log10_ml_disk"]], theta[:, IDX["log10_ml_bulge"]] = log_ml_disk, log_ml_bulge
    theta[:, IDX["log10_dist_factor"]], theta[:, IDX["delta_inc"]] = nuis.log10_dist_factor, nuis.delta_inc
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {"radius": f32(r_obs), "v_obs": f32(v_obs), "e_v_obs": f32(errors), "v_model": f32(v_model),
            "v_gas": f32(to_catalog(v2_gas)), "v_disk": f32(to_catalog(v2_disk)), "v_bulge": f32(np.zeros_like(r_obs)),
            "n_points": n_points.astype(np.int16),
            "context": f32(np.column_stack([nuis.inc_obs, nuis.inc_err, nuis.rel_dist_err])),
            "theta": f32(theta), "family": np.zeros(n, dtype=np.int8), "gamma": np.zeros(n, dtype=np.float32)}
