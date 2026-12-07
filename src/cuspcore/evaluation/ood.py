"""out-of-distribution flags for real galaxies, the exact definitions of protocol section 8.

quantities measured from the curve are compared with the min to max of the train split (edges
included). catalog values the simulator draws from a fixed box are compared with that box, since real
catalogs round to the box edges, which a finite train sample never hits exactly. inclinations below the
simulator's lower edge are flagged; 89 to 90 deg is not (sin(i) differs by under 0.02%). the posterior
predictive flag (p < 0.01) needs the posterior and is added by the caller.
"""

from __future__ import annotations

import numpy as np

from ..simulator.observe import ObservationConfig

PPC_FLAG_P = 0.01


def curve_quantities(data: dict) -> dict[str, np.ndarray]:
    mask = np.asarray(data["radius"]) > 0
    r = np.where(mask, data["radius"], np.nan).astype(float)
    v = np.where(mask, np.abs(data["v_obs"]), np.nan).astype(float)
    e = np.where(mask, data["e_v_obs"], np.nan).astype(float)
    return {"n_points": mask.sum(1).astype(float), "first_radius": np.nanmin(r, 1), "last_radius": np.nanmax(r, 1),
            "v_max": np.nanmax(v, 1), "median_rel_err": np.nanmedian(e / np.maximum(v, 1e-9), 1)}


def training_ranges(train: dict) -> dict[str, tuple[float, float]]:
    return {k: (float(q.min()), float(q.max())) for k, q in curve_quantities(train).items()}


def ood_flags(data: dict, ranges: dict[str, tuple[float, float]],
              obs: ObservationConfig | None = None) -> dict[str, np.ndarray]:
    """one boolean array per reason; a galaxy is out of distribution if any is true."""
    obs = obs or ObservationConfig()
    outside = lambda x, lo, hi: (x < lo) | (x > hi)
    flags = {k: outside(q, *ranges[k]) for k, q in curve_quantities(data).items()}
    inc, inc_err, rel_dist_err = np.asarray(data["context"], dtype=float).T
    flags["inc_err"] = outside(inc_err, *obs.inclination_error_range)
    flags["rel_dist_err"] = outside(rel_dist_err, *obs.distance_error_range)
    flags["inclination"] = inc < obs.inclination_range[0]
    return flags
