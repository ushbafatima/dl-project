"""fit a baseline profile to every galaxy of a split, in parallel over cpu cores."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .fit import fit_curve

CURVE_KEYS = ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")


def _fit_one(job: tuple) -> dict:
    profile, curve, seed, n_samples = job
    start = time.perf_counter()
    out = fit_curve(profile, *curve, np.random.default_rng(seed), n_samples)
    out["ms"] = 1000 * (time.perf_counter() - start)
    return out


def fit_split(profile: str, data: dict, n_samples: int = 1000, seed: int = 0, workers: int | None = None) -> dict:
    """stacked results: params (b, p), chi2, dof, slope_samples (s, b), ms per fit."""
    jobs = []
    for i, n in enumerate(data["n_points"]):
        curve = tuple(data[k][i, :n].astype(float) for k in CURVE_KEYS)
        jobs.append((profile, curve, [seed, i], n_samples))
    with ProcessPoolExecutor(workers) as pool:
        fits = list(pool.map(_fit_one, jobs, chunksize=16))
    return {
        "params": np.stack([f["params"] for f in fits]),
        "std": np.stack([f["std"] for f in fits]),
        "chi2": np.array([f["chi2"] for f in fits]),
        "dof": np.array([f["dof"] for f in fits]),
        "slope_samples": np.stack([f["slope_samples"] for f in fits], axis=1),
        "success": np.array([f["success"] for f in fits]),
        "ms": np.array([f["ms"] for f in fits]),
    }
