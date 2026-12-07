"""posterior predictive checks: does the inferred posterior reproduce the observed curve?"""

from __future__ import annotations

import numpy as np

from ..simulator.theta import model_curve


def predictive_curves(samples: np.ndarray, data: dict, n_draws: int = 200) -> np.ndarray:
    """noiseless model curves for the first n_draws samples, shape (n_draws, b, m)."""
    keys = ("radius", "v_gas", "v_disk", "v_bulge")
    inputs = [np.asarray(data[k], dtype=float) for k in keys]
    inc = np.asarray(data["context"][:, 0], dtype=float)
    return np.stack([model_curve(samples[j], *inputs, inc) for j in range(min(n_draws, len(samples)))])


def predictive_pvalues(curves: np.ndarray, data: dict, rng: np.random.Generator) -> np.ndarray:
    """per-galaxy posterior predictive p-value with the curve chi^2 as discrepancy: the fraction of
    posterior draws whose replicated data fit them at least as badly as the observed data. small p means
    the posterior cannot reproduce the curve. curves (d, b, m) from predictive_curves."""
    mask = np.asarray(data["radius"]) > 0
    v, e = np.asarray(data["v_obs"], dtype=float), np.where(mask, np.asarray(data["e_v_obs"], dtype=float), 1.0)
    chi2_obs = np.where(mask, ((v - curves) / e) ** 2, 0.0).sum(-1)
    chi2_rep = np.where(mask, rng.normal(size=curves.shape) ** 2, 0.0).sum(-1)  # replicated noise around each draw
    return (chi2_rep >= chi2_obs).mean(0)


def predictive_metrics(curves: np.ndarray, data: dict, rng: np.random.Generator) -> dict:
    """median-curve chi^2 per point, and how often observed points fall inside the 68% / 95%
    predictive intervals (model plus measurement noise)."""
    mask = np.asarray(data["radius"]) > 0
    v, e = np.asarray(data["v_obs"], dtype=float), np.asarray(data["e_v_obs"], dtype=float)
    # several noise draws per posterior draw so the predictive quantiles are well resolved
    reps = max(1, 200 // len(curves))
    noisy = (curves[:, None] + rng.normal(size=(len(curves), reps) + curves.shape[1:]) * e).reshape(-1, *curves.shape[1:])
    lo68, hi68, lo95, hi95 = np.quantile(noisy, [0.16, 0.84, 0.025, 0.975], axis=0)
    median = np.median(curves, axis=0)
    chi2 = np.where(mask, ((v - median) / np.where(mask, e, 1.0)) ** 2, 0.0)
    per_galaxy = chi2.sum(1) / mask.sum(1)
    inside = lambda lo, hi: float(((v >= lo) & (v <= hi))[mask].mean())
    return {
        "median_chi2_per_point": float(np.median(per_galaxy)),
        "frac_galaxies_chi2_above_2": float((per_galaxy > 2).mean()),
        "points_in_68": inside(lo68, hi68),
        "points_in_95": inside(lo95, hi95),
    }
