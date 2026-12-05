"""calibration diagnostics: sbc ranks, coverage at every credible level, and tarp.

sbc (talts et al. 2018): for a calibrated posterior the rank of the truth among the samples is
uniform. the central interval at level a contains the truth exactly when the normalized rank
is within a / 2 of 0.5, so the full coverage curve follows from the same ranks.
tarp (lemos et al. 2023): a joint test over all parameters at once, using distances to random
reference points, which catches miscalibration that per-parameter tests can miss.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chisquare, kstest

LEVELS = np.linspace(0.0, 1.0, 51)


def sbc_ranks(samples: np.ndarray, truth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """normalized ranks in [0, 1], shape (b, d). ties are broken at random."""
    below = (samples < truth).sum(0)
    ties = (samples == truth).sum(0)
    return (below + rng.uniform(0, 1, below.shape) * (ties + 1)) / (samples.shape[0] + 1)


def sbc_summary(ranks: np.ndarray, bins: int = 20) -> dict:
    """per-parameter ks distance from uniform and chi^2 p-value of the rank histogram."""
    hist = lambda u: np.histogram(u, bins=bins, range=(0, 1))[0]
    return {
        "ks": [float(kstest(u, "uniform").statistic) for u in ranks.T],
        "chi2_p": [float(chisquare(hist(u)).pvalue) for u in ranks.T],
    }


def coverage_curve(ranks: np.ndarray, levels: np.ndarray = LEVELS) -> np.ndarray:
    """empirical coverage of central intervals, shape (levels, d)."""
    dist = np.abs(ranks - 0.5)
    return (dist[None] <= levels[:, None, None] / 2).mean(1)


def coverage_error(curve: np.ndarray, levels: np.ndarray = LEVELS) -> dict:
    """mean absolute gap to the diagonal and the worst overconfidence (coverage below nominal)."""
    gap = curve - levels[:, None]
    return {"mean_abs_error": float(np.abs(gap).mean()), "max_overconfidence": float(max(0.0, -gap.min()))}


def tarp(samples: np.ndarray, truth: np.ndarray, rng: np.random.Generator, levels: np.ndarray = LEVELS):
    """expected coverage probability curve and its area to the diagonal. inputs should be
    standardized so every parameter counts equally in the distance."""
    lo, hi = truth.min(0), truth.max(0)
    ref = rng.uniform(lo, hi, truth.shape)
    d_samples = np.linalg.norm(samples - ref[None], axis=-1)
    d_truth = np.linalg.norm(truth - ref, axis=-1)
    f = (d_samples < d_truth[None]).mean(0)
    ecp = (f[None] < levels[:, None]).mean(1)
    return ecp, float(np.trapezoid(np.abs(ecp - levels), levels))
