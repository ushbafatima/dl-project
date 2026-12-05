"""metrics on posterior samples against the true parameters of simulated galaxies."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from ..constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE, KNOTS_KPC
from ..simulator.halo import unconstrained_to_gamma
from ..simulator.theta import SLOPES, THETA_NAMES

INNER_KNOT = int(np.argmin(np.abs(KNOTS_KPC - 0.5)))  # slope at 0.5 kpc, the cusp / core radius


def inner_slope(theta: np.ndarray) -> np.ndarray:
    return unconstrained_to_gamma(theta[..., SLOPES])[..., INNER_KNOT]


def with_derived(theta: np.ndarray) -> np.ndarray:
    """theta plus the physical slopes at every knot, the quantities we report."""
    return np.concatenate([theta, unconstrained_to_gamma(theta[..., SLOPES])], axis=-1)


DERIVED_NAMES = list(THETA_NAMES) + [f"gamma_{k:g}kpc" for k in KNOTS_KPC]


def coverage(samples: np.ndarray, truth: np.ndarray, level: float) -> np.ndarray:
    """fraction of galaxies whose central `level` interval contains the truth, per parameter."""
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return ((truth >= lo) & (truth <= hi)).mean(0)


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    ranks = rankdata(score)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def cusp_core_metrics(slope_samples: np.ndarray, slope_true: np.ndarray) -> dict:
    """classes from the slope at 0.5 kpc. galaxies in the gap between the thresholds are unlabeled."""
    p_core = (slope_samples < CORE_MAX_SLOPE).mean(0)
    p_cusp = (slope_samples > CUSP_MIN_SLOPE).mean(0)
    core, cusp = slope_true < CORE_MAX_SLOPE, slope_true > CUSP_MIN_SLOPE
    labeled = core | cusp
    pred_core = p_core > p_cusp
    correct = pred_core[labeled] == core[labeled]
    p_wrong = np.where(core, p_cusp, p_core)[labeled]
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(0.5 * ((pred_core & core).sum() / core.sum() + (~pred_core & cusp).sum() / cusp.sum())),
        "auc": auc((p_core - p_cusp)[labeled], core[labeled]),
        "confidently_wrong": float((p_wrong > 0.95).mean()),  # wrong class with > 95% posterior mass
        "undecided": float(((p_core < 0.5) & (p_cusp < 0.5))[labeled].mean()),
        "n_labeled": int(labeled.sum()),
    }


def posterior_metrics(samples: np.ndarray, truth: np.ndarray, log_prob: np.ndarray | None = None) -> dict:
    """samples (n, b, d) and truth (b, d) of physical theta."""
    s, t = with_derived(samples), with_derived(truth)
    median, std = np.median(s, axis=0), s.std(0)
    per_param = {
        name: {"coverage_68": float(c68), "coverage_95": float(c95), "rmse": float(r), "mean_std": float(sd)}
        for name, c68, c95, r, sd in zip(DERIVED_NAMES, coverage(s, t, 0.68), coverage(s, t, 0.95),
                                         np.sqrt(((median - t) ** 2).mean(0)), std.mean(0))
    }
    out = {
        "n_galaxies": int(truth.shape[0]),
        "mean_coverage_68": float(np.mean([p["coverage_68"] for p in per_param.values()])),
        "mean_coverage_95": float(np.mean([p["coverage_95"] for p in per_param.values()])),
        "inner_slope": per_param[f"gamma_{KNOTS_KPC[INNER_KNOT]:g}kpc"],
        "cusp_core": cusp_core_metrics(inner_slope(samples), inner_slope(truth)),
        "per_parameter": per_param,
    }
    if log_prob is not None:
        out["mean_log_prob"] = float(np.mean(log_prob))
    return out
