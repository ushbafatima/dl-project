"""baseline metrics in the same layout as the npe metrics.json, so compare_runs can read both."""

from __future__ import annotations

import numpy as np

from ..constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE
from ..evaluation.posterior_metrics import auc, coverage, cusp_core_metrics

STRONG_DELTA_CHI2 = 6.0  # same parameter count, so this is a delta bic of 6, "strong" evidence


def fit_report(fits: dict, slope_true: np.ndarray) -> dict:
    # gp galaxies with no physical draws have nan slopes: counted here, metrics on the rest
    ok = np.all(np.isfinite(fits["slope_samples"]), axis=0)
    s, slope_true = fits["slope_samples"][:, ok], slope_true[ok]
    median = np.median(s, axis=0)
    return {
        "n_galaxies": int(len(ok)),
        "n_without_slope": int((~ok).sum()),
        "inner_slope": {
            "coverage_68": float(coverage(s, slope_true, 0.68)),
            "coverage_95": float(coverage(s, slope_true, 0.95)),
            "rmse": float(np.sqrt(np.mean((median - slope_true) ** 2))),
            "mean_std": float(s.std(0).mean()),
            # robust width: gp slope draws have heavy tails, so the sd alone misleads (protocol 5.4)
            "median_width_68": float(np.median(np.diff(np.quantile(s, [0.16, 0.84], axis=0), axis=0))),
        },
        "cusp_core": cusp_core_metrics(s, slope_true),
        "mean_chi2_red": float(np.median(fits["chi2"] / fits["dof"])),
        "fit_failures": float(1 - fits["success"].mean()),
        "ms_per_galaxy": float(fits["ms"].mean()),
    }


def model_selection_report(chi2_nfw: np.ndarray, chi2_burkert: np.ndarray, slope_true: np.ndarray) -> dict:
    """cusp if nfw fits better than burkert, the usual comparison in the literature."""
    core, cusp = slope_true < CORE_MAX_SLOPE, slope_true > CUSP_MIN_SLOPE
    labeled = core | cusp
    delta = chi2_nfw - chi2_burkert  # positive means burkert (core) is preferred
    pred_core = delta > 0
    wrong = (pred_core != core) & labeled
    return {
        "n_galaxies": int(len(slope_true)),
        "cusp_core": {
            "accuracy": float((pred_core == core)[labeled].mean()),
            "balanced_accuracy": float(0.5 * ((pred_core & core).sum() / core.sum() + (~pred_core & cusp).sum() / cusp.sum())),
            "auc": auc(delta[labeled], core[labeled]),
            "confidently_wrong": float((wrong & (np.abs(delta) > STRONG_DELTA_CHI2))[labeled].mean()),
            "undecided": float((np.abs(delta) < 2.0)[labeled].mean()),
            "n_labeled": int(labeled.sum()),
        },
    }
