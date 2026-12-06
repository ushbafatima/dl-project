"""all metrics for one split from cached samples: accuracy, calibration, predictive checks, speed."""

from __future__ import annotations

import numpy as np

from .calibration import coverage_curve, coverage_error, sbc_ranks, sbc_summary, tarp
from .posterior_metrics import DERIVED_NAMES, posterior_metrics, with_derived
from .predictive import predictive_curves, predictive_metrics

TEST_SPLITS = ("test", "test_dc14", "test_exact", "test_inner_bias", "test_noncircular")


def split_report(result: dict, data: dict, stats: dict, seed: int = 0, n_predictive: int = 500) -> dict:
    rng = np.random.default_rng(seed)
    samples, truth = result["samples"].astype(float), result["truth"]
    report = posterior_metrics(samples, truth, result.get("log_prob"))
    report["ms_per_galaxy"] = float(result["ms_per_galaxy"])

    ranks = sbc_ranks(with_derived(samples), with_derived(truth), rng)
    sbc = sbc_summary(ranks)
    curve = coverage_curve(ranks)
    report["calibration"] = {
        "coverage_curve": coverage_error(curve),
        "sbc_max_ks": float(max(sbc["ks"])),
        "sbc_worst_parameter": DERIVED_NAMES[int(np.argmax(sbc["ks"]))],
        "sbc_ks": dict(zip(DERIVED_NAMES, np.round(sbc["ks"], 4).tolist())),
    }
    mean, std = np.asarray(stats["theta_mean"]), np.asarray(stats["theta_std"])
    ecp, tarp_area = tarp((samples - mean) / std, (truth - mean) / std, rng)
    report["calibration"]["tarp_area"] = tarp_area

    k = min(n_predictive, truth.shape[0])
    subset = {key: v[:k] for key, v in data.items()}
    report["predictive"] = predictive_metrics(predictive_curves(samples[:, :k], subset, 100), subset, rng)
    return report, {"ranks": ranks, "coverage_curve": curve, "tarp_ecp": ecp}
