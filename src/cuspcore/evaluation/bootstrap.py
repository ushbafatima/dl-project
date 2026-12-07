"""bootstrap intervals for the inner-slope metrics, and paired differences between two methods.

everything starts from per-galaxy quantities, so the network (cached samples) and the baselines
(slope draws in fits_<split>.npz) are treated the same way. definitions match posterior_metrics:
central intervals, rmse of the posterior median, cusp / core from the slope at 0.5 kpc with the gap
between the thresholds unlabeled. a paired comparison resamples the same galaxies for both methods.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE
from .posterior_metrics import auc, inner_slope
from .sampling import cache_path, load_samples

METRICS = ("coverage_68", "coverage_95", "rmse", "auc", "accuracy", "confidently_wrong", "median_log_prob")


def per_galaxy(slope_samples: np.ndarray, slope_true: np.ndarray, log_prob: np.ndarray | None = None) -> dict:
    """slope draws (s, b) and true slopes (b,) to per-galaxy arrays."""
    lo68, hi68, lo95, hi95 = np.quantile(slope_samples, [0.16, 0.84, 0.025, 0.975], axis=0)
    p_core = (slope_samples < CORE_MAX_SLOPE).mean(0)
    p_cusp = (slope_samples > CUSP_MIN_SLOPE).mean(0)
    core, cusp = slope_true < CORE_MAX_SLOPE, slope_true > CUSP_MIN_SLOPE
    out = {
        "in68": (slope_true >= lo68) & (slope_true <= hi68),
        "in95": (slope_true >= lo95) & (slope_true <= hi95),
        "sq_err": (np.median(slope_samples, axis=0) - slope_true) ** 2,
        "score": p_core - p_cusp, "core": core, "labeled": core | cusp,
        "wrong95": np.where(core, p_cusp, p_core) > 0.95,
    }
    if log_prob is not None:
        out["log_prob"] = np.full(len(slope_true), np.nan)
        out["log_prob"][: len(log_prob)] = log_prob
    return out


def summary(per: dict, idx: np.ndarray | None = None) -> dict:
    idx = np.arange(len(per["in68"])) if idx is None else idx
    p = {k: v[idx] for k, v in per.items()}
    lab = p["labeled"]
    pred_core = p["score"] > 0
    out = {
        "coverage_68": float(p["in68"].mean()), "coverage_95": float(p["in95"].mean()),
        "rmse": float(np.sqrt(p["sq_err"].mean())),
        "auc": auc(p["score"][lab], p["core"][lab]),
        "accuracy": float((pred_core == p["core"])[lab].mean()),
        "confidently_wrong": float(p["wrong95"][lab].mean()),
    }
    if "log_prob" in p and np.isfinite(p["log_prob"]).any():
        out["median_log_prob"] = float(np.nanmedian(p["log_prob"]))
    return out


def _intervals(draws: list[dict], point: dict) -> dict:
    return {m: {"value": point[m], "lo": float(np.percentile([d[m] for d in draws], 2.5)),
                "hi": float(np.percentile([d[m] for d in draws], 97.5))} for m in point}


def bootstrap(per: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """point value and 95% percentile interval of every metric, resampling galaxies."""
    rng = np.random.default_rng(seed)
    n = len(per["in68"])
    return _intervals([summary(per, rng.integers(0, n, n)) for _ in range(n_boot)], summary(per))


def paired(per_a: dict, per_b: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """a minus b on the same galaxies, with a 95% interval; significant if the interval excludes zero."""
    n = len(per_a["in68"])
    if len(per_b["in68"]) != n:
        raise ValueError("paired comparison needs the same galaxies")
    rng = np.random.default_rng(seed)
    diff = lambda idx: {m: v - summary(per_b, idx)[m] for m, v in summary(per_a, idx).items()
                        if m in summary(per_b, idx)}
    out = _intervals([diff(rng.integers(0, n, n)) for _ in range(n_boot)], diff(np.arange(n)))
    for v in out.values():
        v["significant"] = bool(v["lo"] > 0 or v["hi"] < 0)
    return out


def load_npe(run_dir: Path, split: str) -> dict:
    r = load_samples(cache_path(run_dir, split))
    return per_galaxy(inner_slope(r["samples"]), inner_slope(r["truth"]), r.get("log_prob"))


def load_fits(run_dir: Path, split: str) -> dict:
    with np.load(Path(run_dir) / f"fits_{split}.npz") as z:
        return per_galaxy(z["slope_samples"].astype(float), z["slope_true"])


def load_slopes(run_dir: Path, split: str) -> dict:
    """network run evaluated elsewhere: slopes/<split>.npz written by scripts/eval_bundle.py."""
    with np.load(Path(run_dir) / "slopes" / f"{split}.npz") as z:
        return per_galaxy(z["slope_samples"].astype(float), z["slope_true"], z["log_prob"])


def load_any(run_dir: Path, split: str, n_galaxies: int | None = None) -> dict:
    """per-galaxy arrays of a network run (full or slim samples) or a baseline run, cut to the first n galaxies."""
    run_dir = Path(run_dir)
    if cache_path(run_dir, split).exists():
        per = load_npe(run_dir, split)
    elif (run_dir / "slopes" / f"{split}.npz").exists():
        per = load_slopes(run_dir, split)
    else:
        per = load_fits(run_dir, split)
    return {k: v[:n_galaxies] for k, v in per.items()} if n_galaxies else per
