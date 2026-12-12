"""figures for one evaluated run: calibration, inner slope recovery, example posteriors."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE, KNOTS_KPC
from .calibration import LEVELS
from .plots import INK, MUTED, PALETTE
from .posterior_metrics import DERIVED_NAMES, inner_slope, with_derived

SHOWN = ["log10_rho_1kpc", "gamma_0.5kpc", "gamma_2kpc", "gamma_8kpc", "log10_ml_disk", "log10_dist_factor"]


def calibration_figure(diag: dict, split: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax = axes[0]
    for i, name in enumerate(SHOWN):
        # 5 palette colours for 6 lines: the extra lines repeat a colour, dashed
        ls = "-" if i < len(PALETTE) else "--"
        ax.plot(LEVELS, diag["coverage_curve"][:, DERIVED_NAMES.index(name)], color=PALETTE[i % len(PALETTE)],
                ls=ls, lw=1.4, label=name)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.set(xlabel="Credible level", ylabel="Empirical coverage", title="Coverage (below diagonal = overconfident)")
    ax.legend(fontsize=7)

    ax = axes[1]
    u = diag["ranks"][:, DERIVED_NAMES.index("gamma_0.5kpc")]
    ax.hist(u, bins=20, range=(0, 1), color=PALETTE[0], edgecolor="white")
    expected = len(u) / 20
    band = 2 * np.sqrt(expected)
    ax.axhspan(expected - band, expected + band, color=MUTED, alpha=0.2, lw=0)
    ax.set(xlabel="Normalized rank of the truth", ylabel="Galaxies", title="SBC ranks, inner slope (band: 95%)")

    ax = axes[2]
    ax.plot(LEVELS, diag["tarp_ecp"], color=PALETTE[0], lw=1.6)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.set(xlabel="Credibility level", ylabel="Expected coverage", title="TARP, all parameters jointly")
    fig.suptitle(split, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def inner_slope_figure(samples: np.ndarray, truth: np.ndarray, split: str, path: Path, n_show: int = 600) -> None:
    slope_recovery_figure(inner_slope(samples[:, :n_show]), inner_slope(truth[:n_show]), split, path)


def slope_recovery_figure(s: np.ndarray, t: np.ndarray, split: str, path: Path, n_show: int = 600) -> None:
    """slope samples (n, b) against the true slope (b,) at the cusp / core radius."""
    s, t = s[:, :n_show], t[:n_show]
    lo, med, hi = np.quantile(s, [0.16, 0.5, 0.84], axis=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.errorbar(t, med, yerr=[med - lo, hi - med], fmt="o", ms=2.5, color=PALETTE[0], alpha=0.5, elinewidth=0.6)
    ax.plot([0, 2], [0, 2], color=INK, lw=1)
    for x in (CORE_MAX_SLOPE, CUSP_MIN_SLOPE):
        ax.axvline(x, color=MUTED, ls=":", lw=0.8)
        ax.axhline(x, color=MUTED, ls=":", lw=0.8)
    ax.set(xlabel=r"True $\gamma(0.5\,$kpc$)$", ylabel="Posterior median and 68% interval",
           title=f"Inner slope recovery, {split}", xlim=(-0.05, 2.05), ylim=(-0.05, 2.05))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_posteriors(samples: np.ndarray, truth: np.ndarray, path: Path, n: int = 6) -> None:
    gam_s, gam_t = with_derived(samples[:, :n])[..., -len(KNOTS_KPC):], with_derived(truth[:n])[..., -len(KNOTS_KPC):]
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8), sharey=True)
    for i, ax in enumerate(axes):
        for q, alpha in ((0.95, 0.18), (0.68, 0.35)):
            lo, hi = np.quantile(gam_s[:, i], [(1 - q) / 2, (1 + q) / 2], axis=0)
            ax.fill_between(KNOTS_KPC, lo, hi, color=PALETTE[0], alpha=alpha, lw=0)
        ax.plot(KNOTS_KPC, gam_t[i], color=INK, lw=1.4, marker="o", ms=3)
        ax.set(xscale="log", xlabel="Radius (kpc)", ylim=(0, 4))
    axes[0].set_ylabel("Log slope (bands 68%, 95%; line truth)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
