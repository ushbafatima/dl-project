"""simulator diagnostic figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE, KNOTS_KPC
from ..simulator import halo
from ..simulator.families import Family
from ..simulator.theta import IDX, halo_profile
from .plots import COMPONENT_COLORS, FAMILY_COLORS, FAMILY_LABELS, INK, MUTED, PALETTE
from .sim_checks import STAT_LABELS, STAT_NAMES


def _components(sims: dict, i: int) -> dict:
    # mass components in the catalog frame, scaled like the observed curve
    n, theta = sims["n_points"][i], sims["theta"][i].astype(float)
    f = 10 ** theta[IDX["log10_dist_factor"]]
    inc = sims["context"][i, 0]
    s = np.sin(np.radians(inc + theta[IDX["delta_inc"]])) / np.sin(np.radians(inc))
    r = sims["radius"][i, :n].astype(float)
    sq = lambda v: v * np.abs(v)
    v2 = {
        "halo": halo_profile(theta, r * f)["v_halo"][0] ** 2,
        "disk": f * 10 ** theta[IDX["log10_ml_disk"]] * sq(sims["v_disk"][i, :n]),
        "bulge": f * 10 ** theta[IDX["log10_ml_bulge"]] * sq(sims["v_bulge"][i, :n]),
        "gas": f * sq(sims["v_gas"][i, :n]),
    }
    v2["total"] = sum(v2.values())
    return {"r": r} | {k: np.sign(v) * np.sqrt(np.abs(v)) * s for k, v in v2.items()}


def example_curves(sims: dict, rng, path: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.2))
    families = (list(Family) * 2)[:12]
    for ax, fam in zip(axes.flat, families):
        i = rng.choice(np.flatnonzero(sims["family"] == fam))
        c, n = _components(sims, i), sims["n_points"][i]
        for name in ("halo", "disk", "gas", "bulge"):
            if name != "bulge" or sims["has_bulge"][i]:
                ax.plot(c["r"], c[name], color=COMPONENT_COLORS[name], lw=1.3, label=name.capitalize())
        ax.plot(c["r"], c["total"], color=INK, lw=1.4, label="Model total")
        ax.errorbar(c["r"], sims["v_obs"][i, :n], sims["e_v_obs"][i, :n], fmt="o", ms=3.2, color=INK,
                    mfc="white", mew=0.9, elinewidth=0.8, capsize=0, label="Observed", zorder=3)
        ax.axhline(0, color=MUTED, lw=0.6)
        g05 = halo.slope_at(sims["gamma"][i:i + 1].astype(float), np.array([CLASSIFY_RADIUS_KPC]))[0, 0]
        ax.set_title(f"{FAMILY_LABELS[fam]}   log M* = {sims['log10_mstar'][i]:.1f}   $\\gamma_{{0.5}}$ = {g05:.2f}")
    for ax in axes[-1]:
        ax.set_xlabel("Radius (kpc, catalog distance)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Velocity (km/s)")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def slope_profiles(sims: dict, rng, path: Path) -> None:
    r = np.geomspace(0.1, 60, 200)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
    for ax, fam in zip(axes.flat, Family):
        idx = rng.choice(np.flatnonzero(sims["family"] == fam), 40, replace=False)
        ax.plot(r, halo.slope_at(sims["gamma"][idx].astype(float), r).T, color=FAMILY_COLORS[fam], lw=0.8, alpha=0.55)
        for k in KNOTS_KPC:
            ax.axvline(k, color=MUTED, lw=0.5, ls=":")
        ax.set(xscale="log", ylim=(-0.05, 4.0), title=FAMILY_LABELS[fam], xlabel="Radius (kpc)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Log slope $\gamma = -d\ln\rho / d\ln r$")
    _inner_slope_hist(axes.flat[-1], sims)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _inner_slope_hist(ax, sims: dict) -> None:
    train = sims["family"] != Family.DC14
    inner = halo.slope_at(sims["gamma"][train].astype(float), np.array([CLASSIFY_RADIUS_KPC]))[:, 0]
    ax.hist(inner, bins=np.linspace(0, 2, 41), color=PALETTE[0], edgecolor="white", linewidth=0.8)
    ax.axvspan(0, CORE_MAX_SLOPE, color=PALETTE[2], alpha=0.12, lw=0)
    ax.axvspan(CUSP_MIN_SLOPE, 2, color=PALETTE[1], alpha=0.12, lw=0)
    xform = ax.get_xaxis_transform()
    ax.text(0.25, 0.92, f"core\n{np.mean(inner < CORE_MAX_SLOPE):.0%}", transform=xform, ha="center", va="top")
    ax.text(1.4, 0.92, f"cusp\n{np.mean(inner > CUSP_MIN_SLOPE):.0%}", transform=xform, ha="center", va="top")
    ax.set(title=f"Training prior: slope at {CLASSIFY_RADIUS_KPC} kpc", xlabel=r"$\gamma(0.5\,\mathrm{kpc})$",
           ylabel="Galaxies")
    ax.grid(axis="x", visible=False)


def sim_vs_sparc(real: dict, sim: dict, metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, key in zip(axes.flat, STAT_NAMES):
        a, b = real[key][np.isfinite(real[key])], sim[key][np.isfinite(sim[key])]
        bins = np.linspace(*np.percentile(np.concatenate([a, b]), [0.5, 99.5]), 30)
        ax.hist(b, bins=bins, density=True, color=PALETTE[0], alpha=0.35, label=f"Simulated ({b.size})")
        ax.hist(a, bins=bins, density=True, histtype="step", color=PALETTE[1], lw=1.8, label=f"SPARC ({a.size})")
        ax.set_title(f"{STAT_LABELS[key]}   KS = {metrics['ks'][key]:.2f}")
        ax.set_yticks([])
        ax.grid(False)
    axes.flat[0].legend()
    gas = metrics["negative_gas_fraction"]
    fig.suptitle(f"Galaxies with negative V_gas: SPARC {gas['sparc']:.0%}, simulated {gas['sim']:.0%}", y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def spline_accuracy(errors: dict, path: Path) -> None:
    fams = list(errors)
    data = [100 * errors[f] for f in fams]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    parts = ax.violinplot(data, showextrema=False, widths=0.75)
    for body, fam in zip(parts["bodies"], fams):
        body.set(facecolor=FAMILY_COLORS[fam], edgecolor="white", alpha=0.75)
    for k, e in enumerate(data, start=1):
        p50, p95 = np.percentile(e, [50, 95])
        ax.plot([k, k], [0, p95], color=INK, lw=0.8)
        ax.plot(k, p50, "o", color="white", mec=INK, ms=5)
        ax.text(k + 0.08, p95, f"95%: {p95:.1f}%", fontsize=8, va="bottom")
    ax.set_xticks(range(1, len(fams) + 1), [FAMILY_LABELS[f] for f in fams])
    ax.set_ylabel("Max |V_spline / V_exact - 1| (%)\nover 0.3 to 30 kpc")
    ax.set_title("8-knot slope spline against the analytic families (median dot, line to 95th percentile)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
