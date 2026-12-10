"""paper and slide figures from the saved result tables, in the project palette.

    python scripts/paper_figures.py --mode light   # paper, outputs/figures/light
    python scripts/paper_figures.py --mode dark    # slides and app, outputs/figures/dark

nothing is recomputed except bootstrap intervals for the prior-shift panel; every number comes from
outputs/tables, outputs/runs/ensemble_fm, outputs/sparc and outputs/fire.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.evaluation.bootstrap import bootstrap, load_any  # noqa: E402
from cuspcore.evaluation.plots import FONT_SCALE, SPACE, apply_style, space_steps  # noqa: E402

TABLES = ROOT / "outputs" / "tables"
SHIFTS = ["test", "test_shift_ml", "test_shift_mass", "test_shift_errors", "test_shift_cores", "test_shift_cusps",
          "test_dc14", "test_exact", "test_inner_bias", "test_noncircular"]
SHIFT_LABELS = {"test": "test (clean)", "test_shift_ml": "M/L +0.15 dex", "test_shift_mass": "halo mass +0.3 dex",
                "test_shift_errors": "errors off 0.1 dex", "test_shift_cores": "cores only", "test_shift_cusps": "cusps only",
                "test_dc14": "unseen family (DC14)", "test_exact": "analytic profiles",
                "test_inner_bias": "inner bias", "test_noncircular": "non-circular motions"}
METHOD_ORDER = ["network (ensemble)", "mcmc gnfw", "gp", "mcmc burkert", "mcmc nfw", "laplace gnfw", "laplace burkert", "laplace nfw"]
METHOD_LABELS = {"network (ensemble)": "network (ensemble)", "mcmc gnfw": "MCMC gNFW", "gp": "GP", "mcmc burkert": "MCMC Burkert",
                 "mcmc nfw": "MCMC NFW", "laplace gnfw": "Laplace gNFW", "laplace burkert": "Laplace Burkert", "laplace nfw": "Laplace NFW"}


SCALE = {"s": 1.0}  # set from the mode in main


def size(w: float, h: float) -> tuple[float, float]:
    return (w * SCALE["s"], h * SCALE["s"])


def fs(points: float) -> float:
    return points * SCALE["s"]


def roles(mode: str) -> dict:
    """every colour a figure uses, all from the five-colour palette (sec. plots.SPACE); alpha suffixes only soften."""
    k = SPACE
    if mode == "dark":  # carbon black background: violet only as a fill, ink only as the background
        return {"main": k["sage"], "second": k["lavender"], "third": k["blue"], "fourth": k["lavender"],
                "core": k["blue"], "undecided": k["sage"] + "73", "cusp": k["lavender"], "on_core": k["sage"],
                "on_undecided": k["sage"], "on_cusp": k["ink"], "ink": k["sage"], "muted": k["sage"] + "99",
                "fill": k["violet"], "box": k["violet"], "mode": mode}
    return {"main": k["blue"], "second": k["lavender"], "third": k["violet"], "fourth": k["ink"],
            "core": k["blue"], "undecided": k["sage"], "cusp": k["violet"], "on_core": k["sage"],
            "on_undecided": k["ink"], "on_cusp": k["sage"], "ink": k["ink"], "muted": k["ink"] + "99",
            "fill": k["sage"] + "66", "box": k["sage"] + "33", "mode": mode}


def fig_comparison(plt, c, out):
    t = pd.read_csv(TABLES / "main_comparison.csv")
    t = t[t.split == "test"]
    fig, axes = plt.subplots(1, 3, figsize=size(8.2, 3.0), sharey=True)
    for ax, metric, target, title in zip(axes, ("coverage_68", "coverage_95", "rmse"), (0.68, 0.95, None),
                                         ("68% coverage of the true slope", "95% coverage", "slope RMSE")):
        for y, m in enumerate(METHOD_ORDER[::-1]):
            r = t[(t.method == m) & (t.metric == metric)].iloc[0]
            col = c["main"] if m.startswith("network") else c["second"]
            ax.errorbar(r.value, y, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="o" if m.startswith("network") else "s",
                        color=col, ms=5 if m.startswith("network") else 4, capsize=2, lw=1.2)
        if target is not None:
            ax.axvline(target, color=c["ink"], ls="--", lw=0.9)
        ax.set_title(title)
    axes[0].set_yticks(range(len(METHOD_ORDER)), [METHOD_LABELS[m] for m in METHOD_ORDER[::-1]])
    fig.suptitle("test split, same 500 galaxies, bootstrap 95% intervals", y=1.02, fontsize=fs(8.5), color=c["muted"])
    fig.savefig(out / "comparison_test.png")


def fig_overconfidence(plt, c, out):
    t = pd.read_csv(TABLES / "overconfidence.csv")
    fig, ax = plt.subplots(figsize=size(4.8, 3.2))
    steps = ["1 laplace, nuisances fixed", "2 mcmc, distance and inclination fixed", "3 mcmc, everything marginalized"]
    for (prof, col, mk, ls) in (("nfw", c["third"], "v", ":"), ("burkert", c["fourth"], "s", "--"), ("gnfw", c["second"], "o", "-")):
        rows = [t[(t.profile == prof) & (t.step == s)].iloc[0] for s in steps]
        ax.errorbar(range(3), [r.coverage_68 for r in rows], yerr=[[r.coverage_68 - r.coverage_68_lo for r in rows],
                    [r.coverage_68_hi - r.coverage_68 for r in rows]], color=col, marker=mk, ls=ls, capsize=2, label={"nfw": "NFW", "burkert": "Burkert", "gnfw": "gNFW"}[prof])
    for name, col, ls in (("5 network (ensemble)", c["main"], "-"), ("4 gp", c["muted"], ":")):
        v = t[t.step == name].iloc[0].coverage_68
        ax.axhline(v, color=col, ls=ls, lw=1.4, label="network" if "network" in name else "GP")
    ax.axhline(0.68, color=c["ink"], ls="--", lw=0.8)
    ax.set_xticks(range(3), ["Laplace,\nnuisances fixed", "MCMC, distance and\ninclination fixed", "MCMC,\nall marginalized"])
    ax.set_ylabel("68% coverage of the true slope")
    ax.set_ylim(0, 0.8)
    ax.legend(fontsize=fs(7.5), ncol=2, loc="lower right")
    fig.savefig(out / "overconfidence.png")


def fig_robustness(plt, c, out):
    rows = []
    for s in SHIFTS:
        b = bootstrap(load_any(ROOT / "outputs/runs/ensemble_fm", s), 500)
        rows.append((s, b["coverage_68"], b["coverage_95"]))
    fig, axes = plt.subplots(1, 2, figsize=size(7.6, 3.4), sharey=True)
    for ax, k, target in zip(axes, (1, 2), (0.68, 0.95)):
        ax.axvspan(target - 0.03, target + 0.03, color=c["fill"], lw=0)
        ax.axvline(target, color=c["ink"], ls="--", lw=0.8)
        for y, r in enumerate(rows[::-1]):
            v = r[k]
            col = c["main"] if r[0] in SHIFTS[:6] else c["second"]
            ax.errorbar(v["value"], y, xerr=[[v["value"] - v["lo"]], [v["hi"] - v["value"]]], fmt="o", color=col, capsize=2)
        ax.axhline(3.5, color=c["muted"], lw=0.6)  # prior shifts above, other tests below
        ax.set_title(f"{int(target * 100)}% coverage of the true slope")
    axes[0].set_yticks(range(len(rows)), [SHIFT_LABELS[r[0]] for r in rows[::-1]])
    fig.suptitle("ensemble, 2000 galaxies per set; shaded: the 3-point window", y=1.02, fontsize=fs(8.5), color=c["muted"])
    fig.savefig(out / "robustness.png")


def fig_sparc_calls(plt, c, out):
    t = pd.read_csv(TABLES / "sparc_calls.csv")
    t = t[t.group == "science unflagged"]
    order = ["network", "sensitivity (aug)", "network m/l fixed", "gnfw", "gp", "burkert", "nfw"]
    labels = {"network": "network", "sensitivity (aug)": "network, trained with systematics", "network m/l fixed": "network, M/L fixed",
              "gnfw": "MCMC gNFW", "gp": "GP", "burkert": "MCMC Burkert", "nfw": "MCMC NFW"}
    fig, ax = plt.subplots(figsize=size(5.6, 2.9))
    for y, m in enumerate(order[::-1]):
        r = t[t.method == m].iloc[0]
        left = 0
        for key in ("core", "undecided", "cusp"):
            ax.barh(y, r[key], left=left, color=c[key], edgecolor=c["muted"], lw=0.4)
            if r[key] >= 6:
                ax.text(left + r[key] / 2, y, int(r[key]), ha="center", va="center", fontsize=fs(7), color=c[f"on_{key}"])
            left += r[key]
    ax.set_yticks(range(len(order)), [labels[m] for m in order[::-1]])
    ax.set_xlabel("SPARC galaxies (119 unflagged, quality 1 to 2, inclination >= 30 deg)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c["core"], label="core"), Patch(color=c["undecided"], label="undecided"),
                       Patch(color=c["cusp"], label="cusp")], ncol=3, fontsize=fs(7.5), loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(False)
    fig.savefig(out / "sparc_calls.png")


def fig_hayashi(plt, c, out):
    h = pd.read_csv(TABLES / "sparc_hayashi.csv")
    g = pd.read_csv(ROOT / "outputs/sparc/network/galaxies.csv")[["name", "gamma_median", "gamma_q16", "gamma_q84"]]
    t = h.merge(g, on="name")
    t = t[~t.flagged]
    fig, ax = plt.subplots(figsize=size(4.2, 3.9))
    for v in (CORE_MAX_SLOPE, CUSP_MIN_SLOPE):  # core below 0.5, cusp above 0.8
        ax.axhline(v, color=c["muted"], ls=":", lw=0.9)
        ax.axvline(v, color=c["muted"], ls=":", lw=0.9)
    for sub, col, mk, lab in ((t[~t.constrained], c["second"], "s", "not constrained"), (t[t.constrained], c["main"], "o", "constrained")):
        ax.errorbar(sub.hayashi_slope_0p5kpc, sub.gamma_median, yerr=[sub.gamma_median - sub.gamma_q16, sub.gamma_q84 - sub.gamma_median],
                    fmt=mk, color=col, ms=3.5, elinewidth=0.7, alpha=0.9, label=f"{lab} ({len(sub)})")
    lim = [0, max(2.4, t.hayashi_slope_0p5kpc.max() + 0.1)]
    ax.plot(lim, lim, color=c["ink"], ls="--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(0, 2.4)
    ax.set_xlabel("Hayashi et al. 2026: slope at 0.5 kpc (median profile)")
    ax.set_ylabel("this work: slope at 0.5 kpc (median, 68%)")
    ax.legend(fontsize=fs(7.5), loc="upper left")
    fig.savefig(out / "sparc_hayashi.png")


def fig_population(plt, c, out):
    g = pd.read_csv(TABLES / "sparc_population_galaxies.csv")
    b = pd.read_csv(TABLES / "sparc_population.csv")
    fig, ax = plt.subplots(figsize=size(4.4, 3.0))
    ax.scatter(g.log10_mstar, g.p_core, s=12, color=c["second"], alpha=0.75, label="galaxies (constrained)")
    mid = (b.log10_mstar_lo + b.log10_mstar_hi) / 2
    ax.errorbar(mid, b.mean_p_core, yerr=[b.mean_p_core - b.p_core_lo, b.p_core_hi - b.mean_p_core],
                xerr=[mid - b.log10_mstar_lo, b.log10_mstar_hi - mid], fmt="o", color=c["main"], ms=6, capsize=2,
                label="tercile mean, 95%")
    ax.set_xlabel("log stellar mass (Msun)")
    ax.set_ylabel("P(core)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=fs(7.5), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.savefig(out / "sparc_pcore_mass.png")


def fig_sufficiency(plt, c, out):
    cells = pd.read_csv(TABLES / "data_sufficiency.csv")
    n = int(cells.bx.max()) + 1
    grid = np.full((n, n), np.nan)
    for _, r in cells.iterrows():
        grid[int(r.by), int(r.bx)] = r.frac_constrained
    fig, ax = plt.subplots(figsize=size(4.6, 3.9))
    cmap, norm, text = space_steps(c["mode"])
    im = ax.imshow(grid, origin="lower", cmap=cmap, norm=norm)
    for _, r in cells.iterrows():
        ax.text(r.bx, r.by, f"{r.frac_constrained:.2f}\ncov {r.coverage_68:.2f}\nSPARC {r.n_sparc_unflagged}",
                ha="center", va="center", fontsize=fs(6.5), color=text[min(int(r.frac_constrained * 4), 3)])
    xe = sorted(set([float(s.split("-")[0]) for s in cells.bin_inner_radius]) | {float(cells.bin_inner_radius.iloc[-1].split("-")[1])})
    ax.set_xticks(np.arange(n + 1) - 0.5, [f"{e:.2g}" for e in xe])
    ax.set_yticks(np.arange(n + 1) - 0.5, ["", "0.13", "0.33", "0.68", ""])
    ax.set_xlabel("innermost radius / 0.5 kpc")
    ax.set_ylabel("baryon fraction at the innermost point")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="fraction constrained (S >= 0.75)", ticks=[0, 0.25, 0.5, 0.75, 1.0])
    fig.savefig(out / "data_sufficiency.png")


def fig_pipeline(plt, c, out):
    """the method in one picture, for the paper's first figure and the slides."""
    from matplotlib.patches import FancyBboxPatch
    steps = [("Simulator", "500,000 galaxies:\nhalo families, baryons,\nM/L, distance, noise"),
             ("Rotation curve", "velocities and errors,\ngas, disk, bulge curves,\ncatalog inclination"),
             ("Set transformer", "any number of points\nto a 64-number\nsummary"),
             ("Flow matching", "joint posterior over\nthe profile, M/L,\ndistance, inclination"),
             ("Answer", "inner slope at 0.5 kpc\nwith a calibrated error,\nthen core, cusp\nor undecided")]
    fig, ax = plt.subplots(figsize=size(9.0, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.1, 2.5)
    ax.axis("off")
    w, gap = 1.66, 0.38
    for i, (title, text) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        edge = c["main"] if i in (2, 3) else c["second"]
        ax.add_patch(FancyBboxPatch((x, 0.75), w, 1.55, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=c["box"], edgecolor=edge, lw=1.6))
        ax.text(x + w / 2, 2.05, title, ha="center", va="center", fontsize=fs(9.5), fontweight="bold", color=edge)
        ax.text(x + w / 2, 1.35, text, ha="center", va="center", fontsize=fs(7.2), color=c["ink"], linespacing=1.35)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.04, 1.52), xytext=(x + w + 0.04, 1.52),
                        arrowprops={"arrowstyle": "-|>", "color": c["muted"], "lw": 1.4})
    ax.text(5.0, 0.35, "trained once on simulations, 3 seeds pooled; SPARC (175 real galaxies) used for testing only",
            ha="center", va="center", fontsize=fs(7.5), color=c["muted"])
    fig.savefig(out / "pipeline.png")


FIRE_GALAXIES = (("m10q_res30", "m10q"), ("m11b_res2100", "m11b"), ("m11q_res880", "m11q"))


def fig_fire(plt, c, out):
    from cuspcore.evaluation.calls import slope_calls
    fire = ROOT / "outputs" / "fire"
    t = pd.read_csv(fire / "fire_galaxies.csv").set_index("galaxy")
    call_col = {k: c[k] for k in ("core", "undecided", "cusp")}
    fig, axes = plt.subplots(1, 3, figsize=size(8.4, 3.6), sharey=True)
    for ax, (key, short) in zip(axes, FIRE_GALAXIES):
        fits = np.load(fire / f"{key}_fits.npz")
        methods = (("network", np.load(fire / f"{key}_draws.npz")["slopes"]), ("NFW fit", fits["nfw"]), ("Burkert fit", fits["burkert"]))
        ax.axvspan(CORE_MAX_SLOPE, CUSP_MIN_SLOPE, color=c["second"] + "26", lw=0)  # neither core nor cusp
        truth, err = t.loc[key, "truth_slope_05"], t.loc[key, "truth_err"]
        ax.axvspan(truth - err, truth + err, color=c["ink"], alpha=0.15, lw=0)
        ax.axvline(truth, color=c["ink"], lw=1.1)
        for m, (name, s) in enumerate(methods):
            lo, med, hi = np.quantile(s, [0.16, 0.5, 0.84], axis=0)
            calls = slope_calls(s)["call"]
            base = (2 - m) * 120  # bands of 100 mocks with a gap, network on top
            for rank, k in enumerate(np.argsort(med)):
                y = base + rank
                ax.plot([lo[k], hi[k]], [y, y], color=call_col[calls[k]], lw=0.9, solid_capstyle="butt")
        if not np.isnan(t.loc[key, "dmo_twin_slope_05"]):
            tw = t.loc[key, "dmo_twin_slope_05"]
            ax.axvline(tw, color=c["ink"], ls="--", lw=1.0)
            ax.text(tw + 0.04, 5, f"same halo,\nno feedback\n({tw:.2f})", fontsize=fs(6.5), color=c["ink"], va="bottom")
        ax.set_xlim(-0.1, 1.9)
        ax.set_ylim(-8, 350)
        ax.set_title(f"{short}  (true slope {truth:.2f})")
        ax.set_xlabel("dark matter slope at 0.5 kpc")
        ax.grid(False)
    axes[0].set_yticks([290, 170, 50], [name for name, _ in methods])
    axes[0].tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=call_col[k], lw=2, label=f"called {k}") for k in ("core", "undecided", "cusp")]
    handles.append(Line2D([], [], color=c["ink"], lw=1.1, label="true slope (particles)"))
    fig.legend(handles=handles, ncol=4, fontsize=fs(7.5), loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.suptitle("FIRE-2: 100 mock observations per galaxy, one line each (68% interval), sorted by median; shaded: between core and cusp",
                 y=-0.02, va="top", fontsize=fs(8), color=c["muted"])
    fig.savefig(out / "fire.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["light", "dark"], default="light")
    args = parser.parse_args()
    apply_style(args.mode)
    SCALE["s"] = FONT_SCALE[args.mode]
    import matplotlib.pyplot as plt
    out = ROOT / "outputs" / "figures" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    c = roles(args.mode)
    for make in (fig_pipeline, fig_comparison, fig_overconfidence, fig_robustness, fig_sparc_calls, fig_hayashi, fig_population, fig_sufficiency,
                 fig_fire):
        make(plt, c, out)
        plt.close("all")
        print(f"{make.__name__} done", flush=True)


if __name__ == "__main__":
    main()
