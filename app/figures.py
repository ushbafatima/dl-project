"""the four live plots of the demo, drawn from the posterior draws (app/core.py summarize), dark mode."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuspcore.constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.evaluation.plots import SPACE, apply_style  # noqa: E402

apply_style("dark")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 8.5})  # app panels sit side by side, slide sizes are too big
# palette only, as in the slides: the network in sage, calls core blue / cusp lavender, violet as a fill
C = {"model": SPACE["sage"], "observed": SPACE["lavender"], "gas": SPACE["blue"], "stars": SPACE["sage"],
     "truth": SPACE["sage"], "muted": SPACE["sage"] + "99", "core": SPACE["blue"], "cusp": SPACE["lavender"],
     "zone": SPACE["violet"], "nfw": SPACE["lavender"], "burkert": SPACE["blue"]}
SIZE = (5.2, 3.5)
# same canvas and same axes box for all four panels, so they line up when shown side by side.
# keep enough left room for the log density labels (10^8) and bottom room for the x label.
MARGINS = {"left": 0.15, "right": 0.97, "bottom": 0.15, "top": 0.91}


def _fig():
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(**MARGINS)
    return fig, ax


def show(col, fig) -> None:
    """draw a panel at its full fixed canvas. st.pyplot crops each figure tightly, so panels with
    longer labels or legends came out a different size and the grid did not line up."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches=fig.bbox_inches, facecolor=fig.get_facecolor())
    plt.close(fig)
    col.image(buf.getvalue(), width="stretch")


def rotation_curve(s: dict):
    """observed points, baryon parts at the posterior median m/l, and the model's predicted curve."""
    fig, ax = _fig()
    r, c = s["r_obs"], s["curve"]
    ax.fill_between(r, c["lo95"], c["hi95"], color=C["model"], alpha=0.18, lw=0, label="model, 95%")
    ax.fill_between(r, c["lo68"], c["hi68"], color=C["model"], alpha=0.35, lw=0, label="model, 68%")
    sq = lambda v: v * np.abs(v)
    root = lambda v2: np.sign(v2) * np.sqrt(np.abs(v2))
    ax.plot(r, root(sq(s["v_gas"])), color=C["gas"], lw=1.2, ls="--", label="gas")
    ax.plot(r, root(s["ml_disk"] * sq(s["v_disk"])), color=C["stars"], lw=1.2, ls="--", label="stellar disk")
    if np.any(s["v_bulge"] != 0):
        ax.plot(r, root(s["ml_bulge"] * sq(s["v_bulge"])), color=C["stars"], lw=1.2, ls=":", label="bulge")
    ax.errorbar(r, s["v_obs"], yerr=s["e_v_obs"], fmt="o", ms=3.5, color=C["observed"], elinewidth=0.8, label="observed")
    ax.set_xlabel("radius (kpc)")
    ax.set_ylabel("rotation velocity (km/s)")
    ax.set_title("rotation curve")
    ax.set_xlim(0, r.max() * 1.05)
    top = float(np.max(np.r_[c["hi95"], s["v_obs"] + s["e_v_obs"]]))
    # headroom above the curve for the legend: inside the axes, so this panel is the same size as the rest
    ax.set_ylim(min(0, float(np.min(root(sq(s["v_gas"]))) * 1.1)), top * 1.35)
    ax.legend(ncol=3, loc="upper left", columnspacing=1.0, handlelength=1.6)
    return fig


def _shade_data(ax, s):
    ax.axvspan(s["r_obs"].min(), s["r_obs"].max(), color=C["zone"], lw=0, zorder=0, label="radii with data")
    ax.axvline(CLASSIFY_RADIUS_KPC, color=C["muted"], ls=":", lw=1)


def density_profile(s: dict):
    """dark matter density rho(r) with 68 / 95% bands, and the truth for a simulated galaxy."""
    fig, ax = _fig()
    _shade_data(ax, s)
    d, r = s["density"], s["r_grid"]
    ax.fill_between(r, d["lo95"], d["hi95"], color=C["model"], alpha=0.18, lw=0)
    ax.fill_between(r, d["lo68"], d["hi68"], color=C["model"], alpha=0.35, lw=0)
    ax.plot(r, d["median"], color=C["model"], lw=1.8, label="inferred")
    if "truth" in s:
        ax.plot(r, s["truth"]["density"], color=C["truth"], lw=1.4, ls="--", label="true")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("radius (kpc)")
    ax.set_ylabel("dark matter density (Msun / kpc$^3$)")
    ax.set_title("dark matter density profile")
    ax.legend(loc="lower left")
    return fig


def slope_profile(s: dict):
    """the log slope -dln rho / dln r against radius: flat near 0 is a core, near 1 or more a cusp."""
    fig, ax = _fig()
    _shade_data(ax, s)
    g, r = s["slope"], s["r_grid"]
    ax.axhspan(0, CORE_MAX_SLOPE, color=C["core"], alpha=0.3, lw=0)
    ax.axhspan(CUSP_MIN_SLOPE, 3.5, color=C["cusp"], alpha=0.12, lw=0)
    ax.fill_between(r, g["lo95"], g["hi95"], color=C["model"], alpha=0.18, lw=0)
    ax.fill_between(r, g["lo68"], g["hi68"], color=C["model"], alpha=0.35, lw=0)
    ax.plot(r, g["median"], color=C["model"], lw=1.8, label="inferred")
    if "truth" in s:
        ax.plot(r, s["truth"]["slope"], color=C["truth"], lw=1.4, ls="--", label="true")
    ax.text(0.06, 0.2, "core", color=C["muted"], fontsize=9)
    ax.text(0.06, 1.05, "cusp", color=C["muted"], fontsize=9)
    ax.set_xscale("log")
    ax.set_ylim(0, 3.5)
    ax.set_xlabel("radius (kpc)")
    ax.set_ylabel("density slope")
    ax.set_title("how steep is the halo?")
    ax.legend(loc="upper left")
    return fig


def slope_distribution(s: dict, fits: dict | None = None):
    """posterior of the slope at 0.5 kpc, with the core and cusp ranges and the quick formula fits."""
    fig, ax = _fig()
    bins = np.linspace(0, 2.5, 51)
    ax.axvspan(0, CORE_MAX_SLOPE, color=C["core"], alpha=0.3, lw=0)
    ax.axvspan(CUSP_MIN_SLOPE, 2.5, color=C["cusp"], alpha=0.12, lw=0)
    ax.hist(s["slopes"], bins=bins, density=True, color=C["model"], alpha=0.75, label="network (calibrated)")
    for name, fit in (fits or {}).items():  # nfw in the cusp colour, burkert in the core colour
        ax.hist(np.clip(fit["slopes"], 0, 2.5), bins=bins, density=True, histtype="step", lw=1.6, color=C[name],
                label=f"{name.upper() if name == 'nfw' else name.capitalize()} fit")
    if "truth" in s:
        ax.axvline(s["truth"]["slope_05"], color=C["truth"], ls="--", lw=1.4, label="true")
    ax.set_xlim(0, 2.5)
    ax.set_xlabel("density slope at 0.5 kpc")
    ax.set_ylabel("probability density")
    ax.set_title("core or cusp?")
    ax.legend(loc="upper right")
    return fig
