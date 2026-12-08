"""shared figure style, fixed color order so a family or component keeps its color everywhere."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..simulator.families import Family  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#1f1f1f"
MUTED = "#8a8a8a"

FAMILY_COLORS = {fam: PALETTE[i] for i, fam in enumerate(Family)}
FAMILY_LABELS = {
    Family.RANDOM_SPLINE: "Random spline", Family.NFW: "NFW", Family.EINASTO: "Einasto",
    Family.BURKERT: "Burkert", Family.PSEUDO_ISOTHERMAL: "Pseudo-isothermal",
    Family.CORE_NFW: "coreNFW", Family.DC14: "DC14 (held out)",
}
COMPONENT_COLORS = {"halo": PALETTE[0], "disk": PALETTE[1], "gas": PALETTE[2], "bulge": PALETTE[3], "total": INK}


SPACE = {"ink": "#24201A", "purple": "#3F2548", "indigo": "#35369C", "lavender": "#7C679E", "cream": "#C8C793"}


def space_cmap():
    """sequential map in the project palette, light (cream) to dark (deep purple), for paper heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("space", ["#F4F3E6", SPACE["cream"], SPACE["lavender"], SPACE["indigo"], SPACE["purple"]])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "legend.frameon": False,
    })
