"""shared figure style, fixed color order so a family or component keeps its color everywhere."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pathlib import Path  # noqa: E402

from matplotlib import font_manager  # noqa: E402

from ..simulator.families import Family  # noqa: E402

# space grotesk (open font license, assets/fonts) for slides and the app; registered so matplotlib finds it
FONT_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
for _font in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_font))

# the project palette (user's choice): ink, deep purple, indigo, lavender, cream. series use it and tints of it,
# with markers or line styles where many series must stay apart.
SPACE = {"ink": "#24201A", "purple": "#3F2548", "indigo": "#35369C", "lavender": "#7C679E", "cream": "#C8C793"}
PALETTE = ["#35369C", "#7C679E", "#3F2548", "#8A8853", "#6E70C9", "#24201A", "#A898C4", "#B5B37A"]
DARK_PALETTE = ["#9C9EF0", "#C8C793", "#B7A6D6", "#E8E6C8", "#7C7FD9", "#D9CCEB", "#A3A15E", "#F4F3E6"]
INK = SPACE["ink"]
MUTED = "#8a8a8a"

FAMILY_COLORS = {fam: PALETTE[i] for i, fam in enumerate(Family)}
FAMILY_LABELS = {
    Family.RANDOM_SPLINE: "Random spline", Family.NFW: "NFW", Family.EINASTO: "Einasto",
    Family.BURKERT: "Burkert", Family.PSEUDO_ISOTHERMAL: "Pseudo-isothermal",
    Family.CORE_NFW: "coreNFW", Family.DC14: "DC14 (held out)",
}
COMPONENT_COLORS = {"halo": PALETTE[0], "disk": PALETTE[1], "gas": PALETTE[2], "bulge": PALETTE[3], "total": INK}


def space_cmap():
    """sequential map in the project palette, light (cream) to dark (deep purple), for paper heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("space", ["#F4F3E6", SPACE["cream"], SPACE["lavender"], SPACE["indigo"], SPACE["purple"]])


# text scale: the paper prints figures at about column width, slides are read from across a room
FONT_SCALE = {"light": 1.0, "dark": 1.4}


def apply_style(mode: str = "light") -> None:
    """light for the paper (journal serif, white background), dark for slides and the app (clean sans,
    larger text, ink background)."""
    dark = mode == "dark"
    bg, ink, muted, grid = ("#24201A", "#EDEBD7", "#9a978a", "#3a352d") if dark else ("white", INK, MUTED, "#e6e6e6")
    s = FONT_SCALE[mode]
    fonts = ({"font.family": "sans-serif", "font.sans-serif": ["Space Grotesk", "Segoe UI", "Arial", "DejaVu Sans"],
              "mathtext.fontset": "dejavusans"} if dark else
             {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})
    plt.rcParams.update({
        **fonts,
        "figure.dpi": 110, "savefig.dpi": 200 if dark else 160, "savefig.bbox": "tight",
        "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
        "font.size": 9 * s, "axes.titlesize": 9.5 * s, "axes.labelsize": 9 * s,
        "xtick.labelsize": 8.5 * s, "ytick.labelsize": 8.5 * s, "legend.fontsize": 8 * s,
        "axes.titleweight": "medium" if dark else "normal",
        "axes.edgecolor": muted, "axes.labelcolor": ink, "axes.titlecolor": ink, "text.color": ink,
        "xtick.color": muted, "ytick.color": muted, "xtick.labelcolor": ink, "ytick.labelcolor": ink,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6 * (1.15 if dark else 1.0), "lines.markersize": 5 * (1.2 if dark else 1.0),
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=DARK_PALETTE if dark else PALETTE),
    })
