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

# the project palette (user's choice), exactly these five and white; softer shades only as transparency of
# one of them, never a new hue and never a gradient. markers or line styles keep many series apart.
SPACE = {"ink": "#23201B", "violet": "#3F2646", "blue": "#34369B", "lavender": "#7C67A0", "sage": "#C8C693"}
PALETTE = [SPACE["blue"], SPACE["lavender"], SPACE["violet"], SPACE["ink"], SPACE["sage"]]
DARK_PALETTE = [SPACE["sage"], SPACE["lavender"], SPACE["blue"]]  # violet and ink vanish on the dark background
INK = SPACE["ink"]
MUTED = SPACE["ink"] + "99"  # ink at 60%

FAMILY_COLORS = {fam: PALETTE[i % len(PALETTE)] for i, fam in enumerate(Family)}
FAMILY_LABELS = {
    Family.RANDOM_SPLINE: "Random spline", Family.NFW: "NFW", Family.EINASTO: "Einasto",
    Family.BURKERT: "Burkert", Family.PSEUDO_ISOTHERMAL: "Pseudo-isothermal",
    Family.CORE_NFW: "coreNFW", Family.DC14: "DC14 (held out)",
}
COMPONENT_COLORS = {"halo": PALETTE[0], "disk": PALETTE[1], "gas": PALETTE[2], "bulge": PALETTE[3], "total": INK}


def space_steps(mode: str = "light"):
    """four discrete steps for heatmaps of a 0 to 1 fraction, no gradient: (colormap, norm, text color per step)."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    order = ["sage", "lavender", "blue", "violet"] if mode == "light" else ["violet", "blue", "lavender", "sage"]
    text = [SPACE["ink"] if k in ("sage", "lavender") else SPACE["sage"] for k in order]
    return ListedColormap([SPACE[k] for k in order]), BoundaryNorm([0, 0.25, 0.5, 0.75, 1.0], 4), text


# text scale: the paper prints figures at about column width, slides are read from across a room
FONT_SCALE = {"light": 1.0, "dark": 1.4}


def apply_style(mode: str = "light") -> None:
    """light for the paper (journal serif, white background), dark for slides and the app (clean sans,
    larger text, ink background)."""
    dark = mode == "dark"
    bg, ink, muted, grid = ((SPACE["ink"], SPACE["sage"], SPACE["sage"] + "99", SPACE["violet"]) if dark else
                            ("white", INK, MUTED, SPACE["sage"] + "66"))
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
