"""3d views of the live posterior, with plotly (rotate, zoom, hover).

halo: points drawn so their number density follows the inferred dark matter density rho(r): radii from the
enclosed mass of the posterior median profile, directions uniform on the sphere. a cusp piles points at the
centre, a core spreads them evenly. the disk shows the observed radii, coloured by the model's rotation speed.
posterior: the posterior draws themselves in (inner slope, disk m/l, distance), coloured by class.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from cuspcore.constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE
from cuspcore.evaluation.posterior_metrics import inner_slope
from cuspcore.simulator.theta import IDX

# palette only, no colour scales: the point density itself shows the profile
BG, VIOLET, BLUE, LAVENDER, SAGE = "#23201B", "#3F2646", "#34369B", "#7C67A0", "#C8C693"
INK, MUTED = SAGE, "rgba(200,198,147,0.6)"
FONT = dict(family="Space Grotesk, sans-serif", color=INK)


def halo_points(r_grid: np.ndarray, rho: np.ndarray, r_max: float, n: int, rng: np.random.Generator):
    """n points with number density proportional to rho(r) inside r_max: inverse-cdf sampling of the mass."""
    keep = r_grid <= r_max
    r, d = r_grid[keep], rho[keep]
    dm = 4 * np.pi * r**2 * d * np.gradient(r)
    cdf = np.cumsum(dm)
    cdf /= cdf[-1]
    radii = np.interp(rng.random(n), cdf, r)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radii[:, None], np.interp(radii, r, np.log10(d))


def _layout(fig: go.Figure, title: str, axes: dict) -> go.Figure:
    axis = lambda t: dict(title=t, backgroundcolor=BG, gridcolor=VIOLET, zerolinecolor=VIOLET,
                          color=MUTED, showbackground=True)
    fig.update_layout(title=dict(text=title, font=dict(size=16, **FONT)), paper_bgcolor=BG, font=FONT,
                      scene=dict(xaxis=axis(axes["x"]), yaxis=axis(axes["y"]), zaxis=axis(axes["z"]),
                                 bgcolor=BG, aspectmode=axes.get("aspect", "cube")),
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=FONT), margin=dict(l=0, r=0, t=40, b=0), height=560)
    return fig


def halo_figure(s: dict, n: int = 6000, seed: int = 0, r_max: float = 3.0) -> go.Figure:
    """the inner r_max kpc, where cusp or core is decided; further out every halo looks alike."""
    rng = np.random.default_rng(seed)
    fig = go.Figure()
    halos = [("inferred halo (posterior median)", s["density"]["median"], True, LAVENDER)]
    if "truth" in s:
        halos.append(("true halo", s["truth"]["density"], "legendonly", SAGE))
    for name, rho, visible, colour in halos:
        xyz, _ = halo_points(s["r_grid"], rho, r_max, n, rng)
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=name, visible=visible,
                                   marker=dict(size=1.8, color=colour, opacity=0.55),
                                   hovertemplate="r = %{customdata:.2f} kpc<extra></extra>",
                                   customdata=np.linalg.norm(xyz, axis=1)))
    # disk: rings at the observed radii; the model's median rotation speed shows on hover
    inner = s["r_obs"] <= r_max
    phi = rng.uniform(0, 2 * np.pi, (int(inner.sum()), 40))
    rr = np.repeat(s["r_obs"][inner][:, None], 40, axis=1)
    speed = np.repeat(s["curve"]["median"][inner][:, None], 40, axis=1)
    fig.add_trace(go.Scatter3d(x=(rr * np.cos(phi)).ravel(), y=(rr * np.sin(phi)).ravel(), z=np.zeros(rr.size),
                               mode="markers", name="disk (observed radii)",
                               marker=dict(size=3, color=BLUE, opacity=0.95),
                               hovertemplate="r = %{customdata[0]:.2f} kpc, v = %{customdata[1]:.0f} km/s<extra></extra>",
                               customdata=np.column_stack([rr.ravel(), speed.ravel()])))
    t = np.linspace(0, 2 * np.pi, 120)
    fig.add_trace(go.Scatter3d(x=CLASSIFY_RADIUS_KPC * np.cos(t), y=CLASSIFY_RADIUS_KPC * np.sin(t), z=0 * t,
                               mode="lines", name="0.5 kpc, where core or cusp is decided",
                               line=dict(color=SAGE, width=6)))
    lim = [-r_max, r_max]
    fig.update_layout(scene=dict(xaxis=dict(range=lim), yaxis=dict(range=lim), zaxis=dict(range=lim)))
    return _layout(fig, f"inner {r_max:g} kpc of the dark matter halo: point density follows the inferred profile",
                   {"x": "x (kpc)", "y": "y (kpc)", "z": "z (kpc)"})


def posterior_figure(s: dict) -> go.Figure:
    theta = s["samples"]
    slope = inner_slope(theta)
    ml = theta[:, IDX["log10_ml_disk"]]
    dist = theta[:, IDX["log10_dist_factor"]]
    groups = (("core (slope < 0.5)", slope < CORE_MAX_SLOPE, BLUE),
              ("in between", (slope >= CORE_MAX_SLOPE) & (slope <= CUSP_MIN_SLOPE), MUTED),
              ("cusp (slope > 0.8)", slope > CUSP_MIN_SLOPE, LAVENDER))
    fig = go.Figure()
    for name, mask, colour in groups:
        if mask.any():
            fig.add_trace(go.Scatter3d(x=slope[mask], y=ml[mask], z=dist[mask], mode="markers", name=f"{name}: {mask.mean():.0%}",
                                       marker=dict(size=2.5, color=colour, opacity=0.7),
                                       hovertemplate="slope %{x:.2f}<br>log M/L %{y:.2f}<br>log distance factor %{z:.3f}<extra></extra>"))
    return _layout(fig, "every posterior draw: inner slope against disk M/L and distance",
                   {"x": "inner slope at 0.5 kpc", "y": "log disk M/L", "z": "log distance factor"})
