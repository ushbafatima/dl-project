"""pieces of the joint two-sample test (protocol 13): galaxy features made without the network, and the draws.

if the network posterior equals the true posterior, (theta drawn from the network given x, x) has the same
distribution as the simulator's (true theta, x), so a classifier on these pairs cannot beat chance.
"""

from __future__ import annotations

import numpy as np

GRID_KPC = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
CURVES = ("v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")


def curve_features(data: dict) -> np.ndarray:
    """per galaxy: catalog values, size of the curve, and every curve over max |v_obs| at fixed radii with a flag
    for whether the radius is inside the observed range. (b, 7 + 6 * len(GRID_KPC))."""
    r = np.asarray(data["radius"], dtype=float)
    mask = r > 0
    n = mask.sum(1)
    v = {k: np.asarray(data[k], dtype=float) for k in CURVES}
    vmax = np.max(np.where(mask, np.abs(v["v_obs"]), 0.0), axis=1)
    r_first = np.min(np.where(mask, r, np.inf), axis=1)
    r_last = np.max(np.where(mask, r, 0.0), axis=1)
    rows = []
    for g in range(len(n)):
        rg, k = r[g, : n[g]], slice(0, n[g])
        inside = (GRID_KPC >= rg[0]) & (GRID_KPC <= rg[-1])
        interp = [np.where(inside, np.interp(GRID_KPC, rg, v[c][g, k] / vmax[g]), 0.0) for c in CURVES]
        rows.append(np.concatenate(interp + [inside.astype(float)]))
    ctx = np.asarray(data["context"], dtype=float)
    head = np.column_stack([ctx, np.log10(n), np.log10(r_first), np.log10(r_last), np.log10(vmax)])
    return np.hstack([head, np.stack(rows)])


def one_draw_and_shrunk(samples: np.ndarray, rng: np.random.Generator, shrink: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """from pooled draws (s, b, p): one draw per galaxy chosen at random (an equal-mixture draw when the pool is
    balanced across seeds), and the same draw pulled shrink of the way toward the galaxy's posterior median."""
    s, b, _ = samples.shape
    pick = samples[rng.integers(0, s, b), np.arange(b)]
    median = np.median(samples, axis=0)
    return pick, median + (1 - shrink) * (pick - median)
