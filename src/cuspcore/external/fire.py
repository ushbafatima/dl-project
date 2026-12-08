"""fire-2 particle analysis for the external test (protocol 9): centre, profiles, power radius, true slope.

pure numpy on particle positions (physical kpc) and masses (msun); only read_snapshot needs h5py, imported
there. units of the public release: coordinates comoving kpc/h, masses 1e10 msun/h, so physical position =
coordinates * a / h and mass = masses * 1e10 / h, with a (Time) and h (HubbleParam) from the header.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PART_TYPES = {"gas": "PartType0", "dm": "PartType1", "dm_lowres": "PartType2", "star": "PartType4"}
RHO_CRIT_H2 = 277.5366  # critical density today in msun / kpc^3, times h^2


def read_snapshot(paths: list[Path]) -> dict:
    """positions (physical kpc) and masses (msun) per particle type, from one snapshot in one or more files."""
    import h5py

    parts = {k: ([], []) for k in PART_TYPES}
    header = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            a, h = float(f["Header"].attrs["Time"]), float(f["Header"].attrs["HubbleParam"])
            header = {"a": a, "h": h}
            for name, group in PART_TYPES.items():
                if group in f and "Coordinates" in f[group]:
                    parts[name][0].append(f[group]["Coordinates"][:] * a / h)
                    parts[name][1].append(f[group]["Masses"][:] * 1e10 / h)
    out = {k: (np.concatenate(p) if p else np.zeros((0, 3)), np.concatenate(m) if m else np.zeros(0))
           for k, (p, m) in parts.items()}
    return {"parts": out, **header}


def shrinking_centre(pos: np.ndarray, mass: np.ndarray, r_min: float = 0.05, min_n: int = 100,
                     shrink: float = 0.5) -> np.ndarray:
    """iterative shrinking spheres: centre of mass of all particles, then of those within a radius that halves
    each step, down to r_min kpc or until fewer than min_n particles are left."""
    centre = np.average(pos, axis=0, weights=mass)
    radius = np.sqrt(np.max(np.sum((pos - centre) ** 2, axis=1)))
    while radius > r_min:
        inside = np.sum((pos - centre) ** 2, axis=1) < radius**2
        if inside.sum() < min_n:
            break
        centre = np.average(pos[inside], axis=0, weights=mass[inside])
        radius *= shrink
    return centre


def radii(pos: np.ndarray, centre: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((pos - centre) ** 2, axis=1))


def enclosed_mass(r: np.ndarray, mass: np.ndarray, r_grid: np.ndarray) -> np.ndarray:
    """mass inside each grid radius."""
    order = np.argsort(r)
    cum = np.concatenate([[0.0], np.cumsum(mass[order])])
    return cum[np.searchsorted(r[order], r_grid, side="right")]


def half_mass_radius(r: np.ndarray, mass: np.ndarray, r_max: float = 20.0) -> float:
    keep = r < r_max
    order = np.argsort(r[keep])
    cum = np.cumsum(mass[keep][order])
    return float(r[keep][order][np.searchsorted(cum, 0.5 * cum[-1])])


def power_radius(r_dm: np.ndarray, r_all: np.ndarray, m_all: np.ndarray, h: float,
                 r_grid: np.ndarray | None = None) -> float:
    """power et al. (2003): smallest r with (sqrt(200) / 8) n / ln n (rho_mean / rho_crit)^(-1/2) >= 1, n the
    high-resolution dark matter count inside r and rho_mean the mean enclosed density of all matter."""
    r_grid = np.geomspace(0.01, 20.0, 600) if r_grid is None else r_grid
    n = np.searchsorted(np.sort(r_dm), r_grid, side="right").astype(float)
    rho_mean = enclosed_mass(r_all, m_all, r_grid) / (4 / 3 * np.pi * r_grid**3)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.sqrt(200) / 8 * n / np.log(n) * np.sqrt(RHO_CRIT_H2 * h**2 / rho_mean)
    ok = np.flatnonzero((n > 1) & (kappa >= 1))
    return float(r_grid[ok[0]]) if ok.size else float("nan")


def shell_slope(r: np.ndarray, mass: np.ndarray, lo: float = 0.35, hi: float = 0.7, n_shells: int = 8) -> float:
    """-d ln rho / d ln r from a weighted least-squares line through ln rho of logarithmic shells, poisson weights."""
    edges = np.geomspace(lo, hi, n_shells + 1)
    idx = np.digitize(r, edges) - 1
    keep = (idx >= 0) & (idx < n_shells)
    m = np.bincount(idx[keep], weights=mass[keep], minlength=n_shells)
    n = np.bincount(idx[keep], minlength=n_shells)
    if np.any(n < 5):
        return float("nan")
    rho = m / (4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3))
    x = np.log(np.sqrt(edges[1:] * edges[:-1]))
    coef = np.polyfit(x, np.log(rho), 1, w=np.sqrt(n))  # error of ln rho is 1 / sqrt(n)
    return float(-coef[0])


def slope_with_error(r: np.ndarray, mass: np.ndarray, rng: np.random.Generator, n_boot: int = 200, **kw) -> tuple[float, float]:
    """the shell slope and its bootstrap error over particles (only particles near the window are resampled)."""
    near = r < kw.get("hi", 0.7) * 1.01
    r, mass = r[near], mass[near]
    boots = [shell_slope(r[j], mass[j], **kw) for j in (rng.integers(0, r.size, r.size) for _ in range(n_boot))]
    return shell_slope(r, mass, **kw), float(np.nanstd(boots))
