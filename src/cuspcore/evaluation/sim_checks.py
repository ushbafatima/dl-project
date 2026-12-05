"""numbers that validate the simulator: sparc realism and spline accuracy."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

from ..data.sparc import SparcGalaxy
from ..simulator import halo
from ..simulator.baryons import sample_baryons
from ..simulator.cosmology import concentration_dutton_maccio, halo_mass_from_stellar
from ..simulator.families import Family, log_density, sample_shape_params
from ..simulator.theta import IDX

STAT_NAMES = ("n_points", "log_extent", "log_rel_error", "v_max", "spacing_ratio", "baryon_fraction")
STAT_LABELS = {
    "n_points": "Points per galaxy",
    "log_extent": "log10(R_last / R_d)",
    "log_rel_error": "log10(median error / median V)",
    "v_max": "Maximum observed V (km/s)",
    "spacing_ratio": "Inner / outer point spacing",
    "baryon_fraction": "V_bar^2 / V^2 at R_last (M/L 0.5, 0.7)",
}
LUMINOSITY_BINS = (7.0, 8.5, 9.5, 10.5, 12.0)


def curve_stats(radius, v_obs, e_v, v_gas, v_disk, v_bulge, r_disk) -> dict:
    """per-galaxy observing statistics, same code for sparc and simulations."""
    n = len(radius)
    v_bar2 = v_gas * np.abs(v_gas) + 0.5 * v_disk ** 2 + 0.7 * v_bulge ** 2
    third = max(n // 3, 1)
    spacing = np.diff(radius)
    return {
        "n_points": n,
        "log_extent": np.log10(radius[-1] / r_disk),
        "log_rel_error": np.log10(np.median(e_v) / np.median(np.abs(v_obs))),
        "v_max": np.max(v_obs),
        "spacing_ratio": np.median(spacing[:third]) / np.median(spacing[-third:]) if n >= 6 else np.nan,
        "baryon_fraction": v_bar2[-1] / v_obs[-1] ** 2,
    }


def sparc_stats(galaxies: list[SparcGalaxy]) -> dict[str, np.ndarray]:
    rows = [curve_stats(g.radius, g.v_obs, g.e_v_obs, g.v_gas, g.v_disk, g.v_bulge, g.info["r_disk"])
            | {"log_l": np.log10(g.info["l36"] * 1e9), "neg_gas": np.any(g.v_gas < 0), "bulge": g.has_bulge}
            for g in galaxies if g.info["r_disk"] > 0]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def sim_stats(sims: dict, idx: np.ndarray) -> dict[str, np.ndarray]:
    f = 10 ** sims["theta"][:, IDX["log10_dist_factor"]]
    rows = []
    for i in idx:
        n = sims["n_points"][i]
        cols = [sims[k][i, :n].astype(float) for k in ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")]
        log_l = sims["log10_mstar"][i] - sims["theta"][i, IDX["log10_ml_disk"]]
        rows.append(curve_stats(*cols, sims["r_disk"][i] / f[i])
                    | {"log_l": log_l, "neg_gas": np.any(cols[3] < 0), "bulge": sims["has_bulge"][i]})
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def realism_metrics(real: dict, sim: dict) -> dict:
    """ks distance per statistic plus baryon fraction quartiles per luminosity bin."""
    out = {"ks": {}, "baryon_fraction_by_log_l": {}}
    for key in STAT_NAMES:
        a, b = real[key][np.isfinite(real[key])], sim[key][np.isfinite(sim[key])]
        out["ks"][key] = float(ks_2samp(a, b).statistic)
    for lo, hi in zip(LUMINOSITY_BINS[:-1], LUMINOSITY_BINS[1:]):
        q = lambda d: np.percentile(d["baryon_fraction"][(d["log_l"] >= lo) & (d["log_l"] < hi)], [25, 50, 75])
        out["baryon_fraction_by_log_l"][f"{lo}-{hi}"] = {"sparc": q(real).round(3).tolist(),
                                                         "sim": q(sim).round(3).tolist()}
    out["negative_gas_fraction"] = {"sparc": float(real["neg_gas"].mean()), "sim": float(sim["neg_gas"].mean())}
    return out


def spline_errors(fam: Family, n: int, rng: np.random.Generator) -> np.ndarray:
    """max |v_spline / v_exact - 1| over 0.3 to 30 kpc for realistic halos of one family."""
    bary = sample_baryons(rng, n)
    m_star = 0.5 * bary.l_disk + 0.7 * bary.l_bulge
    m200 = halo_mass_from_stellar(m_star) * 10 ** rng.normal(0, 0.3, n)
    c200 = concentration_dutton_maccio(m200) * 10 ** rng.normal(0, 0.15, n)
    params = sample_shape_params(fam, rng, m200, c200, bary.r_disk, m_star)
    shape = lambda r: log_density(fam, np.broadcast_to(r, (n, np.shape(r)[-1])), params)
    exact = shape(halo.R_GRID)
    exact -= exact[:, halo.NORM_INDEX:halo.NORM_INDEX + 1]
    spline = halo.spline_log_density(halo.project_to_valid(halo.slopes_from_log_density(shape)), np.zeros(n))
    r = np.broadcast_to(np.geomspace(0.3, 30, 60), (n, 60))
    ratio = np.sqrt(halo.circular_velocity_sq(spline, r) / halo.circular_velocity_sq(exact, r))
    return np.max(np.abs(ratio - 1), axis=1)
