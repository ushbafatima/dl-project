"""live inference for the demo app: the final 3-seed ensemble on one galaxy, and everything the plots need.

no streamlit here, so it can be tested on its own. the models are the same checkpoints and sampling code
as every result in the paper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.baselines.fit import fit_curve  # noqa: E402
from cuspcore.data.sparc import load_sparc, to_split  # noqa: E402
from cuspcore.evaluation.calls import slope_calls  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.sampling import sample_split  # noqa: E402
from cuspcore.simulator.families import Family  # noqa: E402
from cuspcore.simulator.halo_prior import HaloPrior  # noqa: E402
from cuspcore.simulator.simulate import SimConfig, simulate  # noqa: E402
from cuspcore.simulator.theta import IDX, THETA_NAMES, halo_profile, model_curve  # noqa: E402
from cuspcore.training.trainer import load_model  # noqa: E402

ENSEMBLE = ("transformer_flow_matching_full", "transformer_flow_matching_full_seed1", "transformer_flow_matching_full_seed2")
CURVE_KEYS = ("radius", "v_obs", "e_v_obs", "v_model", "v_gas", "v_disk", "v_bulge")
FAMILY_NAMES = {Family.NFW: "NFW (cusp)", Family.EINASTO: "Einasto (cusp)", Family.BURKERT: "Burkert (core)",
                Family.PSEUDO_ISOTHERMAL: "pseudo-isothermal (core)", Family.CORE_NFW: "coreNFW (core of varying size)",
                Family.RANDOM_SPLINE: "random spline (anything)", Family.DC14: "DC14 (never seen in training)"}
MIN_POINTS = 4


def model_dir(run: str) -> Path:
    """app/models/<run> when the app is deployed with its checkpoints, else the local training output."""
    for base in (ROOT / "app" / "models", ROOT / "outputs" / "runs"):
        if (base / run / "best.pt").exists():
            return base / run
    raise FileNotFoundError(f"checkpoint for {run} not found in app/models or outputs/runs")


def load_ensemble(device: str = "cpu") -> list:
    return [load_model(model_dir(r) / "best.pt", device) for r in ENSEMBLE]


def sparc_dir() -> Path:
    """app/data/sparc (shipped with the app, public sparc files) when deployed, else the downloaded copy."""
    shipped = ROOT / "app" / "data" / "sparc"
    return shipped if (shipped / "SPARC_Lelli2016c.mrt").exists() else ROOT / "data" / "raw" / "sparc"


def sparc_names() -> list[str]:
    return [g.name for g in load_sparc(sparc_dir())]


def sparc_galaxy(name: str) -> tuple[dict, dict]:
    """one sparc galaxy in the split layout, and its catalog facts."""
    g = next(x for x in load_sparc(sparc_dir()) if x.name == name)
    info = {"name": name, "distance_mpc": float(g.distance), "inclination": float(g.info["inclination"]),
            "quality": int(g.info["quality"]), "n_points": len(g.radius)}
    return to_split([g], len(THETA_NAMES)), info


def simulated_galaxy(family: Family, seed: int) -> tuple[dict, dict]:
    """one simulated galaxy of a chosen halo family, with its true parameters."""
    cfg = SimConfig(halo=HaloPrior(families=(family,), family_weights=(1.0,)))
    data = simulate(1, np.random.default_rng(seed), cfg)
    info = {"name": f"simulated {FAMILY_NAMES[family]}", "family": FAMILY_NAMES[family], "n_points": int(data["n_points"][0])}
    return data, info


def drop_inner(data: dict, r_min: float) -> dict:
    """the same galaxy with every point inside r_min kpc removed (at least MIN_POINTS are kept)."""
    n = int(data["n_points"][0])
    r = np.asarray(data["radius"][0, :n])
    keep = np.flatnonzero(r >= r_min)
    if keep.size < MIN_POINTS:
        keep = np.arange(n - MIN_POINTS, n)
    out = {k: v.copy() for k, v in data.items()}
    for k in CURVE_KEYS:
        row = np.zeros_like(data[k][0])
        row[: keep.size] = data[k][0, keep]
        out[k] = row[None]
    out["n_points"] = np.array([keep.size], dtype=data["n_points"].dtype)
    return out


def infer(models: list, data: dict, n_per_seed: int = 334, device: str = "cpu") -> np.ndarray:
    """pooled posterior draws of theta, (s, 13): equal draws from every seed, as in the paper."""
    parts = [sample_split(m, data, n_per_seed, lp_limit=0, device=device)["samples"][:, 0] for m in models]
    return np.concatenate(parts, axis=0)


def _bands(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    return dict(zip(("lo95", "lo68", "median", "hi68", "hi95"), q))


def summarize(samples: np.ndarray, data: dict) -> dict:
    """everything the plots show, from the posterior draws."""
    n = int(data["n_points"][0])
    f = lambda k: np.asarray(data[k][0, :n], dtype=float)
    slopes = inner_slope(samples)
    calls = slope_calls(slopes[:, None])
    r_obs = f("radius")
    r_grid = np.geomspace(0.05, max(30.0, 1.5 * r_obs.max()), 120)
    prof = halo_profile(samples, r_grid)
    pick = samples[np.random.default_rng(0).permutation(len(samples))[:300]]
    rep = lambda a: np.repeat(a[None], len(pick), axis=0)
    curves = model_curve(pick, rep(r_obs), rep(f("v_gas")), rep(f("v_disk")), rep(f("v_bulge")),
                         np.full(len(pick), float(data["context"][0, 0])), rep(r_obs) > 0)
    med = np.median(samples, axis=0)
    out = {"samples": samples, "slopes": slopes, "p_core": float(calls["p_core"][0]), "p_cusp": float(calls["p_cusp"][0]),
           "call": str(calls["call"][0]), "r_grid": r_grid, "density": _bands(prof["rho"]), "slope": _bands(prof["slope"]),
           "curve": _bands(curves), "r_obs": r_obs, "v_obs": f("v_obs"), "e_v_obs": f("e_v_obs"),
           "v_gas": f("v_gas"), "v_disk": f("v_disk"), "v_bulge": f("v_bulge"),
           "ml_disk": float(10 ** med[IDX["log10_ml_disk"]]), "ml_bulge": float(10 ** med[IDX["log10_ml_bulge"]])}
    if np.any(data["theta"]):  # simulated galaxy: the truth is known
        truth = np.asarray(data["theta"][0], dtype=float)[None]
        t = halo_profile(truth, r_grid)
        out["truth"] = {"density": t["rho"][0], "slope": t["slope"][0], "slope_05": float(inner_slope(truth)[0])}
    return out


def formula_fits(data: dict, seed: int = 0) -> dict:
    """the quick nfw and burkert fits many papers quote (laplace errors), on the same points."""
    n = int(data["n_points"][0])
    f = lambda k: np.asarray(data[k][0, :n], dtype=float)
    out = {}
    for name in ("nfw", "burkert"):
        fit = fit_curve(name, f("radius"), f("v_obs"), f("e_v_obs"), f("v_gas"), f("v_disk"), f("v_bulge"),
                        np.random.default_rng(seed), n_samples=1000)
        c = slope_calls(fit["slope_samples"][:, None])
        out[name] = {"slopes": fit["slope_samples"], "p_core": float(c["p_core"][0]), "p_cusp": float(c["p_cusp"][0]),
                     "call": str(c["call"][0]), "chi2_red": fit["chi2"] / fit["dof"]}
    return out


def _table(app_name: str, local: Path) -> Path | None:
    """app/data/<app_name> (shipped with the app), else the local research output."""
    for path in (ROOT / "app" / "data" / app_name, local):
        if path.exists():
            return path
    return None


def precomputed_sparc(name: str) -> dict:
    """the paper's precomputed results for one sparc galaxy: mcmc / gp calls, flags, hayashi et al. 2026."""
    out = {}
    net = _table("sparc_network.csv", ROOT / "outputs" / "sparc" / "network" / "galaxies.csv")
    if net:
        row = pd.read_csv(net).set_index("name").loc[name]
        out |= {"flagged": bool(row["flagged"]), "constrained": bool(row["constrained"]), "science": bool(row["science"]),
                "inner_data": bool(row["data_inside_0p5kpc"])}
    for fit in ("nfw", "burkert", "gnfw", "gp"):
        path = _table(f"sparc_{fit}.csv", ROOT / "outputs" / "sparc" / fit / "galaxies.csv")
        if path:
            out[f"mcmc_{fit}"] = str(pd.read_csv(path).set_index("name").loc[name, "call"])
    hay = _table("sparc_hayashi.csv", ROOT / "outputs" / "tables" / "sparc_hayashi.csv")
    if hay:
        h = pd.read_csv(hay).set_index("name")
        if name in h.index:
            out["hayashi_slope"] = float(h.loc[name, "hayashi_slope_0p5kpc"])
    return out
