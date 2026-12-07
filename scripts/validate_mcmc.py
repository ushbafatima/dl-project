"""checks of the mcmc baselines before they are run on the test splits. val galaxies only.

    python scripts/validate_mcmc.py calibration --n 200
    python scripts/validate_mcmc.py agreement --n 12 --n-dynesty 4

calibration: mock curves drawn from the fitting model itself, on the radii, errors, baryons and catalog
values of val galaxies, with true parameters drawn from the fit prior. the posterior is then exact, so
68 / 95% intervals must contain the truth at those rates (simulation-based calibration). the halo box is
narrowed to physical velocities (40 to 200 km/s at the last point, r_s 1 to 20 kpc) for this check only;
the same box is used to draw the truths and to fit, which keeps the check exact.
agreement: on val galaxies with the real priors, the batched sampler against emcee (standard sparc setup,
200 walkers) and dynesty, the same posterior written three ways of sampling it.
writes outputs/validation/mcmc_<check>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kstest

from cuspcore.baselines.ensemble import EnsembleSettings
from cuspcore.baselines.mcmc import emcee_reference, mcmc_split, subset
from cuspcore.baselines.nested import run_dynesty
from cuspcore.baselines.posterior import LOG_F_MAX_SIGMA, Curves, FitPriors, HaloPosterior
from cuspcore.constants import G
from cuspcore.data.store import load_split

PROFILES = ("nfw", "burkert", "gnfw")
amp_of = lambda v_kms: float(np.log10(v_kms**2 / (4 * np.pi * G)))
CHECK_PRIORS = FitPriors(amp_bounds=(amp_of(40.0), amp_of(200.0)), rs_bounds=(0.0, 1.3))


def draw_truths(post: HaloPosterior, rng: np.random.Generator) -> np.ndarray:
    """one draw per galaxy from the fit prior, by rejection on the prior's support."""
    p, c = post.priors, post.curves
    b = c.radius.shape[0]
    x = np.zeros((b, post.ndim))
    todo = np.arange(b)
    while todo.size:
        n = todo.size
        cols = [rng.uniform(*p.amp_bounds, n), rng.uniform(*p.rs_bounds, n)]
        cols += [rng.uniform(lo, hi, n) for lo, hi in post.profile.shape_bounds]
        if p.free_ml:
            cols += [rng.normal(*p.ml_disk, n), rng.normal(*p.ml_bulge, n)]
        if p.free_geometry:
            z = rng.normal(size=n)
            cols.append(np.where(np.abs(z) < LOG_F_MAX_SIGMA, z, np.nan) * post.log_f_sd[todo])
            inc = c.inc_obs[todo] + c.inc_err[todo] * rng.normal(size=n)
            cols.append(np.where(inc > 90, 180 - inc, inc))
        x[todo] = np.column_stack(cols)
        ok = np.isfinite(post.log_prior(np.nan_to_num(x[todo], nan=1e9)[:, None], todo)[:, 0])
        todo = todo[~ok]
    return x


def coverage_report(draws: np.ndarray, truth: np.ndarray, names, slope_draws, slope_true) -> dict:
    """per parameter 68 / 95% central coverage and sbc ks distance, plus the inner slope."""
    def one(s, t):
        lo68, hi68, lo95, hi95 = np.quantile(s, [0.16, 0.84, 0.025, 0.975], axis=0)
        ranks = (s < t).mean(0)
        return {"coverage_68": float(((t >= lo68) & (t <= hi68)).mean()),
                "coverage_95": float(((t >= lo95) & (t <= hi95)).mean()),
                "sbc_ks_p": float(kstest(ranks, "uniform").pvalue),
                # per-galaxy ranks show how a failure looks: u-shape too narrow, hump too wide, slope shifted
                "ranks": ranks.round(4).tolist(),
                "post_sd_over_prior_sd": float(np.median(s.std(0)) / max(float(t.std()), 1e-12))}
    out = {name: one(draws[..., j], truth[:, j]) for j, name in enumerate(names)}
    out["inner_slope"] = one(slope_draws, slope_true)
    return out


def calibration(args) -> dict:
    data = load_split(args.data_dir, "val", args.n)
    rng = np.random.default_rng(args.seed)
    results = {"n": args.n, "priors": str(CHECK_PRIORS), "profiles": {}}
    for profile in args.profiles:
        curves = Curves.from_split(data, np.arange(args.n))
        post = HaloPosterior(profile, curves, CHECK_PRIORS)
        truth = draw_truths(post, rng)
        v = post.model(truth[:, None], np.arange(args.n))[:, 0]
        curves.v_obs = np.where(curves.mask, v + curves.e_v_obs * rng.normal(size=v.shape), 0.0)
        post = HaloPosterior(profile, curves, CHECK_PRIORS)
        fit = mcmc_split(profile, curves, CHECK_PRIORS, EnsembleSettings(max_steps=args.max_steps),
                         seed=args.seed, workers=args.workers)
        slope_true = post.inner_slope(truth[:, None])[:, 0]
        rep = coverage_report(fit["draws"], truth, fit["names"], fit["slope_samples"], slope_true)
        rep["converged"] = float(fit["converged"].mean())
        rep["steps_over_tau_unconverged"] = (fit["n_steps"] / fit["tau_max"])[~fit["converged"]].round(1).tolist()
        rep["ms_per_galaxy"] = float(fit["ms"].mean())
        results["profiles"][profile] = rep
        s = rep["inner_slope"]
        print(f"{profile:8s} slope cov68 {s['coverage_68']:.3f} cov95 {s['coverage_95']:.3f} sbc p {s['sbc_ks_p']:.2f} "
              f"| worst param cov68 {min(r['coverage_68'] for r in rep.values() if isinstance(r, dict)):.3f} "
              f"| converged {rep['converged']:.2f} | {rep['ms_per_galaxy']:.0f} ms/gal", flush=True)
    return results


def agreement(args) -> dict:
    data = load_split(args.data_dir, "val", args.n)
    curves = Curves.from_split(data, np.arange(args.n))
    rng = np.random.default_rng(args.seed)
    q = [0.16, 0.5, 0.84]
    results = {"n": args.n, "profiles": {}}
    for profile in args.profiles:
        batched = mcmc_split(profile, curves, settings=EnsembleSettings(max_steps=args.max_steps),
                             seed=args.seed, workers=args.workers)
        rows = []
        for i in range(args.n):
            row = {"batched": np.quantile(batched["slope_samples"][:, i], q).tolist(),
                   "batched_converged": bool(batched["converged"][i])}
            ref = emcee_reference(profile, curves, i, rng, max_steps=args.max_steps)
            row["emcee"] = np.quantile(ref["slope_samples"][:, 0], q).tolist()
            row["emcee_converged"] = bool(ref["converged"][0])
            if i < args.n_dynesty:
                dy = run_dynesty(profile, subset(curves, np.array([i])), rng)
                row["dynesty"] = np.quantile(dy["slope_samples"], q).tolist()
                row["log_z"], row["log_z_err"] = dy["log_z"], dy["log_z_err"]
            width = max(row["emcee"][2] - row["emcee"][0], 1e-3)
            row["median_shift_over_width"] = abs(row["batched"][1] - row["emcee"][1]) / width
            row["width_ratio"] = (row["batched"][2] - row["batched"][0]) / width
            rows.append(row)
            print(f"{profile:8s} {i:3d} batched {np.round(row['batched'], 2)} emcee {np.round(row['emcee'], 2)}"
                  + (f" dynesty {np.round(row['dynesty'], 2)}" if "dynesty" in row else ""), flush=True)
        results["profiles"][profile] = rows
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["calibration", "agreement"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--n-dynesty", type=int, default=4)
    parser.add_argument("--profiles", nargs="*", default=list(PROFILES))
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/validation"))
    args = parser.parse_args()
    results = calibration(args) if args.check == "calibration" else agreement(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"mcmc_{args.check}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
