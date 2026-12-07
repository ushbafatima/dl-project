"""mcmc fits of the parametric baselines: batched ensemble sampler for whole splits, emcee as the reference.

both samplers use the same HaloPosterior, so a comparison between them checks the sampler alone.
start points come from the laplace fits (fit.py), in a small ball as in li et al. 2020.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields

import emcee
import numpy as np

from .ensemble import EnsembleSettings, sample
from .fit import fit_curve
from .gp import GPPosterior
from .posterior import Curves, FitPriors, HaloPosterior


def subset(curves: Curves, idx: np.ndarray) -> Curves:
    """galaxies idx, trimmed to their longest curve."""
    n = int(curves.n_points[idx].max())
    pick = lambda a: a[idx][:, :n] if a.ndim == 2 else a[idx]
    return Curves(**{f.name: pick(getattr(curves, f.name)) for f in fields(Curves)})


def laplace_starts(profile_name: str, curves: Curves, rng: np.random.Generator) -> np.ndarray:
    """best-fit (log rho, log r_s, shape, m/l disk, m/l bulge) per galaxy."""
    fits = []
    for i in range(curves.radius.shape[0]):
        g = curves.galaxy(i)
        fit = fit_curve(profile_name, g["radius"], g["v_obs"], g["e_v_obs"], g["v_gas"], g["v_disk"], g["v_bulge"],
                        rng, n_samples=1)
        fits.append(fit["params"])
    return np.stack(fits)


def make_posterior(profile: str, curves: Curves, priors: FitPriors, rng: np.random.Generator):
    """the posterior and its start points: laplace fits for the profiles, a fixed guess for the gp."""
    if profile == "gp":
        post = GPPosterior(curves, priors)
        return post, post.start()
    post = HaloPosterior(profile, curves, priors)
    return post, post.start(laplace_starts(profile, curves, rng))


MAX_REFILLS = 50  # gp: rounds of fresh joint draws before a galaxy is marked as having no slope


def summarize(post, run: dict, rng: np.random.Generator, n_samples: int) -> dict:
    """inner slope draws (s, b), parameter draws (s, b, p), best-fit chi2 and diagnostics per galaxy."""
    b = len(run["samples"])
    slopes, draws, chi2, medians, invalid = [], [], np.zeros(b), [], np.zeros(b)
    for g, s in enumerate(run["samples"]):
        idx = np.array([g])
        pick = s[rng.choice(len(s), n_samples, replace=len(s) < n_samples)]
        slope = post.inner_slope(pick[None], idx, rng)[0]
        # gp only: unphysical joint draws are dropped whole and replaced by fresh joint draws
        tried, ok = len(slope), np.isfinite(slope)
        slope, pick = slope[ok], pick[ok]
        for _ in range(MAX_REFILLS):
            if len(slope) >= n_samples:
                break
            more = s[rng.choice(len(s), n_samples)]
            extra = post.inner_slope(more[None], idx, rng)[0]
            tried += len(extra)
            slope, pick = np.concatenate([slope, extra[np.isfinite(extra)]]), np.concatenate([pick, more[np.isfinite(extra)]])
        invalid[g] = 1 - len(slope) / tried
        if len(slope) < n_samples:  # almost every draw unphysical: no slope estimate for this galaxy
            slope, pick = np.full(n_samples, np.nan), np.full((n_samples, s.shape[1]), np.nan)
        slope, pick = slope[:n_samples], pick[:n_samples]
        slopes.append(slope)
        draws.append(pick)
        lp = post(s[None], idx)[0]
        chi2[g] = post.chi2(s[np.argmax(lp)][None, None], idx)[0, 0]
        medians.append(np.median(s, axis=0))
    return {"slope_samples": np.stack(slopes, axis=1), "draws": np.stack(draws, axis=1), "chi2": chi2,
            "dof": np.maximum(post.curves.n_points - post.n_free, 1), "median": np.stack(medians),
            "names": post.names, "converged": run["converged"], "n_steps": run["n_steps"],
            "tau_max": run["tau_max"], "acceptance": run["acceptance"], "invalid_slope_frac": invalid}


@dataclass(frozen=True)
class _Job:
    profile: str
    curves: Curves
    priors: FitPriors
    settings: EnsembleSettings
    seed: tuple
    n_samples: int


def _run_chunk(job: _Job) -> dict:
    start = time.perf_counter()
    rng = np.random.default_rng(list(job.seed))
    post, x0 = make_posterior(job.profile, job.curves, job.priors, rng)
    out = summarize(post, sample(post, x0, rng, job.settings), rng, job.n_samples)
    out["ms"] = np.full(len(x0), 1000 * (time.perf_counter() - start) / len(x0))
    return out


def mcmc_split(profile: str, curves: Curves, priors: FitPriors | None = None,
               settings: EnsembleSettings | None = None, n_samples: int = 1000, seed: int = 0,
               chunk: int = 64, workers: int | None = None) -> dict:
    """all galaxies of a split. chunks group galaxies of similar length so padding stays small,
    results come back in the original order. ms is wall time per galaxy within its chunk."""
    priors, settings = priors or FitPriors(), settings or EnsembleSettings()
    order = np.argsort(curves.n_points, kind="stable")
    jobs = [_Job(profile, subset(curves, order[s:s + chunk]), priors, settings, (seed, k), n_samples)
            for k, s in enumerate(range(0, len(order), chunk))]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_run_chunk, jobs))

    inverse = np.argsort(order)
    cat = lambda key, axis=0: np.concatenate([p[key] for p in parts], axis=axis)
    out = {key: cat(key)[inverse] for key in ("chi2", "dof", "median", "converged", "n_steps", "tau_max",
                                               "acceptance", "ms", "invalid_slope_frac")}
    out["slope_samples"] = cat("slope_samples", axis=1)[:, inverse]
    out["draws"] = cat("draws", axis=1)[:, inverse]
    out["names"] = parts[0]["names"]
    return out


def emcee_reference(profile: str, curves: Curves, i: int, rng: np.random.Generator,
                    priors: FitPriors | None = None, n_walkers: int = 200, max_steps: int = 20000,
                    n_samples: int = 1000) -> dict:
    """one galaxy with emcee itself (li et al. 2020 setup, 200 walkers), same posterior and stopping rule."""
    priors = priors or FitPriors()
    post = HaloPosterior(profile, subset(curves, np.array([i])), priors)
    x0 = post.start(laplace_starts(profile, post.curves, rng))[0]
    span = post.upper[0] - post.lower[0]
    walkers = np.clip(x0 + 1e-3 * span * rng.normal(size=(n_walkers, post.ndim)),
                      post.lower[0] + 1e-6 * span, post.upper[0] - 1e-6 * span)
    sampler = emcee.EnsembleSampler(n_walkers, post.ndim, lambda x: post(x[None])[0], vectorize=True)
    sampler.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()

    old_tau, state, converged = np.inf, walkers, False
    while sampler.iteration < max_steps:
        state = sampler.run_mcmc(state, 500, progress=False)
        tau = sampler.get_autocorr_time(tol=0)
        if sampler.iteration > 50 * tau.max() and np.all(np.abs(old_tau - tau) < 0.01 * tau):
            converged = True
            break
        old_tau = tau
    flat = sampler.get_chain(discard=int(min(5 * tau.max(), sampler.iteration // 2)), flat=True)
    run = {"samples": [flat], "converged": np.array([converged]), "n_steps": np.array([sampler.iteration]),
           "tau_max": np.array([tau.max()]), "acceptance": np.array([sampler.acceptance_fraction.mean()])}
    return summarize(post, run, rng, n_samples)
