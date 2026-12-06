"""nested sampling (dynesty) of one galaxy's halo posterior: evidence for bayes factors and an independent
check of the mcmc samples. same likelihood and priors as HaloPosterior, written as a prior transform:
flat box in log rho and log r_s (and shape), lognormal m/l, distance factor normal truncated at the same
6 sigma, true inclination drawn the way the simulator draws it (catalog value plus error, reflected at 90).
"""

from __future__ import annotations

import dynesty
import numpy as np
from scipy.stats import norm

from .posterior import LOG_F_MAX_SIGMA, Curves, FitPriors, HaloPosterior

DYNESTY_SETTINGS = {"nlive": 500, "sample": "rslice", "bound": "multi"}
DLOGZ = 0.1


def _transform(post: HaloPosterior):
    p, c = post.priors, post.curves
    box = np.array([p.rho_bounds, p.rs_bounds, *post.profile.shape_bounds])
    k = len(box)
    f_lo, f_hi = norm.cdf(-LOG_F_MAX_SIGMA), norm.cdf(LOG_F_MAX_SIGMA)

    def transform(u: np.ndarray) -> np.ndarray:
        x = np.empty_like(u)
        x[:k] = box[:, 0] + u[:k] * (box[:, 1] - box[:, 0])
        j = k
        if p.free_ml:
            x[j] = p.ml_disk[0] + p.ml_disk[1] * norm.ppf(u[j])
            x[j + 1] = p.ml_bulge[0] + p.ml_bulge[1] * norm.ppf(u[j + 1])
            j += 2
        if p.free_geometry:
            x[j] = post.log_f_sd[0] * norm.ppf(f_lo + u[j] * (f_hi - f_lo))
            inc = c.inc_obs[0] + c.inc_err[0] * norm.ppf(u[j + 1])
            x[j + 1] = 180.0 - inc if inc > 90.0 else inc
        return x
    return transform


def _to_amp(post: HaloPosterior, x: np.ndarray) -> np.ndarray:
    """(n, p) rows in (log rho, ...) to the posterior's (log amp, ...) layout."""
    k = 2 + post.n_shape
    out = x.copy()
    out[:, 0] = x[:, 0] + post._log_unit_amp(x[None, :, 1], [x[None, :, j] for j in range(2, k)], np.array([0]))[0]
    return out


def run_dynesty(profile: str, curve: Curves, rng: np.random.Generator, priors: FitPriors | None = None,
                n_samples: int = 1000) -> dict:
    """curve holds one galaxy. returns log evidence with its error and equal-weight posterior draws."""
    post = HaloPosterior(profile, curve, priors or FitPriors())
    idx = np.array([0])

    def log_like(x: np.ndarray) -> float:
        z = _to_amp(post, x[None])
        if not np.isfinite(post.log_prior(z[None], idx)[0, 0]):  # inclination below 5 deg
            return -1e300
        return float(-0.5 * post.chi2(z[None], idx)[0, 0])

    sampler = dynesty.NestedSampler(log_like, _transform(post), post.ndim, rstate=rng, **DYNESTY_SETTINGS)
    sampler.run_nested(dlogz=DLOGZ, print_progress=False)
    res = sampler.results
    weights = np.exp(res.logwt - res.logz[-1])
    draws = _to_amp(post, res.samples[rng.choice(len(weights), n_samples, p=weights / weights.sum())])
    return {"log_z": float(res.logz[-1]), "log_z_err": float(res.logzerr[-1]), "samples": draws,
            "slope_samples": post.inner_slope(draws[None], idx)[0], "n_calls": int(np.sum(res.ncall))}
