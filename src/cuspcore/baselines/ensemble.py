"""affine-invariant ensemble sampler run on many galaxies at once.

the same algorithm as emcee's default (goodman & weare 2010 stretch move, a = 2, walkers updated in two
halves), vectorized over galaxies so one numpy call advances every galaxy. emcee pays python overhead
per galaxy and step, which dominates for curves of a few dozen points.

stopping rule per galaxy, as in the emcee docs: chain longer than 50 integrated autocorrelation times
(estimated with emcee's own estimator) and tau changed by less than 1% since the last check.
converged galaxies stop moving and leave the batch. burn-in is 5 tau.
the chain is stored every `store_every` steps to keep memory small; tau is estimated on the stored chain
and scaled back, which can only overestimate it, so the rule stays conservative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from emcee.autocorr import integrated_time

from .posterior import HaloPosterior


@dataclass(frozen=True)
class EnsembleSettings:
    n_walkers: int = 32
    a: float = 2.0
    block: int = 500  # steps between convergence checks
    max_steps: int = 20000
    tau_factor: float = 50.0
    tau_rtol: float = 0.01
    burn_factor: float = 5.0
    store_every: int = 10
    ball: float = 1e-3  # start ball, relative to the prior box


def _stretch_half(post, x, lp, s, c, idx, rng, a):
    """move walkers s using walkers c of the same galaxy, in place."""
    b, n_s, p = len(idx), len(s), x.shape[-1]
    partner = x[:, c][np.arange(b)[:, None], rng.integers(0, len(c), (b, n_s))]
    z = ((a - 1.0) * rng.random((b, n_s)) + 1.0) ** 2 / a
    proposal = partner + z[..., None] * (x[:, s] - partner)
    lp_new = post(proposal, idx)
    accept = np.log(rng.random((b, n_s))) < (p - 1) * np.log(z) + lp_new - lp[:, s]
    x[:, s] = np.where(accept[..., None], proposal, x[:, s])
    lp[:, s] = np.where(accept, lp_new, lp[:, s])
    return accept


def sample(post: HaloPosterior, x0: np.ndarray, rng: np.random.Generator, settings: EnsembleSettings) -> dict:
    """x0 (b, p) start points. returns per galaxy the post burn-in chain and diagnostics."""
    st = settings
    b, p, w = x0.shape[0], post.ndim, st.n_walkers
    span = post.upper - post.lower
    x = x0[:, None] + st.ball * span[:, None] * rng.normal(size=(b, w, p))
    x = np.clip(x, post.lower[:, None] + 1e-6 * span[:, None], post.upper[:, None] - 1e-6 * span[:, None])
    if not np.all(np.isfinite(post(x0[:, None]))):
        raise ValueError("start points outside the prior support")
    lp = post(x)
    # walkers of the start ball that leave the support start at the start point instead
    x = np.where(np.isfinite(lp)[..., None], x, x0[:, None])
    lp = post(x)

    n_store = st.max_steps // st.store_every
    chain = np.zeros((n_store, b, w, p), dtype=np.float32)
    steps = np.zeros(b, dtype=int)
    accepted = np.zeros(b)
    tau = np.full((b, p), np.inf)
    converged = np.zeros(b, dtype=bool)
    active = np.arange(b)

    for it in range(1, st.max_steps + 1):
        xa, lpa = x[active], lp[active]
        perm = rng.permutation(w)
        for s, c in ((perm[: w // 2], perm[w // 2:]), (perm[w // 2:], perm[: w // 2])):
            accepted[active] += _stretch_half(post, xa, lpa, s, c, active, rng, st.a).sum(1)
        x[active], lp[active] = xa, lpa
        steps[active] = it
        if it % st.store_every == 0:
            chain[it // st.store_every - 1, active] = xa

        if it % st.block == 0:
            stored = it // st.store_every
            for g in active:
                new = st.store_every * integrated_time(chain[:stored, g], tol=0, quiet=True)
                long_enough = it > st.tau_factor * new.max()
                stable = np.all(np.abs(tau[g] - new) < st.tau_rtol * new)
                tau[g] = new
                converged[g] = long_enough and stable
            active = active[~converged[active]]
            if active.size == 0:
                break

    tau_max = tau.max(1)
    out = []
    for g in range(b):
        stored = steps[g] // st.store_every
        burn = min(int(np.ceil(st.burn_factor * tau_max[g] / st.store_every)), stored // 2)
        out.append(chain[burn:stored, g].reshape(-1, p).astype(float))
    return {"samples": out, "converged": converged, "n_steps": steps, "tau_max": tau_max,
            "acceptance": accepted / (steps * w)}
