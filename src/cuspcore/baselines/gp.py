"""gaussian process baseline: a non-parametric dark matter curve with m/l, distance and inclination free
(protocol section 5.4).

the gp is on y(s) = v_dm^2 at s = ln r (true kpc). given the nuisances the data are linear in y:
    y_obs = (v_obs / sin_ratio)^2 - f (m/l_d v_disk^2 + m/l_b v_bulge^2 + v_gas^2)
with variance 4 v^2 e^2 + 2 e^4 (the variance of the square of a gaussian, v_obs and e scaled by sin_ratio),
so the gp marginal likelihood is exact in y. kernel: squared exponential in s, zero mean; amplitude
half-normal with scale max(v_obs)^2, length scale log-uniform on [0.3, 3]. the hyperparameters and nuisances
are sampled with the batched ensemble sampler, then y, y', y'' at 0.5 kpc are drawn jointly from the gp
posterior and the density slope is gamma = 2 - (y' + y'') / (y + y'). draws with y + y' <= 0 (negative
density) are rejected and the rejection rate is reported.

parameters: log10 a (gp amplitude, v^2 units), log10 l, log10 m/l disk, log10 m/l bulge, log10 distance
factor, true inclination. same layout conventions as HaloPosterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import CLASSIFY_RADIUS_KPC
from .fit import ML_BOUNDS
from .posterior import INC_BOUNDS, LOG_F_MAX_SIGMA, Curves, FitPriors

ELL_BOUNDS = (np.log10(0.3), np.log10(3.0))
AMP_SPAN = (-4.0, 1.0)  # log10 a within this many dex of log10 max(v_obs)^2
JITTER = 1e-9


@dataclass
class GPPosterior:
    curves: Curves
    priors: FitPriors = field(default_factory=FitPriors)
    profile_name: str = "gp"

    def __post_init__(self):
        c, p = self.curves, self.priors
        if not (p.free_ml and p.free_geometry):
            raise ValueError("the gp baseline is defined with m/l, distance and inclination free")
        b = c.radius.shape[0]
        self.n_shape = 0
        self.log_f_sd = c.rel_dist_err / np.log(10)
        self.amp_scale = np.max(np.where(c.mask, np.abs(c.v_obs), 0.0), axis=1) ** 2
        log_s = np.log10(self.amp_scale)
        self.names = ("log10_gp_amp", "log10_gp_ell", "log10_ml_disk", "log10_ml_bulge", "log10_dist_factor", "inc_true")
        self.lower = np.column_stack([log_s + AMP_SPAN[0], np.full(b, ELL_BOUNDS[0]), np.full(b, ML_BOUNDS[0]),
                                      np.full(b, ML_BOUNDS[0]), -LOG_F_MAX_SIGMA * self.log_f_sd, np.full(b, INC_BOUNDS[0])])
        self.upper = np.column_stack([log_s + AMP_SPAN[1], np.full(b, ELL_BOUNDS[1]), np.full(b, ML_BOUNDS[1]),
                                      np.full(b, ML_BOUNDS[1]), LOG_F_MAX_SIGMA * self.log_f_sd, np.full(b, INC_BOUNDS[1])])
        sq = lambda v: v * np.abs(v)
        self._bary = (sq(c.v_disk), sq(c.v_bulge), sq(c.v_gas))
        self._r = np.where(c.mask, c.radius, 1.0)

    @property
    def ndim(self) -> int:
        return len(self.names)

    @property
    def n_free(self) -> np.ndarray:
        return np.full(self.curves.radius.shape[0], 2)  # not used for the gp, kept for the shared summary

    def _data(self, x, idx):
        """y_obs, its variance and s = ln r_true, all (b, w, n), plus the mask (b, 1, n)."""
        c = self.curves
        e = lambda a: a[..., None]
        a, ell, ml_d, ml_b, log_f, inc = np.moveaxis(x, -1, 0)
        f = 10 ** e(log_f)
        sin_ratio = np.sin(np.radians(e(inc))) / np.sin(np.radians(c.inc_obs[idx]))[:, None, None]
        v = c.v_obs[idx][:, None] / sin_ratio
        err = np.where(c.mask, c.e_v_obs, 1.0)[idx][:, None] / sin_ratio
        vd2, vb2, vg2 = (arr[idx][:, None] for arr in self._bary)
        y = v**2 - f * (10 ** e(ml_d) * vd2 + 10 ** e(ml_b) * vb2 + vg2)
        var = 4 * v**2 * err**2 + 2 * err**4
        s = np.log(self._r[idx][:, None] * f)
        return y, var, s, c.mask[idx][:, None]

    def _cov(self, s1, s2, a, ell):
        d = s1[..., :, None] - s2[..., None, :]
        return (10 ** a)[..., None, None] ** 2 * np.exp(-0.5 * d**2 / (10 ** ell)[..., None, None] ** 2)

    def _factor(self, x, idx):
        """cholesky of the data covariance with padded points decoupled, and the masked y."""
        y, var, s, mask = self._data(x, idx)
        a, ell = x[..., 0], x[..., 1]
        m2 = mask[..., :, None] & mask[..., None, :]
        k = np.where(m2, self._cov(s, s, a, ell), 0.0)
        diag = np.where(mask, var, 1.0) + JITTER * (10 ** a)[..., None] ** 2
        k = k + diag[..., None] * np.eye(s.shape[-1])
        return np.linalg.cholesky(k), np.where(mask, y, 0.0), s, mask

    def log_prior(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        p, c = self.priors, self.curves
        inside = np.all((x >= self.lower[idx][:, None]) & (x <= self.upper[idx][:, None]), axis=-1)
        a = 10 ** x[..., 0]
        # half-normal on a, written in log10 a (jacobian a)
        lp = -0.5 * (a / self.amp_scale[idx][:, None]) ** 2 + np.log(a)
        lp += -0.5 * ((x[..., 2] - p.ml_disk[0]) / p.ml_disk[1]) ** 2
        lp += -0.5 * ((x[..., 3] - p.ml_bulge[0]) / p.ml_bulge[1]) ** 2
        lp += -0.5 * (x[..., 4] / self.log_f_sd[idx][:, None]) ** 2
        z = lambda i: -0.5 * ((i - c.inc_obs[idx][:, None]) / c.inc_err[idx][:, None]) ** 2
        lp += np.logaddexp(z(x[..., 5]), z(180.0 - x[..., 5]))
        return np.where(inside, lp, -np.inf)

    def __call__(self, x: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        idx = np.arange(self.curves.radius.shape[0]) if idx is None else idx
        lp = self.log_prior(x, idx)
        ok = np.isfinite(lp)
        safe = np.where(ok[..., None], x, 0.5 * (self.lower[idx] + self.upper[idx])[:, None])
        chol, y, _, _ = self._factor(safe, idx)
        alpha = np.linalg.solve(chol, y[..., None])[..., 0]
        log_like = -0.5 * np.sum(alpha**2, -1) - np.sum(np.log(np.diagonal(chol, axis1=-2, axis2=-1)), -1)
        return np.where(ok, lp + log_like, -np.inf)

    def conditional_at(self, x: np.ndarray, idx: np.ndarray, r_kpc: float = CLASSIFY_RADIUS_KPC):
        """gp posterior mean (b, w, 3) and covariance (b, w, 3, 3) of y, y', y'' at r_kpc (true)."""
        chol, y, s, mask = self._factor(x, idx)
        a2, l2 = (10 ** x[..., 0]) ** 2, (10 ** x[..., 1]) ** 2
        d = np.log(r_kpc) - s  # (b, w, n)
        kern = a2[..., None] * np.exp(-0.5 * d**2 / l2[..., None])
        # covariance of (y, y', y'') at s* with y at the data, derivatives taken at s*
        cross = np.stack([kern, -d / l2[..., None] * kern, (d**2 / l2[..., None] ** 2 - 1 / l2[..., None]) * kern], -1)
        cross = np.where(mask[..., None], cross, 0.0)
        v = np.linalg.solve(chol, cross)  # (b, w, n, 3)
        mean = np.einsum("...nk,...n->...k", v, np.linalg.solve(chol, y[..., None])[..., 0])
        prior = np.zeros(x.shape[:-1] + (3, 3))
        prior[..., 0, 0], prior[..., 1, 1], prior[..., 2, 2] = a2, a2 / l2, 3 * a2 / l2**2
        prior[..., 0, 2] = prior[..., 2, 0] = -a2 / l2
        return mean, prior - np.einsum("...nk,...nj->...kj", v, v)

    def inner_slope(self, x: np.ndarray, idx: np.ndarray | None = None, rng: np.random.Generator | None = None,
                    return_rejected: bool = False):
        """one joint draw of (y, y', y'') per parameter row, turned into the slope at 0.5 kpc.
        rows whose draw has y + y' <= 0 get a new draw (up to 50 tries); still invalid rows are nan."""
        idx = np.arange(self.curves.radius.shape[0]) if idx is None else idx
        rng = rng or np.random.default_rng(0)
        mean, cov = self.conditional_at(x, idx)
        chol = np.linalg.cholesky(cov + 1e-9 * np.eye(3) * np.abs(cov[..., :1, :1]).max())
        slope = np.full(x.shape[:-1], np.nan)
        rejected = np.zeros(x.shape[:-1])
        for _ in range(50):
            todo = np.isnan(slope)
            if not todo.any():
                break
            draw = mean + np.einsum("...kj,...j->...k", chol, rng.normal(size=mean.shape))
            y, y1, y2 = np.moveaxis(draw, -1, 0)
            good = todo & (y + y1 > 0)
            slope = np.where(good, 2 - (y1 + y2) / np.where(good, y + y1, 1.0), slope)
            rejected += todo & ~good
        return (slope, rejected) if return_rejected else slope

    def chi2(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """velocity chi2 of the gp posterior mean curve at the data, a fit-quality summary."""
        chol, y, _, mask = self._factor(x, idx)
        yd, var, _, _ = self._data(x, idx)
        alpha = np.linalg.solve(np.swapaxes(chol, -1, -2), np.linalg.solve(chol, y[..., None]))[..., 0]
        resid = np.where(mask, var * alpha, 0.0)  # y_obs - posterior mean = noise variance times alpha
        return np.sum(np.where(mask, resid**2 / np.where(mask, var, 1.0), 0.0), -1)

    def start(self, _laplace=None) -> np.ndarray:
        c, p = self.curves, self.priors
        b = c.radius.shape[0]
        x = np.column_stack([np.log10(self.amp_scale) - 0.3, np.zeros(b), np.full(b, p.ml_disk[0]),
                             np.full(b, p.ml_bulge[0]), np.zeros(b), np.minimum(c.inc_obs, INC_BOUNDS[1] - 0.5)])
        span = self.upper - self.lower
        return np.clip(x, self.lower + 1e-3 * span, self.upper - 1e-3 * span)
