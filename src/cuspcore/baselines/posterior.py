"""log posterior of parametric halo fits with m/l, distance and inclination as free nuisances,
for a batch of galaxies at once.

follows li et al. 2020 (arXiv 2001.10538): flat priors on log rho and log r_s, lognormal m/l,
gaussian distance and inclination around the catalog values. on simulated data the nuisance priors
are exactly the simulator's, so the fits get the true priors. the forward model is the simulator's:
halo at true radii, catalog baryon v^2 scaled by the distance factor, velocities by the sin(i) ratio.

parameters per galaxy, in this order: log10 amp, log10 r_s, shape..., then if free log10 m/l disk,
log10 m/l bulge, then if free log10 distance factor, true inclination (deg).
the bulge m/l is a parameter for every galaxy so the batch has one layout; without a bulge it only
follows its prior and has no effect on the curve, which leaves the other marginals unchanged.

amp is the halo v^2 / (4 pi g) at the outermost catalog radius. rho and r_s are strongly degenerate,
v at the last point is not. at fixed r_s and shape, log rho and log amp differ by a function of r_s and
shape only, so the jacobian is 1 and the flat prior on the (log rho, log r_s) box is unchanged. the box
is enforced on the derived log rho; the amp bounds are wide enough to never cut into it.

arrays: curves (b, n) with a mask, parameters (b, w, p) for w walkers per galaxy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import CLASSIFY_RADIUS_KPC, G
from ..simulator.simulate import SimConfig
from .fit import ML_BOUNDS, RHO_BOUNDS, RS_BOUNDS
from .profiles import PROFILES

INC_BOUNDS = (5.0, 90.0)  # same clip as the simulator
LOG_F_MAX_SIGMA = 6.0  # distance factor bounded at 6 sigma, the prior is negligible beyond
AMP_BOUNDS = (-10.0, 30.0)  # never active by default, the density box does the work
CURVE_KEYS = ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")


@dataclass(frozen=True)
class FitPriors:
    """flat halo box (in log rho, log r_s, plus an optional box in log amp) and the nuisance priors."""
    rho_bounds: tuple[float, float] = RHO_BOUNDS
    rs_bounds: tuple[float, float] = RS_BOUNDS
    amp_bounds: tuple[float, float] = AMP_BOUNDS
    ml_disk: tuple[float, float] = SimConfig().ml_disk_prior  # log10 mean, dex
    ml_bulge: tuple[float, float] = SimConfig().ml_bulge_prior
    free_ml: bool = True
    free_geometry: bool = True  # distance and inclination


LI2020_PRIORS = FitPriors(ml_disk=(np.log10(0.5), 0.1), ml_bulge=(np.log10(0.7), 0.1))


@dataclass
class Curves:
    """catalog-frame data of b galaxies, zero padded to a common length."""
    radius: np.ndarray
    v_obs: np.ndarray
    e_v_obs: np.ndarray
    v_gas: np.ndarray
    v_disk: np.ndarray
    v_bulge: np.ndarray
    mask: np.ndarray
    inc_obs: np.ndarray
    inc_err: np.ndarray
    rel_dist_err: np.ndarray

    @classmethod
    def from_split(cls, data: dict, idx: np.ndarray) -> "Curves":
        n = int(data["n_points"][idx].max())
        arr = {k: data[k][idx, :n].astype(float) for k in CURVE_KEYS}
        mask = np.arange(n)[None] < data["n_points"][idx][:, None]
        ctx = data["context"][idx].astype(float)
        return cls(**arr, mask=mask, inc_obs=ctx[:, 0], inc_err=ctx[:, 1], rel_dist_err=ctx[:, 2])

    @classmethod
    def from_arrays(cls, curves: list[dict]) -> "Curves":
        """from per-galaxy dicts with the curve keys and inc_obs, inc_err, rel_dist_err (e.g. sparc)."""
        n = max(len(c["radius"]) for c in curves)
        pad = lambda a: np.pad(np.asarray(a, float), (0, n - len(a)))
        arr = {k: np.stack([pad(c[k]) for c in curves]) for k in CURVE_KEYS}
        mask = np.stack([np.arange(n) < len(c["radius"]) for c in curves])
        scal = {k: np.array([float(c[k]) for c in curves]) for k in ("inc_obs", "inc_err", "rel_dist_err")}
        return cls(**arr, mask=mask, **scal)

    @property
    def n_points(self) -> np.ndarray:
        return self.mask.sum(1)

    @property
    def has_bulge(self) -> np.ndarray:
        return np.any(self.v_bulge != 0, axis=1)

    def galaxy(self, i: int) -> dict:
        """one unpadded curve, for the single-galaxy laplace fit."""
        m = self.mask[i]
        return {k: getattr(self, k)[i, m] for k in CURVE_KEYS}


@dataclass
class HaloPosterior:
    profile_name: str
    curves: Curves
    priors: FitPriors = field(default_factory=FitPriors)

    def __post_init__(self):
        self.profile = PROFILES[self.profile_name]
        c, p = self.curves, self.priors
        b = c.radius.shape[0]
        self.n_shape = len(self.profile.shape_names)
        self.log_f_sd = c.rel_dist_err / np.log(10)
        self.r_ref = np.take_along_axis(c.radius, (c.n_points - 1)[:, None], 1)[:, 0]
        self._r = np.where(c.mask, c.radius, 1.0)  # padded radii kept finite
        sq = lambda v: v * np.abs(v)
        self._v2_disk, self._v2_bulge, self._v2_gas = sq(c.v_disk), sq(c.v_bulge), sq(c.v_gas)

        names = ["log10_amp", "log10_rs", *self.profile.shape_names]
        lower = [np.full(b, p.amp_bounds[0]), np.full(b, p.rs_bounds[0])] + [np.full(b, lo) for lo, _ in self.profile.shape_bounds]
        upper = [np.full(b, p.amp_bounds[1]), np.full(b, p.rs_bounds[1])] + [np.full(b, hi) for _, hi in self.profile.shape_bounds]
        if p.free_ml:
            names += ["log10_ml_disk", "log10_ml_bulge"]
            lower += [np.full(b, ML_BOUNDS[0])] * 2
            upper += [np.full(b, ML_BOUNDS[1])] * 2
        if p.free_geometry:
            names += ["log10_dist_factor", "inc_true"]
            lower += [-LOG_F_MAX_SIGMA * self.log_f_sd, np.full(b, INC_BOUNDS[0])]
            upper += [LOG_F_MAX_SIGMA * self.log_f_sd, np.full(b, INC_BOUNDS[1])]
        self.names = tuple(names)
        self.lower, self.upper = np.stack(lower, 1), np.stack(upper, 1)  # (b, p)

    @property
    def ndim(self) -> int:
        return len(self.names)

    @property
    def n_free(self) -> np.ndarray:
        """fitted parameters per galaxy for chi2 / dof: geometry has informative priors and is not counted,
        the bulge m/l only counts with a bulge (same convention as the laplace fit)."""
        n = 2 + self.n_shape
        if self.priors.free_ml:
            n = n + 1 + self.curves.has_bulge.astype(int)
        return np.broadcast_to(n, self.curves.has_bulge.shape)

    def _log_unit_amp(self, log10_rs, shape, idx) -> np.ndarray:
        """log10 of halo v^2 / (4 pi g) at r_ref for unit density, shapes (b, w)."""
        v2 = self.profile.v2(0.0, log10_rs, shape, self.r_ref[idx][:, None])
        return np.log10(np.clip(v2, 1e-300, None) / (4 * np.pi * G))

    def unpack(self, x: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
        """(b, w, p) to named (b, w) columns, fixed nuisances filled in at their prior / catalog values."""
        cols = dict(zip(self.names, np.moveaxis(x, -1, 0)))
        shape = [cols[n] for n in self.profile.shape_names]
        full = lambda v: np.broadcast_to(v, x.shape[:2])
        return {
            "log10_rho": cols["log10_amp"] - self._log_unit_amp(cols["log10_rs"], shape, idx),
            "log10_rs": cols["log10_rs"], "shape": shape,
            "log10_ml_disk": cols.get("log10_ml_disk", full(self.priors.ml_disk[0])),
            "log10_ml_bulge": cols.get("log10_ml_bulge", full(self.priors.ml_bulge[0])),
            "log10_dist_factor": cols.get("log10_dist_factor", full(0.0)),
            "inc_true": cols.get("inc_true", full(self.curves.inc_obs[idx][:, None])),
        }

    def model(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """noiseless observed velocities, (b, w, n)."""
        u = self.unpack(x, idx)
        e = lambda a: np.asarray(a)[..., None]
        f = 10 ** e(u["log10_dist_factor"])
        shape = [e(s) for s in u["shape"]]
        v2 = self.profile.v2(e(u["log10_rho"]), e(u["log10_rs"]), shape, self._r[idx][:, None] * f)
        v2 = v2 + f * (10 ** e(u["log10_ml_disk"]) * self._v2_disk[idx][:, None]
                       + 10 ** e(u["log10_ml_bulge"]) * self._v2_bulge[idx][:, None] + self._v2_gas[idx][:, None])
        sin_ratio = np.sin(np.radians(e(u["inc_true"]))) / np.sin(np.radians(self.curves.inc_obs[idx]))[:, None, None]
        return np.sqrt(np.clip(v2, 0, None)) * sin_ratio

    def chi2(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        c = self.curves
        resid = (self.model(x, idx) - c.v_obs[idx][:, None]) / np.where(c.mask, c.e_v_obs, 1.0)[idx][:, None]
        return np.sum(np.where(c.mask[idx][:, None], resid, 0.0) ** 2, axis=-1)

    def log_prior(self, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        u, p, c = self.unpack(x, idx), self.priors, self.curves
        inside = np.all((x >= self.lower[idx][:, None]) & (x <= self.upper[idx][:, None]), axis=-1)
        inside &= (u["log10_rho"] >= p.rho_bounds[0]) & (u["log10_rho"] <= p.rho_bounds[1])
        lp = np.zeros(x.shape[:2])
        if p.free_ml:
            lp += -0.5 * ((u["log10_ml_disk"] - p.ml_disk[0]) / p.ml_disk[1]) ** 2
            lp += -0.5 * ((u["log10_ml_bulge"] - p.ml_bulge[0]) / p.ml_bulge[1]) ** 2
        if p.free_geometry:
            lp += -0.5 * (u["log10_dist_factor"] / self.log_f_sd[idx][:, None]) ** 2
            # the simulator reflects true inclinations above 90 deg, so the density folds back
            z = lambda i: -0.5 * ((i - c.inc_obs[idx][:, None]) / c.inc_err[idx][:, None]) ** 2
            lp += np.logaddexp(z(u["inc_true"]), z(180.0 - u["inc_true"]))
        return np.where(inside, lp, -np.inf)

    def __call__(self, x: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """log posterior up to a constant, (b, w). idx picks a subset of the galaxies."""
        idx = np.arange(self.curves.radius.shape[0]) if idx is None else idx
        lp = self.log_prior(x, idx)
        with np.errstate(all="ignore"):  # out-of-box points can overflow, they are discarded below
            chi2 = self.chi2(x, idx)
        return np.where(np.isfinite(lp), lp - 0.5 * chi2, -np.inf)

    def inner_slope(self, x: np.ndarray, idx: np.ndarray | None = None, rng=None) -> np.ndarray:
        """density slope at the cusp / core radius in true kpc, the quantity the network infers.
        rng is unused, it keeps the interface of the gp baseline, whose slope is a random draw."""
        idx = np.arange(self.curves.radius.shape[0]) if idx is None else idx
        u = self.unpack(x, idx)
        return self.profile.slope(CLASSIFY_RADIUS_KPC / 10 ** u["log10_rs"], *u["shape"])

    def start(self, laplace_params: np.ndarray) -> np.ndarray:
        """(b, p) start points from laplace fits (log rho, log r_s, shape, m/l disk, m/l bulge)."""
        k = 2 + self.n_shape
        idx = np.arange(laplace_params.shape[0])
        # laplace fits can sit on the box edge (e.g. no halo needed), start just inside it
        box = np.array([self.priors.rho_bounds, self.priors.rs_bounds, *self.profile.shape_bounds, ML_BOUNDS, ML_BOUNDS])
        margin = 0.01 * (box[:, 1] - box[:, 0])
        lap = np.clip(laplace_params, box[:, 0] + margin, box[:, 1] - margin)[:, None]
        x = [lap[..., 0] + self._log_unit_amp(lap[..., 1], [lap[..., j] for j in range(2, k)], idx)]
        x += [lap[..., j] for j in range(1, k)]
        if self.priors.free_ml:
            x += [lap[..., k], lap[..., k + 1]]
        if self.priors.free_geometry:
            x += [np.zeros_like(lap[..., 0]), np.minimum(self.curves.inc_obs[:, None], INC_BOUNDS[1] - 0.5)]
        x = np.stack(x, -1)[:, 0]
        span = self.upper - self.lower
        return np.clip(x, self.lower + 1e-3 * span, self.upper - 1e-3 * span)

