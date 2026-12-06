"""analytic halo profiles used by the classic fitting baselines: nfw, burkert and generalized nfw.

every profile is rho_s f(r / r_s). enclosed mass is 4 pi rho_s r_s^3 m(x), so v^2 = 4 pi g rho_s r_s^2 m(x) / x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import hyp2f1

from ..constants import G, GAMMA_INNER_MAX


def _nfw_mass(x):
    return np.log1p(x) - x / (1 + x)


def _burkert_mass(x):
    return 0.25 * (np.log((1 + x) ** 2 * (1 + x**2)) - 2 * np.arctan(x))


def _gnfw_mass(x, g):
    # integral of t^(2-g) (1+t)^(g-3) from 0 to x
    return x ** (3 - g) / (3 - g) * hyp2f1(3 - g, 3 - g, 4 - g, -x)


@dataclass(frozen=True)
class Profile:
    name: str
    mass: Callable  # m(x, *shape)
    slope: Callable  # -dln rho / dln r at x, *shape
    shape_names: tuple[str, ...] = ()
    shape_bounds: tuple[tuple[float, float], ...] = ()
    shape_init: tuple[float, ...] = ()

    def v2(self, log10_rho: float, log10_rs: float, shape, r: np.ndarray) -> np.ndarray:
        rs = 10**log10_rs
        x = r / rs
        return 4 * np.pi * G * 10**log10_rho * rs**2 * self.mass(x, *shape) / x


PROFILES = {
    "nfw": Profile("nfw", _nfw_mass, lambda x: 1 + 2 * x / (1 + x)),
    "burkert": Profile("burkert", _burkert_mass, lambda x: x / (1 + x) + 2 * x**2 / (1 + x**2)),
    "gnfw": Profile("gnfw", _gnfw_mass, lambda x, g: g + (3 - g) * x / (1 + x),
                    ("gamma_inner",), ((0.0, GAMMA_INNER_MAX),), (1.0,)),
}
