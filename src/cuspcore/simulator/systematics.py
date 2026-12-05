"""optional systematics for robustness tests and augmentation."""

from __future__ import annotations

import numpy as np

from .observe import ObservationConfig


def inner_bias(rng, v, radii, mask, p: float, max_amp: float):
    # beam smearing lowers inner velocities over about one resolution element
    n = v.shape[0]
    amp = rng.uniform(0, max_amp, n) * (rng.random(n) < p)
    spacing = np.where(mask, np.diff(radii, prepend=0.0, axis=1), np.nan)
    beam = np.nanmedian(spacing, axis=1) * rng.uniform(0.5, 2.0, n)
    return v * (1 - amp[:, None] * np.exp(-radii / beam[:, None]))


def noncircular(rng, v, radii, p: float, max_kms: float, n_feat: int = 16):
    # smooth streaming motions: random fourier features of a squared exponential gp
    n = v.shape[0]
    amp = rng.uniform(0, max_kms, n) * (rng.random(n) < p)
    length = rng.uniform(0.5, 3.0, n)
    freq = rng.normal(0, 1, (n, n_feat)) / length[:, None]
    phase = rng.uniform(0, 2 * np.pi, (n, n_feat))
    field = np.sqrt(2.0 / n_feat) * np.cos(radii[:, :, None] * freq[:, None, :] + phase[:, None, :]).sum(-1)
    return v + amp[:, None] * field


def apply_systematics(rng, v, radii, mask, cfg: ObservationConfig):
    if cfg.p_inner_bias > 0:
        v = inner_bias(rng, v, radii, mask, cfg.p_inner_bias, cfg.inner_bias_max)
    if cfg.p_noncircular > 0:
        v = noncircular(rng, v, radii, cfg.p_noncircular, cfg.noncircular_max_kms)
    return np.where(mask, v, 0.0)
