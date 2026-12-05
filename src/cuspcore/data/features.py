"""network inputs built from a batch of curves, in torch so they work on any device.

per point: log10 r and every velocity divided by the galaxy velocity scale (max |v_obs|).
per galaxy: catalog inclination and errors plus the scale, extent, point count and bulge flag,
so the absolute velocity and size information removed from the points is kept.
"""

from __future__ import annotations

import numpy as np
import torch

POINT_FEATURES = ("log10_r", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")
CONTEXT_FEATURES = ("inc_obs", "inc_err", "rel_dist_err", "log10_v_scale", "log10_r_last",
                    "log10_n_points", "has_bulge")
MIN_V_SCALE = 5.0  # km/s


def velocity_scale(v_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (v_obs.abs() * mask).amax(dim=1).clamp_min(MIN_V_SCALE)


def point_tokens(b: dict[str, torch.Tensor], mask: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale[:, None]
    log_r = torch.log10(torch.where(mask, b["radius"], torch.ones_like(b["radius"])))
    cols = [log_r] + [b[k] / s for k in ("v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")]
    return torch.stack(cols, dim=-1) * mask[..., None]


def galaxy_context(b: dict[str, torch.Tensor], mask: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    has_bulge = ((b["v_bulge"].abs() * mask).amax(dim=1) > 0).float()
    r_last = (b["radius"] * mask).amax(dim=1)
    return torch.column_stack([
        b["context"], torch.log10(scale), torch.log10(r_last),
        torch.log10(mask.sum(1).float()), has_bulge,
    ])


def context_numpy(d: dict[str, np.ndarray]) -> np.ndarray:
    """unstandardized context for whole arrays, used to fit the normalization stats."""
    b = {k: torch.from_numpy(np.asarray(d[k], dtype=np.float32)) for k in ("radius", "v_obs", "v_bulge", "context")}
    mask = b["radius"] > 0
    return galaxy_context(b, mask, velocity_scale(b["v_obs"], mask)).numpy()
