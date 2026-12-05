"""fixed radial grid input for the mlp and cnn encoders.

points are binned in log10 r. observed velocities are inverse-variance averaged and the bin
error is the combined error, baryon curves are plain means. empty bins stay zero and are
flagged by an occupancy channel, nothing is interpolated.
"""

from __future__ import annotations

import torch

GRID_BINS = 32
GRID_LOG_R = (-1.3, 2.2)  # 0.05 to 160 kpc
GRID_CHANNELS = ("v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge", "occupied")


def bin_index(log_r: torch.Tensor, n_bins: int = GRID_BINS, bounds=GRID_LOG_R) -> torch.Tensor:
    lo, hi = bounds
    return ((log_r - lo) / (hi - lo) * n_bins).floor().clamp(0, n_bins - 1).long()


def to_grid(tokens: torch.Tensor, mask: torch.Tensor, n_bins: int = GRID_BINS) -> torch.Tensor:
    """tokens (b, n, 6) in POINT_FEATURES order to a grid (b, 6, n_bins)."""
    m = mask.float()
    idx = bin_index(tokens[..., 0], n_bins)
    scatter = lambda x: torch.zeros(x.shape[0], n_bins, device=x.device, dtype=x.dtype).scatter_add_(1, idx, x)

    w = m / tokens[..., 2].clamp_min(1e-4) ** 2
    sum_w = scatter(w)
    count = scatter(m)
    occupied = count > 0
    safe = lambda x: torch.where(occupied, x, torch.zeros_like(x))

    v_obs = safe(scatter(w * tokens[..., 1]) / sum_w.clamp_min(1e-12))
    e_v = safe(sum_w.clamp_min(1e-12).rsqrt())
    baryons = [safe(scatter(m * tokens[..., k]) / count.clamp_min(1)) for k in (3, 4, 5)]
    return torch.stack([v_obs, e_v, *baryons, occupied.float()], dim=1)
