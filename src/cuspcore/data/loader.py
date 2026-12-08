"""fast in-memory batching for simulated curves.

batches are sliced from tensors instead of collated item by item, padding is trimmed to the
longest curve in the batch, and the noise can be redrawn every epoch from the stored
noiseless curve (noise augmentation, effectively infinite noise realizations).
"""

from __future__ import annotations

import numpy as np
import torch

from .features import galaxy_context, input_scale, point_tokens
from .normalize import Normalizer

CURVE_KEYS = ("radius", "v_obs", "e_v_obs", "v_model", "v_gas", "v_disk", "v_bulge")
EXTRA_KEYS = ("family", "gamma")


class CurveLoader:
    def __init__(self, data: dict[str, np.ndarray], normalizer: Normalizer, batch_size: int = 256,
                 shuffle: bool = True, renoise: bool = False, seed: int = 0, device: str | torch.device = "cpu"):
        self.t = {k: torch.from_numpy(np.ascontiguousarray(data[k], dtype=np.float32))
                  for k in CURVE_KEYS + ("context", "theta")}
        self.t["n_points"] = torch.from_numpy(data["n_points"].astype(np.int64))
        for k in EXTRA_KEYS:
            self.t[k] = torch.from_numpy(np.asarray(data[k]))
        self.norm, self.batch_size, self.shuffle, self.renoise = normalizer, batch_size, shuffle, renoise
        self.device = torch.device(device)
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return (len(self.t["n_points"]) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.t["n_points"])
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            yield self.batch(order[start:start + self.batch_size])

    def batch(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        width = int(self.t["n_points"][idx].max())
        b = {k: self.t[k][idx, :width] for k in CURVE_KEYS}
        b |= {k: self.t[k][idx] for k in ("context", "theta", "n_points") + EXTRA_KEYS}
        if self.renoise:
            noise = torch.randn(b["v_obs"].shape, generator=self.gen)
            b["v_obs"] = (b["v_model"] + noise * b["e_v_obs"]) * (b["radius"] > 0)
        b = {k: v.to(self.device, non_blocking=True) for k, v in b.items()}
        return prepare(b, self.norm)


def prepare(b: dict[str, torch.Tensor], norm: Normalizer) -> dict[str, torch.Tensor]:
    """add network inputs to a raw batch: tokens, mask, standardized context and theta."""
    mask = b["radius"] > 0
    scale = input_scale(b, mask, norm.inputs)
    b["mask"] = mask
    b["tokens"] = point_tokens(b, mask, scale, norm.inputs)
    b["context_std"] = norm.context(galaxy_context(b, mask, scale))
    if "theta" in b:
        b["theta_std"] = norm.theta(b["theta"])
    return b
