"""draw posterior samples for a whole split once and cache them, so metrics and figures reuse them."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..data.loader import CurveLoader
from ..data.normalize import Normalizer
from ..models.npe import NPE


@torch.no_grad()
def sample_split(model: NPE, data: dict, n_samples: int, lp_limit: int, batch_size: int = 250,
                 device: str | torch.device = "cpu") -> dict[str, np.ndarray]:
    loader = CurveLoader(data, Normalizer(model.stats, device), batch_size, shuffle=False, device=device)
    samples, log_prob, seen, seconds = [], [], 0, 0.0
    for batch in loader:
        t0 = time.time()
        samples.append(model.sample(batch, n_samples).cpu().numpy())
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        seconds += time.time() - t0
        if seen < lp_limit:
            log_prob.append(model.log_prob(batch).cpu().numpy())
        seen += len(batch["theta"])
    out = {"samples": np.concatenate(samples, axis=1), "truth": data["theta"].astype(np.float64),
           "ms_per_galaxy": np.array(1000 * seconds / seen)}
    if log_prob:
        out["log_prob"] = np.concatenate(log_prob)
    return out


def pooled_samples(runs: list[Path], data: dict, n_samples: int, device) -> np.ndarray:
    """the seed ensemble (protocol 12): n_samples from each run's best.pt, stacked, (runs * n, b, p)."""
    from ..training.trainer import load_model  # here to keep the module import light
    parts = []
    for run in runs:
        model = load_model(Path(run) / "best.pt", device)
        parts.append(sample_split(model, data, n_samples, lp_limit=0, device=device)["samples"])
    return np.concatenate(parts, axis=0)


def cache_path(run_dir: Path, split: str) -> Path:
    return Path(run_dir) / "samples" / f"{split}.npz"


def save_samples(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)


def load_samples(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
