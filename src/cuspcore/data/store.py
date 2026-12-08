"""reading shards back and the normalization statistics fitted on the training split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..simulator.theta import THETA_NAMES
from .features import context_numpy

ARRAY_KEYS = ("radius", "v_obs", "e_v_obs", "v_model", "v_gas", "v_disk", "v_bulge", "n_points",
              "context", "theta", "gamma", "family", "log10_m200", "c200", "log10_mstar", "r_disk", "has_bulge")


def load_split(data_dir: Path, split: str, max_items: int | None = None) -> dict[str, np.ndarray]:
    shards = sorted((Path(data_dir) / split).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {Path(data_dir) / split}")
    parts, have = [], 0
    for path in shards:
        with np.load(path) as z:
            parts.append({k: z[k] for k in ARRAY_KEYS})
        have += len(parts[-1]["n_points"])
        if max_items and have >= max_items:
            break
    return {k: np.concatenate([p[k] for p in parts])[:max_items] for k in ARRAY_KEYS}


def fit_stats(train: dict[str, np.ndarray], inputs: str = "all") -> dict:
    """mean and std of theta and of the galaxy-level context features."""
    ctx = context_numpy(train, inputs)
    return {
        "theta_names": list(THETA_NAMES), "inputs": inputs,
        "theta_mean": train["theta"].mean(0).tolist(), "theta_std": train["theta"].std(0).tolist(),
        "context_mean": ctx.mean(0).tolist(), "context_std": np.maximum(ctx.std(0), 1e-6).tolist(),
    }


def save_stats(stats: dict, data_dir: Path) -> None:
    (Path(data_dir) / "stats.json").write_text(json.dumps(stats, indent=2))


def load_stats(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "stats.json").read_text())
