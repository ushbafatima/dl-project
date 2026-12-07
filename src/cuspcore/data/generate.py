"""parallel, reproducible dataset generation into npz shards.

every shard has its own seed derived from (base seed, split name, shard index), so the
output is identical no matter how many worker processes are used.
"""

from __future__ import annotations

import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..simulator.config_io import sim_config_from_dict, sim_config_to_dict
from ..simulator.simulate import simulate


def shard_seed(base_seed: int, split: str, shard: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([base_seed, zlib.crc32(split.encode()), shard])


def _make_shard(job: tuple) -> str:
    path, n, seed_seq, overrides = job
    data = simulate(n, np.random.default_rng(seed_seq), sim_config_from_dict(overrides))
    np.savez_compressed(path, **data)
    return path


def shard_jobs(spec: dict, out_dir: Path) -> list[tuple]:
    jobs = []
    for split, split_spec in spec["splits"].items():
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        n, size = split_spec["n"], spec["shard_size"]
        overrides = split_spec.get("sim", {})
        for k, start in enumerate(range(0, n, size)):
            path = str(out_dir / split / f"shard_{k:03d}.npz")
            jobs.append((path, min(size, n - start), shard_seed(spec["seed"], split, k), overrides))
    return jobs


def generate(spec: dict, out_dir: Path, workers: int = 1) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = shard_jobs(spec, out_dir)
    start = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_make_shard, jobs))
    else:
        for job in jobs:
            _make_shard(job)
    meta = {
        "spec": spec,
        "resolved_sim_configs": {s: sim_config_to_dict(sim_config_from_dict(v.get("sim")))
                                 for s, v in spec["splits"].items()},
        "n_shards": len(jobs),
        "seconds": round(time.time() - start, 1),
        "numpy_version": np.__version__,
    }
    _write_meta(out_dir / "meta.json", meta)
    return meta


def _write_meta(path: Path, meta: dict) -> None:
    """splits added later are merged into the existing record, so it always describes every split."""
    if path.exists():
        old = json.loads(path.read_text())
        meta = {**meta, "spec": {**meta["spec"], "splits": {**old["spec"]["splits"], **meta["spec"]["splits"]}},
                "resolved_sim_configs": {**old["resolved_sim_configs"], **meta["resolved_sim_configs"]},
                "n_shards": old["n_shards"] + meta["n_shards"], "seconds": old["seconds"] + meta["seconds"]}
    path.write_text(json.dumps(meta, indent=2))
