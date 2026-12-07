"""evaluate several trained runs on a gpu machine (e.g. colab) and keep a small bundle to bring back.

    python scripts/eval_bundle.py --runs-dir outputs/colab_eval --val-runs a b --test-runs c --out bundle

needs the run folders (best.pt, config.json) under --runs-dir. makes the data splits, prints the val
fingerprint and checkpoint hashes, runs scripts/evaluate.py per run and split, then writes per run:
metrics.json, figures/ and slopes/<split>.npz (inner slope draws, true slope, log prob) for the bootstrap.
the full sample caches stay behind, they are too large to download.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.sampling import cache_path, load_samples  # noqa: E402

VAL_SPLITS = ["val", "val_inner_bias", "val_noncircular"]
TEST_SPLITS = ["test", "test_dc14", "test_exact", "test_inner_bias", "test_noncircular"]


def sh(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def fingerprint(data_dir: Path) -> str:
    d = load_split(data_dir, "val")
    return hashlib.sha256(np.ascontiguousarray(d["theta"][:200]).tobytes()).hexdigest()[:16]


def slim(run_dir: Path, split: str, out_dir: Path) -> None:
    r = load_samples(cache_path(run_dir, split))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{split}.npz", slope_samples=inner_slope(r["samples"]).astype(np.float32),
                        slope_true=inner_slope(r["truth"]), log_prob=r["log_prob"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--val-runs", nargs="*", default=[])
    parser.add_argument("--test-runs", nargs="*", default=[])
    parser.add_argument("--data", default="small")
    parser.add_argument("--out", type=Path, default=Path("bundle"))
    args = parser.parse_args()

    data_dir = Path("data/sims") / args.data
    splits = (VAL_SPLITS if args.val_runs else []) + (TEST_SPLITS if args.test_runs else [])
    sh([sys.executable, "scripts/generate_data.py", "--config", f"configs/data/{args.data}.json",
        "--out", str(data_dir), "--splits", "val", *[s for s in splits if s != "val"]])
    print("fingerprint", fingerprint(ROOT / data_dir), flush=True)

    jobs = [(r, s) for r in args.val_runs for s in VAL_SPLITS] + [(r, s) for r in args.test_runs for s in TEST_SPLITS]
    for run in dict.fromkeys(r for r, _ in jobs):
        digest = hashlib.sha256((ROOT / args.runs_dir / run / "best.pt").read_bytes()).hexdigest()[:16]
        print(f"checkpoint {run} sha256 {digest}", flush=True)
    for run, split in jobs:
        run_dir = args.runs_dir / run
        sh([sys.executable, "-W", "ignore", "scripts/evaluate.py", "--run", str(run_dir),
            "--data-dir", str(data_dir), "--splits", split])
        slim(ROOT / run_dir, split, ROOT / args.out / run / "slopes")

    for run in dict.fromkeys(r for r, _ in jobs):
        src, dst = ROOT / args.runs_dir / run, ROOT / args.out / run
        shutil.copy(src / "metrics.json", dst / "metrics.json")
        shutil.copytree(src / "figures", dst / "figures", dirs_exist_ok=True)
    print(f"bundle in {ROOT / args.out}", flush=True)


if __name__ == "__main__":
    main()
