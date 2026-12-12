"""reproduce the headline result on a laptop cpu in about 5 minutes, from a fresh clone.

    python scripts/reproduce_key_results.py                   # 200 test galaxies
    python scripts/reproduce_key_results.py --n-galaxies 500  # the same 500 galaxies as the paper's table

1. regenerates the test split from its fixed seed and checks its fingerprint against the paper's data
2. runs the trained 3-seed model (app/models) on the first n galaxies
3. prints coverage, accuracy and confidently-wrong rate with bootstrap 95% intervals, next to the paper's values
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.bootstrap import bootstrap, load_any  # noqa: E402

PAPER_FINGERPRINT = "36894243933838ce"  # test split, sha256 of the first 200 parameter vectors
MODELS = [ROOT / "app" / "models" / f"transformer_flow_matching_full{s}" for s in ("", "_seed1", "_seed2")]
SHOWN = ["coverage_95", "coverage_68", "accuracy", "auc", "confidently_wrong"]


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def ensure_test_split(data_dir: Path) -> None:
    if not (data_dir / "test").exists():
        run([sys.executable, "scripts/generate_data.py", "--config", "configs/data/small.json",
             "--splits", "test", "--out", data_dir])
    theta = load_split(data_dir, "test")["theta"][:200]
    got = hashlib.sha256(np.ascontiguousarray(theta).tobytes()).hexdigest()[:16]
    status = "matches the paper's data" if got == PAPER_FINGERPRINT else f"DIFFERS from the paper's {PAPER_FINGERPRINT}"
    print(f"test split fingerprint {got}: {status}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-galaxies", type=int, default=200)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sims" / "small")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "reproduce")
    args = parser.parse_args()

    start = time.time()
    ensure_test_split(args.data_dir)
    run([sys.executable, "scripts/eval_ensemble.py", "--runs", *MODELS, "--splits", "test",
         "--data-dir", args.data_dir, "--n-galaxies", args.n_galaxies, "--log-prob-galaxies", 0,
         "--device", "cpu", "--out", args.out])

    mine = bootstrap(load_any(args.out, "test"), 1000)
    paper = pd.read_csv(ROOT / "outputs" / "tables" / "main_comparison.csv")
    paper = paper[(paper.method == "network (ensemble)") & (paper.split == "test")].set_index("metric")
    print(f"\n{'metric':20s} {'this run (' + str(args.n_galaxies) + ' galaxies)':>30s} {'paper (500 galaxies)':>28s}")
    for m in SHOWN:
        a, p = mine[m], paper.loc[m]
        print(f"{m:20s} {a['value']:>12.3f} [{a['lo']:.3f}, {a['hi']:.3f}] {p['value']:>12.3f} [{p['lo']:.3f}, {p['hi']:.3f}]")
    print(f"\ndone in {(time.time() - start) / 60:.1f} min; per-galaxy draws in {args.out / 'slopes'}")


if __name__ == "__main__":
    main()
