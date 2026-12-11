"""per-seed and ensemble results with bootstrap 95% intervals on the 2000-galaxy splits (protocol sec. 12).

    python scripts/seed_table.py --ensemble outputs/runs/ensemble_fm --seeds <seed0 dir> <seed1 dir> <seed2 dir>

each directory needs samples/<split>.npz or slopes/<split>.npz (written by evaluate.py, eval_bundle.py or
eval_ensemble.py). writes outputs/tables/seeds.csv (one row per method, split and metric, with the interval)
and outputs/tables/seeds_summary.csv (mean and standard deviation over the seeds, next to the ensemble).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.evaluation.bootstrap import bootstrap, load_any  # noqa: E402
from cuspcore.evaluation.split_report import TEST_SPLITS  # noqa: E402

SHIFT_SPLITS = ("test_shift_ml", "test_shift_mass", "test_shift_errors", "test_shift_cores", "test_shift_cusps")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", type=Path, default=Path("outputs/runs/ensemble_fm"))
    parser.add_argument("--seeds", nargs=3, type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(TEST_SPLITS) + list(SHIFT_SPLITS))
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    methods = [("ensemble", args.ensemble)] + [(f"seed {i}", d) for i, d in enumerate(args.seeds)]
    rows = []
    for split in args.splits:
        for name, run_dir in methods:
            try:
                per = load_any(run_dir, split, args.n_galaxies)
            except FileNotFoundError:
                print(f"skip {name} on {split}: no samples or slopes file in {run_dir}")
                continue
            for metric, v in bootstrap(per, args.n_boot).items():
                rows.append({"method": name, "split": split, "metric": metric, **v, "n": len(per["in68"])})
        print(f"{split}: done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "seeds.csv", index=False)

    seeds = table[table["method"].str.startswith("seed")]
    spread = seeds.groupby(["split", "metric"])["value"].agg(seed_mean="mean", seed_std="std").reset_index()
    ens = table[table["method"] == "ensemble"][["split", "metric", "value", "lo", "hi"]]
    ens = ens.rename(columns={"value": "ensemble", "lo": "ensemble_lo", "hi": "ensemble_hi"})
    summary = ens.merge(spread, on=["split", "metric"], how="outer")
    summary.to_csv(args.out / "seeds_summary.csv", index=False)
    show = summary[summary["metric"].isin(["coverage_68", "coverage_95", "rmse", "auc"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
