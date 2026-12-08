"""the main comparison: the network ensemble against every baseline on the same galaxies (protocol 5, 14).

    python scripts/main_table.py --out outputs/tables

per split, the first 500 galaxies (the ones the baselines were run on). each method gets bootstrap 95%
intervals, and the paired difference network minus method on the same galaxies. galaxies a method has no
slope for (the gp's no-physical-draw case) are left out of that method's row and of its paired comparison,
and counted. writes main_comparison.csv (one row per method, split and metric) and paired.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.evaluation.bootstrap import bootstrap, load_any, paired  # noqa: E402
from cuspcore.evaluation.split_report import TEST_SPLITS  # noqa: E402

NETWORK = ("network (ensemble)", "outputs/runs/ensemble_fm")
BASELINES = [
    ("laplace nfw", "outputs/runs/baseline_nfw"), ("laplace burkert", "outputs/runs/baseline_burkert"),
    ("laplace gnfw", "outputs/runs/baseline_gnfw"), ("mcmc nfw", "outputs/runs/mcmc_nfw"),
    ("mcmc burkert", "outputs/runs/mcmc_burkert"), ("mcmc gnfw", "outputs/runs/mcmc_gnfw"), ("gp", "outputs/runs/mcmc_gp"),
]


def subset(per: dict, keep: np.ndarray) -> dict:
    return {k: v[keep] for k, v in per.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    parser.add_argument("--n-galaxies", type=int, default=500)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, diffs = [], []
    for split in args.splits:
        net = load_any(ROOT / NETWORK[1], split, args.n_galaxies)
        for name, path in [NETWORK] + BASELINES:
            per = load_any(ROOT / path, split, args.n_galaxies)
            if not np.array_equal(per["core"], net["core"]) or not np.array_equal(per["labeled"], net["labeled"]):
                raise ValueError(f"{name} on {split} is not on the same galaxies as the network")
            keep = np.isfinite(per["sq_err"])
            for metric, v in bootstrap(subset(per, keep), args.n_boot).items():
                rows.append({"method": name, "split": split, "metric": metric, **v, "n": int(keep.sum())})
            if name == NETWORK[0]:
                continue
            for metric, v in paired(subset(net, keep), subset(per, keep), args.n_boot).items():
                diffs.append({"method": name, "split": split, "metric": metric, **v, "n": int(keep.sum())})
        print(f"{split}: done", flush=True)
    table, paired_table = pd.DataFrame(rows), pd.DataFrame(diffs)
    table.to_csv(args.out / "main_comparison.csv", index=False)
    paired_table.to_csv(args.out / "paired.csv", index=False)
    show = table[table["metric"].isin(["coverage_68", "coverage_95", "rmse", "auc", "confidently_wrong"])]
    wide = show.pivot_table(index=["split", "method"], columns="metric", values="value", sort=False).round(3)
    print(wide.to_string())


if __name__ == "__main__":
    main()
