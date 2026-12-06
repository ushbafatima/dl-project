"""collect metrics.json from many runs into one ablation table (printed and saved as csv).

    python scripts/compare_runs.py outputs/runs/* --split test --out outputs/tables/ablation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNS = {
    "mean_log_prob": lambda m: m.get("mean_log_prob"),
    "coverage_68": lambda m: m["mean_coverage_68"],
    "coverage_95": lambda m: m["mean_coverage_95"],
    "coverage_abs_error": lambda m: m["calibration"]["coverage_curve"]["mean_abs_error"],
    "tarp_area": lambda m: m["calibration"]["tarp_area"],
    "sbc_max_ks": lambda m: m["calibration"]["sbc_max_ks"],
    "inner_slope_rmse": lambda m: m["inner_slope"]["rmse"],
    "inner_slope_std": lambda m: m["inner_slope"]["mean_std"],
    "inner_slope_cov68": lambda m: m["inner_slope"]["coverage_68"],
    "inner_slope_cov95": lambda m: m["inner_slope"]["coverage_95"],
    "cusp_core_acc": lambda m: m["cusp_core"]["accuracy"],
    "cusp_core_auc": lambda m: m["cusp_core"]["auc"],
    "confidently_wrong": lambda m: m["cusp_core"]["confidently_wrong"],
    "predictive_in_68": lambda m: m["predictive"]["points_in_68"],
    "ms_per_galaxy": lambda m: m["ms_per_galaxy"],
}


def _get(column, split: dict):
    # baseline fits have no joint posterior, so calibration and predictive columns stay empty
    try:
        return column(split)
    except KeyError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        path = run / "metrics.json"
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())
        if args.split in metrics["splits"]:
            split = metrics["splits"][args.split]
            rows.append({"run": metrics["run"]} | {k: _get(f, split) for k, f in COLUMNS.items()})
    table = pd.DataFrame(rows).set_index("run").round(4)
    print(table.to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
