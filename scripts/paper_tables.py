"""paper-ready tables from results already in the repo: the main table, the seed table and parameter counts.

    python scripts/paper_tables.py

writes outputs/tables/main_comparison_paper.md and .tex (from main_comparison.csv), seeds_summary.csv (from each
seed's metrics.json, 2000 galaxies per split) and parameter_counts.csv (needs the best.pt checkpoints locally).
"""

from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
RUNS = ROOT / "outputs" / "runs"

METHODS = {"network (ensemble)": "Network (ours)", "mcmc gnfw": "MCMC gNFW", "mcmc nfw": "MCMC NFW",
           "mcmc burkert": "MCMC Burkert", "laplace gnfw": "Laplace gNFW", "laplace nfw": "Laplace NFW",
           "laplace burkert": "Laplace Burkert", "gp": "GP"}
COLS = [("coverage_95", "95% cov. (target 0.95)", 2), ("coverage_68", "68% cov. (target 0.68)", 2),
        ("confidently_wrong", "Conf. wrong (%)", 1), ("accuracy", "Accuracy", 2), ("auc", "AUC", 2),
        ("rmse", "Slope RMSE", 2)]
SPLITS = {"test": "Main test set", "test_dc14": "DC14 haloes", "test_exact": "Exact (no noise model mismatch)",
          "test_inner_bias": "Inner-bias", "test_noncircular": "Non-circular motion"}


def cell(row: pd.Series, key: str, digits: int) -> str:
    scale = 100 if key == "confidently_wrong" else 1
    v, lo, hi = (scale * row[k] for k in ("value", "lo", "hi"))
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main_table() -> None:
    df = pd.read_csv(TABLES / "main_comparison.csv")
    md = ["# Main comparison, ready for the paper", "",
          "Each cell is the value with its bootstrap 95% interval, on the first 500 galaxies of each split.",
          "Conf. wrong = a confident call (P >= 0.95) of the wrong class. The GP has 495 to 498 galaxies.", ""]
    tex = []
    for split, title in SPLITS.items():
        s = df[df.split == split]
        md += [f"## {title} ({split})", "", "| Method | " + " | ".join(c[1] for c in COLS) + " |",
               "|---" * (len(COLS) + 1) + "|"]
        tex += [f"% {title}", r"\begin{tabular}{l" + "c" * len(COLS) + "}", r"\hline",
                "Method & " + " & ".join(c[1].replace("%", r"\%") for c in COLS) + r" \\", r"\hline"]
        for method, name in METHODS.items():
            r = s[s.method == method].set_index("metric")
            cells = [cell(r.loc[k], k, d) for k, _, d in COLS]
            md.append(f"| {name} | " + " | ".join(cells) + " |")
            tex.append(f"{name} & " + " & ".join(cells) + r" \\")
        md.append("")
        tex += [r"\hline", r"\end{tabular}", ""]
    (TABLES / "main_comparison_paper.md").write_text("\n".join(md), encoding="utf-8")
    (TABLES / "main_comparison_paper.tex").write_text("\n".join(tex), encoding="utf-8")


def seed_table() -> None:
    files = {"seed0": RUNS / "transformer_flow_matching_full" / "metrics_fulltest.json",
             "seed1": RUNS / "transformer_flow_matching_full_seed1" / "metrics.json",
             "seed2": RUNS / "transformer_flow_matching_full_seed2" / "metrics.json",
             "ensemble": RUNS / "ensemble_fm" / "metrics.json"}
    metrics = {"coverage_68": ("inner_slope", "coverage_68"), "coverage_95": ("inner_slope", "coverage_95"),
               "rmse": ("inner_slope", "rmse"), "accuracy": ("cusp_core", "accuracy"),
               "auc": ("cusp_core", "auc"), "confidently_wrong": ("cusp_core", "confidently_wrong")}
    data = {k: json.loads(p.read_text())["splits"] for k, p in files.items()}
    rows = []
    for split in SPLITS:
        for name, (group, key) in metrics.items():
            seeds = [data[s][split][group][key] for s in ("seed0", "seed1", "seed2")]
            ens = data["ensemble"][split][group][key]
            rows.append([split, name, *(round(v, 4) for v in seeds), round(st.mean(seeds), 4),
                         round(st.stdev(seeds), 4), round(ens, 4)])
    with open(TABLES / "seeds_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "metric", "seed0", "seed1", "seed2", "seed_mean", "seed_std", "ensemble"])
        w.writerows(rows)


def parameter_counts() -> None:
    import torch

    rows = []
    for ckpt in sorted(RUNS.glob("*/best.pt")):
        if ckpt.parent.name == "smoke":
            continue
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        n = sum(v.numel() for k, v in state.items() if torch.is_tensor(v) and v.is_floating_point() and "running" not in k)
        rows.append([ckpt.parent.name, n, f"{n / 1e6:.2f}M"])
    if not rows:
        print("no checkpoints found, parameter_counts.csv left as is")
        return
    with open(TABLES / "parameter_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "parameters", "millions"])
        w.writerows(rows)


if __name__ == "__main__":
    main_table()
    seed_table()
    parameter_counts()
    print(f"wrote tables to {TABLES}")
