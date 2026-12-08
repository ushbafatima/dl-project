"""gp results split by whether a galaxy has a point inside 0.5 kpc (protocol 5.4), next to the network.

    python scripts/gp_inner_split.py --out outputs/tables

on the first 500 galaxies of every test split, catalog radius as for sparc. bootstrap 95% intervals;
galaxies without a gp slope are counted and left out of the gp rows. writes gp_inner_split.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.constants import CLASSIFY_RADIUS_KPC  # noqa: E402
from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.bootstrap import bootstrap, load_any  # noqa: E402
from cuspcore.evaluation.split_report import TEST_SPLITS  # noqa: E402

METHODS = {"gp": "outputs/runs/mcmc_gp", "network (ensemble)": "outputs/runs/ensemble_fm"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--n-galaxies", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    rows = []
    for split in TEST_SPLITS:
        data = load_split(args.data_dir, split, args.n_galaxies)
        r = np.where(data["radius"] > 0, data["radius"], np.inf)
        inner = r.min(1) < CLASSIFY_RADIUS_KPC
        for name, path in METHODS.items():
            per = load_any(ROOT / path, split, args.n_galaxies)
            for label, group in (("point inside 0.5 kpc", inner), ("no point inside 0.5 kpc", ~inner)):
                keep = group & np.isfinite(per["sq_err"])
                stats = bootstrap({k: v[keep] for k, v in per.items()})
                rows.append({"split": split, "method": name, "group": label, "n": int(keep.sum()),
                             "n_without_slope": int((group & ~np.isfinite(per["sq_err"])).sum()),
                             **{f"{m}{s}": stats[m][k] for m in ("coverage_68", "coverage_95", "rmse")
                                for s, k in (("", "value"), ("_lo", "lo"), ("_hi", "hi"))}})
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "gp_inner_split.csv", index=False)
    print(table[["split", "method", "group", "n", "n_without_slope", "coverage_68", "coverage_95", "rmse"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
