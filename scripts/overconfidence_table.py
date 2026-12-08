"""overconfidence decomposition (protocol 6) on the first 500 test galaxies, with bootstrap 95% intervals.

    python scripts/overconfidence_table.py --out outputs/tables

per profile: laplace with nuisances fixed -> mcmc with distance and inclination fixed (m/l free) -> mcmc with
everything marginalized; then gp and the network. steps 1 to 2 measure the error approximation, 2 to 3 the
fixed nuisances, 3 to gp / network the profile shape. mcmc with m/l fixed (distance and inclination free) is
an extra row for the m/l fixed vs free comparison (5.5). writes overconfidence.csv.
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

METRICS = ("coverage_68", "coverage_95", "rmse", "confidently_wrong")


def rows_for(profile: str) -> list[tuple[str, str, str]]:
    return [(profile, "1 laplace, nuisances fixed", f"baseline_{profile}"),
            (profile, "2 mcmc, distance and inclination fixed", f"mcmc_{profile}_fixed_geometry"),
            (profile, "3 mcmc, everything marginalized", f"mcmc_{profile}"),
            (profile, "extra: mcmc, m/l fixed", f"mcmc_{profile}_fixed_ml")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-galaxies", type=int, default=500)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = [r for p in ("nfw", "burkert", "gnfw") for r in rows_for(p)]
    plan += [("free", "4 gp", "mcmc_gp"), ("free", "5 network (ensemble)", "ensemble_fm")]
    ref = load_any(ROOT / "outputs/runs/ensemble_fm", args.split, args.n_galaxies)
    rows = []
    for profile, step, run in plan:
        per = load_any(ROOT / "outputs/runs" / run, args.split, args.n_galaxies)
        if not np.array_equal(per["core"], ref["core"]):
            raise ValueError(f"{run} is not on the same galaxies")
        keep = np.isfinite(per["sq_err"])
        stats = bootstrap({k: v[keep] for k, v in per.items()}, args.n_boot)
        row = {"profile": profile, "step": step, "run": run, "n": int(keep.sum())}
        for m in METRICS:
            row |= {m: stats[m]["value"], f"{m}_lo": stats[m]["lo"], f"{m}_hi": stats[m]["hi"]}
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "overconfidence.csv", index=False)
    print(table[["profile", "step", "n", *METRICS]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
