"""nfw vs burkert bayes factors with dynesty (protocol 5.3), one independent repeat per call.

    python scripts/bayes_factors.py --split test --n 50 --repeat 0
    python scripts/bayes_factors.py --combine outputs/runs/dynesty

each repeat writes repeat_<r>.json (log evidence and its error per galaxy and profile). --combine reads
all repeats and writes summary.json: cusp / core classes from ln B = ln Z_nfw - ln Z_burkert
(|ln B| < 1 undecided, else nfw = cusp, burkert = core), accuracy against the true slope labels, and the
run-to-run scatter of ln Z next to dynesty's own error estimate.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from cuspcore.baselines.mcmc import subset
from cuspcore.baselines.nested import run_dynesty
from cuspcore.baselines.posterior import Curves, FitPriors
from cuspcore.constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE
from cuspcore.data.store import load_split
from cuspcore.evaluation.posterior_metrics import inner_slope

PROFILES = ("nfw", "burkert")
UNDECIDED_LN_B = 1.0


def one_galaxy(job: tuple) -> dict:
    curves, i, seed = job
    out = {"galaxy": int(i)}
    for k, profile in enumerate(PROFILES):
        t0 = time.time()
        res = run_dynesty(profile, subset(curves, np.array([i])), np.random.default_rng([seed, i, k]), FitPriors())
        out[profile] = {"log_z": res["log_z"], "log_z_err": res["log_z_err"], "n_calls": res["n_calls"],
                        "seconds": time.time() - t0}
    return out


def run(args) -> None:
    data = load_split(args.data_dir, args.split, args.n)
    curves = Curves.from_split(data, np.arange(args.n))
    slope_true = inner_slope(np.asarray(data["theta"], dtype=float))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"repeat_{args.repeat}.json"
    # saved after every galaxy, a rerun skips the finished ones (each galaxy has its own seed)
    done = {r["galaxy"]: r for r in json.loads(path.read_text())["rows"]} if path.exists() else {}
    meta = {"split": args.split, "n": args.n, "repeat": args.repeat, "priors": str(FitPriors())}
    todo = [i for i in range(args.n) if i not in done]
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(one_galaxy, (curves, i, args.repeat)) for i in todo]):
            row = fut.result()
            row["slope_true"] = float(slope_true[row["galaxy"]])
            done[row["galaxy"]] = row
            path.write_text(json.dumps({**meta, "rows": [done[i] for i in sorted(done)]}, indent=2))
            print(f"galaxy {row['galaxy']}: {len(done)} / {args.n}, {row['nfw']['seconds'] + row['burkert']['seconds']:.0f} s", flush=True)
    rows = list(done.values())
    print(f"repeat {args.repeat}: {args.n} galaxies, median {np.median([r['nfw']['seconds'] + r['burkert']['seconds'] for r in rows]):.0f} s each")


def combine(folder: Path) -> None:
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("repeat_*.json"))]
    log_z = np.array([[[r[p]["log_z"] for p in PROFILES] for r in run["rows"]] for run in runs])  # (repeat, gal, profile)
    err = np.array([[[r[p]["log_z_err"] for p in PROFILES] for r in run["rows"]] for run in runs])
    slope_true = np.array([r["slope_true"] for r in runs[0]["rows"]])
    ln_b = log_z[..., 0] - log_z[..., 1]  # > 0 favours nfw (cusp)
    core, cusp = slope_true < CORE_MAX_SLOPE, slope_true > CUSP_MIN_SLOPE
    labeled = core | cusp

    def classes(lb):
        decided = np.abs(lb) >= UNDECIDED_LN_B
        right = np.where(core, lb <= -UNDECIDED_LN_B, lb >= UNDECIDED_LN_B)
        return {"undecided": float((~decided)[labeled].mean()),
                "accuracy_decided": float(right[labeled & decided].mean()) if (labeled & decided).any() else None,
                "wrong_decided_frac_of_labeled": float((decided & ~right)[labeled].mean())}

    summary = {"n_galaxies": int(len(slope_true)), "n_repeats": len(runs), "n_labeled": int(labeled.sum()),
               "per_repeat": [classes(lb) for lb in ln_b], "mean_ln_b": classes(ln_b.mean(0))}
    if len(runs) > 1:
        summary["ln_z_scatter_between_runs"] = float(np.median(log_z.std(0, ddof=1)))
        summary["ln_z_error_reported"] = float(np.median(err))
        summary["ln_b_scatter_between_runs"] = float(np.median(ln_b.std(0, ddof=1)))
        summary["class_changes_between_runs"] = float((np.ptp(np.sign(np.where(np.abs(ln_b) < UNDECIDED_LN_B, 0, ln_b)), axis=0) > 0).mean())
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/runs/dynesty"))
    parser.add_argument("--combine", type=Path, default=None)
    args = parser.parse_args()
    combine(args.combine) if args.combine else run(args)


if __name__ == "__main__":
    main()
