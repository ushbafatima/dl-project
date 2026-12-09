"""exact-posterior check (protocol 13, final design): classifier two-sample test of the joint distribution.

    python scripts/joint_c2st.py --runs <3 ensemble run dirs> --data-dir data/sims/full --out outputs/joint_c2st

the network is tested on the full test split (never used for a choice); the full val split serves the null control.

tests, all with the same classifier and half of the rows held out:
  joint: (network draw of all 13 parameters, x) against (true parameters, x)
  slope: the same with gamma(0.5 kpc) only
  positive control: as joint and slope, with the network draw pulled 30% toward the posterior median
  null control: (true parameters, x) of val against those of the test split
rule (protocol 13): chance is 0.5 +- 3 sigma, sigma = sqrt(0.25 / held-out rows). valid if both positive controls
are above chance and the null control is within it. each network test falls in category 1 (indistinguishable),
2 (detected, but closer than a 30% overconfident posterior) or 3 (as far off or further).
writes summary.json and the inputs of every test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.diagnostics import c2st_accuracy  # noqa: E402
from cuspcore.evaluation.joint_test import curve_features, one_draw_and_shrunk  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.sampling import pooled_samples  # noqa: E402
from cuspcore.training.trainer import load_model  # noqa: E402
from cuspcore.training.utils import pick_device, set_seed  # noqa: E402

N_SIGMA = 3.0


def fingerprint(data: dict) -> str:
    return hashlib.sha256(np.ascontiguousarray(data["theta"][:200]).tobytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/full"))
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--n-per-run", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/joint_c2st"))
    args = parser.parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    # network tests on the test split, never used for any choice; the val split (checkpoint selection) only as the null
    val, null = load_split(args.data_dir, "test", args.n), load_split(args.data_dir, "val", args.n)
    stats = load_model(args.runs[0] / "best.pt", "cpu").stats
    mean, sd = np.asarray(stats["theta_mean"]), np.asarray(stats["theta_std"])
    z = lambda theta: (np.asarray(theta, dtype=float) - mean) / sd
    x_val, x_null = curve_features(val), curve_features(null)
    truth = np.asarray(val["theta"], dtype=float)

    samples = pooled_samples(args.runs, val, args.n_per_run, device)  # (s, b, 13)
    draw, shrunk = one_draw_and_shrunk(samples, rng)
    slope = lambda theta: inner_slope(theta)[:, None]
    pool = inner_slope(samples)  # (s, b): the network's slope posterior, summarised as galaxy features
    x_slope = np.hstack([x_val, np.median(pool, 0)[:, None],
                         ((np.quantile(pool, 0.84, 0) - np.quantile(pool, 0.16, 0)) / 2)[:, None]])
    tests = {
        "joint": (np.hstack([z(draw), x_val]), np.hstack([z(truth), x_val])),
        "slope": (np.hstack([slope(draw), x_slope]), np.hstack([slope(truth), x_slope])),
        "positive_control_joint": (np.hstack([z(shrunk), x_val]), np.hstack([z(truth), x_val])),
        "positive_control_slope": (np.hstack([slope(shrunk), x_slope]), np.hstack([slope(truth), x_slope])),
        "null_control": (np.hstack([z(truth), x_val]), np.hstack([z(null["theta"]), x_null])),
    }
    # rows i of the two sets are the same galaxy, except in the null control: paired tests split by galaxy
    acc = {name: float(np.mean([c2st_accuracy(a, b, seed=args.seed + k, paired=name != "null_control") for k in range(3)]))
           for name, (a, b) in tests.items()}  # mean of 3 classifier runs
    for name, a in acc.items():
        print(f"{name:24s} held-out accuracy {a:.3f}", flush=True)
    held_out = 2 * (len(truth) - len(truth) // 2)
    top = 0.5 + N_SIGMA * np.sqrt(0.25 / held_out)  # above this a difference is detected
    valid = (min(acc["positive_control_joint"], acc["positive_control_slope"]) > top
             and abs(acc["null_control"] - 0.5) <= top - 0.5)
    category = lambda name: 1 if acc[name] <= top else (2 if acc[name] < acc[f"positive_control_{name}"] else 3)
    cats = {name: category(name) for name in ("joint", "slope")}
    summary = {"n": len(truth), "fingerprints": {"tested_split_test": fingerprint(val), "null_split_val": fingerprint(null)},
               "accuracy": acc, "chance_band": [1 - top, top], "test_valid": bool(valid), "categories": cats,
               "outcome": ("uninformative" if not valid else
                           "indistinguishable" if max(cats.values()) == 1 else
                           "close to the true posterior" if max(cats.values()) == 2 else "not supported")}
    np.savez_compressed(args.out / "inputs.npz", draw=draw.astype(np.float32), shrunk=shrunk.astype(np.float32),
                        truth=truth.astype(np.float32), features=x_val.astype(np.float32))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
