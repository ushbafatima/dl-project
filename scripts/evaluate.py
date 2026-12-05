"""evaluate a trained run on the simulated test splits and write metrics.json.

    python scripts/evaluate.py --run outputs/runs/transformer_nsf
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cuspcore.data.loader import CurveLoader
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import load_split
from cuspcore.evaluation.posterior_metrics import posterior_metrics
from cuspcore.training.trainer import load_model
from cuspcore.training.utils import pick_device, set_seed

TEST_SPLITS = ("test", "test_dc14", "test_exact", "test_inner_bias", "test_noncircular")


def run_split(model, loader, n_samples: int, lp_limit: int):
    samples, truth, log_prob, seen = [], [], [], 0
    for batch in loader:
        samples.append(model.sample(batch, n_samples).cpu().numpy())
        truth.append(batch["theta"].cpu().numpy())
        if seen < lp_limit:
            log_prob.append(model.log_prob(batch).cpu().numpy())
        seen += len(batch["theta"])
    lp = np.concatenate(log_prob) if log_prob else None
    return np.concatenate(samples, axis=1), np.concatenate(truth), lp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="*", default=list(TEST_SPLITS))
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--log-prob-galaxies", type=int, default=2000, help="lower it for flow matching")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    cfg = json.loads((args.run / "config.json").read_text())
    data_dir = args.data_dir or Path(cfg["data"]["dir"])
    model = load_model(args.run / "best.pt", device)
    norm = Normalizer(model.stats, device)

    results = {"run": cfg["name"], "n_samples": args.n_samples, "seed": args.seed, "splits": {}}
    for split in args.splits:
        t0 = time.time()
        data = load_split(data_dir, split, args.n_galaxies)
        loader = CurveLoader(data, norm, 250, shuffle=False, device=device)
        with torch.no_grad():
            samples, truth, lp = run_split(model, loader, args.n_samples, args.log_prob_galaxies)
        m = posterior_metrics(samples, truth, lp)
        m["seconds"] = round(time.time() - t0, 1)
        results["splits"][split] = m
        cc = m["cusp_core"]
        print(f"{split:18s} cov68 {m['mean_coverage_68']:.3f}  cov95 {m['mean_coverage_95']:.3f}  "
              f"slope rmse {m['inner_slope']['rmse']:.3f}  cusp/core acc {cc['accuracy']:.3f}  "
              f"logp {m.get('mean_log_prob', float('nan')):.2f}")
    (args.run / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
