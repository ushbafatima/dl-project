"""the final model, the seed ensemble (protocol 12), on the test and prior-shift splits.

    python scripts/eval_ensemble.py --runs outputs/runs/transformer_flow_matching_full \
        outputs/runs/transformer_flow_matching_full_seed1 outputs/runs/transformer_flow_matching_full_seed2 \
        --splits test test_dc14 --out outputs/runs/ensemble_fm

every seed gives the same number of draws (334 each, about the 1000 per galaxy of every other method).
the ensemble density is the equal mixture, log p = logsumexp_k log p_k - log K, on the first
--log-prob-galaxies galaxies (flow matching densities are slow). metrics come from split_report, the same
code as evaluate.py. writes metrics.json, slopes/<split>.npz (for the bootstrap, data-sufficiency and
overconfidence tables) and figures, after every split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from cuspcore.data.store import load_split
from cuspcore.evaluation import eval_figures
from cuspcore.evaluation.plots import apply_style
from cuspcore.evaluation.posterior_metrics import inner_slope
from cuspcore.evaluation.sampling import sample_split
from cuspcore.evaluation.split_report import split_report
from cuspcore.training.trainer import load_model
from cuspcore.training.utils import pick_device, set_seed


def ensemble_result(models, data: dict, n_per_run: int, lp_galaxies: int, batch_size: int, device) -> dict:
    parts = [sample_split(m, data, n_per_run, lp_galaxies, batch_size=batch_size, device=device) for m in models]
    out = {"samples": np.concatenate([p["samples"] for p in parts], axis=0), "truth": parts[0]["truth"],
           "ms_per_galaxy": np.array(sum(float(p["ms_per_galaxy"]) for p in parts))}
    if all("log_prob" in p for p in parts):
        out["log_prob"] = logsumexp(np.stack([p["log_prob"] for p in parts]), axis=0) - np.log(len(parts))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-per-run", type=int, default=334)
    parser.add_argument("--log-prob-galaxies", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=500, help="galaxies per sampling batch")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    apply_style()
    device = pick_device(args.device)
    models = [load_model(r / "best.pt", device) for r in args.runs]
    stats = models[0].stats
    for m in models[1:]:  # same training data, so the same normalization; a mismatch means a wrong run
        for k, v in stats.items():
            a, b = np.asarray(m.stats[k]), np.asarray(v)
            same = np.allclose(a, b) if a.dtype.kind in "fiu" else np.array_equal(a, b)
            assert same, f"runs differ in stats: {k}"
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    (args.out / "slopes").mkdir(exist_ok=True)
    metrics_path = args.out / "metrics.json"
    results = {"runs": [str(r) for r in args.runs], "n_per_run": args.n_per_run, "seed": args.seed, "splits": {}}
    if metrics_path.exists():
        results["splits"] = json.loads(metrics_path.read_text())["splits"]

    for split in args.splits:
        data = load_split(args.data_dir, split, args.n_galaxies)
        result = ensemble_result(models, data, args.n_per_run, args.log_prob_galaxies, args.batch_size, device)
        report, diag = split_report(result, data, stats, args.seed)
        results["splits"][split] = report
        np.savez_compressed(args.out / "slopes" / f"{split}.npz", slope_samples=inner_slope(result["samples"]).astype(np.float32),
                            slope_true=inner_slope(result["truth"]), log_prob=result.get("log_prob", np.array([])))
        eval_figures.calibration_figure(diag, split, args.out / "figures" / f"calibration_{split}.png")
        eval_figures.inner_slope_figure(result["samples"], result["truth"], split, args.out / "figures" / f"inner_slope_{split}.png")
        metrics_path.write_text(json.dumps(results, indent=2))
        cal, sl, cc = report["calibration"], report["inner_slope"], report["cusp_core"]
        print(f"{split:17s} slope cov68 {sl['coverage_68']:.3f} cov95 {sl['coverage_95']:.3f} rmse {sl['rmse']:.3f} "
              f"auc {cc['auc']:.3f} | all cov {report['mean_coverage_68']:.3f} {report['mean_coverage_95']:.3f} "
              f"sbc {cal['sbc_max_ks']:.3f} tarp {cal['tarp_area']:.3f} | {report['ms_per_galaxy']:.1f} ms/gal", flush=True)


if __name__ == "__main__":
    main()
