"""evaluate a trained run on the simulated test splits: metrics.json plus figures.

    python scripts/evaluate.py --run outputs/runs/transformer_nsf
samples are cached in <run>/samples, rerun with --reuse to recompute metrics without resampling.
each split is merged into an existing metrics.json, so splits can run as separate processes:
    python scripts/evaluate.py --run outputs/runs/transformer_nsf --splits test_dc14
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuspcore.data.store import load_split
from cuspcore.evaluation import eval_figures
from cuspcore.evaluation.plots import apply_style
from cuspcore.evaluation.sampling import cache_path, load_samples, sample_split, save_samples
from cuspcore.evaluation.split_report import TEST_SPLITS, split_report
from cuspcore.training.trainer import load_model
from cuspcore.training.utils import pick_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="*", default=list(TEST_SPLITS))
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--log-prob-galaxies", type=int, default=2000, help="lower it for flow matching")
    parser.add_argument("--reuse", action="store_true", help="use cached samples if present")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    apply_style()
    device = pick_device(args.device)
    cfg = json.loads((args.run / "config.json").read_text())
    data_dir = args.data_dir or Path(cfg["data"]["dir"])
    model = load_model(args.run / "best.pt", device)
    fig_dir = args.run / "figures"
    fig_dir.mkdir(exist_ok=True)

    metrics_path = args.run / "metrics.json"
    results = {"run": cfg["name"], "n_samples": args.n_samples, "seed": args.seed, "splits": {}}
    if metrics_path.exists():
        results["splits"] = json.loads(metrics_path.read_text())["splits"]
    for split in args.splits:
        data = load_split(data_dir, split, args.n_galaxies)
        path = cache_path(args.run, split)
        if args.reuse and path.exists():
            result = load_samples(path)
        else:
            result = sample_split(model, data, args.n_samples, args.log_prob_galaxies, device=device)
            save_samples(result, path)
        report, diag = split_report(result, data, model.stats, args.seed)
        results["splits"][split] = report
        eval_figures.calibration_figure(diag, split, fig_dir / f"calibration_{split}.png")
        eval_figures.inner_slope_figure(result["samples"], result["truth"], split, fig_dir / f"inner_slope_{split}.png")
        if split == "test":
            eval_figures.example_posteriors(result["samples"], result["truth"], fig_dir / "example_posteriors.png")
        cal, cc = report["calibration"], report["cusp_core"]
        print(f"{split:17s} cov68 {report['mean_coverage_68']:.3f} cov95 {report['mean_coverage_95']:.3f} "
              f"tarp {cal['tarp_area']:.3f} slope rmse {report['inner_slope']['rmse']:.3f} "
              f"acc {cc['accuracy']:.3f} wrong95 {cc['confidently_wrong']:.3f} {report['ms_per_galaxy']:.1f} ms/gal")
        metrics_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
