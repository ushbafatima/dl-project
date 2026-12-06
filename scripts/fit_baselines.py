"""classic profile fits (nfw, burkert, generalized nfw) on the simulated test splits.

    python scripts/fit_baselines.py --data-dir data/sims/small
writes outputs/runs/baseline_<profile>/metrics.json in the npe layout, so compare_runs reads them,
plus baseline_nfw_vs_burkert for the "which profile fits better" classifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cuspcore.baselines.report import fit_report, model_selection_report
from cuspcore.baselines.run import fit_split
from cuspcore.data.store import load_split
from cuspcore.evaluation.eval_figures import slope_recovery_figure
from cuspcore.evaluation.plots import apply_style
from cuspcore.evaluation.posterior_metrics import inner_slope

TEST_SPLITS = ("test", "test_dc14", "test_exact", "test_inner_bias", "test_noncircular")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--splits", nargs="*", default=list(TEST_SPLITS))
    parser.add_argument("--profiles", nargs="*", default=["nfw", "burkert", "gnfw"])
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    apply_style()

    results = {p: {"run": f"baseline_{p}", "n_samples": args.n_samples, "seed": args.seed, "splits": {}}
               for p in args.profiles}
    selection = {"run": "baseline_nfw_vs_burkert", "seed": args.seed, "splits": {}}
    for split in args.splits:
        data = load_split(args.data_dir, split, args.n_galaxies)
        slope_true = inner_slope(data["theta"].astype(float))
        chi2 = {}
        for p in args.profiles:
            fits = fit_split(p, data, args.n_samples, args.seed, args.workers)
            chi2[p] = fits["chi2"]
            report = fit_report(fits, slope_true)
            results[p]["splits"][split] = report
            run_dir = args.out / f"baseline_{p}"
            (run_dir / "figures").mkdir(parents=True, exist_ok=True)
            slope_recovery_figure(fits["slope_samples"], slope_true, f"{split}, {p} fit",
                                  run_dir / "figures" / f"inner_slope_{split}.png")
            np.savez_compressed(run_dir / f"fits_{split}.npz", slope_true=slope_true,
                                **{k: v for k, v in fits.items() if k != "slope_samples"})
            sl, cc = report["inner_slope"], report["cusp_core"]
            print(f"{split:17s} {p:8s} cov68 {sl['coverage_68']:.3f} cov95 {sl['coverage_95']:.3f} "
                  f"rmse {sl['rmse']:.3f} acc {cc['accuracy']:.3f} wrong95 {cc['confidently_wrong']:.3f} "
                  f"chi2_red {report['mean_chi2_red']:.2f} {report['ms_per_galaxy']:.1f} ms/gal", flush=True)
        if {"nfw", "burkert"} <= chi2.keys():
            report = model_selection_report(chi2["nfw"], chi2["burkert"], slope_true)
            selection["splits"][split] = report
            print(f"{split:17s} nfw vs burkert acc {report['cusp_core']['accuracy']:.3f} "
                  f"strong but wrong {report['cusp_core']['confidently_wrong']:.3f}", flush=True)

    for run in [*results.values(), selection]:
        if run["splits"]:
            (args.out / run["run"]).mkdir(parents=True, exist_ok=True)
            (args.out / run["run"] / "metrics.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
