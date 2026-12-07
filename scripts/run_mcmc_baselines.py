"""mcmc fits of nfw, burkert and generalized nfw on the simulated test splits (protocol section 5.2).

    python scripts/run_mcmc_baselines.py --n-galaxies 500
    python scripts/run_mcmc_baselines.py --variant fixed_geometry --splits test
writes outputs/runs/mcmc_<profile>[_<variant>]/metrics.json in the npe layout, so compare_runs reads them,
plus fits_<split>.npz with the slope draws and per-galaxy diagnostics. galaxies that do not meet the
convergence rule are kept and counted in the metrics, never dropped.
variants: full (m/l, distance, inclination free), fixed_geometry (distance and inclination at the catalog
values), fixed_ml (m/l at the prior means).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cuspcore.baselines.ensemble import EnsembleSettings
from cuspcore.baselines.mcmc import mcmc_split
from cuspcore.baselines.posterior import Curves, FitPriors
from cuspcore.baselines.report import fit_report
from cuspcore.data.store import load_split
from cuspcore.evaluation.eval_figures import slope_recovery_figure
from cuspcore.evaluation.plots import apply_style
from cuspcore.evaluation.posterior_metrics import inner_slope
from cuspcore.evaluation.split_report import TEST_SPLITS

VARIANTS = {"full": FitPriors(), "fixed_geometry": replace(FitPriors(), free_geometry=False),
            "fixed_ml": replace(FitPriors(), free_ml=False)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--splits", nargs="*", default=list(TEST_SPLITS))
    parser.add_argument("--profiles", nargs="*", default=["nfw", "burkert", "gnfw"])
    parser.add_argument("--variant", choices=list(VARIANTS), default="full")
    parser.add_argument("--n-galaxies", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    apply_style()

    priors, settings = VARIANTS[args.variant], EnsembleSettings(max_steps=args.max_steps)
    suffix = "" if args.variant == "full" else f"_{args.variant}"
    for profile in args.profiles:
        run_dir = args.out / f"mcmc_{profile}{suffix}"
        (run_dir / "figures").mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.json"
        result = json.loads(metrics_path.read_text()) if metrics_path.exists() else {
            "run": run_dir.name, "priors": str(priors), "settings": asdict(settings), "n_samples": args.n_samples,
            "seed": args.seed, "splits": {}}
        for split in args.splits:
            data = load_split(args.data_dir, split, args.n_galaxies)
            slope_true = inner_slope(data["theta"].astype(float))
            fits = mcmc_split(profile, Curves.from_split(data, np.arange(len(slope_true))), priors, settings,
                              args.n_samples, args.seed, workers=args.workers)
            report = fit_report({**fits, "success": fits["converged"]}, slope_true)
            del report["fit_failures"]  # laplace field, replaced by the convergence fraction
            report["converged"] = float(fits["converged"].mean())
            report["median_tau"] = float(np.median(fits["tau_max"]))
            report["invalid_slope_frac"] = float(np.mean(fits["invalid_slope_frac"]))  # gp rejection rate
            result["splits"][split] = report
            metrics_path.write_text(json.dumps(result, indent=2))  # written after every split
            np.savez_compressed(run_dir / f"fits_{split}.npz", slope_true=slope_true,
                                slope_samples=fits["slope_samples"].astype(np.float32), names=np.array(fits["names"]),
                                **{k: fits[k] for k in ("chi2", "dof", "median", "converged", "n_steps", "tau_max",
                                                        "acceptance", "ms", "invalid_slope_frac")})
            slope_recovery_figure(fits["slope_samples"], slope_true, f"{split}, mcmc {profile}",
                                  run_dir / "figures" / f"inner_slope_{split}.png")
            sl, cc = report["inner_slope"], report["cusp_core"]
            print(f"{split:17s} {profile:8s} cov68 {sl['coverage_68']:.3f} cov95 {sl['coverage_95']:.3f} "
                  f"rmse {sl['rmse']:.3f} auc {cc['auc']:.3f} wrong95 {cc['confidently_wrong']:.3f} "
                  f"converged {report['converged']:.3f} {report['ms_per_galaxy']:.0f} ms/gal", flush=True)


if __name__ == "__main__":
    main()
