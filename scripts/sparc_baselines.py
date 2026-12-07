"""mcmc and gp baselines on the 175 sparc galaxies (protocol 8), nothing tuned on them.

    python scripts/sparc_baselines.py --profiles nfw burkert gnfw gp

priors: the network's nuisance priors (m/l lognormal 0.2 dex) and our flat halo box, so the network and the
fits are compared under one prior (protocol 5.2, 8).
writes outputs/sparc/<profile>/fits.npz, galaxies.csv and meta.json, one folder per profile as it finishes.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.baselines.ensemble import EnsembleSettings  # noqa: E402
from cuspcore.baselines.mcmc import mcmc_split  # noqa: E402
from cuspcore.baselines.posterior import Curves, FitPriors  # noqa: E402
from cuspcore.data.sparc import load_sparc, to_split  # noqa: E402
from cuspcore.evaluation.calls import slope_calls  # noqa: E402
from cuspcore.simulator.theta import THETA_NAMES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", nargs="+", default=["nfw", "burkert", "gnfw", "gp"])
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--max-galaxies", type=int, default=None, help="first n galaxies only, for a quick test")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/sparc"))
    args = parser.parse_args()

    galaxies = load_sparc()[: args.max_galaxies]
    data = to_split(galaxies, len(THETA_NAMES))
    curves = Curves.from_split(data, np.arange(len(galaxies)))
    names = np.array([g.name for g in galaxies])
    priors, settings = FitPriors(), EnsembleSettings(max_steps=args.max_steps)
    for profile in args.profiles:
        fits = mcmc_split(profile, curves, priors, settings, args.n_samples, args.seed, workers=args.workers)
        run_dir = args.out / profile
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / "fits.npz", names=names, slope_samples=fits["slope_samples"].astype(np.float32),
                            draws=fits["draws"].astype(np.float32), param_names=np.array(fits["names"]),
                            **{k: fits[k] for k in ("chi2", "dof", "median", "converged", "n_steps", "tau_max",
                                                    "acceptance", "ms", "invalid_slope_frac")})
        table = pd.DataFrame({"name": names, **slope_calls(fits["slope_samples"]),
                              "chi2_red": fits["chi2"] / fits["dof"], "converged": fits["converged"],
                              "invalid_slope_frac": fits["invalid_slope_frac"]})
        table.to_csv(run_dir / "galaxies.csv", index=False)
        meta = {"profile": profile, "priors": str(priors), "settings": asdict(settings),
                "n_samples": args.n_samples, "seed": args.seed, "n_galaxies": len(names),
                "converged": float(fits["converged"].mean()), "calls": table["call"].value_counts().to_dict()}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{profile:8s} converged {meta['converged']:.3f} calls {meta['calls']} "
              f"{np.mean(fits['ms']) / 1000:.1f} s/galaxy", flush=True)


if __name__ == "__main__":
    main()
