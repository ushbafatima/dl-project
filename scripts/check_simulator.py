"""simulator checks: figures plus metrics.json.

    python scripts/check_simulator.py --out outputs/simulator_checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cuspcore.data.sparc import load_sparc
from cuspcore.evaluation import sim_figures
from cuspcore.evaluation.plots import apply_style
from cuspcore.evaluation.sim_checks import realism_metrics, sim_stats, sparc_stats, spline_errors
from cuspcore.simulator.families import Family
from cuspcore.simulator.halo_prior import HaloPrior
from cuspcore.simulator.simulate import SimConfig, simulate


def simulate_per_family(n: int, rng) -> dict:
    parts = [simulate(n, rng, SimConfig(halo=HaloPrior(families=(f,), family_weights=(1.0,)))) for f in Family]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/simulator_checks"))
    parser.add_argument("--n-per-family", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    apply_style()
    rng = np.random.default_rng(args.seed)

    sims = simulate_per_family(args.n_per_family, rng)
    real = sparc_stats(load_sparc())
    sim = sim_stats(sims, rng.choice(np.flatnonzero(sims["family"] != Family.DC14), 5000, replace=False))
    metrics = realism_metrics(real, sim)

    fams = [f for f in Family if f != Family.RANDOM_SPLINE]
    errors = {f: spline_errors(f, 3000, rng) for f in fams}
    metrics["spline_max_error_pct"] = {
        f.name.lower(): dict(zip(("p50", "p95", "max"), np.round(100 * np.percentile(e, [50, 95, 100]), 2).tolist()))
        for f, e in errors.items()
    }

    sim_figures.example_curves(sims, rng, args.out / "example_curves.png")
    sim_figures.slope_profiles(sims, rng, args.out / "slope_profiles.png")
    sim_figures.sim_vs_sparc(real, sim, metrics, args.out / "sim_vs_sparc.png")
    sim_figures.spline_accuracy(errors, args.out / "spline_accuracy.png")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
