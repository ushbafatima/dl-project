"""the network on the 175 sparc galaxies (protocol 8), nothing tuned on them.

    python scripts/sparc_network.py --runs outputs/runs/transformer_flow_matching_full \
        outputs/runs/transformer_flow_matching_full_seed1 outputs/runs/transformer_flow_matching_full_seed2

several --runs pool an equal number of samples each (the seed ensemble, protocol 12). per galaxy:
gamma(0.5 kpc) summary, P(core) = P(gamma < 0.5), P(cusp) = P(gamma > 0.8), the call (core or cusp at
probability >= 0.95, else undecided), contraction S = 1 - var_post / var_prior (constrained if >= 0.75,
protocol 10), posterior predictive p-value and the out-of-distribution flags. science subset: quality 1 or 2
and inclination >= 30 deg. writes galaxies.csv, samples.npz and summary.json to --out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.data.sparc import load_sparc, to_split  # noqa: E402
from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.ood import PPC_FLAG_P, ood_flags, training_ranges  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.predictive import predictive_curves, predictive_pvalues  # noqa: E402
from cuspcore.evaluation.sampling import pooled_samples  # noqa: E402
from cuspcore.simulator.theta import THETA_NAMES  # noqa: E402
from cuspcore.training.utils import pick_device, set_seed  # noqa: E402

CALL_PROB = 0.95
CONSTRAINED_S = 0.75
SCIENCE_MAX_QUALITY, SCIENCE_MIN_INC = 2, 30.0


def galaxy_table(galaxies, data, slopes, p, flags, var_prior) -> pd.DataFrame:
    p_core, p_cusp = (slopes < CORE_MAX_SLOPE).mean(0), (slopes > CUSP_MIN_SLOPE).mean(0)
    call = np.where(p_core >= CALL_PROB, "core", np.where(p_cusp >= CALL_PROB, "cusp", "undecided"))
    s = 1 - slopes.var(0) / var_prior
    info = lambda key: np.array([g.info[key] for g in galaxies], dtype=float)
    radius = np.where(data["radius"] > 0, data["radius"], np.inf)
    table = pd.DataFrame({
        "name": [g.name for g in galaxies], "quality": info("quality").astype(int), "inclination": info("inclination"),
        "l36": info("l36"), "n_points": data["n_points"].astype(int),
        "data_inside_0p5kpc": radius.min(1) < CLASSIFY_RADIUS_KPC,
        "gamma_median": np.median(slopes, 0), "gamma_q16": np.quantile(slopes, 0.16, 0),
        "gamma_q84": np.quantile(slopes, 0.84, 0), "p_core": p_core, "p_cusp": p_cusp, "call": call,
        "contraction_s": s, "constrained": s >= CONSTRAINED_S, "ppc_p": p,
    })
    for reason, flag in flags.items():
        table[f"ood_{reason}"] = flag
    table["ood_ppc"] = p < PPC_FLAG_P
    table["flagged"] = table[[c for c in table.columns if c.startswith("ood_")]].any(axis=1)
    table["science"] = (table["quality"] <= SCIENCE_MAX_QUALITY) & (table["inclination"] >= SCIENCE_MIN_INC)
    return table


def group_counts(t: pd.DataFrame) -> dict:
    calls = lambda rows: {c: int((rows["call"] == c).sum()) for c in ("core", "cusp", "undecided")}
    return {"n": int(len(t)), "calls": calls(t), "constrained": int(t["constrained"].sum()),
            "constrained_calls": calls(t[t["constrained"]]), "with_data_inside_0p5kpc": int(t["data_inside_0p5kpc"].sum())}


def counts(t: pd.DataFrame) -> dict:
    """galaxies of t split into not flagged (the results) and flagged (reported separately, protocol 8)."""
    return {"n": int(len(t)), "used": group_counts(t[~t["flagged"]]), "flagged": group_counts(t[t["flagged"]])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--n-samples", type=int, default=1000, help="per run")
    parser.add_argument("--n-draws", type=int, default=200, help="posterior draws for the predictive check")
    parser.add_argument("--max-galaxies", type=int, default=None, help="first n galaxies only, for a quick test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/sparc/network"))
    args = parser.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    galaxies = load_sparc()[: args.max_galaxies]
    data = to_split(galaxies, len(THETA_NAMES))
    train = load_split(args.train_dir, "train")
    flags = ood_flags(data, training_ranges(train))  # fixed before any posterior is drawn
    var_prior = float(inner_slope(np.asarray(train["theta"], dtype=float)).var())

    samples = pooled_samples(args.runs, data, args.n_samples, pick_device(args.device))
    slopes = inner_slope(samples)
    pick = rng.permutation(len(samples))[: args.n_draws]
    p = predictive_pvalues(predictive_curves(samples[pick], data, args.n_draws), data, rng)

    table = galaxy_table(galaxies, data, slopes, p, flags, var_prior)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "galaxies.csv", index=False)
    np.savez_compressed(args.out / "samples.npz", names=table["name"].to_numpy(), samples=samples.astype(np.float32),
                        theta_names=np.array(THETA_NAMES))
    summary = {"runs": [str(r) for r in args.runs], "n_samples_per_run": args.n_samples, "var_prior_gamma": var_prior,
               "rules": {"call_prob": CALL_PROB, "constrained_s": CONSTRAINED_S, "ppc_flag_p": PPC_FLAG_P,
                         "science": f"quality <= {SCIENCE_MAX_QUALITY} and inclination >= {SCIENCE_MIN_INC}"},
               "flag_reasons": {c[4:]: int(table[c].sum()) for c in table.columns if c.startswith("ood_")},
               "all": counts(table), "science": counts(table[table["science"]])}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("flag_reasons", "all", "science")}, indent=2))


if __name__ == "__main__":
    main()
