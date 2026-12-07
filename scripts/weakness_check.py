"""protocol 4.1: how strong non-circular motions can be before the network's slope gets overconfident,
and whether the posterior predictive flag (p < 0.01, the sparc rule) catches the galaxies where it does.

    python scripts/weakness_check.py --runs outputs/runs/transformer_flow_matching_full \
        --splits val val_inner_bias val_noncircular --out outputs/weakness/fm

several --runs pool their samples (the seed ensemble). per split: npz with per-galaxy values and a
summary.json with the rules of 4.1 applied. sampling uses the gpu when there is one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.bootstrap import per_galaxy, summary  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.predictive import predictive_curves, predictive_pvalues  # noqa: E402
from cuspcore.evaluation.sampling import sample_split  # noqa: E402
from cuspcore.simulator.theta import model_curve  # noqa: E402
from cuspcore.training.trainer import load_model  # noqa: E402
from cuspcore.training.utils import pick_device, set_seed  # noqa: E402

FLAG_P = 0.01  # sparc out-of-distribution rule, section 8
WINDOW = 0.03  # coverage window of section 4
N_BINS = 4


def systematic_strength(data: dict) -> np.ndarray:
    """rms of (v_model - clean curve from the true theta) over the points, over max |v_obs|."""
    mask = data["radius"] > 0
    f = lambda k: np.asarray(data[k], dtype=float)
    clean = model_curve(f("theta"), f("radius"), f("v_gas"), f("v_disk"), f("v_bulge"), f("context")[:, 0], mask)
    diff = np.where(mask, f("v_model") - clean, 0.0)
    rms = np.sqrt((diff**2).sum(1) / mask.sum(1))
    return rms / np.abs(np.where(mask, f("v_obs"), 0.0)).max(1)


def pooled_samples(runs: list[Path], data: dict, n_samples: int, device) -> np.ndarray:
    parts = []
    for run in runs:
        model = load_model(run / "best.pt", device)
        parts.append(sample_split(model, data, n_samples, lp_limit=0, device=device)["samples"])
    return np.concatenate(parts, axis=0)


def boot(per: dict, idx: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> dict:
    """coverage on a subset of galaxies with a 95% bootstrap interval."""
    if idx.size == 0:
        return {"n": 0}
    draws = np.array([[summary(per, idx[rng.integers(0, idx.size, idx.size)])[k] for k in ("coverage_68", "coverage_95")]
                      for _ in range(n_boot)])
    point = summary(per, idx)
    out = {"n": int(idx.size)}
    for j, k in enumerate(("coverage_68", "coverage_95")):
        out[k] = {"value": point[k], "lo": float(np.percentile(draws[:, j], 2.5)), "hi": float(np.percentile(draws[:, j], 97.5))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--splits", nargs="+", default=["val", "val_inner_bias", "val_noncircular"])
    parser.add_argument("--n-galaxies", type=int, default=2000)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-draws", type=int, default=200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"runs": [str(r) for r in args.runs], "flag_p": FLAG_P, "splits": {}}
    for split in args.splits:
        rng = np.random.default_rng(args.seed)
        data = load_split(args.data_dir, split, args.n_galaxies)
        samples = pooled_samples(args.runs, data, args.n_samples, device)
        per = per_galaxy(inner_slope(samples), inner_slope(np.asarray(data["theta"], dtype=float)))
        pick = rng.permutation(len(samples))[: args.n_draws]
        p = predictive_pvalues(predictive_curves(samples[pick], data, args.n_draws), data, rng)
        strength = systematic_strength(data)
        flagged = p < FLAG_P
        np.savez_compressed(args.out / f"{split}.npz", p=p, strength=strength, **per)

        all_idx = np.arange(len(p))
        res = {"n": len(p), "flagged_frac": float(flagged.mean()), "strength_max": float(strength.max()),
               "all": boot(per, all_idx, rng), "unflagged": boot(per, np.flatnonzero(~flagged), rng),
               "flagged": boot(per, np.flatnonzero(flagged), rng)}
        if strength.max() > 1e-4:  # only splits that carry a systematic
            edges = np.quantile(strength, np.linspace(0, 1, N_BINS + 1))
            which = np.clip(np.searchsorted(edges, strength, side="right") - 1, 0, N_BINS - 1)
            res["bins"] = [{"lo": float(edges[k]), "hi": float(edges[k + 1]), "flagged_frac": float(flagged[which == k].mean()),
                            **boot(per, np.flatnonzero(which == k), rng)} for k in range(N_BINS)]
            reliable = None
            for b in res["bins"]:
                if b["coverage_68"]["hi"] < 0.68 - WINDOW:
                    break
                reliable = b["hi"]
            res["reliable_up_to_strength"] = reliable
        result["splits"][split] = res
        u = res["unflagged"]
        print(f"{split:17s} flagged {res['flagged_frac']:.3f} | all cov68 {res['all']['coverage_68']['value']:.3f} "
              f"| unflagged cov68 {u['coverage_68']['value']:.3f} cov95 {u['coverage_95']['value']:.3f} (n {u['n']}) "
              f"| max strength {res['strength_max']:.4f}", flush=True)

    clean, nc = result["splits"].get("val"), result["splits"].get("val_noncircular")
    if clean and nc:
        u = nc["unflagged"]
        result["flag_works"] = bool(clean["flagged_frac"] < 0.05
                                    and abs(u["coverage_68"]["value"] - 0.68) <= WINDOW
                                    and abs(u["coverage_95"]["value"] - 0.95) <= WINDOW)
        print("flag works (rule 4.1b):", result["flag_works"])
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
