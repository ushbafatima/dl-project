"""exact-posterior check (protocol 13): the network ensemble against a reference posterior from mcmc.

    python scripts/exact_check.py --q outputs/runs/prior_no_vobs_nsf \
        --runs outputs/runs/transformer_flow_matching_full outputs/runs/transformer_flow_matching_full_seed1 \
               outputs/runs/transformer_flow_matching_full_seed2 --stages c2st reference compare

c2st: q(theta | data without v_obs) against true theta on val galaxies (classifier two-sample test).
reference: two independent sampler runs per test galaxy, one started at a draw from q, one at the network's
posterior median, 1000 kept draws each. compare: acceptance (both converged, KS on gamma(0.5 kpc) below 0.1),
network against reference (KS, coverage of the true slope, psis pareto k), and the outcome rule.
every stage saves its result to --out, so a later stage can run in another session.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import ks_2samp

from cuspcore.baselines.ensemble import EnsembleSettings, sample
from cuspcore.baselines.exact import ExactPosterior, log_density, summaries
from cuspcore.data.loader import CurveLoader
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import load_split
from cuspcore.evaluation.diagnostics import c2st_accuracy, pareto_k
from cuspcore.evaluation.posterior_metrics import inner_slope
from cuspcore.evaluation.sampling import pooled_samples
from cuspcore.training.trainer import load_model
from cuspcore.training.utils import pick_device, set_seed

C2ST_MAX = 0.55
KS_AGREE = 0.1
K_MAX = 0.7
MIN_K_FRACTION = 0.8


@torch.no_grad()
def q_draws(q, data: dict, device, batch_size: int = 500) -> np.ndarray:
    """one draw of physical theta per galaxy from q, (b, 13)."""
    loader = CurveLoader(data, Normalizer(q.stats, device), batch_size, shuffle=False, device=device)
    return torch.cat([q.sample(batch, 1)[0] for batch in loader]).cpu().numpy().astype(float)


def catalog_features(data: dict) -> np.ndarray:
    """simple per-galaxy features of everything but v_obs, independent of q's own encoder."""
    mask = np.asarray(data["radius"]) > 0
    r = np.where(mask, data["radius"], np.nan).astype(float)
    vmax = lambda k: np.log10(np.nanmax(np.where(mask, np.abs(data[k]), np.nan), 1) + 1.0)
    return np.column_stack([np.asarray(data["context"], dtype=float), np.log10(mask.sum(1)), np.log10(np.nanmin(r, 1)),
                            np.log10(np.nanmax(r, 1)), vmax("v_disk"), vmax("v_gas"), vmax("v_bulge"),
                            np.log10(np.nanmedian(np.where(mask, data["e_v_obs"], np.nan), 1))])


def stage_c2st(args, q, device) -> None:
    data = load_split(args.val_dir, "val", args.n_val)
    cond = np.hstack([summaries(q, data, device).cpu().numpy(), catalog_features(data)])
    norm = lambda t: (t - np.asarray(q.stats["theta_mean"])) / np.asarray(q.stats["theta_std"])
    truth, fake = norm(np.asarray(data["theta"], dtype=float)), norm(q_draws(q, data, device))
    acc = c2st_accuracy(np.hstack([truth, cond]), np.hstack([fake, cond]), seed=args.seed)
    result = {"n_val": len(truth), "accuracy": acc, "max_accuracy": C2ST_MAX, "q_accepted": acc <= C2ST_MAX}
    (args.out / "c2st.json").write_text(json.dumps(result, indent=2))
    print("c2st", result, flush=True)


def run_chains(post_for, x0: np.ndarray, rng, settings, n_keep: int, chunk: int) -> dict:
    """the ensemble sampler over galaxy chunks; n_keep draws per galaxy from each post burn-in chain."""
    draws, conv, steps = [], [], []
    for start in range(0, len(x0), chunk):
        idx = np.arange(start, min(start + chunk, len(x0)))
        run = sample(post_for(idx), x0[idx], rng, settings)
        draws += [s[rng.choice(len(s), n_keep, replace=len(s) < n_keep)] for s in run["samples"]]
        conv.append(run["converged"])
        steps.append(run["n_steps"])
        print(f"  galaxies {idx[0]}-{idx[-1]}: converged {run['converged'].mean():.2f}", flush=True)
    return {"draws": np.stack(draws), "converged": np.concatenate(conv), "n_steps": np.concatenate(steps)}


def stage_reference(args, q, device) -> None:
    data = load_split(args.data_dir, "test", args.n_galaxies)
    net = pooled_samples(args.runs, data, args.n_per_run, device)  # (s, b, 13)
    np.savez_compressed(args.out / "network.npz", samples=net.astype(np.float32), truth=data["theta"])
    rng = np.random.default_rng(args.seed)
    sub = lambda idx: {k: v[idx] for k, v in data.items()}
    post_for = lambda idx: ExactPosterior(q, sub(idx), device)
    settings = EnsembleSettings(n_walkers=args.walkers, max_steps=args.max_steps, store_every=args.store_every)
    starts = {"from_q": q_draws(q, data, device), "from_network": np.median(net, axis=0)}
    out = {}
    for name, x0 in starts.items():
        print(f"reference run {name}", flush=True)
        r = run_chains(post_for, x0, rng, settings, args.n_keep, args.chunk)
        out |= {f"{name}_draws": r["draws"].astype(np.float32), f"{name}_converged": r["converged"],
                f"{name}_n_steps": r["n_steps"]}
        np.savez_compressed(args.out / "reference.npz", truth=data["theta"], **out)


def covered(draws: np.ndarray, truth: np.ndarray, level: float) -> np.ndarray:
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return (truth >= lo) & (truth <= hi)


def stage_compare(args, q, device) -> None:
    data = load_split(args.data_dir, "test", args.n_galaxies)
    ref, net = np.load(args.out / "reference.npz"), np.load(args.out / "network.npz")
    a, b = inner_slope(ref["from_q_draws"].astype(float)), inner_slope(ref["from_network_draws"].astype(float))
    agree = np.array([ks_2samp(a[g], b[g]).statistic for g in range(len(a))])
    accepted = ref["from_q_converged"] & ref["from_network_converged"] & (agree < KS_AGREE)
    ref_slopes = np.concatenate([a, b], axis=1)  # (b, 2 * n_keep)
    net_theta = net["samples"].astype(float)  # (s, b, 13)
    net_slopes = inner_slope(net_theta).T  # (b, s)
    truth = inner_slope(np.asarray(data["theta"], dtype=float))
    ks = np.array([ks_2samp(net_slopes[g], ref_slopes[g]).statistic for g in range(len(truth))])

    # psis: weights reference / network-ensemble density on the network's own draws
    post = ExactPosterior(q, data, device)
    x = np.transpose(net_theta, (1, 0, 2))  # (b, s, 13)
    log_target = np.concatenate([post(x[i:i + 20], np.arange(i, min(i + 20, len(x)))) for i in range(0, len(x), 20)])
    models = [load_model(r / "best.pt", device) for r in args.runs]
    log_net = logsumexp(np.stack([log_density(m, summaries(m, data, device), x) for m in models]), axis=0) - np.log(len(models))
    k = np.array([pareto_k(lw[np.isfinite(lw)]) for lw in log_target - log_net])

    acc = accepted
    both = ref["from_q_converged"] & ref["from_network_converged"]
    result = {"n_galaxies": int(len(truth)), "accepted": int(acc.sum()), "unconverged": int((~both).sum()),
              "runs_disagree": int((both & (agree >= KS_AGREE)).sum())}
    if acc.any():  # with no accepted galaxy there is nothing to compare, and the outcome stays undecided
        cov = lambda draws, lvl: float(covered(draws[:, acc], truth[acc], lvl).mean())
        result |= {
            "ks_network_reference": {"median": float(np.median(ks[acc])), "p90": float(np.quantile(ks[acc], 0.9))},
            "coverage_true_slope": {"network": {"68": cov(net_slopes.T, 0.68), "95": cov(net_slopes.T, 0.95)},
                                    "reference": {"68": cov(ref_slopes.T, 0.68), "95": cov(ref_slopes.T, 0.95)}},
            "pareto_k": {"median": float(np.median(k[acc])), "frac_below_0.7": float((k[acc] < K_MAX).mean())},
        }
        result["advantage_is_correct_inference"] = bool(result["ks_network_reference"]["median"] < KS_AGREE
                                                        and result["pareto_k"]["frac_below_0.7"] >= MIN_K_FRACTION)
    np.savez_compressed(args.out / "per_galaxy.npz", accepted=acc, ks_runs=agree, ks_network=ks, pareto_k=k, slope_true=truth)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", type=Path, required=True, help="run folder of the no_v_obs spline-flow network")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="the network ensemble")
    parser.add_argument("--stages", nargs="+", default=["c2st", "reference", "compare"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--val-dir", type=Path, default=Path("data/sims/full"))
    parser.add_argument("--n-val", type=int, default=20000)
    parser.add_argument("--n-galaxies", type=int, default=200)
    parser.add_argument("--n-per-run", type=int, default=334)
    parser.add_argument("--n-keep", type=int, default=1000)
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--store-every", type=int, default=50)
    parser.add_argument("--chunk", type=int, default=50, help="galaxies per sampler call, bounds memory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/exact_check"))
    args = parser.parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    q = load_model(args.q / "best.pt", device)
    for stage in args.stages:
        {"c2st": stage_c2st, "reference": stage_reference, "compare": stage_compare}[stage](args, q, device)


if __name__ == "__main__":
    main()
