"""sparc comparisons of protocol 8, all with rules written before the runs.

    python scripts/sparc_compare.py --out outputs/tables

1. calls per method (network ensemble, sensitivity model, fixed-m/l network, nfw, burkert, gnfw, gp), on all
   galaxies and on the science subset, unflagged and flagged apart; opposite calls between the network and
   each fit (core against cusp), listed.
2. sensitivity (4.1d): network calls that change under the model trained with systematics depend on the
   circular-orbit assumption.
3. hayashi et al. 2026 (pasj 78, 745): their median profile's slope at 0.5 kpc and disk m/l inside our 68 / 95%
   intervals (network and gnfw mcmc), opposite calls, listed.
4. williams et al. 2025 (jcap 08, 052) selection (last velocity below 200 km/s, a decade in radius): our core
   fraction next to their 56 of 96, qualitative.
5. p(core) against stellar mass on constrained, unflagged science galaxies. stellar mass = posterior median
   disk m/l times total 3.6 micron luminosity (bulge light at disk m/l, stated as an approximation).
writes sparc_calls.csv, sparc_disagreements.csv, sparc_hayashi.csv, sparc_population.csv (and its
per-galaxy rows), sparc_summary.json.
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

from cuspcore.constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.simulator.theta import IDX  # noqa: E402

FITS = ("nfw", "burkert", "gnfw", "gp")
NETWORKS = {"network": "network", "sensitivity (aug)": "network_aug", "network m/l fixed": "network_fixed_ml"}
WILLIAMS = {"v_last_max": 200.0, "radius_span_min": 10.0, "n": 96, "cored": 56}


def opposite(a: pd.Series, b: pd.Series) -> pd.Series:
    return ((a == "core") & (b == "cusp")) | ((a == "cusp") & (b == "core"))


def call_counts(calls: pd.Series) -> dict:
    return {c: int((calls == c).sum()) for c in ("core", "cusp", "undecided", "none") if (calls == c).any() or c != "none"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparc", type=Path, default=Path("outputs/sparc"))
    parser.add_argument("--hayashi", type=Path, default=Path("data/raw/hayashi2025/table_a1.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.sparc / "network" / "galaxies.csv")
    keys = ["name", "quality", "inclination", "l36", "data_inside_0p5kpc", "flagged", "science", "constrained"]
    t = base[keys].copy()
    for label, folder in NETWORKS.items():
        t[f"call_{label}"] = pd.read_csv(args.sparc / folder / "galaxies.csv")["call"].to_numpy()
    for fit in FITS:
        g = pd.read_csv(args.sparc / fit / "galaxies.csv")
        assert (g["name"] == t["name"]).all(), f"{fit} galaxy order differs"
        t[f"call_{fit}"] = g["call"].to_numpy()

    # 1, 2: calls and disagreements
    groups = {"all": t, "all unflagged": t[~t.flagged], "science unflagged": t[t.science & ~t.flagged],
              "flagged": t[t.flagged]}
    methods = list(NETWORKS) + list(FITS)
    calls = pd.DataFrame([{"group": gname, "method": m, "n": len(g), **call_counts(g[f"call_{m}"])}
                          for gname, g in groups.items() for m in methods]).fillna(0)
    calls.to_csv(args.out / "sparc_calls.csv", index=False)
    use = t[t.science & ~t.flagged]
    dis, summary = [], {"science_unflagged": int(len(use))}
    for m in methods[1:]:
        o = opposite(use["call_network"], use[f"call_{m}"])
        summary[f"opposite_calls_network_vs_{m}"] = int(o.sum())
        dis += [{"name": r["name"], "network": r["call_network"], "other": m, "other_call": r[f"call_{m}"],
                 "constrained": r["constrained"]} for _, r in use[o].iterrows()]
    decided = use[use["call_network"].isin(["core", "cusp"])]
    survive = decided["call_network"] == decided["call_sensitivity (aug)"]
    summary["network_decided"] = int(len(decided))
    summary["network_decided_surviving_sensitivity_model"] = int(survive.sum())
    pd.DataFrame(dis).to_csv(args.out / "sparc_disagreements.csv", index=False)

    # 3: hayashi, per galaxy, slope of their median profile at 0.5 kpc
    hay = pd.read_csv(args.hayashi)
    net = np.load(args.sparc / "network" / "samples.npz", allow_pickle=False)
    names = list(base["name"])  # samples.npz rows follow galaxies.csv
    theta = net["samples"].astype(float)  # (s, b, 13)
    net_slope, net_ml = inner_slope(theta), theta[..., IDX["log10_ml_disk"]]
    gnfw = np.load(args.sparc / "gnfw" / "fits.npz", allow_pickle=False)
    gnfw_slope = gnfw["slope_samples"].astype(float)
    gnfw_ml = gnfw["draws"][..., list(gnfw["param_names"]).index("log10_ml_disk")].astype(float)
    inside = lambda draws, v, lvl: bool(np.quantile(draws, (1 - lvl) / 2) <= v <= np.quantile(draws, (1 + lvl) / 2))
    rows = []
    for _, h in hay.iterrows():
        if h["name"] not in names:
            continue
        i = names.index(h["name"])
        ml_h = np.log10(h["ml_disk"])
        r = t.loc[t.name == h["name"]].iloc[0]
        rows.append({"name": h["name"], "hayashi_slope_0p5kpc": h["slope_0p5kpc"], "hayashi_ml_disk": h["ml_disk"],
                     "flagged": r["flagged"], "science": r["science"], "constrained": r["constrained"],
                     "network_call": r["call_network"],
                     **{f"network_slope_in{l}": inside(net_slope[:, i], h["slope_0p5kpc"], l / 100) for l in (68, 95)},
                     **{f"gnfw_slope_in{l}": inside(gnfw_slope[:, i], h["slope_0p5kpc"], l / 100) for l in (68, 95)},
                     **{f"network_ml_in{l}": inside(net_ml[:, i], ml_h, l / 100) for l in (68, 95)},
                     **{f"gnfw_ml_in{l}": inside(gnfw_ml[:, i], ml_h, l / 100) for l in (68, 95)},
                     "opposite": (r["call_network"] == "core" and h["slope_0p5kpc"] > CUSP_MIN_SLOPE)
                     or (r["call_network"] == "cusp" and h["slope_0p5kpc"] < CORE_MAX_SLOPE)})
    hy = pd.DataFrame(rows)
    hy.to_csv(args.out / "sparc_hayashi.csv", index=False)
    for label, sub in (("hayashi_all", hy), ("hayashi_unflagged", hy[~hy.flagged]),
                       ("hayashi_unflagged_constrained", hy[~hy.flagged & hy.constrained])):
        summary[label] = {"n": int(len(sub)), "opposite_calls": int(sub["opposite"].sum()),
                          **{c: round(float(sub[c].mean()), 3) for c in sub.columns if c.endswith(("in68", "in95"))}}

    # 4: williams selection, from the curves themselves
    from cuspcore.data.sparc import load_sparc
    gal = {g.name: g for g in load_sparc()}
    sel = t["name"].map(lambda n: gal[n].v_obs[-1] < WILLIAMS["v_last_max"]
                        and gal[n].radius.max() / gal[n].radius.min() >= WILLIAMS["radius_span_min"]).astype(bool)
    w = t[sel & ~t.flagged]
    summary["williams"] = {"their_n": WILLIAMS["n"], "their_cored_fraction": round(WILLIAMS["cored"] / WILLIAMS["n"], 3),
                           "our_selected_unflagged": int(len(w)), "our_calls": call_counts(w["call_network"]),
                           "our_core_fraction_of_all": round(float((w["call_network"] == "core").mean()), 3),
                           "our_core_fraction_of_decided": round(float((w["call_network"] == "core").sum()
                                                                      / max(1, w["call_network"].isin(["core", "cusp"]).sum())), 3)}

    # 5: p(core) against stellar mass, constrained unflagged science galaxies
    p_core = (net_slope < CORE_MAX_SLOPE).mean(0)
    t["p_core"] = [p_core[names.index(n)] for n in t["name"]]
    t["log10_mstar"] = [np.log10(10 ** np.median(net_ml[:, names.index(n)]) * l * 1e9) for n, l in zip(t["name"], t["l36"])]
    pop = t[t.science & ~t.flagged & t.constrained].copy()
    pop[["name", "log10_mstar", "p_core", "call_network"]].to_csv(args.out / "sparc_population_galaxies.csv", index=False)
    edges = np.quantile(pop["log10_mstar"], [0, 1 / 3, 2 / 3, 1])
    pop["mass_bin"] = np.clip(np.searchsorted(edges, pop["log10_mstar"], side="right") - 1, 0, 2)
    popt = pop.groupby("mass_bin").agg(n=("p_core", "size"), log10_mstar_lo=("log10_mstar", "min"),
                                       log10_mstar_hi=("log10_mstar", "max"), mean_p_core=("p_core", "mean"),
                                       core_calls=("call_network", lambda c: int((c == "core").sum())))
    rng = np.random.default_rng(0)  # bootstrap 95% interval of the mean p(core) per bin, about 16 galaxies each
    ci = pop.groupby("mass_bin")["p_core"].apply(
        lambda v: np.percentile([rng.choice(v.to_numpy(), len(v)).mean() for _ in range(2000)], [2.5, 97.5]))
    popt["p_core_lo"], popt["p_core_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    popt.to_csv(args.out / "sparc_population.csv")
    (args.out / "sparc_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(calls[calls.group == "science unflagged"].to_string(index=False))
    print(json.dumps(summary, indent=2, default=int))
    print(popt.round(2).to_string())


if __name__ == "__main__":
    main()
