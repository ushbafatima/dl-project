"""data-sufficiency map (protocol 10): where can the data decide the inner slope at all?

    python scripts/data_sufficiency.py --out outputs/tables --fig outputs/figures

contraction S = 1 - var_post / var_prior of gamma(0.5 kpc), var_prior from the train split; constrained if
S >= 0.75. on the test split (ensemble draws): fraction constrained, and 68% coverage, in a 4 x 4 grid of
quantile bins of (innermost radius / 0.5 kpc, baryon fraction v_bar^2 / v_obs^2 at the innermost point with
m/l at the prior mean), plus 1d versions against points inside 1 kpc and median relative error. sparc
galaxies are placed on the same bins: how many fall where the data constrain the slope, next to how many the
ensemble actually constrains on sparc.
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

from cuspcore.constants import CLASSIFY_RADIUS_KPC  # noqa: E402
from cuspcore.data.sparc import load_sparc, to_split  # noqa: E402
from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.plots import SPACE, apply_style, space_cmap  # noqa: E402
from cuspcore.simulator.simulate import SimConfig  # noqa: E402
from cuspcore.simulator.theta import THETA_NAMES  # noqa: E402

CONSTRAINED_S = 0.75
N_BINS = 4


def features(data: dict) -> pd.DataFrame:
    """per-galaxy data properties the map is drawn over, all from catalog-frame curves."""
    mask = np.asarray(data["radius"]) > 0
    f = lambda k: np.asarray(data[k], dtype=float)
    r = np.where(mask, f("radius"), np.inf)
    first = np.argmin(r, axis=1)
    at = lambda k: np.take_along_axis(f(k), first[:, None], 1)[:, 0]
    ml_d, ml_b = 10 ** SimConfig().ml_disk_prior[0], 10 ** SimConfig().ml_bulge_prior[0]
    sq = lambda v: v * np.abs(v)
    v_bar2 = ml_d * sq(at("v_disk")) + ml_b * sq(at("v_bulge")) + sq(at("v_gas"))
    v = np.where(mask, np.abs(f("v_obs")), np.nan)
    return pd.DataFrame({
        "inner_radius_over_0p5": r.min(1) / CLASSIFY_RADIUS_KPC,
        "baryon_fraction_inner": v_bar2 / np.maximum(at("v_obs") ** 2, 1.0),
        "points_inside_1kpc": (mask & (f("radius") < 1.0)).sum(1),
        "median_rel_error": np.nanmedian(np.where(mask, f("e_v_obs"), np.nan) / v, axis=1),
    })


def bin_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", type=Path, default=Path("outputs/runs/ensemble_fm"))
    parser.add_argument("--sparc", type=Path, default=Path("outputs/sparc/network"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--out", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--fig", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.fig.mkdir(parents=True, exist_ok=True)

    var_prior = float(inner_slope(np.asarray(load_split(args.data_dir, "train")["theta"], dtype=float)).var())
    with np.load(args.ensemble / "slopes" / "test.npz") as z:
        slopes, truth = z["slope_samples"].astype(float), z["slope_true"]
    test = features(load_split(args.data_dir, "test", slopes.shape[1]))
    lo, hi = np.quantile(slopes, [0.16, 0.84], axis=0)
    test["s"] = 1 - slopes.var(0) / var_prior
    test["constrained"] = test["s"] >= CONSTRAINED_S
    test["in68"] = (truth >= lo) & (truth <= hi)

    sparc = features(to_split(load_sparc(), len(THETA_NAMES)))
    net = pd.read_csv(args.sparc / "galaxies.csv")
    sparc["constrained"], sparc["flagged"] = net["constrained"].to_numpy(), net["flagged"].to_numpy()

    x, y = "inner_radius_over_0p5", "baryon_fraction_inner"
    ex, ey = (np.quantile(test[c], np.linspace(0, 1, N_BINS + 1)) for c in (x, y))
    for frame in (test, sparc):
        frame["bx"], frame["by"] = bin_index(frame[x].to_numpy(), ex), bin_index(frame[y].to_numpy(), ey)
    cell_rate = test.groupby(["bx", "by"])["constrained"].mean()
    cells = []
    for (bx, by), g in test.groupby(["bx", "by"]):
        s = sparc[(sparc.bx == bx) & (sparc.by == by) & ~sparc.flagged]
        cells.append({"bin_inner_radius": f"{ex[bx]:.2f}-{ex[bx + 1]:.2f}", "bin_baryon_fraction": f"{ey[by]:.2f}-{ey[by + 1]:.2f}",
                      "bx": bx, "by": by, "n_test": len(g), "frac_constrained": g["constrained"].mean(),
                      "coverage_68": g["in68"].mean(), "n_sparc_unflagged": len(s), "sparc_constrained": int(s["constrained"].sum())})
    cells = pd.DataFrame(cells)
    cells.to_csv(args.out / "data_sufficiency.csv", index=False)

    one_d = []
    for col, edges in (("points_inside_1kpc", [0, 1, 3, 6, 10, np.inf]), ("median_rel_error", np.quantile(test["median_rel_error"], np.linspace(0, 1, 5)))):
        b = bin_index(test[col].to_numpy(), np.asarray(edges, dtype=float))
        for k in np.unique(b):
            g = test[b == k]
            one_d.append({"feature": col, "lo": float(edges[k]), "hi": float(edges[k + 1]), "n_test": len(g),
                          "frac_constrained": g["constrained"].mean(), "coverage_68": g["in68"].mean()})
    pd.DataFrame(one_d).to_csv(args.out / "data_sufficiency_1d.csv", index=False)

    used = sparc[~sparc.flagged]
    expected = float(cell_rate.reindex(list(zip(used.bx, used.by))).fillna(0).sum())
    summary = {"var_prior": var_prior, "test_frac_constrained": float(test["constrained"].mean()),
               "test_coverage_68_constrained": float(test.loc[test.constrained, "in68"].mean()),
               "test_coverage_68_unconstrained": float(test.loc[~test.constrained, "in68"].mean()),
               "sparc_unflagged": int(len(used)), "sparc_constrained_by_ensemble": int(used["constrained"].sum()),
               "sparc_constrained_expected_from_map": round(expected, 1),
               "sparc_with_data_inside_0p5kpc": int((used[x] < 1).sum())}
    (args.out / "data_sufficiency_summary.json").write_text(json.dumps(summary, indent=2))
    print(cells.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))

    apply_style()
    import matplotlib.pyplot as plt
    grid = np.full((N_BINS, N_BINS), np.nan)
    for _, c in cells.iterrows():
        grid[int(c.by), int(c.bx)] = c.frac_constrained
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(grid, origin="lower", cmap=space_cmap(), vmin=0, vmax=1)
    for _, c in cells.iterrows():
        dark = c.frac_constrained > 0.55
        ax.text(c.bx, c.by, f"{c.frac_constrained:.2f}\ncov {c.coverage_68:.2f}\nSPARC {c.n_sparc_unflagged}",
                ha="center", va="center", fontsize=6.5, color="white" if dark else SPACE["ink"])
    ax.set_xticks(np.arange(N_BINS + 1) - 0.5, [f"{e:.2g}" for e in ex])
    ax.set_yticks(np.arange(N_BINS + 1) - 0.5, [f"{e:.2g}" for e in ey])
    ax.set_xlabel("innermost radius / 0.5 kpc (test quantile bins)")
    ax.set_ylabel("baryon fraction at the innermost point")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="fraction constrained (S >= 0.75)")
    fig.savefig(args.fig / "data_sufficiency.png")


if __name__ == "__main__":
    main()
