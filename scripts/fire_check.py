"""the final model on fire-2 mock rotation curves, against the true dark matter slope (protocol 9).

    python scripts/fire_check.py --runs <3 ensemble run dirs> --profiles outputs/fire --out outputs/fire

selection by the pre-registered rule (stellar mass 5e6 to 2.5e11 msun inside 20 kpc, power radius below
0.5 kpc), 100 mock curves per selected galaxy through the simulator's observation model, the 3-seed ensemble
on each, and per galaxy: truth and its error, how often the 68 / 95% interval contains the truth, median
P(core), P(cusp), the calls, the sparc out-of-distribution flags of the mocks, quick laplace nfw and burkert
fits, and the dark-matter-only twin's slope. writes fire_galaxies.csv, fire_summary.json and draws per galaxy.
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

from cuspcore.baselines.fit import fit_curve  # noqa: E402
from cuspcore.data.store import load_split  # noqa: E402
from cuspcore.evaluation.calls import slope_calls  # noqa: E402
from cuspcore.evaluation.ood import ood_flags, training_ranges  # noqa: E402
from cuspcore.evaluation.posterior_metrics import inner_slope  # noqa: E402
from cuspcore.evaluation.sampling import pooled_samples  # noqa: E402
from cuspcore.external.fire_mock import mock_curves  # noqa: E402
from cuspcore.training.utils import pick_device, set_seed  # noqa: E402

M_STAR_RANGE = (5e6, 2.5e11)
POWER_MAX = 0.5
R_DISK_FACTOR = 1.678  # half-mass radius of an exponential disk in scale lengths


def covers(draws: np.ndarray, truth: float, level: float) -> np.ndarray:
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return (truth >= lo) & (truth <= hi)


def formula_fit_calls(data: dict, truth: float, seed: int, save: Path) -> dict:
    """coverage and calls of the nfw and burkert fits; their slope draws go to save for the figure."""
    out, draws = {}, {}
    for name in ("nfw", "burkert"):
        slopes = []
        for g in range(len(data["n_points"])):
            n = int(data["n_points"][g])
            f = lambda k: np.asarray(data[k][g, :n], dtype=float)
            fit = fit_curve(name, f("radius"), f("v_obs"), f("e_v_obs"), f("v_gas"), f("v_disk"), f("v_bulge"),
                            np.random.default_rng([seed, g]), n_samples=1000)
            slopes.append(fit["slope_samples"])
        s = draws[name] = np.stack(slopes, axis=1)  # (draws, realizations)
        calls = slope_calls(s)["call"]
        out[name] = {"cover68": float(covers(s, truth, 0.68).mean()), "cover95": float(covers(s, truth, 0.95).mean()),
                     **{f"calls_{c}": int((calls == c).sum()) for c in ("core", "cusp", "undecided")}}
    np.savez_compressed(save, **{k: v.astype(np.float32) for k, v in draws.items()})
    return out


def update_twins(profiles: Path, out: Path) -> None:
    """twin slopes measured after the main run join the table; every other column is left as it was."""
    table = pd.read_csv(out / "fire_galaxies.csv")
    for i, name in enumerate(table["galaxy"]):
        path = profiles / f"{name}_dmo.json"
        if path.exists():
            twin = json.loads(path.read_text())
            table.loc[i, ["dmo_twin_slope_05", "dmo_twin_err"]] = [twin["slope_05"], twin["slope_05_err"]]
    table.to_csv(out / "fire_galaxies.csv", index=False)
    print(table[["galaxy", "truth_slope_05", "dmo_twin_slope_05", "dmo_twin_err"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("outputs/fire"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/sims/small"))
    parser.add_argument("--n-real", type=int, default=100)
    parser.add_argument("--n-per-run", type=int, default=334)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/fire"))
    parser.add_argument("--update-twins", action="store_true",
                        help="only fill the dark-matter-only twin columns of an existing table, no new inference")
    args = parser.parse_args()
    if args.update_twins:
        update_twins(args.profiles, args.out)
        return
    set_seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    ranges = training_ranges(load_split(args.train_dir, "train"))

    rows, excluded = [], {}
    for path in sorted(args.profiles.glob("m*_res*.json")):
        if path.stem.endswith("_dmo"):
            continue
        g = json.loads(path.read_text())
        reasons = []
        if not M_STAR_RANGE[0] <= g["stellar_mass"] <= M_STAR_RANGE[1]:
            reasons.append(f"stellar mass {g['stellar_mass']:.2e} outside the training range")
        if not g["power_radius"] < POWER_MAX:
            reasons.append(f"power radius {g['power_radius']:.2f} kpc not below {POWER_MAX}")
        if reasons:
            excluded[g["name"]] = reasons
            continue
        prof = np.load(args.profiles / f"{g['name']}.npz")
        rng = np.random.default_rng([args.seed, len(rows)])
        data = mock_curves(prof["r_grid"], prof["m_dm"], prof["m_star"], prof["m_gas"],
                           g["half_mass_radius"] / R_DISK_FACTOR, args.n_real, rng)
        samples = pooled_samples(args.runs, data, args.n_per_run, device)
        slopes = inner_slope(samples)  # (draws, realizations)
        truth = g["slope_05"]
        calls = slope_calls(slopes)
        flags = ood_flags(data, ranges)
        twin_path = args.profiles / f"{g['name']}_dmo.json"
        twin = json.loads(twin_path.read_text()) if twin_path.exists() else {}
        np.savez_compressed(args.out / f"{g['name']}_draws.npz", slopes=slopes.astype(np.float32), truth=truth)
        rows.append({
            "galaxy": g["name"], "stellar_mass": g["stellar_mass"], "power_radius": g["power_radius"],
            "truth_slope_05": truth, "truth_err": g["slope_05_err"], "truth_dm_centre": g["slope_05_dm_centre"],
            "truth_uncertain": abs(truth - g["slope_05_dm_centre"]) > max(g["slope_05_err"], g["slope_05_dm_centre_err"]),
            "centre_offset_kpc": g["centre_offset_kpc"], "lowres_dm_mass": g["lowres_dm_mass"],
            "dmo_twin_slope_05": twin.get("slope_05"), "dmo_twin_err": twin.get("slope_05_err"),
            "network_cover68": float(covers(slopes, truth, 0.68).mean()), "network_cover95": float(covers(slopes, truth, 0.95).mean()),
            "network_median_slope": float(np.median(np.median(slopes, axis=0))),
            "median_p_core": float(np.median(calls["p_core"])), "median_p_cusp": float(np.median(calls["p_cusp"])),
            **{f"calls_{c}": int((calls["call"] == c).sum()) for c in ("core", "cusp", "undecided")},
            "mocks_flagged_frac": float(np.any(np.stack(list(flags.values())), axis=0).mean()),
            **{f"{fit}_{k}": v for fit, res in formula_fit_calls(data, truth, args.seed, args.out / f"{g['name']}_fits.npz").items() for k, v in res.items()},
        })
        print(json.dumps(rows[-1], default=float), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "fire_galaxies.csv", index=False)
    summary = {"n_real": args.n_real, "selected": [r["galaxy"] for r in rows], "excluded": excluded}
    (args.out / "fire_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
