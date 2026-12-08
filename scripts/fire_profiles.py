"""fire-2 dwarfs: download the z = 0 snapshot, measure the galaxy, keep only its radial profiles (protocol 9).

    python scripts/fire_profiles.py --out outputs/fire

one galaxy at a time: download (plain https, split snapshots handled), read positions and masses with h5py,
centre on the stars, then stellar mass, half-mass radius, power radius, the true dark matter slope at 0.5 kpc
(around the stellar and the dark matter centre), low-resolution contamination, and enclosed masses of dark
matter, stars and gas on a radius grid. the snapshot is deleted before the next one. dark-matter-only twins get
their slope and power radius. writes <name>.npz and <name>.json per galaxy, nothing else is kept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuspcore.external import fire  # noqa: E402

BASE = "https://users.flatironinstitute.org/~mgrudic/fire2_public_release/core"
# smallest first, so a reading problem shows within minutes
GALAXIES = ["m11i_res7100", "m11e_res7100", "m11h_res7100", "m11d_res7100", "m11b_res2100", "m10q_res30", "m11q_res880"]
TWINS = ["m11d_res7100", "m11e_res7100", "m11h_res7100", "m11i_res7100"]  # dark-matter-only, same resolution
R_GRID = np.geomspace(0.01, 100.0, 500)
GALAXY_R = 20.0  # kpc, the galaxy for stellar mass and contamination
HEADERS = {"User-Agent": "research-client"}


def snapshot_urls(sim_url: str) -> list[str]:
    """one file snapshot_600.hdf5, or the chunks inside snapdir_600/."""
    single = f"{sim_url}/output/snapshot_600.hdf5"
    try:
        urllib.request.urlopen(urllib.request.Request(single, method="HEAD", headers=HEADERS), timeout=60)
        return [single]
    except Exception:
        listing = urllib.request.urlopen(urllib.request.Request(f"{sim_url}/output/snapdir_600/", headers=HEADERS), timeout=60)
        names = sorted(set(re.findall(r'href="(snapshot_600\.\d+\.hdf5)"', listing.read().decode())))
        if not names:
            raise FileNotFoundError(f"no z = 0 snapshot found under {sim_url}")
        return [f"{sim_url}/output/snapdir_600/{n}" for n in names]


def download(url: str, dest: Path, retries: int = 5) -> Path:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            return dest
        except Exception as err:  # flaky connection: retry from the start
            print(f"  retry {attempt + 1} for {url}: {err}", flush=True)
            time.sleep(10)
    raise RuntimeError(f"download failed: {url}")


def fetch(sim_url: str, work: Path) -> list[Path]:
    paths = []
    for url in snapshot_urls(sim_url):
        t0 = time.time()
        paths.append(download(url, work / url.rsplit("/", 1)[1]))
        print(f"  {url.rsplit('/', 1)[1]}: {paths[-1].stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
    return paths


def hydro(name: str, work: Path, out: Path, rng: np.random.Generator) -> None:
    paths = fetch(f"{BASE}/{name}", work)
    snap = fire.read_snapshot(paths)
    for p in paths:
        p.unlink()
    parts, h = snap["parts"], snap["h"]
    centre = fire.shrinking_centre(*parts["star"])
    near_dm = fire.radii(parts["dm"][0], centre) < GALAXY_R
    centre_dm = fire.shrinking_centre(parts["dm"][0][near_dm], parts["dm"][1][near_dm])
    r = {k: fire.radii(pos, centre) for k, (pos, _) in parts.items()}
    m = {k: mass for k, (_, mass) in parts.items()}
    r_all, m_all = np.concatenate(list(r.values())), np.concatenate(list(m.values()))
    slope, err = fire.slope_with_error(r["dm"], m["dm"], rng)
    slope_dmc, err_dmc = fire.slope_with_error(fire.radii(parts["dm"][0], centre_dm), m["dm"], rng)
    in_gal = lambda k: float(m[k][r[k] < GALAXY_R].sum())
    summary = {"name": name, "h": h, "a": snap["a"], "stellar_mass": in_gal("star"), "gas_mass": in_gal("gas"),
               "dm_mass": in_gal("dm"), "lowres_dm_mass": in_gal("dm_lowres"),
               "half_mass_radius": fire.half_mass_radius(r["star"], m["star"], GALAXY_R),
               "power_radius": fire.power_radius(r["dm"], r_all, m_all, h),
               "slope_05": slope, "slope_05_err": err, "slope_05_dm_centre": slope_dmc, "slope_05_dm_centre_err": err_dmc,
               "centre_offset_kpc": float(np.linalg.norm(centre - centre_dm)),
               "n_dm_inside_0p7": int((r["dm"] < 0.7).sum())}
    np.savez_compressed(out / f"{name}.npz", r_grid=R_GRID,
                        m_dm=fire.enclosed_mass(np.concatenate([r["dm"], r["dm_lowres"]]), np.concatenate([m["dm"], m["dm_lowres"]]), R_GRID),
                        m_star=fire.enclosed_mass(r["star"], m["star"], R_GRID), m_gas=fire.enclosed_mass(r["gas"], m["gas"], R_GRID))
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def twin(name: str, work: Path, out: Path, rng: np.random.Generator) -> None:
    paths = fetch(f"{BASE}/dm_only/{name}", work)
    snap = fire.read_snapshot(paths)
    for p in paths:
        p.unlink()
    pos, mass = snap["parts"]["dm"]
    centre = fire.shrinking_centre(pos, mass)
    r = fire.radii(pos, centre)
    slope, err = fire.slope_with_error(r, mass, rng)
    summary = {"name": f"{name}_dmo", "slope_05": slope, "slope_05_err": err,
               "power_radius": fire.power_radius(r, r, mass, snap["h"]), "n_dm_inside_0p7": int((r < 0.7).sum())}
    (out / f"{name}_dmo.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--galaxies", nargs="*", default=GALAXIES)
    parser.add_argument("--twins", nargs="*", default=TWINS)
    parser.add_argument("--work", type=Path, default=Path("/tmp/fire"))
    parser.add_argument("--out", type=Path, default=Path("outputs/fire"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name in args.galaxies:
        if not (args.out / f"{name}.json").exists():  # a rerun skips galaxies already done
            print(f"== {name}", flush=True)
            hydro(name, args.work, args.out, rng)
    for name in args.twins:
        if not (args.out / f"{name}_dmo.json").exists():
            print(f"== {name} dark matter only", flush=True)
            twin(name, args.work, args.out, rng)


if __name__ == "__main__":
    main()
