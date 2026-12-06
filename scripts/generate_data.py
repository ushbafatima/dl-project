"""generate a simulated dataset from a config and fit normalization stats on its train split.

    python scripts/generate_data.py --config configs/data/small.json
    python scripts/generate_data.py --config configs/data/small.json --splits val   # one split only

shard seeds depend only on (base seed, split name, shard), so a split made alone is identical to the
same split made with all the others. stats need the train split and are only fitted when it is made.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cuspcore.data.generate import generate
from cuspcore.data.store import fit_stats, load_split, save_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="default: data/sims/<config name>")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--splits", nargs="*", default=None, help="default: every split in the config")
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())
    if args.splits:
        spec["splits"] = {s: spec["splits"][s] for s in args.splits}
    out = args.out or Path("data/sims") / spec["name"]
    meta = generate(spec, out, args.workers)
    if "train" in spec["splits"]:
        save_stats(fit_stats(load_split(out, "train")), out)
    sizes = {s: v["n"] for s, v in spec["splits"].items()}
    print(f"wrote {sum(sizes.values())} galaxies in {meta['n_shards']} shards to {out} ({meta['seconds']} s)")


if __name__ == "__main__":
    main()
