"""training and validation loss per epoch for the 3 final seeds, from each run's history.json.

    python scripts/loss_curves.py --runs <seed0 dir> <seed1 dir> <seed2 dir> --out outputs/figures/light/loss_curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

COLORS = ["#34369B", "#3F2646", "#7C67A0"]  # egyptian blue, midnight violet, vintage lavender


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/light/loss_curves.png"))
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral"]})
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, run in enumerate(args.runs):
        hist = json.loads((run / "history.json").read_text())
        epochs = [h["epoch"] for h in hist]
        ax.plot(epochs, [h["train_loss"] for h in hist], color=COLORS[i % 3], lw=1.2, label=f"seed {i} train")
        ax.plot(epochs, [h["val_loss"] for h in hist], color=COLORS[i % 3], lw=1.2, ls="--", label=f"seed {i} val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("flow matching loss")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
