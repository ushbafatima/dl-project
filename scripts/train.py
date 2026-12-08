"""train one npe model from an experiment config.

    python scripts/train.py --config configs/experiments/transformer_nsf.json
    python scripts/train.py --config ... --data-dir /kaggle/input/cuspcore-full --resume
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from cuspcore.data.loader import CurveLoader
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import fit_stats, load_split, load_stats
from cuspcore.models.npe import NPE
from cuspcore.training.trainer import TrainConfig, train
from cuspcore.training.utils import pick_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="default: outputs/runs/<name>")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-train", type=int, default=None, help="subset size for quick debugging")
    parser.add_argument("--set", nargs="*", default=[], help="train overrides, e.g. epochs=3 lr=1e-3")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    if args.data_dir:
        cfg["data"]["dir"] = str(args.data_dir)
    types = {f.name: f.type for f in fields(TrainConfig)}
    for item in args.set:
        key, value = item.split("=")
        cfg["train"][key] = json.loads(value) if types[key] != "bool" else value.lower() == "true"
    out = args.out or Path("outputs/runs") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    set_seed(cfg["seed"])
    device = pick_device(args.device)
    data_dir = Path(cfg["data"]["dir"])
    tcfg = TrainConfig(**cfg["train"])
    train_data = load_split(data_dir, cfg["data"].get("train_split", "train"), args.max_train)
    inputs = cfg["model"].get("inputs", "all")
    # a model that hides observables gets context stats fitted on the features it actually sees
    stats = load_stats(data_dir) if inputs == "all" else fit_stats(train_data, inputs)
    norm = Normalizer(stats, device)
    val_data = load_split(data_dir, cfg["data"].get("val_split", "val"))
    train_loader = CurveLoader(train_data, norm, tcfg.batch_size, shuffle=True, renoise=tcfg.renoise,
                               seed=cfg["seed"], device=device)
    val_loader = CurveLoader(val_data, norm, 1024, shuffle=False, device=device)

    model = NPE(cfg["model"], stats).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['name']}: {n_params / 1e6:.2f}M parameters, {len(train_data['theta'])} training galaxies, {device}")
    train(model, train_loader, val_loader, tcfg, out, resume=args.resume)


if __name__ == "__main__":
    main()
