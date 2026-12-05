"""training loop: adamw, warmup plus cosine schedule, clipping, early stopping, resumable checkpoints."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..data.loader import CurveLoader
from ..models.npe import NPE


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 256
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    patience: int = 20
    renoise: bool = True
    max_minutes: float | None = None  # stop cleanly before a kaggle session limit


def cosine_with_warmup(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


@torch.no_grad()
def evaluate_loss(model: NPE, loader: CurveLoader) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        total += model.loss(batch).item() * len(batch["theta"])
        count += len(batch["theta"])
    return total / count


def train(model: NPE, train_loader: CurveLoader, val_loader: CurveLoader, cfg: TrainConfig,
          out_dir: Path, resume: bool = False) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, cfg.warmup_epochs * steps, cfg.epochs * steps))
    state = {"epoch": 0, "best": float("inf"), "bad_epochs": 0, "history": []}
    if resume and (out_dir / "last.pt").exists():
        ckpt = torch.load(out_dir / "last.pt", map_location=train_loader.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        train_loader.gen.set_state(ckpt["loader_rng"])
        state = ckpt["state"]

    start = time.time()
    while state["epoch"] < cfg.epochs and state["bad_epochs"] < cfg.patience:
        model.train()
        running, t0 = 0.0, time.time()
        for batch in train_loader:
            loss = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            running += loss.item()
        val = evaluate_loss(model, val_loader)
        state["epoch"] += 1
        improved = val < state["best"]
        state["best"], state["bad_epochs"] = (val, 0) if improved else (state["best"], state["bad_epochs"] + 1)
        state["history"].append({"epoch": state["epoch"], "train_loss": running / steps, "val_loss": val,
                                 "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)})
        print(json.dumps(state["history"][-1]), flush=True)
        if improved:
            save_model(model, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "loader_rng": train_loader.gen.get_state(), "state": state, "train_cfg": asdict(cfg)},
                   out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(state["history"], indent=1))
        if cfg.max_minutes and (time.time() - start) / 60 > cfg.max_minutes:
            print("time budget reached, resume with --resume")
            break
    return state["history"]


def save_model(model: NPE, path: Path) -> None:
    torch.save({"model": model.state_dict(), "model_cfg": model.model_cfg, "stats": model.stats}, path)


def load_model(path: Path, device: str | torch.device = "cpu") -> NPE:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = NPE(ckpt["model_cfg"], ckpt["stats"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
