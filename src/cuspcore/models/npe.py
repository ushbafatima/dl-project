"""neural posterior estimator: encoder plus conditional density head, built from a config dict."""

from __future__ import annotations

import torch
from torch import nn

from ..simulator.theta import THETA_NAMES
from .flow_matching import FlowMatchingHead
from .grid_encoders import CNNEncoder, MLPEncoder
from .heads import ZukoHead
from .set_encoders import DeepSetEncoder, SetTransformerEncoder

ENCODERS = {"transformer": SetTransformerEncoder, "deepset": DeepSetEncoder, "cnn": CNNEncoder, "mlp": MLPEncoder}


def build_head(cfg: dict, context: int, dim: int) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "flow_matching":
        return FlowMatchingHead(dim, context, **cfg)
    return ZukoHead(kind, dim, context, **cfg)


class NPE(nn.Module):
    def __init__(self, model_cfg: dict, stats: dict):
        super().__init__()
        enc = dict(model_cfg["encoder"])
        summary_dim = model_cfg.get("summary_dim", 64)
        self.encoder = ENCODERS[enc.pop("type")](summary_dim=summary_dim, **enc)
        # parameters held fixed in the simulator (e.g. m/l) are not learned, they are put back when sampling
        fixed = model_cfg.get("fixed", {})
        unknown = set(fixed) - set(THETA_NAMES)
        if unknown:
            raise ValueError(f"fixed parameters not in theta: {sorted(unknown)}")
        free = [i for i, name in enumerate(THETA_NAMES) if name not in fixed]
        self.head = build_head(model_cfg["head"], summary_dim, len(free))
        self.model_cfg, self.stats = model_cfg, stats
        # buffers follow the model across devices and into checkpoints
        self.register_buffer("theta_mean", torch.tensor(stats["theta_mean"], dtype=torch.float32))
        self.register_buffer("theta_std", torch.tensor(stats["theta_std"], dtype=torch.float32))
        # rebuilt from model_cfg, so kept out of checkpoints and older checkpoints still load
        self.register_buffer("free", torch.tensor(free, dtype=torch.long), persistent=False)
        values = [fixed.get(name, 0.0) for name in THETA_NAMES]
        self.register_buffer("fixed_values", torch.tensor(values, dtype=torch.float32), persistent=False)

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head.loss(batch["theta_std"][:, self.free], self.encoder(batch)).mean()

    @torch.no_grad()
    def sample(self, batch: dict[str, torch.Tensor], n: int, max_draws: int = 50_000) -> torch.Tensor:
        """posterior samples of physical theta, shape (n, b, d), drawn in memory-safe chunks."""
        summary = self.encoder(batch)
        chunk = max(1, max_draws // summary.shape[0])
        draws = [self.head.sample(summary, min(chunk, n - i)) for i in range(0, n, chunk)]
        free = torch.cat(draws) * self.theta_std[self.free] + self.theta_mean[self.free]
        theta = self.fixed_values.expand(*free.shape[:-1], -1).clone()
        theta[..., self.free] = free
        return theta

    @torch.no_grad()
    def log_prob(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """log density of the true physical theta under the posterior (over the free parameters)."""
        lp = self.head.log_prob(batch["theta_std"][:, self.free], self.encoder(batch))
        return lp - torch.log(self.theta_std[self.free]).sum()
