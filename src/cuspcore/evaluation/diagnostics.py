"""two checks of one distribution against another, for the exact-posterior check (protocol 13).

c2st_accuracy: a classifier two-sample test. held-out accuracy near 0.5 means the classifier cannot tell the
two samples apart. pareto_k: the shape of a generalized pareto fit to the largest importance weights (psis,
vehtari et al.); below 0.7 the proposal covers the target well enough for importance sampling.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import genpareto
from torch import nn


def c2st_accuracy(a: np.ndarray, b: np.ndarray, seed: int = 0, epochs: int = 20, hidden: int = 128,
                  paired: bool = False) -> float:
    """held-out accuracy of an mlp telling rows of a (n, d) from rows of b (n, d); half the rows are held out.
    paired: row i of a and row i of b describe the same galaxy, so both go to the same half. otherwise the
    classifier can memorise a galaxy from one copy and is pushed below chance on the other."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(np.concatenate([a, b]), dtype=torch.float32)
    y = torch.cat([torch.zeros(len(a)), torch.ones(len(b))])
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    if paired:
        g = torch.randperm(len(a), generator=gen)
        tr, te = g[: len(a) // 2], g[len(a) // 2:]
        train, test = torch.cat([tr, tr + len(a)]), torch.cat([te, te + len(a)])
    else:
        perm = torch.randperm(len(x), generator=gen)
        train, test = perm[: len(x) // 2], perm[len(x) // 2:]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for i in torch.split(train[torch.randperm(len(train), generator=gen)], 256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[i])[:, 0], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return float(((net(x[test])[:, 0] > 0).float() == y[test]).float().mean())


def pareto_k(log_w: np.ndarray) -> float:
    """psis shape estimate from log importance weights of one galaxy (any constant offset)."""
    w = np.exp(log_w - np.max(log_w))
    m = int(min(0.2 * len(w), 3 * np.sqrt(len(w))))
    tail = np.sort(w)[-m - 1:]
    c, _, _ = genpareto.fit(tail[1:] - tail[0], floc=0.0)
    return float(c)
