import numpy as np
import pytest
import torch

from cuspcore.data.generate import generate
from cuspcore.data.grid import GRID_BINS, bin_index, to_grid
from cuspcore.data.loader import CurveLoader
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import fit_stats, load_split
from cuspcore.simulator.config_io import sim_config_from_dict, sim_config_to_dict
from cuspcore.simulator.families import Family

SPEC = {
    "name": "pytest", "seed": 1, "shard_size": 150,
    "splits": {
        "train": {"n": 400},
        "test_dc14": {"n": 100, "sim": {"halo": {"families": ["dc14"], "family_weights": [1.0]}}},
    },
}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("sims")
    generate(SPEC, out, workers=1)
    return out


def test_generation_is_independent_of_worker_count(data_dir, tmp_path):
    generate(SPEC, tmp_path, workers=2)
    for split in SPEC["splits"]:
        a, b = load_split(data_dir, split), load_split(tmp_path, split)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


def test_split_sizes_and_overrides(data_dir):
    train, dc14 = load_split(data_dir, "train"), load_split(data_dir, "test_dc14")
    assert len(train["n_points"]) == 400 and len(dc14["n_points"]) == 100
    assert np.all(dc14["family"] == Family.DC14)


def test_config_round_trip():
    cfg = sim_config_from_dict(SPEC["splits"]["test_dc14"]["sim"])
    assert sim_config_from_dict(sim_config_to_dict(cfg)) == cfg


def test_loader_batches(data_dir):
    train = load_split(data_dir, "train")
    norm = Normalizer(fit_stats(train))
    batches = list(CurveLoader(train, norm, batch_size=64, seed=0))
    assert sum(len(b["theta"]) for b in batches) == 400
    for b in batches:
        assert b["tokens"].shape[1] == int(b["n_points"].max())
        assert torch.equal(b["mask"].sum(1), b["n_points"])
        assert torch.all(b["tokens"][~b["mask"]] == 0)
        torch.testing.assert_close(norm.theta_inverse(b["theta_std"]), b["theta"])
    stacked = torch.cat([b["theta_std"] for b in batches])
    assert stacked.mean(0).abs().max() < 1e-4 and (stacked.std(0) - 1).abs().max() < 1e-2


def test_renoise_draws_fresh_consistent_noise(data_dir):
    train = load_split(data_dir, "train")
    loader = CurveLoader(train, Normalizer(fit_stats(train)), batch_size=400, shuffle=False, renoise=True)
    first, second = next(iter(loader)), next(iter(loader))
    assert not torch.equal(first["v_obs"], second["v_obs"])
    m = first["mask"]
    chi2 = (((first["v_obs"] - first["v_model"]) / first["e_v_obs"])[m] ** 2).mean()
    assert 0.85 < chi2 < 1.15


def test_grid_inverse_variance_average():
    # two points in one bin with errors 1 and 2, one point alone in another bin
    log_r = torch.tensor([[0.0, 0.01, 1.0]])
    tokens = torch.zeros(1, 3, 6)
    tokens[0, :, 0] = log_r
    tokens[0, :, 1] = torch.tensor([1.0, 2.0, 5.0])
    tokens[0, :, 2] = torch.tensor([1.0, 2.0, 0.5])
    grid = to_grid(tokens, torch.ones(1, 3, dtype=torch.bool))
    b0, b1 = bin_index(log_r[0, :1]).item(), bin_index(log_r[0, 2:]).item()
    torch.testing.assert_close(grid[0, 0, b0], torch.tensor((1 / 1 + 2 / 4) / (1 + 1 / 4)))
    torch.testing.assert_close(grid[0, 1, b0], torch.tensor((1 + 1 / 4) ** -0.5))
    torch.testing.assert_close(grid[0, 0, b1], torch.tensor(5.0))
    assert grid[0, 5].sum() == 2 and grid.shape == (1, 6, GRID_BINS)


def test_grid_ignores_padding(data_dir):
    train = load_split(data_dir, "train")
    b = next(iter(CurveLoader(train, Normalizer(fit_stats(train)), batch_size=128)))
    grid = to_grid(b["tokens"], b["mask"])
    assert torch.all(torch.isfinite(grid))
    assert torch.all(grid[:, 5].sum(1) <= b["n_points"])
