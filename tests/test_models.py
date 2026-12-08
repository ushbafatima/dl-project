import numpy as np
import pytest
import torch

from cuspcore.data.loader import CurveLoader, prepare
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import fit_stats
from cuspcore.evaluation.posterior_metrics import coverage, posterior_metrics
from cuspcore.models.flow_matching import FlowMatchingHead
from cuspcore.models.npe import NPE
from cuspcore.simulator.simulate import simulate
from cuspcore.simulator.theta import THETA_NAMES
from cuspcore.training.trainer import load_model, save_model

ENCODERS = ["transformer", "deepset", "cnn", "mlp"]
HEADS = ["nsf", "realnvp", "mdn", "flow_matching"]


@pytest.fixture(scope="module")
def setup():
    data = simulate(64, np.random.default_rng(0))
    stats = fit_stats(data)
    batch = next(iter(CurveLoader(data, Normalizer(stats), batch_size=16, shuffle=False)))
    return stats, batch


def small_model(enc: str, head: str, stats: dict) -> NPE:
    head_cfg = {"type": head, "steps": 8} if head == "flow_matching" else {"type": head}
    return NPE({"summary_dim": 16, "encoder": {"type": enc}, "head": head_cfg}, stats)


@pytest.mark.parametrize("enc", ENCODERS)
@pytest.mark.parametrize("head", HEADS)
def test_every_encoder_head_pair_trains_and_samples(enc, head, setup):
    stats, batch = setup
    model = small_model(enc, head, stats)
    loss = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.sample(batch, 5).shape == (5, 16, len(THETA_NAMES))
    assert model.log_prob(batch).shape == (16,)


@pytest.mark.parametrize("enc", ["transformer", "deepset"])
def test_set_encoders_ignore_order_and_padding(enc, setup):
    stats, batch = setup
    model = small_model(enc, "nsf", stats).eval()
    raw = {k: batch[k] for k in ("radius", "v_obs", "e_v_obs", "v_model", "v_gas", "v_disk", "v_bulge", "context")}
    perm = torch.randperm(raw["radius"].shape[1])
    shuffled = {k: v[:, perm] if v.dim() == 2 and k != "context" else v for k, v in raw.items()}
    padded = {k: torch.nn.functional.pad(v, (0, 7)) if k != "context" else v for k, v in raw.items()}
    norm = Normalizer(stats)
    with torch.no_grad():
        ref = model.encoder(prepare(dict(raw), norm))
        torch.testing.assert_close(model.encoder(prepare(shuffled, norm)), ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model.encoder(prepare(padded, norm)), ref, atol=1e-4, rtol=1e-4)


def test_flow_matching_density_normalizes():
    torch.manual_seed(0)
    head = FlowMatchingHead(features=1, context=2, hidden=32, layers=2, steps=40)
    x = torch.linspace(-9, 9, 1201)[:, None]
    summary = torch.tensor([[0.3, -1.0]]).expand(len(x), 2)
    density = head.log_prob(x, summary).exp()
    assert abs(torch.trapezoid(density, x[:, 0]).item() - 1) < 0.02


def test_checkpoint_round_trip(setup, tmp_path):
    stats, batch = setup
    model = small_model("transformer", "nsf", stats).eval()
    save_model(model, tmp_path / "m.pt")
    loaded = load_model(tmp_path / "m.pt")
    torch.testing.assert_close(loaded.log_prob(batch), model.log_prob(batch))


def test_coverage_of_a_calibrated_gaussian():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(4000, 1))
    truth = mu + rng.normal(size=mu.shape)
    samples = mu[None] + rng.normal(size=(2000, *mu.shape))
    assert abs(coverage(samples, truth, 0.68)[0] - 0.68) < 0.03
    assert abs(coverage(samples, truth, 0.95)[0] - 0.95) < 0.02


def test_posterior_metrics_runs_on_theta(setup):
    _, batch = setup
    truth = batch["theta"].numpy().astype(float)
    samples = truth[None] + 0.05 * np.random.default_rng(1).normal(size=(200, *truth.shape))
    m = posterior_metrics(samples, truth)
    assert 0 <= m["cusp_core"]["accuracy"] <= 1 and m["inner_slope"]["rmse"] < 0.2


def test_fixed_parameters_are_not_learned_and_come_back_when_sampling(setup, tmp_path):
    import json
    from pathlib import Path
    stats, batch = setup
    fixed = {"log10_ml_disk": float(np.log10(0.5)), "log10_ml_bulge": float(np.log10(0.7))}
    model = NPE({"summary_dim": 16, "encoder": {"type": "deepset"}, "head": {"type": "flow_matching", "steps": 8},
                 "fixed": fixed}, stats)
    assert torch.isfinite(model.loss(batch))
    draws = model.sample(batch, 4)
    assert draws.shape == (4, 16, len(THETA_NAMES))
    for name, value in fixed.items():
        assert torch.allclose(draws[..., THETA_NAMES.index(name)], torch.tensor(value))
    save_model(model.eval(), tmp_path / "f.pt")
    torch.testing.assert_close(load_model(tmp_path / "f.pt").log_prob(batch), model.log_prob(batch))
    # the experiment and the data agree on the fixed values
    root = Path(__file__).resolve().parents[1]
    exp = json.loads((root / "configs/experiments/transformer_flow_matching_full_fixed_ml.json").read_text())
    data = json.loads((root / "configs/data/full.json").read_text())["splits"]["train_fixed_ml"]["sim"]
    assert exp["model"]["fixed"] == {"log10_ml_disk": data["ml_disk_prior"][0], "log10_ml_bulge": data["ml_bulge_prior"][0]}
    assert data["ml_disk_prior"][1] == 0 and data["ml_bulge_prior"][1] == 0


def test_existing_checkpoints_still_load():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "outputs/runs/transformer_flow_matching_full/best.pt"
    if not path.exists():
        pytest.skip("trained checkpoint not present")
    model = load_model(path)
    assert len(model.free) == len(THETA_NAMES)


def test_no_v_obs_mode_hides_the_observed_velocities():
    data = simulate(64, np.random.default_rng(0))
    stats = fit_stats(data, "no_v_obs")
    other = {k: v.copy() for k, v in data.items()}
    other["v_obs"] = other["v_obs"] * 1.7 + 3.0 * (other["radius"] > 0)  # very different observed curves
    seen = [next(iter(CurveLoader(d, Normalizer(stats), 64, shuffle=False))) for d in (data, other)]
    for key in ("tokens", "context_std", "mask"):
        assert torch.equal(seen[0][key], seen[1][key])
    full = Normalizer(fit_stats(data, "all"))
    a, b = (next(iter(CurveLoader(d, full, 64, shuffle=False))) for d in (data, other))
    assert not torch.equal(a["tokens"], b["tokens"])  # the default mode does see them
