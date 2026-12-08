import numpy as np
import torch

from cuspcore.baselines.exact import ExactPosterior, log_density, summaries
from cuspcore.data.loader import CurveLoader
from cuspcore.data.normalize import Normalizer
from cuspcore.data.store import fit_stats
from cuspcore.evaluation.diagnostics import c2st_accuracy, pareto_k
from cuspcore.models.npe import NPE
from cuspcore.simulator.simulate import simulate
from cuspcore.simulator.theta import model_curve


def _q(data):
    """an untrained no_v_obs spline-flow network: enough to test the plumbing, not the answers."""
    torch.manual_seed(0)
    cfg = {"summary_dim": 16, "inputs": "no_v_obs", "encoder": {"type": "deepset"}, "head": {"type": "nsf"}}
    return NPE(cfg, fit_stats(data, "no_v_obs")).eval()


def test_model_curve_is_the_simulators_noiseless_curve():
    # the reference likelihood is exact only if this holds on clean data
    data = simulate(200, np.random.default_rng(1))
    f = lambda k: np.asarray(data[k], dtype=float)
    mask = f("radius") > 0
    v = model_curve(f("theta"), f("radius"), f("v_gas"), f("v_disk"), f("v_bulge"), f("context")[:, 0], mask)
    assert np.allclose(v[mask], f("v_model")[mask], rtol=1e-4, atol=1e-3)


def test_reference_posterior_is_prior_density_plus_gaussian_likelihood():
    data = simulate(8, np.random.default_rng(2))
    q = _q(data)
    post = ExactPosterior(q, data, "cpu")
    truth = np.asarray(data["theta"], dtype=float)[:, None]
    lp = post(truth)
    assert lp.shape == (8, 1) and np.all(np.isfinite(lp))
    # q part equals the network's own log density of the truth
    batch = next(iter(CurveLoader(data, Normalizer(q.stats), 8, shuffle=False)))
    assert np.allclose(log_density(q, summaries(q, data, "cpu"), truth)[:, 0], q.log_prob(batch).numpy(), atol=1e-3)
    # likelihood part: -chi2 / 2 against the observed curve
    mask = data["radius"] > 0
    chi2 = np.where(mask, ((data["v_obs"] - data["v_model"]) / np.where(mask, data["e_v_obs"], 1)) ** 2, 0).sum(1)
    assert np.allclose(post.log_likelihood(truth, np.arange(8))[:, 0], -0.5 * chi2, rtol=1e-3)
    assert np.all(np.isneginf(post(truth + 100.0)))  # outside the box


def test_two_sample_checks_tell_same_from_different():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2000, 3)), rng.normal(size=(2000, 3))
    assert abs(c2st_accuracy(a, b) - 0.5) < 0.05
    assert c2st_accuracy(a, b + 3.0) > 0.95
    assert pareto_k(np.zeros(1000) + rng.normal(0, 0.05, 1000)) < 0.5  # near-equal weights
    assert pareto_k(np.log(rng.pareto(0.8, 1000) + 1)) > 0.7  # weights with a pareto tail of shape 1 / 0.8


def test_torch_curve_equals_numpy_curve_also_off_the_truth():
    from cuspcore.simulator import torch_curve
    data = simulate(100, np.random.default_rng(3))
    f = lambda k: np.asarray(data[k], dtype=float)
    theta = f("theta") + 0.3 * np.random.default_rng(0).normal(size=f("theta").shape)
    mask = f("radius") > 0
    ref = model_curve(theta, f("radius"), f("v_gas"), f("v_disk"), f("v_bulge"), f("context")[:, 0], mask)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    out = torch_curve.model_curve(t(theta), t(f("radius")), t(f("v_gas")), t(f("v_disk")), t(f("v_bulge")),
                                  t(f("context")[:, 0]), torch.as_tensor(mask)).numpy()
    assert np.allclose(out[mask], ref[mask], rtol=1e-10, atol=1e-8)
