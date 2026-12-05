import numpy as np
import pytest

from cuspcore.simulator.families import Family
from cuspcore.simulator.halo_prior import HaloPrior
from cuspcore.simulator.observe import ObservationConfig
from cuspcore.simulator.simulate import V_OBS_MAX, SimConfig, simulate
from cuspcore.simulator.theta import THETA_NAMES, model_curve


@pytest.fixture(scope="module")
def sims():
    return simulate(3000, np.random.default_rng(42))


def test_shapes_and_padding(sims):
    n, n_max = sims["radius"].shape
    assert sims["theta"].shape == (n, len(THETA_NAMES))
    pad = np.arange(n_max)[None, :] >= sims["n_points"][:, None]
    for key in ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge"):
        assert np.all(np.isfinite(sims[key]))
        assert np.all(sims[key][pad] == 0)
    valid = ~pad
    assert np.all(np.diff(sims["radius"], axis=1)[valid[:, 1:]] > 0)
    assert np.all(sims["e_v_obs"][valid] > 0)
    assert np.all(sims["v_obs"][valid] < V_OBS_MAX)


def test_reproducible():
    a = simulate(200, np.random.default_rng(7))
    b = simulate(200, np.random.default_rng(7))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_theta_and_catalog_inputs_determine_the_curve(sims):
    # rebuilding the noiseless curve from theta must leave chi^2 per point near 1,
    # this checks labels, distance / inclination conventions and the noise model together
    v_model = model_curve(sims["theta"].astype(float), sims["radius"], sims["v_gas"], sims["v_disk"],
                          sims["v_bulge"], sims["context"][:, 0])
    mask = sims["radius"] > 0
    resid = (sims["v_obs"] - v_model)[mask] / sims["e_v_obs"][mask]
    assert 0.9 < np.mean(resid ** 2) < 1.1


def test_training_never_contains_held_out_family(sims):
    assert Family.DC14 not in set(sims["family"].tolist())


def test_held_out_family_with_exact_profiles():
    prior = HaloPrior(families=(Family.DC14,), family_weights=(1.0,), exact_family_profiles=True)
    out = simulate(300, np.random.default_rng(3), SimConfig(halo=prior))
    assert np.all(out["family"] == Family.DC14)
    assert np.all(np.isfinite(out["theta"]))


def test_inner_bias_lowers_inner_velocities():
    clean = simulate(500, np.random.default_rng(5))
    biased = simulate(500, np.random.default_rng(5), SimConfig(observation=ObservationConfig(p_inner_bias=1.0)))
    first = lambda d: d["v_obs"][:, 0] / np.max(d["v_obs"], axis=1)
    assert np.median(first(biased)) < np.median(first(clean))
