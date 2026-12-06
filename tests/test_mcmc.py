import numpy as np

from cuspcore.baselines.ensemble import EnsembleSettings, sample
from cuspcore.baselines.mcmc import subset
from cuspcore.baselines.posterior import Curves, HaloPosterior
from cuspcore.simulator.simulate import simulate
from cuspcore.simulator.theta import IDX, halo_profile, model_curve


def _sims(n=16, seed=0):
    data = simulate(n, np.random.default_rng(seed))
    return data, Curves.from_split(data, np.arange(n))


def _nuisance_x(post, data, halo):
    """parameter rows with the simulator's true nuisances and a given halo (log amp, log r_s)."""
    t = data["theta"].astype(float)
    nuis = np.column_stack([t[:, IDX["log10_ml_disk"]], t[:, IDX["log10_ml_bulge"]], t[:, IDX["log10_dist_factor"]],
                            data["context"][:, 0] + t[:, IDX["delta_inc"]]])
    return np.column_stack([np.tile(halo, (len(t), 1)), nuis])[:, None]


def test_forward_model_matches_the_simulator_baryons_and_nuisances():
    data, curves = _sims()
    post = HaloPosterior("nfw", curves)
    x = _nuisance_x(post, data, [5.0, 1.0])
    t = data["theta"].astype(float)
    f = 10 ** t[:, IDX["log10_dist_factor"]][:, None]
    inc_true = data["context"][:, 0] + t[:, IDX["delta_inc"]]
    sin_r = (np.sin(np.radians(inc_true)) / np.sin(np.radians(data["context"][:, 0])))[:, None]
    mask = curves.mask
    r_true = np.where(mask, curves.radius * f, 1.0)

    # baryon part of v^2 in the true frame, from our model and from the simulator's own forward model
    u = post.unpack(x, np.arange(len(t)))
    ours = (post.model(x, np.arange(len(t)))[:, 0] / sin_r) ** 2 - post.profile.v2(
        u["log10_rho"], u["log10_rs"], [], r_true)
    sim = (model_curve(t, curves.radius, curves.v_gas, curves.v_disk, curves.v_bulge, data["context"][:, 0],
                       mask) / sin_r) ** 2 - halo_profile(t, r_true)["v_halo"] ** 2
    ok = mask & (sim > 1.0) & (ours > 1.0)  # skip points where either clips v^2 at zero
    assert ok.sum() > 0.5 * mask.sum()
    assert np.allclose(ours[ok], sim[ok], rtol=1e-5)


def test_batch_posterior_equals_single_galaxy_posteriors():
    data, curves = _sims(6)
    for name in ("nfw", "burkert", "gnfw"):
        post = HaloPosterior(name, curves)
        x = post.start(np.column_stack([np.full(6, 7.0), np.full(6, 0.8), *([np.full(6, 0.7)] if name == "gnfw" else []),
                                        np.full(6, -0.3), np.full(6, -0.15)]))
        x = x[:, None] + 0.01 * np.random.default_rng(1).normal(size=(6, 4, post.ndim))
        batch = post(x)
        for g in range(6):
            single = HaloPosterior(name, subset(curves, np.array([g])))
            assert np.allclose(single(x[g:g + 1]), batch[g:g + 1], equal_nan=True)


def test_sampler_recovers_a_known_nfw_halo():
    data, curves = _sims(8, seed=3)
    post = HaloPosterior("nfw", curves)
    rng = np.random.default_rng(0)
    truth = _nuisance_x(post, data, [0.0, 0.9])[:, 0]
    # amp chosen so the halo dominates the last point: halo v^2 = v_obs_last^2 / 2
    last = (curves.n_points - 1)
    v_last = curves.v_obs[np.arange(8), last]
    truth[:, 0] = np.log10(0.5 * v_last**2 / (4 * np.pi * 4.30091e-6))
    v = post.model(truth[:, None], np.arange(8))[:, 0]
    curves.v_obs = np.where(curves.mask, v + rng.normal(size=v.shape) * curves.e_v_obs, 0.0)
    post = HaloPosterior("nfw", curves)
    run = sample(post, truth, rng, EnsembleSettings(max_steps=6000))
    slope_true = post.inner_slope(truth[:, None])[:, 0]
    inside = [np.quantile(post.inner_slope(s[None], np.array([g]))[0], 0.001) <= slope_true[g]
              <= np.quantile(post.inner_slope(s[None], np.array([g]))[0], 0.999) for g, s in enumerate(run["samples"])]
    assert np.mean(inside) >= 0.75
