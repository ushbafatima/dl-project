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


def test_bootstrap_summary_matches_the_reported_metrics():
    from cuspcore.evaluation.bootstrap import paired, per_galaxy, summary
    from cuspcore.evaluation.posterior_metrics import coverage, cusp_core_metrics
    rng = np.random.default_rng(0)
    truth = rng.uniform(0, 2, 300)
    draws = truth + 0.2 * rng.normal(size=(500, 300)) + 0.1 * rng.normal(size=300)
    s = summary(per_galaxy(draws, truth))
    cc = cusp_core_metrics(draws, truth)
    assert np.isclose(s["coverage_68"], coverage(draws, truth, 0.68))
    assert np.isclose(s["coverage_95"], coverage(draws, truth, 0.95))
    assert np.isclose(s["rmse"], np.sqrt(np.mean((np.median(draws, 0) - truth) ** 2)))
    for k in ("auc", "accuracy", "confidently_wrong"):
        assert np.isclose(s[k], cc[k])
    same = paired(per_galaxy(draws, truth), per_galaxy(draws, truth), n_boot=50)
    assert all(abs(v["value"]) < 1e-12 and not v["significant"] for v in same.values())


def test_gp_conditional_matches_direct_regression_and_its_derivatives():
    from cuspcore.baselines.gp import GPPosterior
    data, curves = _sims(3, seed=5)
    post = GPPosterior(curves)
    x = post.start()[:, None]
    idx = np.arange(3)
    mean, cov = post.conditional_at(x, idx)
    y, var, s, mask = post._data(x, idx)
    a2, l2 = (10 ** x[..., 0]) ** 2, (10 ** x[..., 1]) ** 2
    for g in range(3):
        m = mask[g, 0]
        sg, yg, vg = s[g, 0, m], y[g, 0, m], var[g, 0, m]
        k = lambda u, w: a2[g, 0] * np.exp(-0.5 * (u[:, None] - w[None]) ** 2 / l2[g, 0])
        c = k(sg, sg) + np.diag(vg) + 1e-9 * a2[g, 0] * np.eye(m.sum())
        grid = np.log(0.5) + np.array([-1e-3, 0.0, 1e-3])
        mu = k(grid, sg) @ np.linalg.solve(c, yg)  # direct posterior mean of y near 0.5 kpc
        h = 1e-3
        assert np.isclose(mean[g, 0, 0], mu[1], rtol=1e-6)
        assert np.isclose(mean[g, 0, 1], (mu[2] - mu[0]) / (2 * h), rtol=1e-4)
        assert np.isclose(mean[g, 0, 2], (mu[2] - 2 * mu[1] + mu[0]) / h**2, rtol=1e-3, atol=1e-3 * abs(mu[1]))
        var_direct = a2[g, 0] - k(grid[1:2], sg) @ np.linalg.solve(c, k(sg, grid[1:2]))
        assert np.isclose(cov[g, 0, 0, 0], var_direct[0, 0], rtol=1e-5)
        assert np.all(np.linalg.eigvalsh(cov[g, 0]) > -1e-6 * a2[g, 0])


def test_gp_runs_through_the_shared_sampler():
    from cuspcore.baselines.gp import GPPosterior
    from cuspcore.baselines.mcmc import summarize
    data, curves = _sims(4, seed=6)
    post = GPPosterior(curves)
    run = sample(post, post.start(), np.random.default_rng(0), EnsembleSettings(max_steps=1000, block=500))
    out = summarize(post, run, np.random.default_rng(1), 200)
    assert out["slope_samples"].shape == (200, 4) and np.all(np.isfinite(out["slope_samples"]))
    assert np.all(out["slope_samples"] >= 0)  # density never rises outward


def test_gp_slope_draws_are_physical_or_nan():
    from cuspcore.baselines.gp import GPPosterior
    data, curves = _sims(3, seed=7)
    post = GPPosterior(curves)
    x = np.repeat(post.start()[:, None], 2000, axis=1)
    x[..., 1] = np.log10(0.3)  # short length scale: wide posterior at 0.5 kpc, many unphysical draws
    slope = post.inner_slope(x, np.arange(3), np.random.default_rng(0))
    assert np.isnan(slope).any() and np.all(slope[np.isfinite(slope)] >= 0)
