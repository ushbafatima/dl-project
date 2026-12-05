import numpy as np

from cuspcore.evaluation.calibration import LEVELS, coverage_curve, coverage_error, sbc_ranks, sbc_summary, tarp
from cuspcore.evaluation.predictive import predictive_curves, predictive_metrics
from cuspcore.simulator.simulate import simulate

RNG = np.random.default_rng(0)


def gaussian_case(scale: float, n_gal: int = 3000, n_samp: int = 500, d: int = 3):
    # truth ~ n(mu, 1); the posterior is n(mu, scale^2), calibrated only for scale = 1
    mu = RNG.normal(size=(n_gal, d))
    truth = mu + RNG.normal(size=mu.shape)
    samples = mu[None] + scale * RNG.normal(size=(n_samp, n_gal, d))
    return samples, truth


def test_calibrated_posterior_passes_every_check():
    samples, truth = gaussian_case(1.0)
    ranks = sbc_ranks(samples, truth, RNG)
    assert max(sbc_summary(ranks)["ks"]) < 0.04
    assert coverage_error(coverage_curve(ranks))["mean_abs_error"] < 0.02
    assert tarp(samples, truth, RNG)[1] < 0.03


def test_overconfident_posterior_is_flagged():
    samples, truth = gaussian_case(0.5)
    ranks = sbc_ranks(samples, truth, RNG)
    err = coverage_error(coverage_curve(ranks))
    assert err["max_overconfidence"] > 0.2
    curve = coverage_curve(ranks)
    assert curve[LEVELS.searchsorted(0.68), 0] < 0.5
    assert tarp(samples, truth, RNG)[1] > 0.1


def test_underconfident_posterior_covers_too_much():
    samples, truth = gaussian_case(2.0)
    curve = coverage_curve(sbc_ranks(samples, truth, RNG))
    assert curve[LEVELS.searchsorted(0.68), 0] > 0.85


def test_true_parameters_reproduce_the_curve():
    data = simulate(200, np.random.default_rng(1))
    truth = data["theta"].astype(float)
    m = predictive_metrics(predictive_curves(truth[None], data, 1), data, RNG)
    assert 0.6 < m["points_in_68"] < 0.76 and 0.92 < m["points_in_95"] < 0.98
    assert 0.6 < m["median_chi2_per_point"] < 1.4
