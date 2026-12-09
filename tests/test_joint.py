import numpy as np

from cuspcore.evaluation.diagnostics import c2st_accuracy
from cuspcore.evaluation.joint_test import GRID_KPC, curve_features, one_draw_and_shrunk
from cuspcore.simulator.simulate import simulate


def test_joint_test_passes_the_exact_posterior_and_catches_an_overconfident_one():
    # toy with a known posterior: theta ~ N(0, 1), x = theta + N(0, 0.5^2), so theta | x ~ N(0.8 x, 0.2)
    rng = np.random.default_rng(0)
    n = 6000
    theta = rng.normal(size=n)
    x = theta + 0.5 * rng.normal(size=n)
    pool = 0.8 * x + np.sqrt(0.2) * rng.normal(size=(21, n))  # 21 exact posterior draws per x
    draw, shrunk = one_draw_and_shrunk(pool[..., None], rng)
    truth_pairs = np.column_stack([theta, x])
    exact = c2st_accuracy(np.column_stack([draw[:, 0], x]), truth_pairs, paired=True)
    over = c2st_accuracy(np.column_stack([shrunk[:, 0], x]), truth_pairs, paired=True)
    assert exact < 0.53, exact  # the exact posterior cannot be told from the truth
    assert over > 0.55, over  # a 30% overconfident posterior is caught


def test_shrunk_draw_is_30_percent_closer_to_the_median():
    rng = np.random.default_rng(1)
    pool = rng.normal(size=(21, 500, 3))
    draw, shrunk = one_draw_and_shrunk(pool, rng)
    median = np.median(pool, axis=0)
    assert np.allclose(shrunk - median, 0.7 * (draw - median))


def test_curve_features_are_finite_and_flag_the_observed_range():
    data = simulate(50, np.random.default_rng(2))
    f = curve_features(data)
    assert f.shape == (50, 7 + 6 * len(GRID_KPC)) and np.all(np.isfinite(f))
    flags = f[:, -len(GRID_KPC):]
    r = np.where(data["radius"] > 0, data["radius"], np.nan)
    inside = (GRID_KPC[None] >= np.nanmin(r, 1)[:, None]) & (GRID_KPC[None] <= np.nanmax(r, 1)[:, None])
    assert np.array_equal(flags.astype(bool), inside)


def test_paired_split_removes_the_below_chance_bias_of_shared_galaxies():
    # both classes come from the same distribution and share each galaxy's features: the honest answer is 0.5
    rng = np.random.default_rng(3)
    n = 300
    features = rng.normal(size=(n, 50))  # rich features, easy to memorise
    a = np.column_stack([rng.normal(size=n), features])
    b = np.column_stack([rng.normal(size=n), features])
    paired = np.mean([c2st_accuracy(a, b, seed=s, paired=True) for s in range(3)])
    assert abs(paired - 0.5) < 0.06, paired
