import numpy as np
import pytest

from cuspcore.constants import G, GAMMA_INNER_MAX, GAMMA_MAX, KNOTS_KPC, N_KNOTS
from cuspcore.simulator import halo
from cuspcore.simulator.cosmology import nfw_mass_shape
from cuspcore.simulator.families import Family, dc14_shape, log_density, sample_random_spline_slopes

RNG = np.random.default_rng(1)
R_TEST = np.geomspace(0.1, 100, 60)


def test_mass_integral_matches_analytic_nfw():
    r_s = np.array([2.0, 10.0, 30.0])
    log_rho = log_density(Family.NFW, np.broadcast_to(halo.R_GRID, (3, halo.R_GRID.size)), {"r_s": r_s})
    mass = halo.enclosed_mass_at(log_rho, np.broadcast_to(R_TEST, (3, R_TEST.size)))
    exact = 4 * np.pi * r_s[:, None] ** 3 * nfw_mass_shape(R_TEST / r_s[:, None])
    np.testing.assert_allclose(mass, exact, rtol=2e-3)


def test_mass_integral_matches_analytic_burkert():
    r0 = np.array([0.5, 3.0])
    log_rho = log_density(Family.BURKERT, np.broadcast_to(halo.R_GRID, (2, halo.R_GRID.size)), {"r_core": r0})
    mass = halo.enclosed_mass_at(log_rho, np.broadcast_to(R_TEST, (2, R_TEST.size)))
    x = R_TEST / r0[:, None]
    exact = np.pi * r0[:, None] ** 3 * (2 * np.log1p(x) + np.log1p(x * x) - 2 * np.arctan(x))
    np.testing.assert_allclose(mass, exact, rtol=2e-3)


def test_bijection_round_trip_and_validity():
    u = np.clip(RNG.normal(0, 3, (500, N_KNOTS)), -9, 9)  # the bijection saturates past ~9.2 by design
    g = halo.unconstrained_to_gamma(u)
    assert np.all(np.diff(g, axis=1) >= 0)
    assert np.all(g[:, 0] <= GAMMA_INNER_MAX) and np.all(g <= GAMMA_MAX) and np.all(g >= 0)
    np.testing.assert_allclose(halo.unconstrained_to_gamma(halo.gamma_to_unconstrained(g)), g, atol=1e-9)
    # u only round trips up to float cancellation when almost no slope room is left
    np.testing.assert_allclose(halo.gamma_to_unconstrained(g), u, atol=1e-4)


def test_spline_passes_through_knots_and_stays_monotone():
    g = halo.project_to_valid(sample_random_spline_slopes(RNG, 200, N_KNOTS))
    np.testing.assert_allclose(halo.slope_at(g, KNOTS_KPC), g, atol=1e-10)
    fine = halo.slope_at(g, np.geomspace(0.01, 300, 2000))
    assert np.all(np.diff(fine, axis=1) >= -1e-12)


def test_density_slope_consistent_with_spline():
    g = halo.project_to_valid(sample_random_spline_slopes(RNG, 50, N_KNOTS))
    log_rho = halo.spline_log_density(g, np.full(50, 7.5))
    numeric = -np.gradient(log_rho, halo.GRID_STEP, axis=1)
    expected = halo.slope_at(g, halo.R_GRID)
    inner = (halo.R_GRID > 0.05) & (halo.R_GRID < 100)
    np.testing.assert_allclose(numeric[:, inner], expected[:, inner], atol=2e-3)
    np.testing.assert_allclose(log_rho[:, halo.NORM_INDEX] / np.log(10), 7.5)


@pytest.mark.parametrize("family, params", [
    (Family.NFW, {"r_s": np.array([1.5, 5.0, 20.0])}),
    (Family.EINASTO, {"r_s": np.array([1.5, 5.0, 20.0]), "alpha": np.array([0.12, 0.17, 0.3])}),
    (Family.BURKERT, {"r_core": np.array([0.5, 2.0, 8.0])}),
    (Family.PSEUDO_ISOTHERMAL, {"r_core": np.array([0.3, 1.0, 4.0])}),
    (Family.CORE_NFW, {"r_s": np.array([3.0, 8.0, 20.0]), "r_core": np.array([0.5, 2.0, 6.0]),
                       "n": np.array([0.3, 0.7, 1.0])}),
])
def test_spline_reproduces_family_rotation_curves(family, params):
    # the 8 knot spline must match the training families to a few percent in v
    _assert_spline_matches(family, params, rtol=0.03)


def test_spline_reproduces_held_out_dc14():
    x = np.array([-3.5, -2.7, -2.0])
    alpha, beta, gamma, _ = dc14_shape(x)
    r_s = 5.0 / ((2 - gamma) / (beta - 2)) ** (1 / alpha)
    _assert_spline_matches(Family.DC14, {"r_s": r_s, "alpha": alpha, "beta": beta, "gamma": gamma}, rtol=0.05)


def _assert_spline_matches(family, params, rtol):
    b = len(next(iter(params.values())))
    fn = lambda r: log_density(family, np.broadcast_to(r, (b, np.shape(r)[-1])), params)
    exact = fn(halo.R_GRID)
    exact -= exact[:, halo.NORM_INDEX:halo.NORM_INDEX + 1]
    gamma = halo.project_to_valid(halo.slopes_from_log_density(fn))
    spline = halo.spline_log_density(gamma, np.zeros(b))
    r = np.broadcast_to(np.geomspace(0.3, 30, 40), (b, 40))
    v_exact = np.sqrt(halo.circular_velocity_sq(exact, r))
    v_spline = np.sqrt(halo.circular_velocity_sq(spline, r))
    np.testing.assert_allclose(v_spline, v_exact, rtol=rtol)


def test_circular_velocity_point_mass_limit():
    g = np.tile([0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 3.8, 3.9], (1, 1)).astype(float)
    log_rho = halo.spline_log_density(halo.project_to_valid(g), np.array([7.0]))
    total = halo.enclosed_mass_grid(log_rho)[0, -1]
    v2 = halo.circular_velocity_sq(log_rho, np.array([[400.0]]))
    np.testing.assert_allclose(v2[0, 0], G * total / 400.0, rtol=0.05)
