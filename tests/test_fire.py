import numpy as np

from cuspcore.external import fire
from cuspcore.external.fire_mock import mock_curves
from cuspcore.simulator import halo
from cuspcore.simulator.simulate import simulate
from cuspcore.simulator.theta import IDX, SLOPES, model_curve


def _power_law_halo(gamma: float, n: int, r_max: float, rng) -> np.ndarray:
    """particle radii of rho ~ r^-gamma inside r_max: M(<r) ~ r^(3 - gamma)."""
    return r_max * rng.random(n) ** (1 / (3 - gamma))


def _positions(r: np.ndarray, rng) -> np.ndarray:
    v = rng.normal(size=(r.size, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True) * r[:, None]


def test_mock_builder_uses_the_simulators_frames():
    # a simulated galaxy's own spline halo as the "fire" dark matter: the mock must equal the forward model
    data = simulate(1, np.random.default_rng(4))
    theta = np.asarray(data["theta"][0], dtype=float)
    log_rho = halo.spline_log_density(halo.unconstrained_to_gamma(theta[None, SLOPES]), theta[None, IDX["log10_rho_1kpc"]])
    m_dm = halo.enclosed_mass_grid(log_rho)[0]
    r = halo.R_GRID
    m_star, m_gas = 2e9 * (1 - np.exp(-r / 1.5) * (1 + r / 1.5)), 5e8 * (1 - np.exp(-r / 4.0) * (1 + r / 4.0))
    mock = mock_curves(r, m_dm, m_star, m_gas, r_disk=1.5, n=30, rng=np.random.default_rng(0))
    th = np.repeat(theta[None], 30, axis=0)
    for k in ("log10_ml_disk", "log10_ml_bulge", "log10_dist_factor", "delta_inc"):
        th[:, IDX[k]] = mock["theta"][:, IDX[k]]
    f = lambda k: np.asarray(mock[k], dtype=float)
    mask = f("radius") > 0
    v = model_curve(th, f("radius"), f("v_gas"), f("v_disk"), f("v_bulge"), f("context")[:, 0], mask)
    assert np.allclose(v[mask], f("v_model")[mask], rtol=1e-4)


def test_shell_slope_recovers_cusps_and_cores():
    rng = np.random.default_rng(1)
    for gamma in (1.0, 0.3):
        r = _power_law_halo(gamma, 300_000, 5.0, rng)
        slope, err = fire.slope_with_error(r, np.ones_like(r), rng, n_boot=50)
        assert abs(slope - gamma) < max(4 * err, 0.05), (gamma, slope, err)


def test_shrinking_centre_finds_an_offset_galaxy():
    rng = np.random.default_rng(2)
    centre = np.array([12.0, -3.0, 7.5])
    pos = _positions(_power_law_halo(1.0, 50_000, 3.0, rng), rng) + centre
    pos = np.vstack([pos, rng.uniform(-200, 200, (5_000, 3))])  # unrelated background particles
    found = fire.shrinking_centre(pos, np.ones(len(pos)))
    assert np.linalg.norm(found - centre) < 0.05


def test_power_radius_shrinks_with_more_particles():
    rng = np.random.default_rng(3)
    out = []
    for n in (20_000, 2_000_000):
        r = _power_law_halo(1.0, n, 50.0, rng)
        m = np.full(n, 1e11 / n)  # same halo, finer particles
        out.append(fire.power_radius(r, r, m, h=0.7))
    assert out[1] < out[0]


def test_enclosed_and_half_mass():
    r = np.array([0.5, 1.0, 2.0, 3.0])
    m = np.ones(4)
    assert np.allclose(fire.enclosed_mass(r, m, np.array([0.7, 2.0, 10.0])), [1, 3, 4])
    assert fire.half_mass_radius(r, m) == 1.0
