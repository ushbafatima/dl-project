import numpy as np
from scipy.integrate import quad

from cuspcore.baselines.fit import fit_curve, model_velocity
from cuspcore.baselines.profiles import PROFILES
from cuspcore.baselines.report import model_selection_report


def numeric_mass(density, x):
    return quad(lambda t: t**2 * density(t), 0, x)[0]


def test_enclosed_masses_match_numeric_integrals():
    for x in (0.05, 1.0, 30.0):
        assert np.isclose(PROFILES["nfw"].mass(x), numeric_mass(lambda t: 1 / (t * (1 + t) ** 2), x), rtol=1e-6)
        assert np.isclose(PROFILES["burkert"].mass(x), numeric_mass(lambda t: 1 / ((1 + t) * (1 + t**2)), x), rtol=1e-6)
        for g in (0.0, 0.6, 1.7):
            gnfw = lambda t: t**-g * (1 + t) ** (g - 3)
            assert np.isclose(PROFILES["gnfw"].mass(x, g), numeric_mass(gnfw, x), rtol=1e-5)


def test_gnfw_with_unit_slope_is_nfw():
    x = np.geomspace(0.01, 100, 20)
    assert np.allclose(PROFILES["gnfw"].mass(x, 1.0), PROFILES["nfw"].mass(x), rtol=1e-8)
    assert np.allclose(PROFILES["gnfw"].slope(x, 1.0), PROFILES["nfw"].slope(x))


def test_fit_recovers_an_nfw_curve():
    rng = np.random.default_rng(0)
    r = np.linspace(0.5, 15, 25)
    v_disk, v_gas, v_bulge = 40 * np.sqrt(r) * np.exp(-r / 6), 15 * np.ones_like(r), np.zeros_like(r)
    true = np.array([7.0, 1.0, np.log10(0.5), np.log10(0.7)])
    v = model_velocity(true, PROFILES["nfw"], r, v_gas, v_disk, v_bulge)
    e = np.full_like(r, 2.0)
    fit = fit_curve("nfw", r, v + rng.normal(0, 2.0, r.size), e, v_gas, v_disk, v_bulge, rng)
    assert abs(fit["params"][1] - true[1]) < 3 * fit["std"][1] + 0.05
    true_slope = PROFILES["nfw"].slope(0.5 / 10 ** true[1])
    lo, hi = np.quantile(fit["slope_samples"], [0.005, 0.995])
    assert lo <= true_slope <= hi


def test_model_selection_prefers_the_better_fit():
    slope_true = np.array([0.1, 0.2, 1.0, 1.2])
    rep = model_selection_report(np.array([20.0, 15.0, 5.0, 4.0]), np.array([5.0, 6.0, 15.0, 20.0]), slope_true)
    assert rep["cusp_core"]["accuracy"] == 1.0
    assert rep["cusp_core"]["confidently_wrong"] == 0.0
