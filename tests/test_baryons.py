import numpy as np

from cuspcore.constants import G
from cuspcore.simulator.baryons import sample_baryons, v2_exponential_disk


def test_exponential_disk_peak():
    # freeman 1970: v peaks at r = 2.15 r_d with v^2 = 0.3870 g m / r_d
    r = np.linspace(0.5, 5, 20001)[None, :]
    v2 = v2_exponential_disk(r, np.array([[1e10]]), np.array([[1.0]]))[0]
    assert abs(r[0, np.argmax(v2)] - 2.15) < 0.01
    np.testing.assert_allclose(v2.max(), 0.3870 * G * 1e10, rtol=2e-3)


def test_exponential_disk_keplerian_limit():
    v2 = v2_exponential_disk(np.array([[200.0]]), np.array([[1e10]]), np.array([[2.0]]))
    np.testing.assert_allclose(v2[0, 0], G * 1e10 / 200.0, rtol=5e-3)


def test_gas_disk_total_mass_and_inner_depression():
    bary = sample_baryons(np.random.default_rng(0), 2000)
    r_far = np.full((2000, 1), 1e4)
    _, _, v2_gas = bary.velocities_sq(r_far)
    np.testing.assert_allclose(v2_gas[:, 0] * 1e4 / G, bary.m_gas, rtol=1e-3)

    r = np.geomspace(0.01, 1, 30)[None, :] * bary.r_gas[:, None]
    _, _, v2_inner = bary.velocities_sq(r)
    negative = np.any(v2_inner < 0, axis=1)
    assert np.all(~negative[bary.hole_depth == 0])
    assert 0.05 < negative.mean() < 0.5


def test_bulges_only_in_bright_galaxies():
    bary = sample_baryons(np.random.default_rng(0), 5000)
    log_l = np.log10(bary.l_disk + bary.l_bulge)
    assert not np.any(bary.has_bulge & (log_l < 10.0))
    assert 0.1 < bary.has_bulge.mean() < 0.3
