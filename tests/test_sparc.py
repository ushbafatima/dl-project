import numpy as np
import pytest

from cuspcore.data.sparc import DEFAULT_DIR, load_sparc, to_split
from cuspcore.evaluation.ood import ood_flags, training_ranges
from cuspcore.simulator.simulate import simulate
from cuspcore.simulator.theta import THETA_NAMES

needs_sparc = pytest.mark.skipif(not (DEFAULT_DIR / "SPARC_Lelli2016c.mrt").exists(), reason="sparc not downloaded")


@needs_sparc
def test_sparc_split_keeps_every_curve_and_catalog_value():
    galaxies = load_sparc()[:6]
    data = to_split(galaxies, len(THETA_NAMES))
    for i, g in enumerate(galaxies):
        n = len(g.radius)
        assert data["n_points"][i] == n
        for key in ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge"):
            assert np.allclose(data[key][i, :n], getattr(g, key), rtol=1e-6)
            assert np.all(data[key][i, n:] == 0)  # padding is masked by radius == 0
        inc, inc_err, rel = data["context"][i]
        assert np.isclose(inc, g.info["inclination"]) and np.isclose(inc_err, g.info["e_inclination"])
        assert np.isclose(rel, g.info["e_distance"] / g.info["distance"], rtol=1e-6)


def test_ood_flags_use_train_ranges_and_simulator_boxes():
    train = simulate(300, np.random.default_rng(0))
    ranges = training_ranges(train)
    assert not any(f.any() for f in ood_flags(train, ranges).values())  # nothing flagged inside its own range
    data = {k: v[:4].copy() for k, v in train.items()}
    data["context"][:, 0] = [24.9, 25.0, 89.5, 90.0]  # only the first is below the simulator's edge
    data["context"][:, 1] = [1.0, 10.0, 0.9, 5.0]  # box edges included, 0.9 is outside
    flags = ood_flags(data, ranges)
    assert flags["inclination"].tolist() == [True, False, False, False]
    assert flags["inc_err"].tolist() == [False, False, True, False]
    data["v_obs"][1] *= 0  # max |v_obs| below every train galaxy
    data["v_obs"][1, 0] = 0.5 * ranges["v_max"][0]
    assert ood_flags(data, ranges)["v_max"].tolist() == [False, True, False, False]
