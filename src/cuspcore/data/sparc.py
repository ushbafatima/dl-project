"""sparc loader (lelli, mcgaugh & schombert 2016). used for testing and summary statistics only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "sparc"

# units: mpc, deg, 1e9 lsun, kpc, lsun/pc^2, 1e9 msun, km/s
_COLUMNS = (
    "name", "hubble_type", "distance", "e_distance", "distance_method", "inclination",
    "e_inclination", "l36", "e_l36", "r_eff", "sb_eff", "r_disk", "sb_disk", "m_hi", "r_hi",
    "v_flat", "e_v_flat", "quality",
)


@dataclass
class SparcGalaxy:
    name: str
    distance: float  # mpc
    radius: np.ndarray  # kpc
    v_obs: np.ndarray
    e_v_obs: np.ndarray
    v_gas: np.ndarray  # negative where the gas pulls outward
    v_disk: np.ndarray  # for m/l = 1
    v_bulge: np.ndarray  # for m/l = 1
    info: pd.Series

    @property
    def has_bulge(self) -> bool:
        return bool(np.any(self.v_bulge > 0))


def load_table(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    # rows are shifted one byte from the header spec, so split on whitespace instead
    records = []
    for line in (data_dir / "SPARC_Lelli2016c.mrt").read_text().splitlines():
        tokens = line.split()
        if len(tokens) == len(_COLUMNS) + 1 and _is_number(tokens[1]):
            records.append(dict(zip(_COLUMNS, tokens[: len(_COLUMNS)])))
    return pd.DataFrame(records).set_index("name").apply(pd.to_numeric)


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def load_curve(name: str, data_dir: Path = DEFAULT_DIR) -> np.ndarray:
    """columns: radius, v_obs, e_v_obs, v_gas, v_disk, v_bulge, sb_disk, sb_bulge."""
    return np.atleast_2d(np.loadtxt(data_dir / "rotmod" / f"{name}_rotmod.dat", comments="#"))


def to_split(galaxies: list[SparcGalaxy], n_theta: int) -> dict[str, np.ndarray]:
    """sparc curves in the simulator's split layout (catalog frame, baryons at m/l = 1, signed gas),
    zero padded. the truth fields (theta, family, gamma) are unknown and set to zero; v_model is v_obs,
    it is only read when noise is redrawn, which never happens here."""
    b, n = len(galaxies), max(len(g.radius) for g in galaxies)
    pad = lambda key: np.stack([np.pad(getattr(g, key), (0, n - len(g.radius))) for g in galaxies]).astype(np.float32)
    out = {k: pad(k) for k in ("radius", "v_obs", "e_v_obs", "v_gas", "v_disk", "v_bulge")}
    out["v_model"] = out["v_obs"].copy()
    out["n_points"] = np.array([len(g.radius) for g in galaxies], dtype=np.int16)
    info = lambda key: np.array([g.info[key] for g in galaxies], dtype=float)
    out["context"] = np.column_stack([info("inclination"), info("e_inclination"),
                                      info("e_distance") / info("distance")]).astype(np.float32)
    out["theta"] = np.zeros((b, n_theta), dtype=np.float32)
    out["family"], out["gamma"] = np.zeros(b, dtype=np.int8), np.zeros(b, dtype=np.float32)
    return out


def load_sparc(data_dir: Path = DEFAULT_DIR, max_quality: int = 3) -> list[SparcGalaxy]:
    galaxies = []
    for name, info in load_table(data_dir).iterrows():
        if info["quality"] > max_quality:
            continue
        c = load_curve(name, data_dir)
        galaxies.append(SparcGalaxy(
            name=name, distance=float(info["distance"]), radius=c[:, 0], v_obs=c[:, 1],
            e_v_obs=c[:, 2], v_gas=c[:, 3], v_disk=c[:, 4], v_bulge=c[:, 5], info=info,
        ))
    return galaxies
