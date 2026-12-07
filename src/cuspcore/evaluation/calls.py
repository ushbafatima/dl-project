"""per-galaxy cusp / core call from slope draws, the protocol 8 rule shared by every method on sparc."""

from __future__ import annotations

import numpy as np

from ..constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE

CALL_PROB = 0.95


def slope_calls(slopes: np.ndarray) -> dict[str, np.ndarray]:
    """slopes (s, b) at 0.5 kpc. core if P(gamma < 0.5) >= 0.95, cusp if P(gamma > 0.8) >= 0.95, else
    undecided. galaxies without draws (all nan, the gp's no-slope case) get 'none'."""
    ok = np.all(np.isfinite(slopes), axis=0)
    p_core, p_cusp = (slopes < CORE_MAX_SLOPE).mean(0), (slopes > CUSP_MIN_SLOPE).mean(0)
    call = np.where(p_core >= CALL_PROB, "core", np.where(p_cusp >= CALL_PROB, "cusp", "undecided"))
    nan = np.full(slopes.shape[1], np.nan)
    return {"p_core": np.where(ok, p_core, nan), "p_cusp": np.where(ok, p_cusp, nan),
            "call": np.where(ok, call, "none"),
            "gamma_median": np.where(ok, np.median(np.where(ok, slopes, 0.0), 0), nan),
            "gamma_q16": np.where(ok, np.quantile(np.where(ok, slopes, 0.0), 0.16, 0), nan),
            "gamma_q84": np.where(ok, np.quantile(np.where(ok, slopes, 0.0), 0.84, 0), nan)}
