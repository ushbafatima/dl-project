"""physical constants and fixed model choices. units: kpc, km/s, msun, lsun at 3.6 micron."""

import numpy as np

G = 4.30091e-6  # kpc (km/s)^2 / msun
H = 0.7
RHO_CRIT = 277.5366 * H**2  # msun / kpc^3 at z = 0
DELTA_VIR = 200.0

GAS_HELIUM_FACTOR = 1.33  # m_gas = 1.33 m_hi, same as sparc

# halo slope spline knots, a factor 2 apart
KNOTS_KPC = 0.25 * 2.0 ** np.arange(8)
N_KNOTS = KNOTS_KPC.size
R_NORM_KPC = 1.0  # density normalization radius

# slope bounds, inner slope < 3 keeps the central mass finite
GAMMA_INNER_MAX = 2.0
GAMMA_MAX = 4.0

# cusp / core labels from the slope at 0.5 kpc, the gap in between stays unlabeled
CLASSIFY_RADIUS_KPC = 0.5
CORE_MAX_SLOPE = 0.5
CUSP_MIN_SLOPE = 0.8
