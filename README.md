# Neural Posterior Inference of Cusp and Core Profiles from Galaxy Rotation Curves

CS 405 Deep Learning project, NUST SEECS.
Ushba Fatima and Anoosheh Arshad.

How reliably can the inner density slope of a dark matter halo be recovered from a rotation
curve, and do classic formula fits (NFW, Burkert) look more certain than the data allows?
We answer this with simulation-based inference: a physics simulator, a neural encoder and a
conditional normalizing flow that returns the joint posterior over a flexible spline density
profile, the stellar mass-to-light ratios, distance and inclination.

## Setup

```bash
python -m venv .venv
# windows: .venv\Scripts\activate    linux / mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip on kaggle / gpu machines
pip install -e ".[dev]"
python scripts/download_sparc.py
pytest
```

## Reproducing results

| Result | Command | Output |
|---|---|---|
| Simulator validation (realism against SPARC, spline accuracy) | `python scripts/check_simulator.py` | `outputs/simulator_checks/` |

All scripts take a `--seed` and write their numbers to a `metrics.json` next to the figures.

## Repository layout

```
src/cuspcore/
  simulator/    physics simulator (halo spline, families, baryons, observation model)
  data/         sparc loader
  evaluation/   metrics and figures
scripts/        one entry point per result
tests/          unit tests (pytest)
```

## Data

SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157) is public and downloaded by
`scripts/download_sparc.py`. It is used only for testing and for summary statistics of the
observing setup, never for training.
