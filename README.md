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
| Simulated datasets (debug / full) | `python scripts/generate_data.py --config configs/data/small.json` (or `full.json`) | `data/sims/<name>/` |

All scripts take a `--seed` and write their numbers to a `metrics.json` next to the figures.
Datasets are fully determined by their config: every shard has its own seed, so the output is
identical for any number of worker processes. `small` (118k galaxies, about 40 s on 8 cores)
is for local debugging, `full` (about 1.07M galaxies) is for the Kaggle runs.

Dataset splits: `train`, `train_aug` (with beam smearing, non-circular motions and misestimated
errors, for the augmentation ablation), `val`, `test`, and stress tests `test_dc14` (held-out
halo family), `test_exact` (analytic profiles the spline only approximates),
`test_inner_bias` and `test_noncircular`.

## Repository layout

```
src/cuspcore/
  simulator/    physics simulator (halo spline, families, baryons, observation model)
  data/         sparc loader, dataset generation, batching, network inputs
  evaluation/   metrics and figures
configs/        dataset (and later experiment) configs
scripts/        one entry point per result
tests/          unit tests (pytest)
```

## Data

SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157) is public and downloaded by
`scripts/download_sparc.py`. It is used only for testing and for summary statistics of the
observing setup, never for training.
