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
pip install -e ".[mcmc]"   # only for the mcmc baselines (emcee, dynesty)
python scripts/download_sparc.py
pytest
```

## Running on Kaggle

1. `pip install -e ".[kaggle]"`, then create an API token (kaggle.com > Settings > API) and
   save it as `~/.kaggle/kaggle.json`. Phone verification is needed for GPU and internet.
2. Push your branch to GitHub, the Kaggle job clones it.
3. `python scripts/kaggle_run.py push --data small --experiments transformer_nsf --branch <branch>`
4. `python scripts/kaggle_run.py status ...` until it says complete, then `fetch ...`.

## Reproducing results

| Result | Command | Output |
|---|---|---|
| Simulator validation (realism against SPARC, spline accuracy) | `python scripts/check_simulator.py` | `outputs/simulator_checks/` |
| Simulated datasets (debug / full) | `python scripts/generate_data.py --config configs/data/small.json` (or `full.json`) | `data/sims/<name>/` |
| Train one model | `python scripts/train.py --config configs/experiments/transformer_nsf.json` | `outputs/runs/<name>/best.pt`, `history.json` |
| Evaluate on all simulated test splits | `python scripts/evaluate.py --run outputs/runs/transformer_nsf` | `outputs/runs/<name>/metrics.json`, `figures/` |
| Classic fits (NFW, Burkert, generalized NFW) on the same test splits | `python scripts/fit_baselines.py --data-dir data/sims/small` | `outputs/runs/baseline_*/metrics.json`, `figures/` |
| Ablation table across runs | `python scripts/compare_runs.py outputs/runs/* --split test --out outputs/tables/ablation` | `outputs/tables/ablation.csv` |
| Train on a Kaggle GPU from the terminal | `python scripts/kaggle_run.py push --data small --experiments transformer_nsf` then `fetch` | `outputs/runs/<name>/` |

All scripts take a `--seed` and write their numbers to a `metrics.json` next to the figures.
Datasets are fully determined by their config: every shard has its own seed, so the output is
identical for any number of worker processes. `small` (118k galaxies, about 40 s on 8 cores)
is for local debugging, `full` (about 1.07M galaxies) is for the Kaggle runs.

Dataset splits: `train`, `train_aug` (with beam smearing, non-circular motions and misestimated
errors, for the augmentation ablation), `val`, `test`, and stress tests `test_dc14` (held-out
halo family), `test_exact` (analytic profiles the spline only approximates),
`test_inner_bias` and `test_noncircular`.

## Models

Every model is an encoder that compresses a curve into a 64-number summary, followed by a
conditional density head over the 13 parameters (halo density at 1 kpc, 8 monotone slope
knots, disk and bulge M/L, distance factor, inclination offset).

| Encoders | Heads |
|---|---|
| `transformer`: self-attention over points, attention pooling | `nsf`: neural spline flow (coupling; `"passes": null` for autoregressive) |
| `deepset`: per-point MLP, mean and max pooling | `realnvp`: affine coupling flow |
| `cnn`: residual 1D CNN on a 32-bin radial grid | `mdn`: Gaussian mixture density network |
| `mlp`: MLP on the same grid | `flow_matching`: flow matching with an ODE sampler |

Baselines: the fits most cusp / core papers use. NFW, Burkert and a generalized NFW with a free
inner slope, each with free disk and bulge M/L (same lognormal prior as the simulator) and
distance and inclination fixed at the catalog values. Error bars come from the curvature of the
chi-square at the best fit. `baseline_nfw_vs_burkert` is the "cusp if NFW fits better" classifier.

Metrics in `metrics.json`, per test split:

- accuracy: RMSE and posterior width of every parameter and of the slope at each knot, mean
  log probability of the true parameters
- calibration: 68% / 95% coverage, coverage error over all credible levels, SBC rank
  uniformity (KS per parameter, Talts et al. 2018), TARP joint coverage (Lemos et al. 2023)
- cusp vs core: accuracy, balanced accuracy, AUC, rate of confidently wrong answers
  (wrong class with more than 95% posterior mass)
- posterior predictive: fraction of observed points inside the 68% / 95% predictive bands
- speed: milliseconds per galaxy for the requested number of posterior samples

## Repository layout

```
src/cuspcore/
  simulator/    physics simulator (halo spline, families, baryons, observation model)
  data/         sparc loader, dataset generation, batching, network inputs
  models/       encoders, density heads, the npe wrapper
  baselines/    classic nfw / burkert / gnfw fits
  training/     training loop, checkpoints
  evaluation/   metrics and figures
configs/        dataset and experiment configs
kaggle/         gpu sweep runner
scripts/        one entry point per result
tests/          unit tests (pytest)
```

## Data

SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157) is public and downloaded by
`scripts/download_sparc.py`. It is used only for testing and for summary statistics of the
observing setup, never for training.
