# Neural Posterior Inference of Cusp and Core Profiles from Galaxy Rotation Curves

CS 405 Deep Learning project, NUST SEECS. Ushba Fatima and Anoosheh Arshad.

Do dark matter halos have cusps (density rising steeply to the centre) or cores (flat centres)? The usual
answer comes from fitting one assumed profile (NFW, Burkert) to a rotation curve, and the fit tends to return
the shape it assumed. We train a neural posterior estimator on 500,000 simulated galaxies to infer a flexible
halo profile jointly with the stellar mass-to-light ratios, distance and inclination, and report the density
slope at 0.5 kpc with calibrated uncertainty.

## Main results

All numbers below come from scripts that write them to files (paths in `docs/paper_brief.md`), with bootstrap
95% intervals. The figures, tables and summary files are in `outputs/` in this repository. Every decision rule was written down before the result it governs (`docs/protocol.md`).

- **Calibrated:** on 2000 held-out simulated galaxies the 68% / 95% intervals of the slope contain the truth
  69.4% / 95.2% of the time, and stay calibrated when the network's own prior is wrong (5 prior-shift tests)
  and for a halo family never seen in training.
- **Better than standard fits:** significantly better coverage and error than MCMC fits of NFW, Burkert and a
  free-slope gNFW (given the true nuisance priors) and a Gaussian process, on the same galaxies. The fits'
  overconfidence comes mainly from the assumed shape; fixing M/L adds to it.
- **Indistinguishable from the exact posterior:** a classifier cannot tell the network's draws from the true
  parameters (accuracy 0.502, chance band 0.489 to 0.511) but easily catches a 30% overconfident posterior.
- **Realistic galaxies (FIRE-2):** on mock curves of 3 hydrodynamic dwarfs the network is never confidently
  wrong and recovers a core made by feedback, while NFW and Burkert fits are each confidently wrong on one.
- **Where the data can decide:** with data inside 0.5 kpc and a dark-matter-dominated centre, 92% of galaxies
  are constrained; with the first point beyond about 1.2 kpc, 10 to 17%.
- **SPARC (175 real galaxies):** most cannot be decided; the confident calls are cores, with zero
  contradictions against an independent 2026 analysis (Hayashi et al., PASJ 78, 745), but they depend on the
  circular-orbit assumption, under which the model is known to be overconfident.

## Repository map

| Path | Contents |
|---|---|
| `src/cuspcore/simulator` | physics simulator: halo families, baryons, M/L, observation model, systematics |
| `src/cuspcore/models` | encoders (set transformer, DeepSet, CNN, MLP) and posterior heads (flow matching, NSF, RealNVP, MDN) |
| `src/cuspcore/baselines` | Laplace, MCMC (batched emcee stretch move), Gaussian process, dynesty, exact-posterior reference |
| `src/cuspcore/evaluation` | metrics, calibration (SBC, TARP), bootstrap, SPARC flags and calls, figures |
| `scripts/` | every experiment and table (see below) |
| `configs/` | dataset and experiment configs |
| `docs/protocol.md` | the analysis protocol: pre-registered rules, outcomes, deviations log, limitations |
| `docs/paper_brief.md` | everything needed to write the paper and the slides: every number with its source file, literature, figure list, slide plan |
| `app/` | live demo app (see below) |
| `outputs/` | figures (light for the paper, dark for slides), result tables and summaries |
| `tests/` | 84 automated tests (`pytest`) |

## Setup

```bash
python -m venv .venv
# windows: .venv\Scripts\activate    linux / mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip on GPU machines
pip install -e ".[dev,mcmc]"
python scripts/download_sparc.py
pytest
```

Extras: `mcmc` (emcee, dynesty) for the baselines, `kaggle` for remote runs, `app` (streamlit, plotly) for the demo.

## Reproducing the results

Datasets are fully determined by their config: every shard has its own seed, so regenerating gives identical
galaxies. Every remote run prints a fingerprint (sha256 of the first 200 parameter vectors, first 16 hex) to
confirm it used the same data: val `5185bc2d847a5a23`, test `36894243933838ce`, test_dc14 `5c91a35bb715e8e3`,
test_exact `c23cc76ea630d0b1`, test_inner_bias `110f51b4a1f7cb4d`, test_noncircular `466d9c62092a30f1`.

| Step | Command | Output |
|---|---|---|
| Data (small: test splits; full: 500k training) | `python scripts/generate_data.py --config configs/data/small.json` (or `full.json`) | `data/sims/<name>/` |
| Simulator checks | `python scripts/check_simulator.py` | `outputs/simulator_checks/` |
| Train the final model (3 seeds) | `python scripts/train.py --config configs/experiments/transformer_flow_matching_full.json` (and `_seed1`, `_seed2`) | `outputs/runs/<name>/best.pt` |
| Evaluate the 3-seed ensemble (test and prior-shift splits) | `python scripts/eval_ensemble.py --runs <3 run dirs> --splits test test_dc14 ... --out outputs/runs/ensemble_fm` | `metrics.json`, `slopes/` |
| Laplace baselines | `python scripts/fit_baselines.py` | `outputs/runs/baseline_*/` |
| MCMC and GP baselines | `python scripts/run_mcmc_baselines.py --profiles nfw burkert gnfw gp` | `outputs/runs/mcmc_*/` |
| MCMC calibration on mocks | `python scripts/validate_mcmc.py calibration --n 500 --seed 1 --max-steps 60000` | `outputs/validation/` |
| Bayes factors (dynesty) | `python scripts/bayes_factors.py --repeat 0` (1, 2), then `--combine outputs/runs/dynesty` | `outputs/runs/dynesty/summary.json` |
| Weakness under systematics | `python scripts/weakness_check.py --runs <run dirs>` | `outputs/weakness/` |
| Main comparison table | `python scripts/main_table.py` | `outputs/tables/main_comparison.csv`, `paired.csv` |
| Main table formatted for the paper (markdown and LaTeX) | `python scripts/paper_tables.py` | `outputs/tables/main_comparison_paper.md`, `.tex` |
| Seed table (3 seeds, mean and spread, next to the ensemble) | same script, from each seed's `metrics.json` | `outputs/tables/seeds_summary.csv` |
| Loss curves of the 3 seeds | `python scripts/loss_curves.py --runs <3 run dirs> --out outputs/figures/light/loss_curves.png` | `outputs/figures/light/loss_curves.png` |
| Parameter count of every model | same script, from each `best.pt` | `outputs/tables/parameter_counts.csv` |
| Overconfidence decomposition | `python scripts/overconfidence_table.py` | `outputs/tables/overconfidence.csv` |
| Data-sufficiency map | `python scripts/data_sufficiency.py` | `outputs/tables/data_sufficiency*.csv` |
| GP by inner data | `python scripts/gp_inner_split.py` | `outputs/tables/gp_inner_split.csv` |
| SPARC: network, baselines, comparisons | `python scripts/sparc_network.py --runs <3 run dirs>`, `scripts/sparc_baselines.py`, `scripts/download_hayashi.py`, `scripts/sparc_compare.py` | `outputs/sparc/`, `outputs/tables/sparc_*` |
| Exact-posterior check (joint classifier test) | `python scripts/joint_c2st.py --runs <3 run dirs> --data-dir data/sims/full` | `outputs/joint_c2st/summary.json` |
| FIRE-2: profiles from the particles, then the model on mocks | `python scripts/fire_profiles.py --out outputs/fire`, then `python scripts/fire_check.py --runs <3 run dirs>` | `outputs/fire/` |
| Paper and slide figures | `python scripts/paper_figures.py --mode light` (or `dark`) | `outputs/figures/light`, `dark` |

Training and the long runs used free Kaggle and Colab resources. `scripts/kaggle_run.py` pushes any of the
above as a Kaggle job (`push --task <name>` or `push --data full --experiments <name>`), checks `status` and
`fetch`es the outputs; the task names are listed in the `TASKS` table at the top of that script.

Final checkpoints (sha256, first 16 hex): seed 0 `e70b8eeea058c390`, seed 1 `c59529f8c5a5fe0c`, seed 2
`c660c1b6798363b8`. They are included in `app/models/`.

## Live demo app

A Streamlit app that runs the trained 3-seed model live: pick one of the 175 SPARC galaxies or simulate a
galaxy with a chosen halo type, and see its rotation curve, inferred dark matter profile, slope distribution,
quick NFW and Burkert fits for comparison, and 3D views of the halo and the posterior.

```bash
pip install -e ".[app]"
streamlit run app/app.py
```

See `app/README.md` for details.

## Model

Every model is an encoder that compresses a rotation curve (any number of points) into a 64-number summary,
followed by a conditional density head over 13 parameters: the halo density at 1 kpc, 8 monotone slope knots
(0.25 to 32 kpc), disk and bulge M/L, distance factor and inclination offset. The selected model (by a rule
fixed before the results, on validation data) is a set transformer with a flow matching head; the final model
pools 3 seeds.

## Limitations

Newtonian gravity with dark matter; spherical halos and circular orbits in the simulator (non-circular motions
make the model overconfident, and its warning flag does not catch that); no asymmetric drift correction; claims
are for the slope at 0.5 kpc; SPARC is a consistency check, not ground truth. The full list is in
`docs/protocol.md`, section 16.
