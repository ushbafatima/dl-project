# Paper brief: neural posterior inference of cusp and core profiles from galaxy rotation curves

Everything needed to write the paper and build the presentation in one place: the story, the methods, every
design decision with its reason, every result with its uncertainty and source file, the limitations, the
literature, the figures and a slide plan. `docs/protocol.md` remains the dated, authoritative record; this brief
summarizes it for writing. Numbers here are copied from the result files named next to them. If a number in the
paper ever differs from the file, the file is right.

Status: 2026-12-10. Final. All results are in, all five related-work papers are verified as published, and the
figures, tables and summary files are in the repository under `outputs/` (sec. 10).

---

## 1. The story in six sentences

1. Whether dark matter halos have cusps (density slope near 1 at the centre) or cores (near 0) is usually
   decided by fitting one assumed profile (NFW, Burkert) to a rotation curve, and the answer is then largely
   decided by that assumption.
2. We train a neural posterior estimator on 500,000 simulated SPARC-like galaxies to infer a flexible halo
   profile jointly with the stellar mass-to-light ratios, distance and inclination, and we report the slope
   at 0.5 kpc with calibrated uncertainty.
3. On held-out simulations it is calibrated (68 / 95% intervals contain the truth 69 / 95% of the time),
   stays calibrated when its own prior is wrong, and beats carefully calibrated MCMC fits of NFW, Burkert and
   generalized NFW and a Gaussian process, whose overconfidence we decompose into its sources. A classifier
   test cannot tell its posterior apart from the exact Bayesian posterior.
4. On realistic FIRE-2 hydrodynamic dwarfs it is never confidently wrong and recovers a core that feedback
   made, where NFW and Burkert fits are each confidently wrong on one kind of galaxy.
5. A data-sufficiency map shows where rotation curves can decide the slope at all: almost always with points
   inside 0.5 kpc and a dark-matter-dominated centre, rarely otherwise.
6. On the 175 SPARC galaxies, most cannot be decided; the few confident calls are cores, agree with an
   independent 2026 analysis (Hayashi et al.) with zero contradictions, but depend on the circular-orbit
   assumption, while fixed-shape fits return whatever shape they assume.

## 2. Claims we can make, and how strongly

| Claim | Evidence | Strength |
|---|---|---|
| The network's inner-slope posteriors are calibrated on clean simulated data | ensemble test coverage 0.694 / 0.952, TARP 0.010 (sec. 6.1) | strong |
| They stay calibrated when the network's prior is wrong | 5 prior-shift sets, all within 3 points or over-covering (sec. 6.3) | strong |
| Calibrated for a halo family never seen in training, at 0.5 kpc | DC14: 0.671 / 0.958; the full profile away from 0.5 kpc is not (SBC 0.37) | strong for gamma(0.5 kpc) only |
| Standard fits are overconfident, mainly from the assumed shape | overconfidence decomposition (sec. 6.4) | strong |
| The network beats every baseline | paired bootstrap on the same galaxies (sec. 6.2) | strong, except DC14 68% coverage and AUC (tie with gNFW) |
| We map where the data can decide the slope | data-sufficiency map, SPARC prediction 52 vs actual 53 (sec. 6.6) | strong |
| Most SPARC galaxies cannot decide cusp vs core | 108 of 119 undecided (sec. 6.7) | strong, it is what calibrated inference says |
| SPARC confident calls are cores | 11 of 11 decided are cores, 0 contradictions with Hayashi et al. 2026 | moderate: none survives the sensitivity model |
| P(core) rises with stellar mass | 0.63, 0.57, 0.85 by tercile, intervals overlap partly | suggestive only, say "consistent with" |
| The network's posterior is indistinguishable from the true Bayesian posterior | joint classifier test, all 13 parameters and the slope, valid controls (sec. 6.10) | strong |
| On realistic hydrodynamic galaxies it is never confidently wrong and recovers a feedback core | FIRE-2, 3 galaxies (sec. 6.12) | strong for these 3, a case study |
| Robust to non-circular motions | no: coverage 0.574 / 0.855 under them, and the predictive flag does not catch it | a stated limitation |
| Fixing M/L makes slopes overconfident; knowing it helps little | paired -0.039 coverage when wrongly fixed; 9% narrower when known (sec. 6.9) | strong |

Words to avoid: "solves the cusp-core problem", "proves cores", "the profile of galaxy X is", any claim about
the full profile shape for unseen families, any claim at radii other than 0.5 kpc as a headline.

## 3. Suggested paper outline

1. Introduction: cusp-core problem; fixed-profile fits decide by assumption; gap (no amortized, calibration-
   tested joint posterior over a flexible inner profile with baryons and nuisances for disk rotation curves).
2. Data and simulator (sec. 4.1 here).
3. Method: network, training, selection, ensemble (sec. 4.2 to 4.4).
4. Baselines and evaluation protocol (sec. 4.5, 4.6), pre-registration (sec. 5).
5. Results on simulations: calibration, comparison, overconfidence decomposition, robustness, exact check.
6. Realistic galaxies: FIRE-2 (sec. 6.12).
7. Data sufficiency.
8. SPARC: calls, sensitivity, external comparison, population trend.
9. Limitations, conclusion.

Page budget if the venue is 8 pages: introduction and related work 1.25, data and method 1.75, simulation
results 2, FIRE-2 0.5, data sufficiency 0.5, SPARC 1.25, limitations and conclusion 0.75. Put the full
baseline tables (sec. 6.2 for all splits), SBC and TARP plots and the deviations log in an appendix.

---

## 4. Methods

### 4.1 Simulator (src/cuspcore/simulator)

- **Units:** kpc, km/s, solar masses, luminosity at 3.6 micron (SPARC band).
- **Baryons:** total 3.6 micron luminosity log-uniform in 1e7 to 5e11 Lsun (log L in [7, 11.7]); exponential
  stellar disk, optional bulge, HI gas disk (gas mass = 1.33 x HI, as SPARC). Curves stored like SPARC: disk
  and bulge at M/L = 1, gas signed (negative where it pulls outward).
- **Stellar mass-to-light:** lognormal, 0.2 dex, centred on 0.5 (disk) and 0.7 (bulge), the standard
  3.6 micron values.
- **Halo mass:** stellar-to-halo relation (Moster et al.) with a correction and scatter; concentration from
  Dutton and Maccio with scatter.
- **Halo shape families (training):** random monotone spline (35%), NFW, Einasto, Burkert, pseudo-isothermal,
  coreNFW (13% each). **DC14 is held out** for testing. Amplitude matched to the enclosed mass within
  5 disk scale lengths of a reference NFW halo, with scatter.
- **Profile representation (what the network infers):** the logarithmic density slope at 8 knots,
  0.25 to 32 kpc, a factor 2 apart, joined by a monotone (PCHIP) spline in ln r and held constant beyond the
  ends, plus the density at 1 kpc. Slopes are monotone non-decreasing outward, inner slope at most 2
  (finite central mass), all at most 4. They are stored in an unconstrained form so every network draw is a
  valid profile.
- **Observation model:** catalog inclination uniform 25 to 89 deg with error 1 to 10 deg (true inclination =
  catalog + Gaussian error, reflected at 90); relative distance error 0.02 to 0.32 (true distance =
  catalog x lognormal factor); 4 to 120 radii with uniform, hybrid or irregular spacing like SPARC; quoted
  errors roughly constant in km/s within a galaxy; Gaussian noise with the quoted errors; galaxies with any
  observed velocity above 450 km/s or non-positive v^2 are redrawn.
- **Parameters inferred (13):** log density at 1 kpc, 8 slope knots, log M/L disk, log M/L bulge, log
  distance factor, inclination offset.
- **Main quantity:** the slope gamma at 0.5 kpc in the true (distance-corrected) frame. **Cusp if gamma > 0.8,
  core if gamma < 0.5**, in between unlabeled for classification.
- **Systematics (test sets only, and the sensitivity model):** inner bias (inner velocities lowered, up to
  30%), non-circular motions (up to 6 km/s), quoted errors misestimated.

### 4.2 Network (src/cuspcore/models)

- **Inputs per point:** log10 r and every velocity (observed, error, gas, disk, bulge) divided by the galaxy's
  velocity scale max |v_obs|. **Per galaxy:** catalog inclination and its error, relative distance error,
  log velocity scale, log last radius, log number of points, bulge flag. So the absolute scales are kept.
- **Encoder:** set transformer (3 self-attention layers, width 128, 4 heads, attention pooling with 4 learned
  seeds), a 64-dimensional summary. A set model, so it handles any number and spacing of points.
- **Posterior head (selected):** conditional flow matching, a continuous-time normalizing flow (MLP 4 x 256,
  SiLU, Fourier time features), sampled with 50 RK4 steps. Log densities via the probability-flow ODE.
- **Training:** 500,000 simulated galaxies, 60 epochs, batch 256, AdamW lr 5e-4 with warm-up and cosine decay,
  weight decay 1e-4, gradient clipping 1.0; observation noise redrawn every epoch (effectively infinite noise
  realizations).
- **Final model:** the ensemble of 3 seeds, pooling an equal number of draws from each (about 1000 per galaxy).
- **Inference cost:** about 40 ms per galaxy on a GPU for the ensemble's 1000 draws, against seconds to
  minutes per galaxy for MCMC.

### 4.3 Model selection (protocol sec. 4), decided before results

- **Candidates:** encoders MLP, CNN, DeepSet, set transformer; heads neural spline flow (NSF), RealNVP, mixture
  density network, flow matching; 50k and 500k training galaxies; with and without augmentation.
- **Rule:** among models whose all-parameter coverage on **val** is within 3 points of 68 / 95%, pick the best
  slope RMSE and AUC (paired bootstrap). Val loss is not compared because flow matching uses a different loss.
- **Outcome:** transformer + flow matching (500k), 0.690 / 0.951 on val; better than transformer NSF 50k
  (RMSE -0.035 [-0.045, -0.026], AUC +0.031 [+0.021, +0.041]). The 500k NSF and DeepSet models were too
  cautious (coverage 0.74 / 0.96), outside the window.
- **Augmentation rule:** adopt training with systematics only if it improves coverage under systematics
  without costing more than 0.01 AUC on clean val. It improved coverage (+0.03 and +0.06) but cost 0.038 AUC,
  so **the clean model stays**; the augmented model is kept as the **sensitivity model** for SPARC.

### 4.4 Ensemble (protocol sec. 12)

Pooling 3 seeds was decided before selection. Seeds agree within about 0.01 on every metric; the ensemble is
slightly better than a single seed on the same galaxies (test coverage 0.694 vs 0.692, RMSE 0.298 vs 0.300).

### 4.5 Baselines (protocol sec. 5)

All run on the **first 500 galaxies of each test split**, the same galaxies as the network rows in the tables.

| Baseline | What it is | Priors |
|---|---|---|
| Laplace (NFW, Burkert, gNFW) | least squares, errors from the curvature; distance and inclination fixed | M/L lognormal |
| MCMC (NFW, Burkert, gNFW) | affine-invariant ensemble sampler (emcee stretch move, batched), M/L, distance, inclination marginalized; 60,000 steps max, converged at 50 autocorrelation times | **the simulator's true nuisance priors** (most favourable to the fits); flat halo priors as published fits use |
| MCMC variants | distance and inclination fixed; M/L fixed | same |
| Gaussian process | GP on v_dm^2 in ln r, exact marginal likelihood given the nuisances; slope from joint draws of the curve and its derivatives | same nuisance priors |
| Bayes factors (dynesty) | NFW vs Burkert evidence, 50 galaxies, 3 repeats | same |

Checks of the baselines themselves:
- **MCMC calibration on 500 mocks per profile** (true posterior known): NFW passes every check; Burkert fails
  only on its amplitude (68% coverage 0.624, slope fine); gNFW calibrated on every quantity but 94.8% of chains
  converged against a 95% bar. Reported as is, not rerun to pass.
- MCMC agrees with emcee (200 walkers) and dynesty on val galaxies.
- dynesty's evidence errors are trustworthy: scatter between runs 0.15 vs reported 0.14.
- GP: a physical condition was added (density positive and not rising outward at 0.5 kpc), with unphysical
  draws rejected as whole joint draws (sec. 5).

### 4.6 Evaluation (protocol sec. 3)

- Per method and split: 68 / 95% coverage of the true gamma(0.5 kpc), RMSE of the posterior median, cusp /
  core AUC and accuracy, **confidently wrong** (more than 95% posterior mass on the wrong class), SBC (KS
  distance of ranks), TARP area, posterior predictive checks.
- **Uncertainty:** 1000 bootstrap resamples of galaxies, 95% percentile intervals. Two methods are compared
  with a **paired** bootstrap on the same galaxies; "significant" means the interval excludes zero.
- **Test splits (2000 galaxies each):** test (clean), test_dc14 (held-out family), test_exact (analytic
  profiles instead of their spline fits), test_inner_bias, test_noncircular, and 5 prior-shift sets.

### 4.7 SPARC (protocol sec. 8)

- 175 galaxies, used only for testing. **Science subset:** quality 1 or 2 and inclination at least 30 deg.
- **Out-of-distribution flags, fixed before any posterior:** any curve property outside the training range, or
  catalog values outside the simulator's boxes, inclination below 25 deg, or a posterior predictive p-value
  below 0.01. Flagged galaxies are reported separately.
- **Per-galaxy call:** core if P(gamma < 0.5) >= 0.95, cusp if P(gamma > 0.8) >= 0.95, else undecided.
- **Constrained:** contraction S = 1 - var_posterior / var_prior >= 0.75.
- **Sensitivity rule:** a call that changes under the sensitivity model (trained with systematics) is reported
  as depending on the circular-orbit assumption.
- Baselines on SPARC use the network's priors, so everything is compared under one prior.

---

## 5. Design decisions and why (for the methods and discussion sections)

The project ran under a written protocol, fixed before the main analyses (`docs/protocol.md`): every rule was
written before the results it governs, test sets were never used for choices, and every later change is in a
dated deviations log. This is a selling point; say so in the paper.

| Decision | Reason |
|---|---|
| Flexible spline profile instead of a fixed family | fixed families decide cusp vs core by assumption, the main point of the paper |
| Slope at 0.5 kpc as the headline | inside most well-sampled curves, a standard radius in cusp-core work; claims elsewhere are not made |
| M/L, distance and inclination inferred jointly | they are degenerate with the inner halo; fixing them makes fits overconfident (shown in sec. 6.4) |
| Training on simulations only, SPARC for testing only | no circularity, SPARC has no ground truth |
| Set transformer encoder | rotation curves have any number of irregularly spaced points |
| Flow matching head (deviation from the proposal's NSF) | chosen by the pre-registered rule on val; still a normalizing flow, so the promised joint posterior is delivered; NSF kept in the tables |
| Clean model, not the augmented one | pre-registered AUC rule; augmenting with our own toy systematics would also be circular as a "fix" |
| 3-seed ensemble | decided before selection; known to improve calibration at no training cost |
| MCMC baselines with the true nuisance priors | the most favourable setting for them, so the comparison cannot be called unfair |
| Batched sampler instead of plain emcee | about 12x faster with the same answers, validated by calibration and agreement checks |
| Halo amplitude parametrization in the MCMC | removes a strong degeneracy, an exact change of variables |
| GP physical condition | a density cannot rise outward (isotropic or radially biased orbits); every other method has it built in |
| GP centre pseudo-observation tried and **not** used | it barely changed the slope (2.15 to 2.08) in a test; the GP's weakness without inner data is reported instead |
| Literature comparisons only with 2025+ peer-reviewed work | instructor's requirement; Li et al. 2020 catalog comparison dropped, Hayashi et al. 2026 used |
| Exact-posterior check as a joint classifier test | needs no reference posterior: if the network is exact, (network draw, data) and (truth, data) have the same distribution. Split by galaxy so no galaxy is in both halves; positive and null controls show the test has power and no false alarms |
| FIRE-2 as a fixed-truth test | coverage on simulations is an average over the prior (Alokda et al. 2026); 100 mocks of one real-looking galaxy test the posterior at a single fixed truth |
| No retraining after seeing test results | would be tuning on the test set |

Deviations log (protocol sec. 15), each dated with its reason: MCMC amplitude parametrization; batched
sampler; bulge M/L always present; flow matching instead of NSF; GP physical condition; Li et al. comparison
dropped; exact-check design corrected.

---

## 6. Results

Files: tables in `outputs/tables/`, model metrics in `outputs/runs/<run>/metrics.json`, the ensemble in
`outputs/runs/ensemble_fm/`, SPARC in `outputs/sparc/`. All intervals are bootstrap 95%.

### 6.1 Calibration of the final model (ensemble, 2000 galaxies per split; outputs/runs/ensemble_fm/metrics.json)

| Split | Slope coverage 68 / 95 | RMSE | AUC | Confidently wrong | SBC worst KS | TARP |
|---|---|---|---|---|---|---|
| test | **0.694 / 0.952** | 0.298 | 0.935 | 0.0% | 0.043 | 0.010 |
| test_dc14 (held-out family) | 0.671 / 0.958 | 0.290 | 0.950 | 0.0% | 0.367 (knots) | 0.054 |
| test_exact | 0.705 / 0.973 | 0.293 | 0.944 | 0.0% | 0.086 | 0.014 |
| test_inner_bias | 0.634 / 0.914 | 0.320 | 0.928 | 0.0% | 0.126 | 0.006 |
| test_noncircular | 0.574 / 0.855 | 0.381 | 0.873 | 1.0% | 0.082 | 0.016 |

Pre-registered targets (protocol sec. 14): met on test (coverage, RMSE below every baseline, AUC above gNFW,
accuracy 86.5%, confidently wrong 0%, TARP); SBC missed narrowly (0.043 vs 0.041 Bonferroni limit, at 2 kpc);
coverage missed on the two systematics splits (the known weakness).

### 6.2 Network vs baselines (first 500 galaxies; main_comparison.csv, paired.csv)

Test split:

| Method | Coverage 68 / 95 | RMSE | AUC | Confidently wrong |
|---|---|---|---|---|
| **Network (ensemble)** | **0.700 / 0.954** | **0.298** | **0.933** | **0.0%** |
| MCMC gNFW | 0.552 / 0.772 | 0.432 | 0.902 | 1.4% |
| GP | 0.528 / 0.896 | 1.420 | 0.702 | 2.1% |
| MCMC Burkert | 0.290 / 0.458 | 0.774 | 0.747 | 27.3% |
| MCMC NFW | 0.230 / 0.372 | 0.504 | 0.500 | 24.7% |
| Laplace gNFW | 0.364 / 0.582 | 0.736 | 0.883 | 5.1% |
| Laplace Burkert | 0.198 / 0.330 | 0.748 | 0.744 | 29.8% |
| Laplace NFW | 0.180 / 0.288 | 0.538 | 0.500 | 24.7% |

Paired differences, network minus MCMC gNFW on test: coverage 68 +0.148 [+0.083, +0.195], coverage 95 +0.182
[+0.146, +0.217], RMSE -0.134 [-0.166, -0.104], AUC +0.032 [+0.011, +0.059]; all significant.
The network is significantly better than every baseline in coverage and RMSE on test, test_exact,
test_inner_bias and test_noncircular. **On test_dc14 against gNFW**, 95% coverage and RMSE are significantly
better but 68% coverage (-0.022 [-0.070, +0.028]) and AUC are tied: DC14 halos resemble the gNFW shape, so
gNFW is nearly well specified there. This supports the paper's argument that fits fail through shape mismatch.
NFW's AUC is exactly 0.5 because an NFW fit gives a cusp-like slope at 0.5 kpc for every galaxy.

### 6.3 Prior-shift robustness (ensemble, 2000 galaxies each)

| Shift (never used for any choice) | Slope coverage 68 / 95 | RMSE |
|---|---|---|
| M/L prior mean +0.15 dex | 0.684 / 0.951 | 0.308 |
| halo mass +0.3 dex | 0.698 / 0.954 | 0.288 |
| quoted errors wrong by 0.1 dex | 0.687 / 0.951 | 0.304 |
| only cored families | 0.673 / 0.956 | 0.350 |
| only cuspy families | 0.794 / 0.986 (too cautious, never overconfident) | 0.200 |

### 6.4 Overconfidence decomposition (test, 500 galaxies; overconfidence.csv)

Slope coverage at 68% (target 0.68):

| Step | NFW | Burkert | gNFW |
|---|---|---|---|
| 1 Laplace, nuisances fixed | 0.18 | 0.20 | 0.36 |
| 2 MCMC, distance and inclination fixed | 0.17 | 0.21 | 0.50 |
| 3 MCMC, all marginalized | 0.23 | 0.29 | 0.55 |
| extra: MCMC, M/L fixed | 0.19 | 0.24 | 0.50 |

GP 0.53, network 0.70. Reading: for NFW and Burkert the assumed shape is almost the whole problem (they are
confidently wrong for 25 to 30% of galaxies at every step). For gNFW the Laplace approximation costs most
(+0.13), the fixed distance and inclination +0.05, the remaining shape mismatch +0.15. Fixing M/L always
increases overconfidence (by 0.04 to 0.06).

### 6.5 Gaussian process by inner data (test, 500 galaxies; gp_inner_split.csv)

| | GP | Network |
|---|---|---|
| point inside 0.5 kpc | 0.64 / 0.93 | 0.71 / 0.96 |
| no point inside 0.5 kpc | 0.41 / 0.85 | 0.69 / 0.95 |

A non-parametric method cannot extrapolate inward; the network stays calibrated by widening its posterior.

### 6.6 Data sufficiency (test, ensemble; data_sufficiency*.csv, outputs/figures/data_sufficiency.png)

- 46% of test galaxies are constrained (S >= 0.75).
- By (innermost radius / 0.5 kpc, baryon fraction at the innermost point): 92% constrained with data inside
  0.5 kpc and a dark-matter-dominated centre, 10 to 17% when the first point is beyond about 1.2 kpc;
  baryon-dominated centres roughly halve the fraction (M/L degeneracy).
- 1D: points inside 1 kpc: none 16%, 6 or more 71%. Median relative error: smallest quartile 61%, largest 27%.
- Coverage stays 0.66 to 0.77 in almost every cell: where the data are weak the network says so.
- **SPARC on the map:** it predicts 52 of the 134 unflagged SPARC galaxies to be constrained; the network
  constrains 53.

### 6.7 SPARC (sparc_calls.csv, sparc_summary.json, sparc_hayashi.csv, sparc_population.csv)

- **Flags:** 7 galaxies by inclination (below 25 deg), 34 by the posterior predictive check (19%, against 4%
  on simulated galaxies: real curves contain features the simulator does not make).
- **Calls, 119 unflagged science galaxies:**

| Method | Core | Cusp | Undecided |
|---|---|---|---|
| Network (ensemble) | 11 | 0 | 108 |
| Sensitivity model (trained with systematics) | 0 | 0 | 119 |
| Network with M/L fixed | 17 | 2 | 100 |
| MCMC NFW | 0 | 119 | 0 |
| MCMC Burkert | 92 | 0 | 27 |
| MCMC gNFW | 9 | 8 | 102 |
| GP | 0 | 10 | 109 |

- The network never contradicts gNFW or Burkert (0 opposite calls), contradicts the GP 3 times and NFW 11 times
  (NFW calls everything a cusp by construction).
- **None of the 11 core calls survives the sensitivity model**: all depend on the circular-orbit assumption.
- Fixing M/L makes the network more decisive (17 core, 2 cusp), the same spurious confidence seen on
  simulations.
- **Hayashi et al. 2026 (115 shared galaxies), their median profile's slope at 0.5 kpc:** 0 opposite calls in
  every subset. Their value lies inside our 95% interval for 84% of all shared galaxies, 95% of the 81
  unflagged ones and **all 33 unflagged constrained ones** (our gNFW fit: 77%, 85%, 76%). Their disk M/L lies
  inside our 95% interval for 95 to 96%. Where they find steep slopes (above about 1) our medians are lower,
  pulled toward the prior with wide intervals that still contain their value: calibrated inference where
  the data are weak (figure sparc_hayashi). Caveats: they publish medians, not posteriors, use M/L 0.1 dex
  priors and a different profile family; this is agreement, not accuracy.
- **Williams et al. 2025 selection (80 unflagged galaxies):** we call 14% core (92% of the 12 decided);
  they report 58% cored with no undecided class. Same direction; most of these galaxies are undecidable with
  calibrated uncertainty.
- **P(core) against stellar mass** (47 constrained unflagged science galaxies, terciles of log M* = 6.8 to 8.3,
  8.4 to 9.2, 9.3 to 10.4): 0.63 [0.44, 0.80], 0.57 [0.41, 0.72], 0.85 [0.74, 0.93]. Higher in the most massive
  third, consistent with Hayashi et al.'s cusp-to-core transition at higher SPARC masses; suggestive only.
  Stellar mass = posterior median disk M/L x total 3.6 micron luminosity (bulge light at disk M/L).

### 6.8 Weakness under systematics (protocol sec. 4.1, seed 0 on val)

- Reliable up to a non-circular strength of 0.025 (rms non-circular velocity 2.5% of the maximum velocity);
  coverage falls from 0.662 / 0.950 in the weakest quartile to 0.374 / 0.706 in the strongest.
- The posterior predictive flag (p < 0.01) flags 4% of clean galaxies but does **not** catch the failure:
  unflagged galaxies under non-circular motions still have 0.577 / 0.884 coverage.
- Ensemble version (4.1c; outputs/weakness/ensemble/summary.json): the same conclusions. Reliable up to the
  same strength 0.025; the flag again fails (unflagged coverage 0.582 / 0.887). Coverage by strength quartile
  0.662 / 0.948, 0.626 / 0.920, 0.576 / 0.862, 0.400 / 0.724, slightly better than seed 0 in each: pooling seeds
  helps a little but does not remove the weakness.

### 6.9 M/L fixed vs free (protocol sec. 7)

- Network trained with M/L fixed at 0.5 / 0.7, on matching data (test_fixed_ml): slope coverage 0.676 / 0.940,
  RMSE 0.279, AUC 0.947 (ensemble with M/L free on standard test: 0.694 / 0.952, RMSE 0.298, AUC 0.935).
  Knowing M/L helps only a little.
- **Wrongly fixing M/L** when it varies (paired, same 2000 test galaxies; outputs/runs/fixed_ml_eval):
  coverage -0.039 [-0.054, -0.024] at 68% and -0.032 [-0.042, -0.023] at 95%, RMSE +0.017 [+0.009, +0.024],
  AUC -0.006 [-0.011, -0.001]; all significant. Fixing M/L at a wrong value makes the slope overconfident.
- **Knowing M/L** (fixed-M/L network on matching data vs the ensemble on test, unpaired, different galaxies):
  slope posterior 9% narrower (mean sd 0.248 vs 0.273), RMSE -0.019 [-0.035, -0.001] (significant), coverage
  and AUC not significantly different. M/L uncertainty is a modest part of the slope uncertainty.
- Take-home: marginalize M/L rather than fix it; fixing it buys little precision and costs calibration.
- Baselines: fixing M/L lowers coverage for every profile (sec. 6.4). SPARC: more decisive calls (sec. 6.7).

### 6.10 Exact-posterior check (protocol sec. 13; outputs/joint_c2st/summary.json)

Question: is the network's posterior the true Bayesian posterior of the simulator, so that its advantage is correct
inference and not only its prior? Final design: a classifier two-sample test of the joint distribution (Lopez-Paz and
Oquab 2017; Linhart et al. 2023). If the network were exact, pairs (parameters drawn from the network given the data,
data) would be statistically identical to the simulator's (true parameters, data), and no classifier could beat 50%.
On 20000 test galaxies never used for any choice, mean of 3 classifier runs:

| Test | Held-out accuracy | Meaning |
|---|---|---|
| network, all 13 parameters | **0.502** | indistinguishable (chance band 0.489 to 0.511) |
| network, slope at 0.5 kpc | **0.504** | indistinguishable |
| positive control, 30% overconfident, all parameters | 0.678 | detected: the test has power |
| positive control, 30% overconfident, slope | 0.574 | detected (best possible 0.585) |
| null control, truth against truth | 0.503 | no false alarm |

Result: **the network's posterior cannot be told apart from the true posterior**, at a sensitivity where a 30%
overconfident posterior is caught easily. This closes the "is it just the prior?" question on simulated data.
History, to state briefly in the paper: a first design (reference posterior from a learned prior and 13-D MCMC)
was inconclusive because its helper model failed its own quality check; it was replaced before the final test
ran, and every change is logged (protocol sec. 13 and 15). Limit: "indistinguishable" means no difference this
classifier can detect, strong evidence but not a proof.

### 6.11 Bayes factors (protocol sec. 5.3)

NFW vs Burkert on 50 test galaxies: 26 to 30% undecided (|ln B| < 1), 84 to 87% of decided calls correct,
9 to 12% of labeled galaxies called wrongly; 6% change call between repeated runs.

---

### 6.12 FIRE-2 realistic galaxies (protocol sec. 9; outputs/fire/fire_galaxies.csv)

Test on hydrodynamic simulations of dwarf galaxies (gas, star formation, supernova feedback; Wetzel et al. 2023),
whose true dark matter profile is known and which our simulator never made. Mock curves through our own
observation model (100 per galaxy). Selected by a fixed rule (stellar mass in range, simulation resolved at
0.5 kpc): m10q, m11b, m11q; four others excluded as unresolved.

| Galaxy | True slope | Network (95% contains truth; calls) | NFW fit | Burkert fit |
|---|---|---|---|---|
| m10q (cusp) | 0.99 +- 0.01 | 90 / 100; never wrong, 99 undecided | always cusp, truth never inside its interval | wrong (core) in 7 |
| m11b (cusp) | 1.05 +- 0.06 | 89 / 100; never wrong, 99 undecided | always cusp, truth inside in 31 | **wrong (core) in 73** |
| m11q (core) | 0.24 +- 0.05 | 100 / 100; 9 core calls, never wrong | **wrong (cusp) in all 100** | core in 98 |

- m11q's dark-matter-only twin has slope 1.11 +- 0.03: **feedback turned a cusp into a core**, and the network
  finds that core from the rotation curve alone.
- The network is never confidently wrong; each fixed-shape fit is confidently wrong on one class of galaxy.
- Caveats: for the two cusps the network's slope is about 0.15 low and 95% coverage about 0.90 (mildly
  overconfident); 3 galaxies make a case study, not statistics; mock velocities are the true circular velocity
  (no gas kinematics, so non-circular motions are not tested here); spherical baryon curves.

## 7. Limitations (protocol sec. 16; state them plainly)

- Newtonian gravity with dark matter; modified gravity not tested.
- Spherical halos and circular orbits in the simulator. Non-circular motions are the weakest case, the
  predictive flag does not catch them, and all SPARC core calls depend on this assumption. Non-equilibrium gas
  motions are strongest in the inner few kpc (Dado et al. 2026, MNRAS), exactly where the slope is measured.
- No pressure-support (asymmetric drift) correction, shared with most SPARC analyses.
- The prior shapes the slope where data are weak; quantified by the data-sufficiency map and the prior-shift
  sets, not removed.
- Claims are for the slope at 0.5 kpc; for an unseen family the full profile is miscalibrated.
- Real data limited to SPARC: no other public sample has per-radius baryon curves with distance and
  inclination errors.
- The GP baseline is one design (zero-mean squared exponential in ln r).
- Baselines use flat halo priors (as published fits do) while the network learns the simulator's halo prior;
  the prior-shift sets and the exact-posterior check address this.
- Two baseline calibration near-misses (Burkert amplitude, gNFW convergence 94.8%), reported as is.
- FIRE-2 is 3 galaxies (a case study), with spherical baryon curves and no gas kinematics in the mocks; for the
  two cusps the network runs about 0.15 low with 95% coverage about 0.90.
- The exact-posterior check shows no difference a classifier can detect; strong evidence, not a proof.

---

## 8. Literature (rule: related work from 2025+ peer-reviewed papers; older only for data and tools)

Instructor's requirement: about five related-work papers, all published in peer-reviewed journals, 2025 or
later. These five are checked on Crossref (2026-12-10: journal article, volume, pages, DOI all resolve). Cite
exactly these as related work.

| # | Paper | What they did | How it relates to us |
|---|---|---|---|
| 1 | **Hayashi, Kaneda, Mori, Shinozaki 2026**, PASJ 78, 745 to 763, doi 10.1093/pasj/psag016 | Bayesian fits of SPARC with a free inner slope (generalized Hernquist), 115 galaxies; cusp-to-core transition with mass | our external comparison (sec. 6.7, figure sparc_hayashi): 0 opposite calls, their slope inside our 95% interval for all 33 unflagged constrained galaxies |
| 2 | **Williams, Hjorth, Skillman 2025**, JCAP 2025(08), 052, doi 10.1088/1475-7516/2025/08/052 | DARKexp fits to 96 SPARC galaxies, 56 cored, no undecided class | population comparison (sec. 6.7): same direction (cores), but most of their galaxies are undecidable with calibrated uncertainty |
| 3 | **Mancera Pina, Read, Sarrato-Alos, Muni 2026**, A&A 716, A4, doi 10.1051/0004-6361/202662621 | inner dark matter of 48 gas-rich discs and 8 Milky Way satellites; both cusps and cores across stellar mass; cores energetically consistent with feedback; agreement with NIHAO, FIRE-2 and EDGE | the current observational picture we test against: diversity, no systematic tension, feedback cores. Our FIRE-2 m11q result (feedback turns slope 1.11 into 0.24, and the network recovers it) is the same physics seen from the inference side |
| 4 | **Dado, Oman et al. 2026**, MNRAS 547, doi 10.1093/mnras/stag356 | non-equilibrium gas motions in dwarfs bias rotation curves in the inner few kpc and can mimic cores | why non-circular motions are our main limitation, and why none of our SPARC core calls survives the sensitivity model |
| 5 | **Alokda, Porciani, Eggemeier 2026**, A&A 714, A66, doi 10.1051/0004-6361/202660668 | coverage tests of simulation-based inference check calibration only on average over the prior, not at a fixed true parameter | motivates our two tests beyond coverage: the joint classifier test (sec. 6.10) and FIRE-2, 100 mocks at one fixed truth (sec. 6.12) |

How to write the related-work paragraph (one paragraph each, in this order): the cusp-core debate today
(3, then 1 and 2 as SPARC analyses that fix a profile family or a theory); why rotation curves can mislead (4);
how neural posteriors are checked and why coverage is not enough (5). Then the gap: no amortized,
calibration-tested joint posterior over a flexible inner profile for disk rotation curves, with baryons and
nuisances marginalized.

Data and tools (cite as such, not as related work; age does not matter for these): SPARC (Lelli, McGaugh,
Schombert 2016); FIRE-2 public data (Wetzel et al. 2023); emcee (Foreman-Mackey et al. 2013); dynesty
(Speagle 2020); flow matching (Lipman et al. 2023); neural spline flows (Durkan et al. 2019); set transformer
(Lee et al. 2019); SBC (Talts et al. 2018); TARP (Lemos et al. 2023); classifier two-sample tests (Lopez-Paz and
Oquab 2017); PSIS (Vehtari et al.); stellar-to-halo relation (Moster et al.); concentration relation (Dutton and
Maccio 2014).

Not cited as related work: Li et al. 2020 and Khelashvili et al. 2023 (before 2025); Shinozaki et al. (arXiv
2601.13868), Da Silva (arXiv 2610.05871) and JFlow (arXiv 2505.00763), preprints when checked. Neural-network
papers on rotation curves or dark matter profiles (Dave and Goswami, arXiv 2412.03547; GraphNPE on FIRE-2 dwarfs,
arXiv 2503.03812) were found as arXiv versions and their journal status was not checked; leave them out, the
five above are the list.

Positioning: the first amortized, calibration-tested joint posterior over a flexible inner profile for disk
rotation curves with baryons and nuisances, with the overconfidence of standard fits decomposed, a map of
where the data can decide, and tests at fixed truth (exact-posterior check, FIRE-2).

---

## 9. Reproducibility facts (for the methods or an appendix)

- Code: github.com/ushbafatima/dl-project (branch main).
- Data are regenerated deterministically from configs (`configs/data/small.json`, `full.json`); fingerprints
  (sha256 of theta[:200], first 16 hex): val 5185bc2d847a5a23, test 36894243933838ce, test_dc14
  5c91a35bb715e8e3, test_exact c23cc76ea630d0b1, test_inner_bias 110f51b4a1f7cb4d, test_noncircular
  466d9c62092a30f1. Every remote job printed its fingerprint and matched.
- Final checkpoints (sha256 first 16): seed 0 e70b8eeea058c390, seed 1 c59529f8c5a5fe0c, seed 2
  c660c1b6798363b8, sensitivity model 70fcf753d1482e0a, fixed M/L 14751dcdc9981bd5.
- Compute: training on Kaggle and Colab GPUs (about 2 h per 500k model), baselines on Kaggle CPUs.
- 84 automated tests (`pytest`), including checks that the MCMC likelihood and the simulator agree, that the
  joint classifier test passes an exact posterior and catches an overconfident one, and that the FIRE-2 mocks
  reproduce the simulator's observation model.
- In the repository: every figure, result table and summary file (`outputs/figures`, `outputs/tables`,
  `outputs/sparc/*/galaxies.csv`, `outputs/fire/*.csv`, `outputs/joint_c2st/summary.json`,
  `outputs/runs/ensemble_fm/metrics.json`, `outputs/weakness/*/summary.json`). Posterior draws (`.npz`), model
  checkpoints (`.pt`) and simulated data stay out of git because of size; the 3 final checkpoints are in
  `app/models` for the demo, and the data regenerate from the configs.

## 10. Figures (scripts/paper_figures.py; light for the paper, dark for slides)

All in `outputs/figures/light/` (paper: STIX serif, white) and `outputs/figures/dark/` (slides and app: Space
Grotesk, ink background, larger text). Regenerate with `python scripts/paper_figures.py --mode light|dark`.

| File | Shows | Paper section |
|---|---|---|
| pipeline.png | the method in one picture | Fig. 1 |
| comparison_test.png | network vs every baseline on test, coverage and RMSE with intervals | results, comparison |
| overconfidence.png | overconfidence decomposition by step and profile | results, RQ2 |
| robustness.png | coverage under prior shifts and systematics | results, robustness |
| data_sufficiency.png | where the data can decide the slope, with SPARC counts | data sufficiency |
| sparc_calls.png | core / cusp / undecided per method on SPARC | SPARC |
| sparc_hayashi.png | our slopes against Hayashi et al. 2026 | SPARC |
| sparc_pcore_mass.png | P(core) against stellar mass | SPARC population |
| fire.png | FIRE-2: every mock's 68% interval for network, NFW fit, Burkert fit, coloured by call; true slope and the m11q no-feedback twin | FIRE-2 (sec. 6.12) |
| exact-check result | a table, not a figure (sec. 6.10) | results, exact check |

Older per-run figures (calibration curves and slope scatter per split) are in `outputs/runs/ensemble_fm/figures`
(old colours; use for an appendix only).

Palette, exactly these five and nothing else, no gradients: carbon black #23201B, midnight violet #3F2646,
Egyptian blue #34369B, vintage lavender #7C67A0, dry sage #C8C693. Paper figures: white background, core
blue, cusp violet, undecided sage. Slides: carbon black background, sage text, core blue, cusp lavender,
undecided translucent sage. Use the same in the slides (lighter shades only as transparency, never new colours).
Slide font: Space Grotesk (`assets/fonts`, open font licence); install it to use the same font in the slides.

## 11. Presentation plan (dark figures from `outputs/figures/dark/`)

About 15 minutes, one message per slide. Numbers are from sec. 6; keep them exactly as written there.

| # | Slide | Message (say this) | Visual |
|---|---|---|---|
| 1 | Title | Neural posterior inference of cusp and core profiles from galaxy rotation curves; both names | palette background |
| 2 | The cusp-core question | simulations predict steep centres (slope near 1), many observed dwarfs look flat (near 0); recent work finds both (Mancera Pina et al. 2026) | sketch of a cusp and a core density curve |
| 3 | Why the usual answer is unreliable | fitting NFW or Burkert decides the answer by assumption; M/L, distance and inclination are degenerate with the centre | sparc_calls.png (NFW: 119 cusps, Burkert: 92 cores, same data) |
| 4 | Our method | simulator of SPARC-like galaxies, set transformer, flow matching posterior, 3-seed ensemble; output: the slope at 0.5 kpc with honest uncertainty | pipeline.png |
| 5 | Pre-registered protocol | every rule written before its result, test sets never used for choices, deviations logged | short list |
| 6 | It is calibrated | 68 / 95% intervals contain the truth 69 / 95% of the time; also under 5 prior shifts and an unseen halo family | robustness.png |
| 7 | It beats every baseline | against MCMC NFW, Burkert, gNFW and a GP on the same galaxies: best coverage and RMSE, 0% confidently wrong | comparison_test.png |
| 8 | Why fits are overconfident | the assumed shape is most of the problem; fixing M/L adds more | overconfidence.png |
| 9 | Is it the exact posterior? | a classifier cannot tell network draws from the truth (0.502, chance 0.489 to 0.511), but catches a 30% overconfident posterior (0.678) | table from sec. 6.10 |
| 10 | Realistic galaxies (FIRE-2) | never confidently wrong; NFW wrong on the core 100/100, Burkert wrong on a cusp 73/100; feedback core recovered | fire.png |
| 11 | When can data decide? | data inside 0.5 kpc and a dark-matter-dominated centre: 92% constrained; first point beyond 1.2 kpc: 10 to 17% | data_sufficiency.png |
| 12 | SPARC | 108 of 119 undecided; 11 cores, 0 cusps; 0 contradictions with Hayashi et al. 2026 | sparc_hayashi.png |
| 13 | Population | P(core) higher in the most massive third, suggestive only | sparc_pcore_mass.png |
| 14 | Limitations | non-circular motions (Dado et al. 2026) are the weak point; every SPARC core call depends on circular orbits; FIRE-2 is 3 galaxies | text |
| 15 | Live demo | the app runs the real ensemble on a SPARC galaxy in seconds | the app (below) |
| 16 | Conclusion | calibrated inference says most rotation curves cannot decide cusp vs core; where they can, the answer is a core, and it depends on circular orbits | text |

Live demo: from the project folder, `.venv\Scripts\python.exe -m streamlit run app\app.py`, then open
http://localhost:8501. Start it before the talk (the first load takes 15 to 20 s). Pick a galaxy that is
decided (one of the 11 core calls, listed in `outputs/sparc/network/galaxies.csv`) and one that is undecided, to
show both answers. Keep screenshots of the same two galaxies as a backup in case the laptop fails.

Things to be ready for in questions: why not just fit gNFW (sec. 6.2: it is the best baseline, still
overconfident, coverage 0.55); is the network only reproducing its prior (sec. 6.3 prior shifts, sec. 6.10
exact check); why most SPARC galaxies are undecided (sec. 6.6); what about modified gravity (out of scope, sec. 7).
