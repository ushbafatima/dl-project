# Analysis protocol

Fixed on 2026-12-07, before any MCMC, GP, SPARC or external-simulation result was looked at.
Network results on the small synthetic splits (50k training galaxies) and the Laplace baselines
already existed at that point; they are listed in section 1 so it is clear what was seen.

Rules:
- Every choice below is made before running the analysis it governs.
- The test splits are used for reporting only. No choice uses test, SPARC or FIRE results.
- The proposal is a minimum, not a limit. A better model or method found along the way can replace a
  planned one if it still answers the same promised question and the reason is evidence, not a nicer
  test number (for example a val result, a known flaw, or the literature).
- Any later change is written in the deviations log (section 15) with the date and reason,
  and the original version of the analysis is still reported.
- Every reported number comes from a script that writes a `metrics.json`. No hand-copied numbers.

## 0. Research questions and what the proposal promised

From the proposal (October 2026):
- **RQ1** How reliably can the inner slope be recovered?
- **RQ2** Do formula fits look too certain?
- Gap claimed: a flexible profile with joint M/L, tested when data and simulation disagree.

| promised in the proposal | where |
|---|---|
| simulator with halo families, M/L, gas / disk / bulge, SPARC-level noise | done (src/cuspcore/simulator) |
| PyTorch encoder + normalizing flow, joint posterior over spline profile and M/L | done, selection in 4 |
| SPARC used for testing only, never for training | 2, 8 |
| 68 / 95% coverage, cusp vs core accuracy | 3 |
| held-out halo family | test_dc14 (2) |
| biased inner velocities | test_inner_bias (2), augmentation decision (4) |
| 175 SPARC galaxies: reproduces the observed curve | posterior predictive (8) |
| agrees with formula fits | 8 |
| M/L fixed vs free | 7, 5.5, 8 |
| where is the data too weak | 10 |
| baselines NFW, Burkert, free inner slope, Gaussian process, all with M/L free | 5.2, 5.4 |
| baselines on a few hundred synthetic galaxies and on SPARC | 5 (N >= 300), 8 |
| limitation: the prior shapes the inner slope | prior-shift sets (11), data-sufficiency (10) |
| limitation: circular orbits, spherical halos, disequilibrium tested roughly | test_noncircular (2) |
| limitation: a good fit is not a true profile | test_exact (2), FIRE-2 (9) |

RQ1 is answered by sections 3, 4, 9 and 10. RQ2 by sections 5 and 6.
"When data and simulation disagree" is tested by test_dc14, test_exact, test_inner_bias,
test_noncircular, the prior-shift sets (11) and FIRE-2 (9).

Priority if time runs short:
1. Everything in the table above (the promises), including the prior-shift sets (11), which back the
   first limitation and cost no training.
2. Overconfidence decomposition (6), bootstrap intervals and seeds (3, 12), FIRE-2 (9), Bayes factors (5.3),
   real galaxies beyond SPARC (8.1).
3. Exact-posterior check (13).

## 1. What already existed when this was written

- Simulator, data configs `configs/data/small.json` and `full.json`.
- Trained on small (50k): cnn_nsf, mlp_nsf, deepset_nsf (3 seeds), transformer_nsf,
  transformer_nsf_aug, transformer_flow_matching, transformer_mdn, transformer_realnvp.
  Their test metrics were seen.
- Laplace baselines (NFW, Burkert, gNFW, NFW vs Burkert by delta chi2) on all test splits. Seen.
- Running on Kaggle, not seen: deepset_nsf_full, transformer_nsf_full, transformer_flow_matching_full.

## 2. Data and splits

| split | n (small) | used for |
|---|---|---|
| train, train_aug | 50000 each | training |
| val | 5000 | model selection |
| val_inner_bias, val_noncircular (new) | 2000 each | augmentation decision only |
| test | 5000 | headline numbers |
| test_dc14 | 2000 | held-out halo family |
| test_exact | 2000 | analytic profiles instead of their spline fits |
| test_inner_bias, test_noncircular | 2000 each | biased inner velocities, streaming motions |
| test_shift_* (new, section 11) | 2000 each | prior-shift robustness |
| SPARC | 175 | consistency check only (section 8) |
| FIRE-2 mocks | section 9 | external test with known truth |

New splits use the same generator. Shard seeds come from (base seed, split name, shard), so adding
splits does not change any existing galaxy.

All models, including those trained on the full set (500k), are evaluated on the **small** test
splits, so every number in one table refers to the same galaxies.

## 3. Quantities and metrics

Main quantity: the dark matter density slope gamma at 0.5 kpc in the true (distance-corrected) frame.
Cusp if gamma > 0.8, core if gamma < 0.5, galaxies in between are unlabeled for classification.

Per model and split:
- 68% and 95% coverage of gamma(0.5 kpc) and the mean over all parameters, coverage curve error,
  SBC KS distance, TARP area.
- gamma(0.5 kpc) RMSE of the posterior median, mean posterior std.
- cusp / core accuracy, balanced accuracy, AUC, confidently wrong (> 95% posterior mass on the wrong class),
  undecided fraction.
- median log probability of the true theta (the mean is reported too, but it is dominated by a few outliers).
- posterior predictive chi2 and coverage of the observed curve.
- ms per galaxy.

Uncertainty on every metric: 1000 bootstrap resamples of galaxies, 95% percentile interval.
Comparisons between two methods use a **paired** bootstrap on the same galaxies; a difference is called
significant only if its 95% interval excludes zero. Seed spread is reported separately (section 12).

## 4. Model selection

Final architecture: best gamma(0.5 kpc) RMSE and AUC on **val**, among models whose val coverage of all
parameters is within 3 points of 68% and 95%. If RMSE and AUC disagree, the lower RMSE wins unless its
AUC is lower by a significant margin (paired bootstrap). Raw val loss is not used because it is not
comparable across heads (flow matching uses a regression loss).

Augmentation (training on train_aug) becomes the default if, on val_inner_bias and val_noncircular,
it moves gamma(0.5 kpc) 68% coverage significantly closer to 68%, while on clean val its coverage stays
within 3 points and its AUC drops by less than 0.01. Otherwise the clean model stays the default and
the systematics results are reported as a limitation.

Scaling (50k vs 500k): same architecture, same small test splits, paired bootstrap.

## 5. Baselines

All baselines use the same galaxies as the network: the first N galaxies of each test split
(N fixed in section 14 from timing on val galaxies, at least 300, target 500).
The Laplace baselines stay on 2000 galaxies, as already run.

### 5.1 Laplace (exists)
Least squares, halo parameters and both M/L free with a lognormal prior, distance and inclination
fixed at catalog values, errors from (J^T J)^-1. This is how many cusp / core papers quote errors.

### 5.2 Parametric MCMC (emcee), the fair baseline
Follows Li et al. 2020 (arXiv 2001.10538): affine-invariant ensemble sampler, M/L, distance and
inclination marginalized.
- Profiles: NFW (log rho_s, log r_s), Burkert (log rho_0, log r_0), gNFW (+ inner slope in [0, 2]).
- Nuisances: log M/L disk and bulge (bulge only if the galaxy has one), log10 distance factor, inclination.
- Priors on synthetic data: exactly the simulator's nuisance priors (M/L lognormal 0.2 dex around 0.5 / 0.7,
  log distance factor normal with the catalog relative error, inclination normal with the catalog error,
  truncated to 5 to 90 deg). Halo parameters uniform within the Laplace fit bounds. This gives the
  parametric fits the true nuisance priors, the most favourable case for them.
  The halo prior differs: the network learns the simulator's halo prior, the fits use flat priors as
  published fits do. Part of any gain of the network can come from this better prior; that is stated
  with the results, and the prior-shift sets (11) show what happens when the network's prior is wrong.
- Priors on SPARC: Li et al. 2020 (M/L lognormal 0.1 dex), so our fits can be checked against their catalog.
- Likelihood: Gaussian with the quoted errors, the same forward model as the simulator (halo evaluated at
  true radii, baryon curves scaled by the distance factor, velocities by the sin(i) ratio).
- Sampler: 200 walkers (Li et al.), started in a small ball around the Laplace best fit, stretch move a = 2.
  Run in blocks until the chain is longer than 50 integrated autocorrelation times (emcee guideline),
  burn-in 5 times tau, at most 20000 steps. Galaxies that do not converge are flagged and reported, not dropped.
- gamma at 0.5 kpc is computed per sample in the true frame.

### 5.3 Model comparison (dynesty)
NFW vs Burkert Bayes factors with nested sampling: dynesty, `sample="rslice"`, `bound="multi"`,
500 live points, stop at dlogz = 0.1, same priors as 5.2. Classes from ln B: |ln B| < 1 undecided,
otherwise the preferred profile (cusp for NFW, core for Burkert). On 50 galaxies, 3 independent runs
check the evidence scatter against dynesty's own error estimate. Bayes factors depend on the halo prior
bounds, which are stated with the results.

### 5.4 Gaussian process baseline (non-parametric)
A GP on the dark matter contribution y(r) = v_dm^2(r) as a function of s = ln r (true frame).
- Likelihood linearized in v^2: v_obs^2 - M/L_d v_disk^2 - M/L_b v_bulge^2 - v_gas^2 = y(r) + noise with
  sigma = 2 |v_obs| e_v, after the distance and inclination scaling. Given the nuisances this is a linear
  Gaussian model, so the GP marginal likelihood is exact.
- Kernel: squared exponential in s, zero mean. Amplitude half-normal with scale max(v_obs)^2,
  length scale log-uniform in [0.3, 3] in units of ln r.
- emcee (64 walkers, same convergence rule as 5.2) samples M/L, distance, inclination and the two
  kernel hyperparameters from the GP marginal likelihood with the same nuisance priors as 5.2.
- For each sample, y, y' and y'' at 0.5 kpc are drawn jointly from the GP posterior and
  gamma = 2 - (y' + y'') / (y + y'). Draws with y + y' <= 0 (negative density) are rejected and the
  rejection rate is reported.
- Where the innermost point is far outside 0.5 kpc the GP posterior is wide. That is the intended,
  honest behaviour of a non-parametric method.

### 5.5 M/L fixed
5.2 and 5.4 are also run with M/L fixed at 0.5 / 0.7 (distance and inclination still marginalized).

## 6. Overconfidence decomposition

On the same galaxies, gamma(0.5 kpc) coverage, RMSE and confidently wrong for:
1. Laplace, nuisances fixed (5.1)
2. MCMC, distance and inclination fixed, M/L free
3. MCMC, everything marginalized (5.2)
4. GP (5.4)
5. NPE (selected model)

This separates how much overconfidence comes from the error approximation (1 to 2), from fixed
nuisances (2 to 3), and from the profile shape assumption (3 to 4 and 5).

## 7. M/L fixed vs free

- Network: one extra run of the selected architecture on simulations with M/L fixed at 0.5 / 0.7.
  Its posterior has no M/L dimensions.
- Evaluated on (a) matching data with fixed M/L, showing how much tighter gamma becomes when M/L is known,
  and (b) the standard test split, where M/L varies, showing the bias and overconfidence from wrongly
  fixing it.
- The same comparison for the MCMC and GP baselines (5.5) and on SPARC (section 8).

## 8. SPARC (consistency check, not ground truth)

- All 175 galaxies are run through the network and all four baselines (NFW, Burkert, gNFW, GP), each
  with M/L free. Science conclusions use quality 1 and 2 with inclination >= 30 deg (the Lelli et al.
  convention); results on all 175 are reported too.
- Out-of-distribution flag, set before looking at any posterior: number of points, radial extent, maximum
  velocity or catalog errors outside the training ranges, or a posterior predictive p-value below 0.01.
  Flagged galaxies are reported separately.
- Checks: posterior predictive reproduces the observed curve; gamma and the cusp / core call agree with our
  MCMC fits and with the Li et al. 2020 catalog (agreement rate, and the disagreements listed with reasons);
  our MCMC with Li priors must reproduce Li's best-fit parameters (a check of our own code);
  M/L fixed vs free; data-sufficiency (section 10).
- Population result: P(core) against stellar mass, using only galaxies the data constrain.

### 8.1 Real galaxies beyond SPARC (priority 2, if the data qualify)

A dataset qualifies only if it gives, per radius, the observed velocity with errors and the gas, disk and
bulge contributions, plus distance and inclination with errors. Candidates:
- LITTLE THINGS (Oh et al. 2015, arXiv 1502.01281): 26 dwarfs with high-resolution inner curves, the
  most informative for cusp vs core. Their published inner slopes (mean -0.32 +- 0.24) give a direct comparison.
- GHASP (Korsaga et al. 2018, 2019): about 100 galaxies with H-alpha inner curves and WISE photometry.
- BIG-SPARC (Haubner et al. 2024, arXiv 2411.13329): about 4000 galaxies announced, used if released.

Rules: the M/L prior must match the photometric band (SPARC 3.6 micron vs WISE 3.4 micron); a band
the network was not trained for is either handled by a retrain with that prior or reported as a prior shift.
The same out-of-distribution flag as SPARC applies. Galaxies also in SPARC are a consistency check between
independent observations of the same galaxy.

## 9. External test on hydrodynamical simulations (FIRE-2)

FIRE-2 public data (Wetzel et al. 2023, arXiv 2202.06969, and DR2, arXiv 2508.06608) contain particle data
of dwarf galaxies with dark-matter-only twins, which gives realistic profiles the simulator never made,
with known truth.
- Galaxies: the m10 and m11 runs, hydro and dark-matter-only. A galaxy is used only if its convergence
  radius (Power et al. 2003) is below 0.5 kpc. Before downloading, total size is checked and the list is
  fixed here.
- Truth: gamma(0.5 kpc) from the dark matter particle density profile.
- Mock observations: circular velocity of dark matter, gas and stars from spherical enclosed masses,
  then our observation model (radii, errors, catalog distance and inclination errors), 100 noise
  realizations per galaxy.
- Reported per galaxy, since realizations of one galaxy are not independent.
- Limitations stated with the result: spherical baryon curves instead of thin-disk ones, no real gas
  kinematics, few galaxies.

## 10. Data-sufficiency map

Contraction of gamma(0.5 kpc): S = 1 - var_posterior / var_prior, with var_prior from the training prior
(train split). A galaxy is **constrained** if S >= 0.75 (posterior width at most half the prior width).
- Map on the test split: fraction constrained in a 4 x 4 grid of quantile bins of
  (innermost radius / 0.5 kpc, baryon fraction v_bar^2 / v_obs^2 at the innermost point, with M/L at the prior mean).
  1D versions against points inside 1 kpc and median relative error.
- In each cell the coverage is reported as well, so a narrow posterior that is wrong is visible.
- SPARC galaxies are placed on the same map, giving how many SPARC galaxies can decide cusp vs core at all.

## 11. Prior-shift robustness

New test splits, 2000 galaxies each, never used for any choice:
- test_shift_ml: M/L prior mean +0.15 dex
- test_shift_mass: halo mass correction +0.3 dex
- test_shift_errors: quoted errors wrong by 0.1 dex
- test_shift_cores and test_shift_cusps: only cored families, only cuspy families

## 12. Seeds

The final configuration is trained with 3 seeds. Headline numbers are from seed 0 with bootstrap intervals,
and the seed mean and standard deviation are reported next to them.

## 13. Exact-posterior check (done last, cut first if time runs out)

On the first 200 test galaxies, the NPE posterior is compared with a reference posterior from MCMC on the
same spline model. The simulator prior has no closed form, so its density comes from an unconditional flow
trained on train theta, checked with a classifier two-sample test against held-out prior draws.
The reference is accepted for a galaxy only if emcee and dynesty agree (KS distance on gamma(0.5 kpc) below 0.1).
Galaxies where they disagree are counted and reported as multimodal.

## 14. Targets and compute

Targets (from 2026-12-06), on test, for the selected model:
- coverage within 3 points of 68 / 95 on every split, SBC and TARP clean
- gamma(0.5 kpc) RMSE below the best baseline
- AUC above gNFW, accuracy above 80%
- confidently wrong below 1%
- DC14 AUC clearly above 0.5 with nominal coverage

The targets were set against the Laplace baselines. They are now evaluated against the MCMC and GP baselines,
which are stronger. Targets that are missed are reported as missed, with a reason.

Compute: N (section 5), the emcee step limit, and the number of SPARC and FIRE runs are fixed here after
timing on 20 **val** galaxies. To be filled in.

## 15. Deviations log

| date | change | reason |
|---|---|---|
| 2026-12-07 | MCMC halo amplitude sampled as log v^2 / (4 pi G) at the outermost radius instead of log rho | rho and r_s are strongly degenerate and chains mixed slowly. exact change of variables (Jacobian 1), the flat (log rho, log r_s) prior box is unchanged |
| 2026-12-07 | 5.2 run with a batched affine-invariant sampler (the emcee stretch move, vectorized over galaxies), 32 walkers; emcee with 200 walkers (Li et al.) kept as the reference on val galaxies | emcee per galaxy took 20 to 170 s, mostly python overhead; batched is about 12x faster with the same answers on the first val galaxies. accepted only if scripts/validate_mcmc.py passes (calibration on mocks and agreement with emcee and dynesty) |
| 2026-12-07 | bulge M/L is a parameter for every galaxy; without a bulge it only follows its prior | one parameter layout for the batch; it has no effect on the curve, so other marginals are unchanged |
