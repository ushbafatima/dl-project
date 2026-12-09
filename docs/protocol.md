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
| added limitation: no pressure-support (asymmetric drift) correction; shared with most SPARC curves, largest in slow dwarfs | stated with the SPARC results (8) |
| added limitation: the GP enforces positive and non-increasing density at 0.5 kpc only, not a monotone profile at all radii | stated with 5.4 |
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

Scope rule (2026-12-07): no new architectures, bigger models, new datasets that need our own mass models,
or alternative gravity. Anything outside this plan that a reviewer could raise is written as a limitation
(section 16), not added as work. FIRE-2 feasibility (download size, resolved dwarfs) is checked early,
because it is the strongest test and the largest unknown.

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

**Outcome (2026-12-07, val only, 2000 galaxies, all evaluated in one Colab environment).**
Within the coverage window on clean val: transformer flow matching 500k (0.690 / 0.951), transformer NSF
50k (0.669 / 0.936), transformer NSF aug 50k (0.661 / 0.936). Outside it, too cautious: transformer NSF 500k
(0.739 / 0.964), DeepSet NSF 500k (0.740 / 0.969). Selected: **transformer flow matching (500k)**, best RMSE and
AUC of the eligible models, both significant (paired bootstrap vs transformer NSF 50k: RMSE -0.035
[-0.045, -0.026], AUC +0.031 [+0.021, +0.041]). Against the excluded transformer NSF 500k it ties on RMSE
(-0.001 [-0.005, +0.003]) with slightly higher AUC (+0.007 [+0.003, +0.011]).
Augmentation: it moves slope 68% coverage significantly closer to 68% on val_inner_bias (+0.033
[+0.013, +0.057]) and val_noncircular (+0.060 [+0.039, +0.084]), but lowers clean-val AUC by 0.038
[0.024, 0.052], more than the 0.01 allowed. **The clean model stays the default**; systematics are reported
as a limitation. Known weakness of the selected model: slope coverage on val_noncircular 0.547 / 0.855.
Laptop vs Colab check: DeepSet 500k test metrics agree within 0.004 on every split.

### 4.1 Known weakness of the selected model (written 2026-12-07 after selection, before computing)
On val_noncircular the selected model is overconfident. Three checks, on val only (2000 galaxies), then
run once on test_noncircular and test_inner_bias with nothing changed:
- (a) Tolerance. Per galaxy, non-circular strength A = rms over points of (v_model - v_clean) / max |v_obs|,
  where v_clean is the noiseless curve from the true theta (the systematic is the difference, no
  regeneration needed). Slope 68 / 95% coverage in 4 quantile bins of A with bootstrap intervals. The model
  is called reliable up to the upper edge of the last bin, counted from the weakest, whose 68% coverage
  interval reaches 0.65 (the 3-point window of section 4).
- (b) Detection. Per-galaxy posterior predictive p-value, discrepancy chi^2 of the curve:
  p = fraction of 200 posterior draws with chi^2(replicated data) >= chi^2(observed data). Flag p < 0.01,
  the SPARC rule of section 8, unchanged. Reported on val, val_inner_bias, val_noncircular: fraction
  flagged, and slope coverage of the unflagged galaxies. The flag **works** if on val_noncircular the
  unflagged coverage is within 3 points of 68 / 95% while on clean val it flags under 5%. Otherwise the
  paper says the SPARC flag does not catch this failure, and SPARC results carry the caveat.
- (c) The 3-seed ensemble (section 12) gets the same numbers on val_noncircular.
- (d) Sensitivity model (decided before any of (a) to (c) was computed): the selected architecture trained
  on the 500k augmented split (train_aug: inner bias and non-circular motions in half the galaxies, error
  misestimate), seed 0. It does not replace the selected model (rule above). It gets (a) and (b) on val, and
  on SPARC every population result is reported for both models; a conclusion that changes between them is
  reported as depending on the circular-orbit assumption.
Not done: a physical model of non-circular motions, asymmetric drift correction (section 16).

**Outcome of (a) and (b) on val (2026-12-07, selected model, seed 0, Colab GPU).** (a) val_noncircular slope
coverage by strength quartile: 0.662 / 0.950, 0.604 / 0.914, 0.546 / 0.854, 0.374 / 0.706; reliable up to
strength 0.025 (rms non-circular velocity 2.5% of max |v_obs|). val_inner_bias: reliable up to 0.008.
(b) Flags 4.0% of clean val (rule: under 5%), but unflagged galaxies on val_noncircular keep 0.577 / 0.884
coverage (rule: within 3 points of 68 / 95). **The flag does not work** for this failure: SPARC results carry
the caveat, and the sensitivity model (d) is the main check of which SPARC conclusions survive.

## 5. Baselines

All baselines use the same galaxies as the network: the first N galaxies of each test split
(N fixed in section 14 from timing on val galaxies, at least 300, target 500).
The Laplace baselines stay on 2000 galaxies, as already run.

### 5.1 Laplace (exists)
Least squares, halo parameters and both M/L free with a lognormal prior, distance and inclination
fixed at catalog values, errors from (J^T J)^-1. This is how many cusp / core papers quote errors.

### 5.2 Parametric MCMC (emcee), the fair baseline
The standard setup of Bayesian SPARC halo fits (most recently Hayashi et al. 2026, PASJ 78, 745): emcee
affine-invariant ensemble sampler, M/L, distance and inclination marginalized.
- Profiles: NFW (log rho_s, log r_s), Burkert (log rho_0, log r_0), gNFW (+ inner slope in [0, 2]).
- Nuisances: log M/L disk and bulge (bulge only if the galaxy has one), log10 distance factor, inclination.
- Priors on synthetic data: exactly the simulator's nuisance priors (M/L lognormal 0.2 dex around 0.5 / 0.7,
  log distance factor normal with the catalog relative error, inclination normal with the catalog error,
  truncated to 5 to 90 deg). Halo parameters uniform within the Laplace fit bounds. This gives the
  parametric fits the true nuisance priors, the most favourable case for them.
  The halo prior differs: the network learns the simulator's halo prior, the fits use flat priors as
  published fits do. Part of any gain of the network can come from this better prior; that is stated
  with the results, and the prior-shift sets (11) show what happens when the network's prior is wrong.
- Priors on SPARC: the same as on synthetic data (the network's priors), so the network and the fits are
  compared under one prior (decided 2026-12-08, section 15).
- Likelihood: Gaussian with the quoted errors, the same forward model as the simulator (halo evaluated at
  true radii, baryon curves scaled by the distance factor, velocities by the sin(i) ratio).
- Sampler: 200 walkers, started in a small ball around the Laplace best fit, stretch move a = 2.
  Run in blocks until the chain is longer than 50 integrated autocorrelation times (emcee guideline),
  burn-in 5 times tau, at most 20000 steps. Galaxies that do not converge are flagged and reported, not dropped.
- gamma at 0.5 kpc is computed per sample in the true frame.

Acceptance of 5.2 (written 2026-12-07 after two 200-mock calibration runs, before the larger one):
calibration on 500 new mocks per profile (seed 1, 60000 steps, same narrowed box). Accepted if, for every
parameter and the slope, 68 / 95% coverage is within 3 points and the SBC KS p-value exceeds 0.05 / k
(k = number of quantities tested for that profile, Bonferroni), and at least 95% of chains converge.
If only log10_dist_factor fails (the data do not constrain it: posterior width equals prior width), MCMC
is accepted for slope comparisons and the failure is reported. If the slope fails, MCMC results are not
used until the sampler is fixed. On the test splits, where convergence is below 95% for some profiles,
main tables use all galaxies and converged-only results are shown next to them; if a conclusion changes
between the two, the unconverged galaxies are rerun with 150000 steps.

Outcome of the 500-mock calibration (outputs/validation/sbc500, Bonferroni threshold 0.05 / 7):
- NFW: accepted. Every quantity is inside the window (lowest: log10_ml_bulge 68% at 0.650, on the edge),
  all KS p > 0.25, slope 0.694 / 0.958, converged 97.4%.
- Burkert: not accepted by the rule. log10_amp 68% coverage is 0.624 (needs >= 0.65); its KS p is 0.16 and
  the rank histogram has extra mass in the top decile (70 vs 50 expected), so the amplitude posterior sits
  slightly low. Everything else passes, including the slope (0.684 / 0.946, KS p 0.82), converged 98.8%.
  The rule has no exception for this case, so Burkert MCMC results are reported with this failure stated
  next to them and are not called calibrated.
- gNFW: every quantity inside the window and every KS p >= 0.14 (log10_dist_factor now passes), but 94.8% of
  chains converged (474 of 500), one short of the 95% bar. Not accepted by the rule; reported as calibrated on
  every quantity with convergence 94.8%. Not rerun to pass.
- Test splits (500 galaxies each), convergence: NFW 94 to 96%, Burkert 90 to 95%, gNFW 85 to 88%. Converged-only
  slope coverage differs from all-galaxy coverage by at most 0.02 (gNFW test 0.556 vs 0.552) and no conclusion
  changes, so no 150000-step rerun is triggered.

### 5.3 Model comparison (dynesty)
NFW vs Burkert Bayes factors with nested sampling: dynesty, `sample="rslice"`, `bound="multi"`,
500 live points, stop at dlogz = 0.1, same priors as 5.2. Classes from ln B: |ln B| < 1 undecided,
otherwise the preferred profile (cusp for NFW, core for Burkert). On 50 galaxies, 3 independent runs
check the evidence scatter against dynesty's own error estimate. Bayes factors depend on the halo prior
bounds, which are stated with the results.

Outcome of 5.3 (50 test galaxies, 3 repeats): 43 labeled; 26 to 30% undecided (|ln B| < 1); 84 to 87% of
decided calls correct; 9 to 12% of labeled galaxies called wrongly. ln Z scatter between runs 0.15 against
dynesty's reported error 0.14, so the error estimate holds; 6% of galaxies change call between runs, all near
|ln B| = 1.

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
  gamma = 2 - (y' + y'') / (y + y'). A draw is kept only if it is physical: positive density (y + y' > 0)
  and density not rising outward (gamma >= 0). Unphysical draws are rejected as a whole (hyperparameters
  and curve together, then fresh joint draws), which conditions the posterior on a physical halo; redrawing
  only the curve would bias the hyperparameters. The rejection rate is reported per galaxy. A galaxy with
  fewer than n physical draws after 50 refill rounds has no GP slope and is counted, not dropped silently.
- Val result (100 galaxies, 2026-12-07; 1 galaxy has no physical draws): coverage 0.47 / 0.85, RMSE 1.28.
  Split by whether the galaxy has a catalog radius inside 0.5 kpc: with one (48 galaxies) 0.54 / 0.92,
  bias +0.41, median 68% width 0.78; without one (51) 0.41 / 0.80, bias +1.24, width 2.53. Without inner
  data the posterior is wide and still biased high: the zero-mean GP continues the first points smoothly
  inward, which gives gamma near 2. The slope is a ratio of derivatives, (y' + y'') / (y + y'), so its draws
  have heavy tails (mean posterior sd 33): GP widths are reported as the median 68% interval width.
- Considered and not used: a centre pseudo-observation v_dm^2(0.01 kpc) = 0 (finite central mass). A quick
  check on 3 simulated curves with no data inside 3 kpc, at fixed hyperparameters (length scale 1 to 3),
  before any run: the posterior mean slope moved by under 0.1 (2.15 to 2.08 at length scale 3). The GP's
  prediction at 0.01 kpc is already near zero, so observing zero there adds little; the bias comes from
  the smooth continuation next to the data. Changing the kernel or adding a power-law mean is a different
  method (section 16). The GP stays as specified above.
- Reporting: every GP metric is given for all galaxies and split by whether there is a catalog radius
  inside 0.5 kpc (the same test SPARC galaxies get), part of the data-sufficiency result (section 10).
- Galaxies without a GP slope are counted in the metrics as n_without_slope; coverage, RMSE and AUC are on
  the galaxies with a slope, and comparisons with the network are paired on that same subset.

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
  Design (written 2026-12-07, before any code): the flow learns the 11 free parameters only; at sampling the
  two fixed log M/L values are put back, so every downstream step still sees the 13-D theta. Data: the same
  simulator with the M/L prior width set to 0 (new splits train_fixed_ml 500k, val_fixed_ml, and
  test_fixed_ml on the small set). These are new galaxies from the same simulator, not copies of train / val /
  test: stellar mass is M/L times luminosity and sets the halo mass, so fixing M/L also changes the halos
  (checked: only the first galaxies coincide). Comparisons between the two networks are therefore unpaired
  bootstraps over galaxies. Same architecture, epochs and seed 0 as the selected model. Metrics in (b) exclude the two M/L dimensions from "all parameters", since the network
  cannot cover them by construction. Log probabilities are not compared between the two networks
  (11 vs 13 dimensions); slope coverage, RMSE and AUC are.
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
  Exact definitions (written 2026-12-07, before any network or baseline posterior on SPARC): "training range"
  is the min to max of the small train split (50k), edges included, for quantities measured from the curve:
  points, last radius, first radius, max |v_obs| and median relative velocity error. Catalog values the
  simulator draws from a fixed box use that box, edges included: inclination error 1 to 10 deg, relative
  distance error as in the simulator. (SPARC rounds: 36 galaxies sit at exactly 10.0 deg and 16 at exactly
  1.0 deg, on the box edges, which a finite train sample never hits exactly.) Inclination: below 25 deg
  (the simulator's lower edge) is flagged; 89 to 90 deg is not, since sin(i) differs by under 0.02%.
  Checked on the catalog only: all 175 galaxies lie inside every range except 7 by inclination
  (15 to 24 deg).
  Per-galaxy call: core if P(gamma < 0.5) >= 0.95, cusp if P(gamma > 0.8) >= 0.95, otherwise undecided;
  P(core) and P(cusp) are reported for every galaxy. Constrained (section 10): S >= 0.75.
- Checks: posterior predictive reproduces the observed curve; gamma and the cusp / core call agree with our
  MCMC fits (NFW, Burkert, gNFW, GP; agreement rate, disagreements listed with reasons); inner slopes and
  disk M/L compared with Hayashi et al. 2026 (PASJ 78, 745, doi 10.1093/pasj/psag016; 115 SPARC galaxies),
  the most recent peer-reviewed free-slope analysis of SPARC; M/L fixed vs free; data-sufficiency (section 10).
- Baseline priors on SPARC (written 2026-12-08, before any baseline run on SPARC): our priors (the network's,
  M/L 0.2 dex) for NFW, Burkert, gNFW and GP, halo priors our flat box in log rho, log r_s.
- Hayashi comparison, exact definition (written 2026-12-08, before any network or baseline posterior on
  SPARC was looked at). Their gamma is the asymptotic slope (r -> 0) of a generalized Hernquist profile, not
  the slope at 0.5 kpc, so the numbers are not compared directly. From their Table A.1 (per-galaxy medians,
  read from the arXiv source) their slope at 0.5 kpc is gamma + (beta - gamma) x^alpha / (1 + x^alpha),
  x = 0.5 kpc / b_halo (in the disk plane, where their flattened radius equals R). They publish medians, not
  posteriors, so this is the slope of the median profile, a point value. Reported on the galaxies in both
  samples, for the network and for our gNFW MCMC (the free-slope fit closest to theirs): whether that value
  and their disk M/L median lie inside our 68 / 95% intervals, the rate of opposite calls (our call core
  while their value is above 0.8, or the reverse), and the list of such galaxies. Their priors differ from ours
  (M/L lognormal 0.1 dex, flat gamma in [0, 2], at least 9 points), which is stated next to the result.
- Population-level comparison with published 2025+ SPARC studies (written 2026-12-08, before any SPARC
  posterior). Eligible: peer-reviewed, 2025 or later, SPARC rotation curves, an inner-slope or cusp / core
  result. Checked on Crossref the same day:
  - Hayashi et al. 2026 (PASJ 78, 745): per galaxy (above), and their trend of cores with galaxy mass against
    our P(core) against stellar mass.
  - Williams, Hjorth & Skillman 2025 (JCAP 08, 052, doi 10.1088/1475-7516/2025/08/052): 96 galaxies
    (last velocity below about 200 km/s, curve spanning a decade in radius), 56 cored by their log-slope
    threshold. No per-galaxy slopes are published and M/L, distance and inclination are not marginalized, so
    only the fraction is compared: our fraction of core calls among galaxies meeting their selection, with the
    differences in definition stated. Qualitative agreement only, no pass / fail.
  Not used: preprints without a published version (Shinozaki et al. 2026, arXiv 2601.13868; Da Silva 2026,
  arXiv 2610.05871) and pre-2025 analyses (Li et al. 2020; Khelashvili et al. 2023), per the literature rule.
- Population result: P(core) against stellar mass, using only galaxies the data constrain.
- Convergence on SPARC: the test-split rule of 5.2 applies unchanged (all galaxies in the tables, converged-only
  next to them, 150000-step rerun of the unconverged if a conclusion changes). Written 2026-12-08 after the
  SPARC baseline run finished (gNFW converged 89%) and before any comparison with the network.

### 8.1 Real galaxies beyond SPARC (priority 2, if the data qualify)

A dataset qualifies only if it gives, per radius, the observed velocity with errors and the gas, disk and
bulge contributions, plus distance and inclination with errors. Candidates:
- LITTLE THINGS (Oh et al. 2015, arXiv 1502.01281): 26 dwarfs with high-resolution inner curves, the
  most informative for cusp vs core. Their published inner slopes (mean -0.32 +- 0.24) give a direct comparison.
- GHASP (Korsaga et al. 2018, 2019): about 100 galaxies with H-alpha inner curves and WISE photometry.
- BIG-SPARC (Haubner et al. 2024, arXiv 2411.13329): about 4000 galaxies announced, used if released.

Check on 2026-12-07: no public dataset beyond SPARC has per-radius gas / disk / bulge curves.
- LITTLE THINGS on VizieR (J/AJ/149/180) gives radius, velocity and error only; the mass models of
  Oh et al. 2015 are not released as per-radius tables.
- The unified corpora of Flynn (arXiv 2604.13489, 438 galaxies; arXiv 2605.22163, 122 dwarfs) add THINGS,
  LITTLE THINGS, WALLABY DR2, LVHIS and VLA-ANGST, but state that only the SPARC entries carry baryonic
  decompositions, and only SPARC has distance and inclination errors.
- BIG-SPARC has no public release yet.
So SPARC (175) is the real-data test. Building our own mass models for LITTLE THINGS (gas from HI maps, stars
from Spitzer 3.6 micron images) is possible but is a separate astrophysics project; it is not planned.
Revisit if BIG-SPARC is released.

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
- Feasibility check (2026-12-07, from the DR1 / DR2 papers; table values to be verified on the files):
  hydro dwarfs below M200 ~ 3e11 Msun: m09, m10q, m10v (DM softening 14 pc), m11b, m11q (20 to 26 pc),
  m11i, m11e, m11h (40 pc). One z=0 snapshot is about 1 to 25 GB. Dark-matter-only twins exist for m10q,
  m10v, m11e, m11h, m11i, m11q (not m09, m11b); m10q and m10v twins have 8x coarser mass resolution.
  Rockstar halo catalogs give halo centres. No precomputed density profiles are released.
- Fixed selection rule: stellar mass inside the training range of the simulator (luminosity 1e7 to 5e11
  Lsun at 3.6 micron, so roughly M* >= 5e6 Msun), and the Power radius below 0.5 kpc, computed by us from the
  particles. This leaves at most m10q (borderline in M*), m11b, m11q, m11i, m11e, m11h: about 5 galaxies,
  reported one by one. m09 and m10v are fainter than any training galaxy and would be out of distribution.
- Dark-matter-only twins are not network inputs (no baryons); their profiles show how much each hydro halo
  was changed by baryonic physics, i.e. whether the hydro truth is a core because of feedback.
- Processing runs remotely (Kaggle CPU): download, compute profiles, keep only the radial profiles.
  Reading HDF5 needs h5py, a new dependency to be approved by the user before this step.
- Truth: gamma(0.5 kpc) from the dark matter particle density profile.
- Mock observations: circular velocity of dark matter, gas and stars from spherical enclosed masses,
  then our observation model (radii, errors, catalog distance and inclination errors), 100 noise
  realizations per galaxy.
- Reported per galaxy, since realizations of one galaxy are not independent.
- Limitations stated with the result: spherical baryon curves instead of thin-disk ones, no real gas
  kinematics, few galaxies.

**Exact definitions (written 2026-12-09, after the user approved h5py, before any FIRE-2 file was downloaded).**
- Data: the public FIRE-2 core release, z = 0 snapshot (600), plain HTTPS from
  users.flatironinstitute.org/~mgrudic/fire2_public_release/core/ (checked: m11i 0.95 GB, m11e 2.1 GB,
  m11h 2.9 GB, m11d 3.0 GB, m11b 3.3 GB single files; m10q and m11q split into chunks). Units from the release
  paper: coordinates comoving kpc/h, masses 1e10 Msun/h, h per simulation from the header (HubbleParam).
- Candidates: m10q, m11b, m11d, m11e, m11h, m11i, m11q. m09 and m10v are excluded before download (stellar
  mass far below the training range, as stated above). The rule below decides the rest from the particles.
- Centre: iterative shrinking spheres on star particles, as the release paper recommends (start from all stars,
  shrink the radius by half each step down to 0.05 kpc, keep at least 100 stars). The same on dark matter gives
  the dark-matter centre; the offset is reported.
- Selection, from the particles: stellar mass within 20 kpc inside the training range, 5e6 to 2.5e11 Msun
  (luminosity 1e7 to 5e11 Lsun at M/L 0.5), and Power et al. (2003) radius below 0.5 kpc. Power radius: the
  smallest radius where (sqrt(200) / 8) N(<r) / ln N(<r) (rho_mean(<r) / rho_crit)^(-1/2) >= 1, with N the
  high-resolution dark matter particle count and rho_mean the mean enclosed density of all matter
  (conservative), rho_crit = 277.5 h^2 Msun / kpc^3. Low-resolution dark matter within 20 kpc is reported.
- Truth: gamma(0.5 kpc) as the slope of a weighted least-squares fit of ln rho against ln r over 8 logarithmic
  shells of high-resolution dark matter between 0.35 and 0.7 kpc around the stellar centre, Poisson weights;
  error from 200 bootstrap resamples of the particles. The same fit around the dark-matter centre is reported;
  if the two differ by more than the bootstrap error, the galaxy's truth is called uncertain and that is stated.
- Mock curves: circular velocities v^2 = G M(<r) / r from spherical enclosed masses of dark matter (high- and
  low-resolution), stars and **all** gas, so the decomposition is exact and the test isolates the dark matter
  inference (an observer sees only HI; that is a stated limitation). The gas input curve is the same all-gas
  curve; stars enter as a disk curve at M/L = 1 using a true M/L drawn from the simulator's prior per
  realization; no bulge. Disk scale length = 3D stellar half-mass radius / 1.678. Then exactly the simulator's
  observation model (nuisances, radii, errors, noise; no systematics), 100 realizations per galaxy, seed 0.
  The mock builder is checked by a test: fed a simulated galaxy's own halo and baryons with its own nuisances, it
  must reproduce the simulator's forward model to round-off.
- Inference: the final ensemble (3 seeds, 334 draws each). Per galaxy reported: the truth with its error, the
  fraction of realizations whose 68 / 95% interval contains the truth, median P(core) and P(cusp), the calls,
  the SPARC out-of-distribution flags of the mocks, and quick Laplace NFW and Burkert fits on the same mocks.
  For galaxies with a dark-matter-only twin: the twin's slope at 0.5 kpc with the same estimator (did feedback
  flatten the centre?).
- Claims are per galaxy ("in k of N galaxies"), no pooled statistics. Cut-off: if results are not in by the end
  of 2026-12-10, FIRE-2 becomes a stated limitation (section 16).

**Outcome (2026-12-09, Kaggle CPU, 100 mocks per galaxy).** Selected by the rule: m10q, m11b, m11q. Excluded:
m11d, m11e, m11h, m11i (power radius 0.94 to 1.32 kpc; their 0.5 kpc slopes are unresolved, e.g. m11i 1.11 around the
stars against 0.09 around the dark matter). Per selected galaxy (truth, then the network, then the fits):
- m10q, truth 0.99 +- 0.01 (cusp): network median 0.83, truth inside 68 / 95% in 56 / 90 of 100 mocks, calls 99
  undecided, 1 cusp, 0 wrong; NFW always cusp but its 95% interval never contains the truth; Burkert wrong (core) in 7.
- m11b, truth 1.05 +- 0.06 (cusp): network median 0.88, 53 / 89, 99 undecided, 1 cusp, 0 wrong; NFW always cusp,
  95% interval contains the truth in 31; Burkert wrong (core) in 73.
- m11q, truth 0.24 +- 0.05 (core): network median 0.35, 82 / 100, 9 core, 91 undecided, 0 wrong; NFW wrong (cusp) in
  all 100; Burkert core in 98. Its dark-matter-only twin has slope 1.11 +- 0.03 (power radius 0.32 kpc): feedback
  turned a cusp into a core, and the network recovers the core without being told.
- None of the 300 mock curves is out of distribution by the SPARC flags.
Reading: in 3 of 3 galaxies the network is never confidently wrong; each fixed-shape fit is confidently wrong on one
class. For the two cusps the network's slopes are about 0.15 low and 95% coverage is about 0.90, mildly overconfident.
Twins of the selected m10q and m11b: none available at this resolution (m10q's twin is a 64 GB run; m11b has none).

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
- test_shift_cores and test_shift_cusps: only the cored families (Burkert, pseudo-isothermal, coreNFW) and
  only the cuspy families (NFW, Einasto). This shifts the family mix, not the class labels: cores smaller than
  0.5 kpc still count as cusps at 0.5 kpc (44% of test_shift_cores galaxies are labeled core, 41% cusp).

## 12. Seeds

The final configuration is trained with 3 seeds. The **final model is the ensemble of the 3 seeds**: its
posterior pools an equal number of samples from each seed (decided on 2026-12-07, before model selection,
because pooling seeds is a known way to improve calibration and robustness at no extra training cost).
Headline numbers are from the ensemble with bootstrap intervals. Each single seed is also reported, with the
seed mean and standard deviation, so the effect of pooling is visible.

## 13. Exact-posterior check

Promoted on 2026-12-08 from "done last, cut first" to a priority, before it was run: it is the direct test
of whether the network's advantage over the baselines is correct inference or only its prior.

Design corrected on 2026-12-08, before any of it was run (section 15). The first version used an
unconditional prior over theta, but in the simulator theta is not independent of the rest of the galaxy:
the halo prior depends on stellar mass and disk size, the quoted errors are set from the true curve, and the
radii and catalog baryon curves scale with the distance factor. The network learns p(theta | all inputs), so
the reference must be the same posterior.
- Reference posterior, on the first 200 galaxies of the clean test split:
  log p(theta | data) = log q(theta | data without v_obs) + log N(v_obs; model_curve(theta), e_v_obs) + const.
  This is Bayes' rule for the simulator: v_obs is drawn last, the noiseless curve plus Gaussian noise with the
  quoted errors, so given theta and the rest it carries only this likelihood, which is exact. (The simulator
  also drops galaxies with any v_obs above 450 km/s; among the 200 galaxies the fastest point is 409 km/s,
  over 10 errors below the cut, so the truncation of the likelihood is negligible.) The likelihood runs on the
  GPU through a torch port of the forward model, equal to the numpy version to round-off (tests/test_exact.py).
- q: the selected encoder with a neural spline flow head (exact, fast log density), trained like the selected
  model (500k, 60 epochs, seed 0) with v_obs hidden: its token column is zero and the velocity scale comes
  from the baryon curves (configs/experiments/prior_no_vobs_nsf.json).
- Check of q (classifier two-sample test): on 20000 val galaxies, a classifier sees theta with q's summary of
  the galaxy and simple catalog features computed without q (point count, first and last radius, largest disk,
  gas and bulge velocities, median error, inclination and distance errors), for true theta against a draw from
  q. q is accepted if held-out accuracy is at most 0.55.
- Sampling: the batched ensemble sampler of 5.2 with 64 walkers, two independent runs per galaxy, one started
  at a draw from q (far from the posterior), one at the network's posterior median. A galaxy's reference is
  accepted only if the two runs agree: KS distance on gamma(0.5 kpc) below 0.1. Others are counted and reported
  as multimodal or unconverged, not dropped silently.
- Comparison on accepted galaxies: KS distance between the network ensemble and the reference on
  gamma(0.5 kpc) (median and 90th percentile over galaxies), 68 / 95% coverage of the true slope by each, and
  the Pareto k of importance weights reference / network on the network's own draws (PSIS): k below 0.7 means
  the network posterior covers the reference; the fraction of galaxies above 0.7 is reported.
- Outcome rule: the network's advantage over the baselines is attributed to correct inference, not only its
  prior, if the median KS distance is below 0.1 and at least 80% of accepted galaxies have k below 0.7.
  Otherwise the gap is reported as it is.

**Outcome of the first run (2026-12-09, Kaggle T4, test fingerprint 36894243933838ce, ensemble hashes checked).**
q trained 60 epochs and was still improving at the end (val loss -13.5 to -14.8 over the last 10 epochs). The
classifier test rejected it (accuracy 0.620 > 0.55). The reference sampler converged for 1 to 9% of galaxies per
block within 60000 steps; 7 of 200 were accepted. Under the rules above the check is **inconclusive**: no valid
reference exists, which says nothing about the network.

**Second attempt planned, then dropped before it ran (2026-12-09).** Continuing q's training was tested first on a
small set: its loss went from -15.0 to +13.5 within one epoch even with a warm-up, so restarting the optimizer
throws q off its solution and the late improvement of the first run came from the learning rate falling to
zero, not from too few epochs. Importance weights on 3 galaxies were also extremely uneven (effective sample
size about 2 of 60). The reference-posterior route needs a second learned model and 13-D sampling, the two parts
that failed, so it is replaced (section 15).

**Final design: classifier two-sample test of the joint (written 2026-12-09, before it was run).**
If the network's posterior equals the true posterior, pairs (theta from the network given x, x) have exactly the
distribution of the simulator's pairs (true theta, x), so no classifier can tell them apart (Lopez-Paz and Oquab
2017; Linhart et al. 2023). No reference posterior, no helper model, no MCMC.
- Data (amended before the run): the full test split (20000 galaxies), which no choice ever used; the full val
  split is not used for the network tests because each seed's saved checkpoint was the epoch with the best loss on
  it. Null control: true parameters of the full val split against those of the full test split. Both regenerated,
  fingerprints printed.
- Network draws: per galaxy, 7 draws from each seed (21); one of them, chosen at random, is the network's draw (an
  equal-mixture draw of the ensemble).
- Features of x, computed without the network: catalog inclination and its error, relative distance error, log
  number of points, log first and last radius, log max |v_obs|, and v_obs, its error and the gas, disk and bulge
  curves divided by max |v_obs|, linearly interpolated at 8 radii (0.25, 0.5, 1, 2, 4, 8, 16, 32 kpc), each with
  a flag for whether the radius lies inside the observed range (0 outside).
- Each accuracy is the mean of 3 classifier runs with different seeds and splits (amended before the run, to remove
  the luck of one initialisation and split; the chance band below is that of a single run, so slightly conservative).
- Tests (the classifier of the q check: MLP 2 x 128, 20 epochs; half of the galaxies held out, both rows of a
  galaxy on the same side, since a galaxy seen in training would otherwise push the classifier below chance on
  its other row; found and fixed in a small local check before the run):
  1. joint: (all 13 parameters standardized, features), network against truth;
  2. slope: (gamma(0.5 kpc), features), network against truth;
  3. positive control: as 1 and 2 with the network draw pulled 30% toward the galaxy's posterior median (an
     overconfident posterior, about the size of the known failure under non-circular motions);
  4. null control: (true theta, features) of val against those of the test split.
- Features of the slope test also include the network's posterior median and 68% half-width of gamma(0.5 kpc)
  (functions of x, the same for both rows of a galaxy, so the hypothesis tested is unchanged).
- Rule (amended 2026-12-09 before the run, see below): sigma = sqrt(0.25 / held-out rows); chance is 0.5 +- 3 sigma
  (0.489 to 0.511 at 20000 rows). The test is valid if both positive controls exceed 0.5 + 3 sigma and the null
  control lies within 0.5 +- 3 sigma; otherwise it is reported as uninformative. For the joint and the slope test:
  category 1, indistinguishable from the true posterior (at most 0.5 + 3 sigma); category 2, detectably different
  but closer to the truth than a 30% overconfident posterior (above 0.5 + 3 sigma, below that test's positive
  control); category 3, as far off as a 30% overconfident posterior or further. The network's advantage is
  attributed to correct inference if both tests are in category 1 (stated as indistinguishable) or in categories 1
  and 2 (stated as close to, not equal to, the true posterior).
- Amendment, disclosed: the first version of this rule (pass at most 0.55, power at least 0.60, null at most 0.53)
  was replaced before the real run. A local pilot computed **only the controls** (2000 small-val galaxies; the
  network's own tests were not computed): joint positive control 0.608, slope positive control 0.525 (0.536 with
  the median and width features), null 0.484. The best possible accuracy for a single number shrunk by 30% is
  0.585 (overlap of the two distributions), so the 0.60 power bar could never be met by the slope test.
- Disclosure: the first-run results above (q rejected, 7 of 200 accepted, PSIS k of the rejected q) were seen
  before this design; none of them involves this test or its data.

**Outcome of the joint test (2026-12-09, Kaggle T4, ensemble hashes checked, full test split 20000 galaxies,
fingerprint 8c8679002a6b636b; null split full val, f88431fca1eaeff5).** Mean held-out accuracy of 3 classifier runs:
joint 0.502, slope 0.504; positive controls 0.678 (joint) and 0.574 (slope, near its ceiling of 0.585); null control
0.503; chance band 0.489 to 0.511. The test is valid (both controls detected, null within chance) and both network
tests fall in category 1: **the network's posterior is indistinguishable from the true posterior** of the simulator,
for all 13 parameters jointly and for gamma(0.5 kpc), at a sensitivity that detects a 30% overconfidence easily.

## 14. Targets and compute

Targets (from 2026-12-06), on test, for the selected model:
- coverage within 3 points of 68 / 95 on every split, SBC and TARP clean
- gamma(0.5 kpc) RMSE below the best baseline
- AUC above gNFW, accuracy above 80%
- confidently wrong below 1%
- DC14 AUC clearly above 0.5 with nominal coverage

The targets were set against the Laplace baselines. They are now evaluated against the MCMC and GP baselines,
which are stronger. Targets that are missed are reported as missed, with a reason.

Compute (fixed before the test runs, recorded 2026-12-08): N = 500 galaxies per test split for every baseline,
60000 steps per MCMC chain, 1000 posterior draws per galaxy for every method, 50 galaxies x 3 repeats for
dynesty, all 175 SPARC galaxies once per method. FIRE-2 (section 9): h5py approved 2026-12-09.
"SBC and TARP clean" is read as: every SBC KS distance below the Bonferroni 5% critical value for the
number of quantities tested, and TARP area below 0.02. Scored on the ensemble (section 12).

Outcome on the ensemble (2026-12-08, outputs/runs/ensemble_fm, small test splits, 2000 galaxies each):
- test: slope coverage 0.694 / 0.952, RMSE 0.298, AUC 0.935, confidently wrong 0.0%, TARP 0.010: met.
  SBC worst KS 0.043 (gamma at 2 kpc) against the Bonferroni limit 0.041 for 21 quantities: missed narrowly.
- test_dc14: slope 0.671 / 0.958 and AUC 0.950 (met), but SBC on the slope knots fails (0.37): the profile
  away from 0.5 kpc is miscalibrated for an unseen family. Claims about unseen families are therefore made for
  gamma(0.5 kpc) only, never for the full profile (written before the analysis).
- test_inner_bias 0.634 / 0.914 and test_noncircular 0.574 / 0.855 (confidently wrong 1.0%): coverage target
  missed on both, the known weakness (4.1).
- prior shift (11): slope coverage within 3 points for M/L, halo mass, errors and cores only; cusps only
  over-covers (0.794 / 0.986), never overconfident.
- Baseline comparisons use the first 500 galaxies of each split, the galaxies the baselines were run on
  (section 5); the network's 2000-galaxy numbers are reported separately (written before the analysis).

Outcome of the analysis (2026-12-08, outputs/tables, first 500 galaxies per split, bootstrap 95% intervals):
- Main comparison (main_comparison.csv, paired.csv): the ensemble is significantly better than every baseline
  on test, test_exact, test_inner_bias and test_noncircular in coverage and RMSE. On test_dc14 it is better in
  95% coverage and RMSE, while 68% coverage (-0.022, interval -0.070 to +0.028) and AUC against gNFW are not
  significantly different: DC14 halos are close to the gNFW shape.
- Overconfidence decomposition (overconfidence.csv), slope coverage at 68%: NFW 0.18 / 0.17 / 0.23 and Burkert
  0.20 / 0.21 / 0.29 across steps 1 / 2 / 3, confidently wrong 25 to 30% throughout, so the shape assumption
  dominates; gNFW 0.36 / 0.50 / 0.55, so the Laplace approximation is its largest source, then the shape (0.55
  to the network's 0.70), then the nuisances. Fixing M/L lowers coverage for every profile (by 0.04 to 0.06).
- GP by inner data (gp_inner_split.csv), test: with a point inside 0.5 kpc 0.64 / 0.93, without 0.41 / 0.85;
  the ensemble 0.71 / 0.96 and 0.69 / 0.95.
- Data sufficiency (data_sufficiency*.csv): 46% of test galaxies constrained; 92% in the cell with inner data
  and low baryon fraction, 10 to 17% when the first point is beyond about 1.2 kpc; coverage 0.66 to 0.77 in
  almost every cell. On SPARC the map predicts 52 constrained unflagged galaxies, the ensemble constrains 53.
- SPARC (sparc_*.csv, sparc_summary.json), 119 unflagged science galaxies: ensemble 11 core, 0 cusp, 108
  undecided; none of the 11 survives the sensitivity model, so all depend on the circular-orbit assumption.
  No opposite calls against gNFW or Burkert, 3 against the GP, 11 against NFW (all cusp by construction).
  Hayashi et al.: 0 opposite calls; their slope at 0.5 kpc inside our 95% interval for 95% of 81 unflagged
  shared galaxies and for all 33 constrained ones (gNFW: 85% and 76%). Williams et al. selection: 14% of
  galaxies called core, 92% of the decided ones, against their 58% with no undecided class. P(core) by
  stellar-mass tercile 0.63 (0.44 to 0.80), 0.57 (0.41 to 0.72), 0.85 (0.74 to 0.93): suggestive only.

Outcome of 4.1(c) and section 7 (2026-12-08, Kaggle interactive GPU, fingerprints and checkpoint hashes checked):
- 4.1(c), the ensemble on val: reliable up to the same non-circular strength 0.025 as seed 0; the flag again does
  not work (unflagged val_noncircular 0.582 / 0.887); coverage per strength quartile 0.02 to 0.03 better than seed 0.
- Section 7 (b), M/L wrongly fixed, paired on the 2000 test galaxies: coverage -0.039 [-0.054, -0.024] and
  -0.032 [-0.042, -0.023], RMSE +0.017 [+0.009, +0.024], AUC -0.006 [-0.011, -0.001], all significant.
- Section 7 (a), M/L known (test_fixed_ml) against M/L free (test), unpaired: slope posterior 9% narrower, RMSE
  -0.019 [-0.035, -0.001] significant, coverage and AUC not significantly different. All-parameter coverage
  excludes the two M/L dimensions (0.684 at 68% on test_fixed_ml).

## 15. Deviations log

| date | change | reason |
|---|---|---|
| 2026-12-07 | MCMC halo amplitude sampled as log v^2 / (4 pi G) at the outermost radius instead of log rho | rho and r_s are strongly degenerate and chains mixed slowly. exact change of variables (Jacobian 1), the flat (log rho, log r_s) prior box is unchanged |
| 2026-12-07 | 5.2 run with a batched affine-invariant sampler (the emcee stretch move, vectorized over galaxies), 32 walkers; emcee with 200 walkers (Li et al.) kept as the reference on val galaxies | emcee per galaxy took 20 to 170 s, mostly python overhead; batched is about 12x faster with the same answers on the first val galaxies. accepted only if scripts/validate_mcmc.py passes (calibration on mocks and agreement with emcee and dynesty) |
| 2026-12-07 | bulge M/L is a parameter for every galaxy; without a bulge it only follows its prior | one parameter layout for the batch; it has no effect on the curve, so other marginals are unchanged |
| 2026-12-07 | final model is a continuous normalizing flow trained by flow matching, not the discrete normalizing flow (NSF) named in the proposal | the selection rule of section 4, written before the results, picked it on val: best RMSE and AUC within the coverage window. it is still a normalizing flow (continuous time) over the same 13-D theta, so the promised joint posterior is delivered; the NSF models stay in every table as the comparison |
| 2026-12-07 | GP (5.4) also requires gamma(0.5 kpc) >= 0, and rejects unphysical draws as whole joint draws instead of redrawing the curve | physics: for a spherical halo with isotropic or radially biased orbits the density cannot rise outward (Eddington; An & Evans 2006 at the centre), and every other method already has gamma >= 0 through its profile family, so without it the GP alone could return impossible slopes. statistics: redrawing only the curve kept hyperparameters at full weight that mostly give unphysical curves, a biased posterior. decided after a 32-galaxy val sanity run (slopes from -2.6 to 6.5), before any GP result on test |
| 2026-12-08 | no comparison with the Li et al. 2020 halo catalog; Hayashi et al. 2026 is the external comparison, and the SPARC baselines use the network's priors only | the instructor asks for 2025+ peer-reviewed literature. Li et al. 2020 is released only as raw chains; its role as a check of our MCMC code is already covered by the 500-mock calibration and the agreement with emcee and dynesty (5.2). "agrees with formula fits" (proposal) is our own NFW, Burkert and gNFW fits on SPARC. decided before any SPARC fit was run |
| 2026-12-08 | exact-posterior check (13): conditional prior q(theta | data without v_obs) instead of an unconditional prior; two emcee runs from different starts instead of emcee against dynesty; PSIS k added | the simulator's theta depends on baryons, errors and radii, so an unconditional prior gives a different posterior from the one the network learns; a neural prior inside 13-D nested sampling would take days; PSIS is the standard check that one posterior covers another. decided before any part was run |
| 2026-12-09 | exact-posterior check (13) replaced by a classifier two-sample test of the joint (network draws against true parameters, with positive and null controls) | the reference-posterior design failed twice at its helper model (q rejected; continued training destabilized it) and its 13-D sampling (1 to 9% converged); the joint test checks the network directly against the simulator, needs no helper model or MCMC, and is a standard calibration test in simulation-based inference. first-run results were seen before this choice (disclosed in section 13) |

## 16. Limitations and out of scope (stated in the paper)

- Newtonian gravity with dark matter is assumed; modified gravity (e.g. MOND) is not tested.
- Spherical halo and circular orbits in the simulator; non-circular motions are tested (test_noncircular)
  and remain the weakest case. Non-equilibrium gas motions are strongest in the inner few kpc
  (Dado et al. 2026, MNRAS), exactly where the slope is measured.
- No pressure-support (asymmetric drift) correction, shared with most SPARC curves.
- The prior shapes the inner slope where data are weak; quantified by the data-sufficiency map (10) and
  the prior-shift sets (11), not removed.
- Real data limited to SPARC: no other public sample has per-radius baryonic curves (8.1).
- The GP baseline enforces positive, non-increasing density only at 0.5 kpc, not a monotone profile at all radii;
  tangentially biased orbits, which could allow a rising density, are excluded like in every other method.
- The GP baseline is one design (zero-mean squared exponential in ln r); other kernels or a power-law mean
  could extrapolate inward differently and are not explored. Its weakness without inner data is reported,
  not fixed (5.4).
- FIRE-2 mock curves use spherical baryon contributions and no gas kinematics.
