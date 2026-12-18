# Confirmatory protocol (written 2026-12-16, before any South Australian result exists)

Purpose: fix claims, datasets, procedures and decision rules in advance, so that the confirmatory results cannot be
tuned to the outcome. Everything below was derived from the exploratory (pilot) work on TZcase, four BC assessment
reports and synthetic fields. The South Australian (SARIG) datasets were only inventoried (sample counts, hole counts,
operators) when this file was written; no grade distribution, ensemble or statistic had been computed on them.

## 1. Data

| Role | Datasets | Seeds |
|---|---|---|
| Exploratory (already seen) | TZcase graphite; BC GeoFile 2025-11 reports 36761, 37059, 37584, 38235 (Cu, Zn, Pb, Mo); synthetic null_matched and skew_1.8 | pilot seeds 77001000-99005000 |
| Re-estimation (same data, fresh seeds) | the same TZcase and BC datasets | 20261216000 + 1000*dataset_index + 10*pair |
| **Held-out confirmation** | SARIG projects Pasminco EL 2152, Challenger EL 4468, Southern Cross EL 2956, Oxiana EL 3056, Teck EL 3688, OZ Minerals EL 4903, Rex Minerals EL 3874 | 20261216500 + 1000*dataset_index + 10*pair |

SARIG variables: for each project, the (at most) two elements of {Cu, Pb, Zn, Au, U, Ag, Ni, Co, As, Mo} with the most
samples, provided there are >= 30 holes, >= 2,000 samples and >= 200 distinct values; units converted to ppm; values flagged
below detection kept at the detection limit and the share reported. A project failing these rules is dropped and reported.
Independent datasets are counted by project, not by element.

Preparation (as in the BC analysis): sample midpoint projected from the collar along azimuth and inclination (no downhole
survey), repeated determinations of one sample reduced to their maximum, holes with missing orientation dropped.

## 2. Procedure (identical for every dataset)

- Folds: whole holes withheld, grouped into pads (single-linkage clusters of collars within 50 m), 5 folds.
- Model: isotropic exponential covariance fitted to the normal-score semivariogram of each training set (as run_second_dataset.py).
- Ensembles: R = 10 independent pairs (A, B) per dataset, each of 800 realisations; nested sub-ensembles of n = 10, 25, 50, 100, 200, 400, 800.
- Occupancy threshold: grade quantile giving 0.615 above-threshold prevalence (not an economic threshold).
- Statistics per pair and n: rank agreement between A and B of the mean, occupancy, SD and 80%-width maps; Pearson agreement of the SD map;
  top-10% overlap of the highest-SD targets; noise and signal variances of the SD map; analytic (kriging-quadrature) maps and the
  delta-method reliability prediction r(n) = S/(S + N(n)), S = variance of the analytic SD map, N(n) = mean_i sigma_i^2 (kappa_i - 1)/(4n).
- Uncertainty: mean and 95% range over the 10 pairs (Monte Carlo); 95% interval from a pad-level bootstrap (2,000 resamples) for pair 0.
- Error ranking: Spearman of |ensemble-mean error| with the SD map, the mean map, distance to the nearest training sample and the local SD of
  the 12 nearest training grades; partial Spearman of SD given the mean.
- Targeting experiment: share of the 10% largest |errors| that fall in the 10% of targets flagged by each criterion (chance 0.10).

## 3. Hypotheses and decision rules (held-out SARIG datasets)

H1. At n = 100 the SD-map agreement is lower than the mean-map agreement and lower than the occupancy-map agreement in every dataset.
    Supported if it holds in >= 80% of SARIG datasets; refuted if it fails in more than 20%.
H2. At n = 100 the SD-map rank agreement is below 0.70 in >= 80% of SARIG datasets.
H3. The delta-method prediction of Pearson agreement has median absolute error <= 0.06 over SARIG datasets and n >= 25, and median
    absolute error <= 0.04 over the points with n / kappa > 3, where kappa is the median kurtosis of the analytic target law.
    For points with n / kappa <= 3 the prediction is optimistic (predicted > observed) in >= 60% of points.
H4. The analytic SD-error and mean-error rank correlations differ by <= 0.05 in >= 80% of SARIG datasets (spread adds nothing beyond the mean).
H5. The Spearman correlation across datasets (SARIG and BC pooled) between the noise-decay exponent and sample skewness is negative.
H6. In the targeting experiment the 10% highest-SD targets capture no larger a share of the largest errors than the mean-based or
    distance-based criteria (difference of capture shares within the bootstrap interval) in >= 80% of SARIG datasets.

Failures are reported as failures. Pre-specified changes are not allowed after the SARIG ensembles are run; any later change
is documented as a deviation with its reason and its effect on the results.

## 4. What the paper may claim

Only claims supported under section 3, with the exploratory results described as exploratory. A claim that rests on one
dataset or on correlated elements of one report is stated as such.

## 5. Implementation notes (added 2026-12-16 11:35 local, before any confirmatory ensemble was run; no hypothesis or threshold changed)

- Seeds inside a dataset are base + 97*pair + 10*fold (+500000 for ensemble B), not 10*pair as written in section 1; they remain distinct for every pair, fold and ensemble.
  Dataset bases: TZcase and BC re-estimation 20261216000 + 1000*index (TZcase index 0, then the 13 BC variables in the order of the run script);
  SARIG 20261300000 + 1000*index.
- The BC working set is the 13 variables already analysed (reports 36761, 37059, 37584, 38235); variables of one report share holes and are not independent.
- The code is pilot/confirm_run.py; smoke test used seed 1 and is not part of the analysis.

## 6. Log of deviations and post-hoc steps (added 2026-12-16 ~12:05 local)

- The re-estimation (TZcase + 13 BC variables) was run first and evaluated with pilot/evaluate_protocol.py. Result: H1, H2, H4, H5 supported; **H3 and H6 not supported as pre-specified** (see PILOT_FINDINGS_v2.md addendum 6).
  These two outcomes stand as they are; the hypotheses and thresholds are not changed.
- The JSON output was extended to store per-pair values (`pairs_raw`) so that pilot-based predictors can be assessed on a single pair. The run was repeated unchanged
  (same seeds) into results_confirm/reest2; results_confirm/reest holds the first run (aggregates only). Identical aggregates are checked.
- Anything computed after seeing these results (signal/noise decomposition, pilot-based rules, comparison of SD with mean for error capture) is **exploratory** and is labelled as such.
  The SARIG datasets have not been run at the time of writing; they will be evaluated against H1-H6 exactly as written in section 3.

## 7. Pre-run decisions for the SARIG data (added 2026-12-16 ~12:25 local; at this time no SARIG grade statistic, ensemble or hypothesis result existed - only sample/hole counts, unit and value-format inspection)

1. Holes without a collar elevation are dropped (instead of assuming z = 0); 20% of Rex Minerals EL 3874 holes lacked elevation.
2. Compute cap (replaces an earlier draft of this rule that kept random whole holes up to 12,000 samples and left some datasets with 11-19 holes; changed at 12:35 local after seeing hole counts only):
   a dataset with more than 25,000 eligible samples is thinned by keeping every k-th sample by depth within each hole, k = ceil(n / 25,000); all holes are kept.
   Eligibility (>= 30 holes, >= 2,000 samples, >= 200 distinct values; two elements with most samples) is applied to the full project data before thinning.
3. Southern Cross EL 2956 and any project/element failing eligibility are dropped and listed with the reason.
Hypotheses, thresholds and statistics in section 3 are unchanged.

## 8. Outcome log (2026-12-16 ~13:00 local)
SARIG held-out run completed with the code and protocol as of section 7. Results against H1-H6 as written: H1 10/11, H2 9/11, H3 not supported, H4 9/11, H5 supported (-0.94), H6 not supported (1/11). See PILOT_FINDINGS_v2.md addendum 7.
Post-hoc/exploratory analyses (pilot-based rules, mean-vs-SD error capture) are labelled as such and were conceived after the re-estimation results, not after the SARIG results.

## 9. Robustness predictions (written 2026-12-16 ~13:20 local, before the sensitivity and support runs)

Datasets (8, spanning the observed range): tzcase, bc_36761_Cu, bc_37584_Mo, bc_38235_Cu, sarig_Oxiana_EL3056_Au, sarig_OZ_EL4903_Au, sarig_Pasminco_EL2152_Au, sarig_Teck_EL3688_Co.
Design: 3 independent pairs of up to 400 realisations; fresh seeds 20261400000 + 100000*variant + 1000*dataset (variant 0 = fitted model, repeated at these settings).

R1 Covariance misspecification. Variants applied to the per-fold fitted model: range x0.5, range x2, nugget +0.2, nugget -0.2 (bounded to [0, 0.9]).
   Prediction: H1 (SD-map agreement below mean-map and occupancy-map agreement at n=100) holds in >= 80% of dataset x variant cells, and the ordering of datasets by SD-map agreement
   is preserved (Spearman >= 0.7 between each variant and the fitted model).
R2 Change of support. Composites formed by averaging k = 5 consecutive withheld samples of the same hole (arithmetic mean of simulated grades, per realisation).
   Prediction: SD-map agreement at n=100 is higher for composites than for points in >= 80% of datasets, and remains below the composite mean-map agreement in >= 80% of datasets.
R3 (descriptive, no threshold) Dependence of the SD-map agreement on n for composites vs points.

Results are reported whatever they are. A reproducibility index built from the analytic law (4 n CV_sd^2 / (kappa - 1)) reached Spearman 0.45 with SD-map agreement on the re-estimation data and is not pursued.
Analytic spread map vs 100-realisation SGS spread map as a flag for the largest errors: analytic higher in 11/14 (re-estimation) and 11/11 (SARIG); exploratory.

## 10. Outcome log for section 9 (2026-12-16 ~13:30 local)
R1 met (39/40 cells; ordering Spearman >= 0.86). R2 met (8/8 and 8/8). R3: SD agreement point -> composite at n=25/100/400: 0.38->0.50, 0.53->0.63, 0.65->0.79 (medians).

## 11. Second held-out SARIG batch (rule written 2026-12-16 ~14:00 local, before the chemistry was filtered for these projects)

Projects: the 25 projects with the most geochemical drill samples among those with >= 30 holes and >= 2,000 samples, excluding the 7 used in batch 1 (selected by sample and hole counts only; list: Dominion Mining EL 1971, Helix EL 2028,
Iluka EL 2900/3742/3638/5198, Dominion Gold Operations EL 2637 and EL 4468, Investigator EL 4228, OneSteel EL 4732/5828, OZ Minerals EL 4025/4283, Rex EL 5055, Heathgate EL 4387, Iron Road EL 3699, Sinosteel EL 3278, Grenfell EL 1827,
Adelaide Resources EL 4961, Aberfoyle EL 2508/2688, Havilah EL 3442, Minotaur EL 3056, Helix EL 2697, Hillgrove EL 3277).
Per project, only the single element with the most samples that passes the eligibility rules of section 1 (>= 30 holes, >= 2,000 samples, >= 200 distinct values; elements Cu, Pb, Zn, Au, U, Ag, Ni, Co, As, Mo) is analysed.
Same preparation, thinning (25,000 cap), fold, ensemble and statistics rules as section 2 and 7; seeds 20261700000 + 1000*index. H1, H2, H4, H5 are evaluated again exactly as written; H3 and H6 are reported as descriptive only (already shown not to hold).

## 12. Predictions for the variance-reduced estimators (written 2026-12-16 ~14:15 local, before any real-data run of src/rb_summaries.py)

Estimators: RB = Rao-Blackwellised summaries (src/rb_summaries.py; mean, above-threshold occupancy, SD by the law of total variance, Gauss-Hermite 24 nodes);
SM = spatial smoothing of the SD map by averaging each target with its 9 nearest withheld targets in the model-scaled space (k = 10, within a fold); RB+SM = both.
Raw = the usual ensemble summaries. Data: the 8 robustness datasets (section 9), 3 independent pairs, nested n = 25, 50, 100, 200, 400, fresh seeds 20261800000 + 1000*dataset.
Metric: rank agreement between independent ensembles A and B (as before).

M1 Mean and occupancy maps: RB at n = 100 has agreement >= raw agreement at n = 200, in >= 6/8 datasets for each of the two maps.
M2 SD map: RB at n = 100 has agreement >= raw at n = 200 in >= 5/8 datasets.
M3 SD map: RB+SM at n = 100 has agreement >= raw at n = 400 in >= 5/8 datasets.
M4 No bias: Spearman correlation between the RB and raw maps built from the same n = 400 realisations is >= 0.95 on average over datasets for each of the three maps, and the SM map correlates >= 0.9 with the raw SD map.
M5 Not at the expense of usefulness: the share of the largest 10% errors captured by the RB+SM SD map at n = 100 is not lower than that of the raw SD map at n = 100 by more than 0.02 (median over datasets).
Failure of any of M1-M5 is reported as such and the estimator is then described as ineffective for that summary.

Note added 2026-12-16 ~14:25, still before the registered run: M4 as written cannot be met for the SD map even by an unbiased estimator, because the raw n = 400 SD map is itself noisy (its agreement between independent ensembles is ~0.6-0.7, which caps its correlation with any other estimate at ~sqrt(0.65)).
M4 is kept and reported as written. A valid unbiasedness check is added, M4b: for each map, the rank correlation between the RB map from ensemble A and the raw map from ensemble B (n = 400) should equal the value implied by independent noise,
sqrt(agreement_RB x agreement_raw), within 0.05 on average over datasets. A shortfall larger than 0.05 would indicate bias (different estimand), not just noise.

## 13. Second simulation algorithm (written 2026-12-16 ~14:35 local, before any real-data run of src/kcs_sim.py)

Algorithm KCS (kriging-conditioned spectral simulation): unconditional Gaussian field with the same model (nugget + exponential) from random Fourier features (500 features, new frequencies and phases per realisation),
conditioned by simple kriging with the same data-only <= 20 neighbour sets as the analytic limit (Journel's residual method). It does not condition on previously simulated targets, so the marginal law at each target is N(kriging mean, kriging variance), i.e. the analytic limit.
Datasets: tzcase, bc_36761_Cu, bc_38235_Cu, sarig_Teck_EL3688_Co (the four smallest of the robustness set); 2 pairs, n up to 200; seeds 20261900000 + 1000*dataset.
S1 H1 holds (SD agreement below mean and occupancy agreement at n = 100) in >= 3/4 datasets, i.e. the main finding does not depend on SGS.
S2 Signal gap: for KCS the observed signal (cov of two SD maps at n = 200) is within 0.85-1.15 of the analytic signal (median over the 4 datasets); for SGS on the same datasets it is outside this range (observed 0.55-0.62 before).
S3 Delta-method prediction (analytic signal, kurtosis noise) for KCS: median absolute error of the Pearson agreement <= 0.06 over n >= 25 (SGS: 0.07-0.12).
S1-S3 failing is reported as failing; S2 failing means the signal-gap explanation is not supported.

## 14. 3-D block support (written 2026-12-16 ~14:50 local, before any block run)

Blocks: cubic cells of side = (fitted range of the fold's covariance)/4, anchored at the fold's withheld-target minimum; a block value is the arithmetic mean of the simulated (or observed) grades of all withheld samples in the cell; cells with fewer than 5 samples are ignored.
Same 8 datasets as section 9, 3 pairs, n up to 400, fresh seeds 20262000000 + 1000*dataset. Point and block summaries come from the same ensembles.
B1 SD-map agreement at n = 100 is higher for blocks than for points in >= 6/8 datasets.
B2 Block SD-map agreement stays below block mean-map agreement at n = 100 in >= 6/8 datasets.
Both are reported whatever the outcome. (The 1-D composite result of section 10 is kept as it was.)

## 15. Held-out test of the variance-reduced estimators on batch 2 (written 2026-12-16 ~15:30 local, before the batch 2 chemistry is prepared)
On every eligible batch 2 dataset (section 11), run the section 12 design (raw, RB, SM, RB+SM; 3 pairs; n up to 400; seeds 20262100000 + 1000*index).
Predictions: M1 (mean and occupancy, RB(100) >= raw(200)) in >= 80% of datasets for each map; M2 (SD, RB(100) >= raw(200)) in >= 80%; M3 (SD, RB+SM(100) >= raw(400)) in >= 80%; M5 (median capture difference RB+SM minus raw >= -0.02).
These are evaluated exactly as in section 12 (the 80% rule replaces the counts 6/8 and 5/8).

## 16. Batch 2 eligibility outcome (2026-12-16 ~15:45 local; only counts and eligibility computed, no ensemble yet)
14 of the 25 projects of section 11 had an eligible element (>= 30 holes, >= 2,000 samples, >= 200 distinct values among Cu, Pb, Zn, Au, U, Ag, Ni, Co, As, Mo): Adelaide EL 4961 (As), Dominion EL 2637 (Au), Dominion EL 4468 (Au), Grenfell EL 1827 (Au), Havilah EL 3442 (As), Helix EL 2028 (Ag), Helix EL 2697 (Au), Hillgrove EL 3277 (Cu), Investigator EL 4228 (Ag), OZ Minerals EL 4025 (As), OZ Minerals EL 4283 (Cu), OneSteel EL 4732 (Zn), OneSteel EL 5828 (Pb; 57% below detection), Rex EL 5055 (As).
The 11 others had no eligible element and are dropped (heavy-mineral, iron-ore and uranium projects among them). Thinning k = 1-2. Run: pilot/launch_batch2.py.

## 17. Outcome of batch 2 (sections 11, 15, 16), recorded 2026-12-16; 14 datasets from 14 distinct licence areas (10 companies), 10 pairs x 800 realisations, seeds 20261700000+ (ensembles) and 20262100000+ (RB design, 3 pairs, n <= 400)
Ensembles (evaluate_protocol.py): H1 12/14 = 0.86 (met; fails for Dominion EL2637 and Grenfell EL1827, both by small margins); H2 14/14 (met); H4 13/14 (met); H5 Spearman -0.85 (met). H3 not supported (median |error| 0.101; n/kappa > 3: 0.097) and H6 not supported (SD no better than the mean map and distance in 4/14) - both descriptive here, as for the other groups. Median agreement at n=100: mean map 0.60, occupancy 0.76, SD 0.39 (range 0.01-0.70).
Estimators (section 15): M1 14/14 (mean) and 14/14 (occupancy); M2 14/14; M3 14/14; M5 median capture RB+SM minus raw +0.045 (all met). The cross-check M4b met (-0.012, -0.015, -0.035). M4 (same-ensemble correlation >= 0.95) again not met (0.84, 0.90, 0.70), expected, see section 12.
Where nothing is reproducible: sarig_OZ_EL4283_Cu (all summaries ~0; fitted ranges 70-103 m with nugget 0.23-0.45, so not a pure-nugget model; the short range relative to the distance between withheld and training holes is the probable reason, not tested) and sarig_Adelaide_EL4961_As (mean-map agreement 0.30 at n=100, RB 0.48; fitted ranges 54-155 m, nugget 0.24-0.42). Rao-Blackwellising cannot fix a weak signal; M1-M3 pass there only because RB(100) >= raw(200) is trivially met when every number is small. Report these two cases explicitly.
Pooling: pilot/pooled_project_bootstrap.py now includes batch 2 and merges Challenger EL4468 and Dominion EL4468 (same licence area, overlapping extent, no shared holes or coordinates) into one cluster: 39 datasets, 19 clusters.
