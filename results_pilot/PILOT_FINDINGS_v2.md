# Pilot findings v2 (2026-12-16): corrections and real-data check

Data: pilot_synth_v3.json (dose-response, mixtures), pilot_synth_nreal{20,100,200,400}.json,
pilot_real_tzcase_grouped{,_n200,_n400}.json, pilot_real_tzcase_blocked.json. Copper not run (file absent).

## Correction
v1 said skewness explains the +0.08 gap between the Gaussian reference and the grade-ensemble reference.
Dose-response in sigma_ln (matched model, n_real=40): gap +0.090 (0.2), +0.085 (0.5), +0.077 (0.9),
+0.047 (1.3), +0.006 (1.8). It SHRINKS with skewness, so skewness is not the cause.

## What the gap is: forecast-ensemble size (n_real), 60 fields/cell, k=1
n_real        20     40     100    200    400
null gap    +0.107 +0.077 +0.046 +0.023 +0.004
skew0.2     +0.142 +0.090 +0.045 +0.026 +0.015
skew1.8     +0.036 +0.007 -0.022 -0.042 -0.061   (genuine skewness effect: opposite sign)
spread CV (null) 0.56 0.47 0.39 0.35 0.33 : estimated spread variation is inflated by sampling noise.
Real TZcase grouped (3 repeats): gauss-coher gap +0.055 (n=100), +0.034 (200), +0.018 (400);
observed 0.056-0.071; coherent/marginal reference 0.059-0.066 throughout (observed consistent).
Mechanism (plausible, NOT derived): the Gaussian reference treats the noisy ensemble sd as exact, so noise
in the spread counts as signal; a simple regression-dilution formula does not reproduce the size of the gap.

## What held
* Coherent and marginal references: size 0.01-0.09 for Spearman across all truth families incl. unmodelled
  mixtures (mixture_100: other statistics mildly liberal, 0.10-0.21 for pit_var/cov80); marg == coher
  (spatial dependence irrelevant) in every scenario and on TZcase.
* Gaussian reference size 0.18-0.80 for Spearman, 0.95-1.00 for other statistics (n_real=40).
* Lognormal moment-matched analytic reference FAILS (size 0.14-0.73; on TZcase ref 0.114 = Gaussian).
* Power of spread-error statistics against misspecification stays <=15% (v1/v2).
* TZcase buffered section-out (single repeat): Spearman -0.024 vs reference +0.031 (below all 100 pseudo),
  CRPS, z2, ss_slope flagged: the test does detect extrapolation failure on real data.
* Support: Gaussian reference's inside-95% rate rises with composite length (0.30 -> 0.86 null) but
  this also reflects ensemble-size effects; not yet separated.

## Open
No closed-form expectation yet. Copper not tested. Literature novelty unchecked beyond one pass
(prior art: Whitaker & Loughe 1998, Grimit & Mass 2007, Hopson 2014, Dirkson & Buehner 2025 on
ensemble-size effects in spread-error). Classical geostatistics already knows the proportional effect.

# Addendum (2026-12-16, later): new angles
Data: angles_tzcase_synth.json, pilot_synth_v4.json (n_real=100, 560 fields), pilot_real_tzcase_{grouped,blocked}_v4.json.

## A. Spread-map reproducibility (two independent ensembles of n realisations, same targets)
Rank agreement between the two spread maps, Spearman(sA, sB):
n_real           10    25    50    100   200   400
TZcase (real)   0.055 0.161 0.189 0.312 0.431 0.597
synthetic null 0.259 0.392 0.492 0.582 0.704 0.817
synthetic skew1.8 0.273 0.376 0.445 0.511 0.620 0.732
TZcase: spread CV falls 0.268 -> 0.079 with n; true spatial variation of spread is small, so at 100 realisations
the map is mostly Monte Carlo noise (rank agreement 0.31). Observed TZcase spread-error rho does not rise with n.

## B. Does spread rank errors beyond the grade map itself?
Synthetic (n_real=100): Spearman(mean,|e|) 0.349 vs Spearman(spread,|e|) 0.326 (null); partial spread|mean 0.05.
TZcase grouped: spread 0.054, mean 0.032, partial 0.045; TZcase blocked partial -0.041 (below reference 0.012).
pspear / mean_err have power <=10% against every misspecification: no detection benefit.

## C. Spread versus cheap predictors of |error| (TZcase, 3,355 assays, hole-bootstrap)
Spearman with |e|: spread 0.054, mean 0.032, distance to nearest training sample 0.020, local sd of 12 nearest
training grades 0.104. Differences vs spread: s-dist CI [-0.034, 0.098]; s-localsd CI [-0.106, 0.013];
s-mean CI [-0.044, 0.086]. Nothing separates; all weak; the local-sd heuristic is nominally best.

## Power with n_real=100 (coherent reference), unchanged conclusion
Spearman 2-8%, PIT variance up to 63% (range errors only), cov80 up to 58%.

## Caveats
Truth and engine share the Gaussian-copula family, so B reflects the proportional effect by construction.
Reliability depends on the true variation of spread: TZcase is a low-variation case.

# Addendum 2 (2026-12-16): which ensemble summaries are stable, how many realisations, analytic limit
Scripts: pilot/angle_analytic_limit.py, pilot/angle_paths.py. Data: angles_analytic_limit.json (TZcase + 5 fields each of
null_matched and skew_1.8; two independent ensembles A, B per fold; nested n by evenly spaced rows), angles_paths.json.
Occupancy = fraction of realisations above 3% TGC (a screening grade, not an economic cutoff); prevalence 0.615.
Seeds 99002000 / 99003000 are pilot seeds: final confirmatory runs need fresh seeds.

## 1. Rank agreement between two independent ensembles (TZcase, 3,355 withheld assays), n = 10 / 25 / 50 / 100 / 200 / 400
mean            0.45 0.62 0.71 0.80 0.86 0.91
occupancy       0.39 0.56 0.65 0.76 0.83 0.89
SD              0.05 0.13 0.23 0.35 0.44 0.60
80% width       0.03 0.12 0.19 0.29 0.40 0.56
Top-decile overlap of highest-SD targets (chance 0.10): 0.13 0.13 0.17 0.23 0.30 0.45
Top-decile overlap of highest-occupancy targets (random tie-breaks): 0.45 0.70 0.78 0.87 0.91 0.93
=> the mean and occupancy maps are stable at the usual 100 realisations; the spread map and the "most uncertain targets" are not.

## 2. Noise/signal rule (split-half): signal = cov(sA,sB), noise = mean var - signal
TZcase: signal 0.020-0.027 (flat in n); noise 0.314/0.133/0.066/0.034/0.018/0.009 => noise x n ~ 3.1-3.6 (about 1/n).
Pearson(sA,sB) predicted from a 25-realisation pilot, r(n) = S/(S + N25*25/n): max error 0.04 (TZcase), 0.04 (null synthetic),
0.11 (skew_1.8, optimistic at large n because noise falls slower than 1/n there). Log-scale version is no better.
Required n for Pearson 0.8 / 0.9 / 0.95 (pilot of 25-100): TZcase ~ 500-600 / 1100-1300 / 2400-2800;
null synthetic ~ 160-200 / 360-445 / 760-940; skew_1.8 ~ 260-385 / 590-870 / 1240-1830.
This is the Spearman-Brown logic applied to Monte Carlo ensembles; the formula is not new, its use here is.

## 3. Analytic (ensemble-free) limit at point support
Under the multi-Gaussian model the target law given the data is N(m, v) in score space (simple kriging), so mean, SD and
occupancy follow by quadrature (script: analytic_summaries). Agreement with the mean of two n=400 ensembles (Spearman):
TZcase SD 0.83, mean 0.96, occupancy 0.95; null synthetic SD 0.93; skew_1.8 SD 0.88.
Not exact: SGS also conditions on earlier simulated targets within a 20-neighbour search, so the analytic map is an
approximation of the SGS limit, not the same object. How much of the shortfall (0.83 vs ~0.93 expected if identical)
is neighbourhood versus noise has not been separated. Block support still needs simulation.
Analytic SD vs |error|: TZcase 0.070 (n=400 ensemble 0.054); synthetic 0.34 / 0.61 (null / skew), nearly equal to mean vs |error|.
Analytic SD vs analytic mean: TZcase 0.54; synthetic 0.92-0.94 (spread is nearly a function of the mean when the proportional effect dominates).
Spread CV: TZcase analytic 0.071 vs ensemble 0.080 at n=400: TZcase has very little real spatial variation in spread.

## 4. Number of visiting paths (n_real = 200, paths 5/20/100/200)
TZcase SD-map rank agreement 0.47/0.46/0.45/0.47; synthetic null 0.74/0.73/0.75/0.74; skew 0.65/0.65/0.66/0.65.
=> hypothesis (path sharing limits reproducibility) REFUTED; ensemble size alone drives it.

## 5. Prior art found (abstract-level only)
Geiger J (2018) Statistical process control in the evaluation of geostatistical simulations, Central European Geology 61, doi 10.1556/24.61.2018.04:
asks how many SGS/SIS realisations give a stable description (grid mean and variance). Yakovleva & Quevedo (2020) EAGE seismic inversion "How many realizations?"
doi 10.3997/2214-4609.202037035. So the question is not new; the new parts are ranking-level reproducibility of the spread map, the noise/signal rule with
a pilot-based n, the contrast across summaries, and the link to spread-error use.

## 6. Limits of this evidence
One real dataset (TZcase). Synthetic truth shares the engine's Gaussian-copula family. Copper file absent (not downloaded). 5 synthetic fields per scenario.
Support is point support only. n_real for real data up to 400 per ensemble.

# Addendum 3 (2026-12-16): second real dataset, open BC copper (BCGS GeoFile 2025-11, assessment report 36761)
Source: Fortin & Silva (2025), BCGS GeoFile 2025-11, https://cmscontent.nrs.gov.bc.ca/geoscience/PublicationCatalogue/GeoFile/BCGS_GF2025-11.zip
(78 MB zip, GeoPackage bcgs_ardh.gpkg; open government release; licence text not yet read - check before redistributing derived tables).
Prepared with calibration_study/prepare_bcgs.py (Cu ppm, unit_code 2): 6,607 samples, 58 holes, 27 pads, skewness 9.6, max 10,000 ppm.
Raw downloads and prepared CSVs are kept outside this package: re-fetch with the URL above.
Run: pilot/angle_second.py (pad-grouped 5-fold, per-fold fitted isotropic exponential, ranges 217-330 m, nugget 0.48-0.57,
threshold 119 ppm = same 0.61 above-threshold prevalence as TZcase, seed 99004000). Output: angles_second_copper.json.

## Rank agreement of two independent ensembles, n = 10/25/50/100/200/400
                 copper                               TZcase
mean        .33 .51 .64 .76 .85 .92          .45 .62 .71 .80 .86 .91
occupancy   .31 .49 .65 .78 .88 .93          .39 .56 .65 .76 .83 .89
SD          .19 .30 .39 .48 .57 .65          .05 .13 .23 .35 .44 .60
80% width   .24 .39 .53 .68 .80 .88          .03 .12 .19 .29 .40 .56
Top-10% SD overlap (chance .10): copper .16 .16 .17 .17 .20 .29; TZcase .13 .13 .17 .23 .30 .45.
Same ordering on both deposits: mean and occupancy stable, SD and its top decile not.
Copper has more real variation in spread (analytic CV 0.40 vs TZcase 0.07), hence higher SD agreement at small n.

## Spread versus mean on copper
Analytic SD vs analytic mean rank corr 0.98; SD vs |error| 0.44, mean vs |error| 0.43: spread-error correlation on copper is the proportional
effect (spread tracks the mean) and adds nothing beyond the mean. On TZcase both are ~0.
Ensemble SD vs |error| on copper falls with n (0.42 at n=10 to 0.34 at n=400); observed only, cause not investigated.

## The noise ~ 1/n rule is NOT general
Decay exponent of noise variance (1 = Monte Carlo 1/n): TZcase 0.98; null synthetic 0.82-0.92; skew_1.8 synthetic 0.58-0.75; copper 0.64.
Heavier-tailed grades decay more slowly; at n = 400 the SD of heavy-tailed back-transformed distributions seems still pre-asymptotic (not shown).
Pearson at n=400, observed vs 1/n rule from a 25-pilot vs exponent-fitted rule from 25 and 100 pilots:
TZcase .754 | .730 | .756 ; copper .602 | .770 | .505 ; null synthetic .880 | .909 | .860 ; skew_1.8 .771 | .861 | .694.
At n=200 the same ordering holds. In all four groups the observed value lies between the two rules: the 1/n rule is the optimistic bound and the
two-pilot exponent rule the pessimistic one. Tentative: 4 groups only, one deposit each for real data.
Required n for Pearson 0.8 on copper: >= 480 (optimistic) to ~2,600 (exponent extrapolation from n<=400; untested beyond 400).

## Open points
- Assessment report 36761 only; one deposit. Pad-grouped folds, point support.
- Prior submission's copper results used 100 realisations and the same data; no data are new, but the new analyses are.
- Licence of GeoFile 2025-11: not read; BC Open Government Licence is typical but unverified.
- Alternatives if more datasets are wanted (not downloaded): WA DMIRS company drillhole database (CC BY 4.0 per search result), NSW MinView drilling geochemistry, Qld exploration geochemistry.

# Addendum 4 (2026-12-16): 13 further real grade variables from four BC assessment reports (CORRECTS addendum 1-3 wording on "stable" mean maps)
Script: pilot/run_bc_batch.py (uses angle_second.py); output angles_bc_batch.json. Same GeoFile 2025-11 download, pad-grouped 5-fold,
per-fold fitted isotropic exponential, threshold = quantile giving 0.61 above-threshold prevalence, seeds 99005000+1000*i, n up to 400, two ensembles.
Datasets (report:element): 36761 Cu/Zn/Pb; 37059 Cu/Zn; 37584 Cu/Zn/Pb/Mo; 38235 Cu/Zn/Pb/Mo. Share of values below detection <=1.3% in all.
Elements of one report share holes: count 4 independent datasets (reports), 13 grade variables. Skewness 1.8-68.

## Result 1 (robust): the SD map is the least reproducible summary in every dataset
Rank agreement of two independent 100-realisation ensembles: SD < mean in 13/13 and SD < occupancy in 13/13.
SD agreement = 0.65 x mean agreement (median; range 0.56-0.90). Top-10% highest-SD targets overlap 0.09-0.51 (median ~0.21; chance 0.10).
SD agreement reaches >= 0.8 at n=400 in only 2 of 13 datasets.

## Result 2 (CORRECTION): the mean and occupancy maps are NOT reliably stable at 100 realisations
Mean-map agreement at n=100: median 0.46, IQR 0.37-0.77, range 0.10-0.86; >= 0.7 in only 5 of 13. Occupancy median 0.61 (0.23-0.92).
TZcase (0.80) and copper 36761 (0.74-0.76) are on the favourable side. Mean agreement tracks the fitted range (Spearman +0.85, n=13) and, weakly, nugget.
So say: reproducibility is dataset dependent, with spread always worst; do not say "mean maps are stable at 100".

## Result 3: decay exponent of noise falls with skewness
Exponent beta (1 = Monte Carlo 1/n): Spearman(beta, skewness) = -0.97 over the 13 variables (not independent: 4 reports). beta range 0.14 (Mo, skew 68) to 1.00 (Zn, skew 1.8).
The optimistic (1/n from a 25-pilot) vs pessimistic (exponent-fitted from 25&100) bracket contained the observed Pearson at n=200 and 400 in 11 of 13;
it failed for 38235 Pb and 37584 Mo (the most extreme tails). Use as a rough guide only.

## Result 4: spread adds nothing beyond the mean for error ranking
Analytic SD vs |error| and mean vs |error| differ by <= 0.05 in 12 of 13 datasets (Mo 37584: 0.42 vs 0.55); SD tracks the mean (rank 0.78-1.00).
37584 Zn: both ~0 (error is unpredictable from either).

## Caveats
Four report areas only; elements are correlated within a report; fitted range hit the 2000 m upper bound for 38235 Cu and was near it for Zn/Mo of that report.
Point support, projected (not surveyed) sample coordinates, max over repeated determinations, below-DL values left at the limit.
Australia: GA portal datasets are mostly sparse research drill-core whole-rock geochemistry (xlsx, licence 'not specified' on data.gov.au) - poor fit for spatial simulation.
NSW Drillholes Mineral downhole assays (CC BY 3.0 AU) are reachable via MinView / WFS, not a bulk file; WA DMIRS company drillhole database is multi-GB, pivoted.
Not downloaded.

## Addendum 5 (2026-12-16): ensemble-free reliability prediction, its validity range, and the Australian data plan

**Delta-method prediction.** Var(sample SD) at a target ~ sigma^2 (kappa - 1)/(4n), kappa = kurtosis of the analytic back-transformed
target law; signal = variance of the analytic SD map; predicted Pearson agreement of two SD maps r(n) = S/(S+N(n)). Needs no ensemble.

Accuracy over 144 points (TZcase, 13 BC variables, synthetic; n = 10..400), error = predicted - observed:
- n/kappa > 3 (35 points): median |err| 0.017, p90 0.106, bias +0.024, max 0.184.
- n/kappa <= 3 (109 points): median |err| 0.053, p90 0.154, bias +0.008, max 0.394 (max at heavy-tailed BC variables).
- Among points with n/kappa > 3 where the formula says r >= 0.8 (13 points), 10 truly reach 0.8.
- n = 3*kappa realisations (median kappa): TZcase 11, BC 18-1777 (median ~700).

**Why a simple correction does not help.** Observed signal and noise are both smaller than the analytic ones when n/kappa is small
(fS/fN medians 0.28/0.20, 0.47/0.41, 0.64/0.66, 0.87/0.92, 0.94/0.98, 0.98/0.96 for n/kappa bins <=0.1, 0.1-0.3, 0.3-1, 1-3, 3-10, 10-30).
They shrink together, which is why r = S/(S+N) is still roughly right. A leave-one-dataset-out lookup correction by n/kappa made things worse
(median |err| 0.048 -> 0.060), so it is NOT used. Plain formula is reported, with its validity range (n/kappa > 3 reliable; below that, treat as approximate
and not conservative: bias is small on average but the largest errors are at heavy tails).
(Earlier statement "delta method is optimistic when n/kappa <= 3" was too strong: median bias there is +0.008; the optimism is concentrated in a few heavy-tailed variables.)
The protocol is unchanged: H3's clause "optimistic in >= 60% of points when n/kappa <= 3" will be tested as written, and the pilot bias (+0.008) suggests it may fail.

**Engine validation (tests/test_conditional_moments.py).** With a complete neighbourhood the SGS engine reproduces the exact simple-kriging
mean/variance (single target, 20,000 realisations: variance ratio 0.996) and conditional covariance (two targets), and the analytic limit matches ensembles for an
isolated target. Negative control: a reference model with nugget 0.3 or 0.4 instead of 0.2 fails the variance test (ratio 0.90 / 0.82). The engine gap in the full-data
case (analytic vs 400-realisation agreement 0.83) is therefore neighbourhood/sequential conditioning, not a coding error.

**Data (Australia).** SARIG (Geological Survey of South Australia; CC BY per the SARIG index) drillhole metadata and a 23 GB long-format chemistry file were obtained over HTTP.
2,996,207 geochemical samples with depth intervals in 120,690 drillholes; inclination and azimuth known for 2,929,580. Seven projects chosen from sample/hole counts only
(before any grade statistics): Pasminco EL 2152, Challenger EL 4468, Southern Cross EL 2956, Oxiana EL 3056, Teck Cominco EL 3688, OZ Minerals EL 4903, Rex Minerals EL 3874.
The chemistry file is NOT sorted by sample number, so it is streamed once and filtered (script pilot/fetch_sarig_chem.py).
Protocol written and hashed BEFORE any Australian grade value was examined: calibration_study/PROTOCOL_confirmatory.md (sha256 855847b9...).
Rejected sources: NSW WFS geochemistry_assay_drillhole (one value per hole, not sample-level); GA research drill-core geochemistry (sparse, licence not specified); WA DMIRS (2.6 GB pivoted, not needed).

## Addendum 6 (2026-12-16): fresh-seed re-estimation (TZcase + 13 BC variables; 10 independent ensemble pairs of 800 realisations; seeds 20261216000+)

Results in results_confirm/reest (aggregates) and reest2 (same seeds, with per-pair values). Evaluated with pilot/evaluate_protocol.py.

| Pre-specified hypothesis | Result on the 14 re-estimated datasets | Verdict |
|---|---|---|
| H1 SD-map agreement below mean and occupancy at n=100 | 14/14 | supported |
| H2 SD-map agreement < 0.70 at n=100 | 14/14 (range 0.09-0.69, median 0.36; mean map median 0.56, occupancy 0.68) | supported |
| H3 ensemble-free prediction accurate | median abs error 0.071 (limit 0.06); 0.081 where n/kappa > 3 (limit 0.04); optimistic in 83% of n/kappa <= 3 points | **not supported** |
| H4 SD-error and mean-error rank correlations within 0.05 | 12/14 | supported |
| H5 noise-decay exponent falls with skewness | Spearman -0.97 | supported |
| H6 SD no better than mean/distance at capturing largest errors | 6/14 | **not supported as written** |

Reading of H6: the comparison that the data speak to is the mean map, which captures 0.33 of the largest errors (median; chance 0.10) against 0.18 for the SD map (n=100) and 0.25 for the analytic SD map; distance-to-data (0.06, below chance in pad-withheld folds) and local SD (0.16) are weaker.
With pad-level bootstrap intervals (pair 0): the SD map is significantly better than the mean map in 0/14 datasets and significantly worse in 7/14; it is significantly better than distance-to-data in 8/14 and worse in 0/14. H6 failed because of the second comparison. Reported as written; the substantive finding (the mean map is the better flag) is exploratory.

**Why H3 failed (exploratory decomposition).** Observed/analytic ratios (median over datasets): noise 0.68 (n=100), 1.06 (n=400), 1.15 (n=800) - the delta-method noise term is right once n is large;
signal 0.55-0.62 at all n - the analytic SD map (data-only kriging) has about 1.6x the between-target variance of the SGS limit, (probable reason, not tested: SGS also conditions on previously simulated nodes, which analytic data-only kriging ignores; a test would compare against SGS with all targets simulated in one visit order and no previously simulated neighbours).
Using the delta noise with the observed n=800 signal gives median abs error 0.027 (vs 0.071). So: the noise of an SD map is predictable from the target-law kurtosis without any ensemble, but the signal is not; it has to come from an ensemble pilot.
The earlier pilot figure (error <= 0.017 on TZcase) used the study's anisotropic geology-based model; the protocol fits an isotropic model per fold, and the analytic signal then overstates the SGS signal. Do not quote the earlier figure as general.

## Addendum 7 (2026-12-16): HELD-OUT South Australian (SARIG) confirmation, 11 datasets from 6 projects, 10 pairs x 800 realisations, seeds 20261300000+

Data: SARIG drillhole geochemistry (Geological Survey of South Australia, CC BY). Projects: Challenger EL 4468 (Au), Oxiana EL 3056 (Au, Cu), OZ Minerals EL 4903 (Au, U), Pasminco EL 2152 (Au, As), Rex Minerals EL 3874 (Ag, As), Teck Cominco EL 3688 (Co, Mo).
Southern Cross EL 2956 (uranium) did not yield an eligible element. Samples were thinned along holes (k = 2-6) to 13k-22k targets; Rex holes without elevation were dropped. Elements of one project share holes and are not independent.
Results: results_confirm/sarig/*.json; evaluation: pilot/evaluate_protocol.py.

| Hypothesis | Re-estimation (14) | SARIG held-out (11) |
|---|---|---|
| H1 SD agreement below mean and occupancy at n=100 | 14/14 supported | 10/11 supported (fails Oxiana Cu: mean 0.22, occupancy 0.10, SD 0.17) |
| H2 SD agreement < 0.70 at n=100 | 14/14 | 9/11 = 0.82 supported narrowly (OZ Au 0.70, OZ U 0.84 fail) |
| H3 ensemble-free prediction | not supported (median error 0.071) | not supported (median error 0.118; 0.144 where n/kappa > 3) |
| H4 SD-error and mean-error correlations within 0.05 | 12/14 | 9/11 = 0.82 supported narrowly |
| H5 exponent falls with skewness | -0.97 | -0.94 supported |
| H6 SD no better than mean/distance for large errors | 6/14 not supported | 1/11 not supported |

SD-map rank agreement between two independent ensembles, median [IQR] over datasets (mean map and occupancy map in brackets):
- n=100: re-estimation 0.36 [0.26-0.52] (0.56, 0.68); SARIG 0.60 [0.36-0.68] (0.84, 0.85)
- n=400: 0.52 (0.74, 0.85); SARIG 0.71 (0.93, 0.95)
- n=800: 0.62 (0.83, 0.90); SARIG 0.77 (0.95, 0.97)
Smallest tested n reaching rank agreement >= 0.8: SD map reached by n=800 in 3/14 (re-estimation) and 5/11 (SARIG); mean map in 8/14 and 7/11; occupancy map in 13/14 and 8/11.
So: the SD map is the least reproducible summary everywhere except one dataset, but how reproducible depends strongly on the dataset (SD agreement at n=100 spans 0.09-0.84). "The SD map needs several hundred to thousands of realisations" is supported; a single number is not.
Exploratory (post hoc): the capture of the largest errors is led by the mean map (median 0.38 SARIG, 0.33 re-estimation; chance 0.10) over the SD map (0.24, 0.18). Distance to data is at or below chance (0.06) under pad/hole-withheld folds.

**Pilot-based prediction (exploratory; parameter-free rules, assessed per pilot pair against the mean of the other nine pairs).** For a pilot of two ensembles of 100 realisations predicting SD-map Pearson agreement at 200/400/800:
median |error| 0.043 (1/n rule) / 0.032 (kurtosis-noise hybrid) on re-estimation and 0.075 / 0.056 on SARIG; share of predictions within 0.10 of the truth 0.85 / 0.89 and 0.74 / 0.79.
Pilot of 25 is too small (median error 0.085-0.148, 1/n rule optimistic). Ensemble-free analytic prediction: 0.109 and 0.157 (within 0.10 only 48% and 18% of the time).
Rule of practice that the data support: run two independent 100-realisation ensembles, estimate signal and noise from them, extrapolate noise as 1/n (or from the kurtosis of the target law).

Limits to state in the paper: point support only (no block averaging yet); isotropic exponential covariance fitted per fold (no sensitivity study); folds by whole holes/pads but no spatial buffer; SARIG thinned along holes; 6 SARIG projects and 4 BC reports are the real independent units.

## Addendum 8 (2026-12-16): robustness predictions R1-R3 (protocol section 9), pooled project-level statistics

**R1 covariance misspecification (8 datasets x 5 variants, 3 pairs, n <= 400; seeds 20261400000+): prediction met.**
H1 (SD agreement below mean and occupancy agreement at n=100) holds in 39/40 cells (the exception is one range x0.5 cell). Ordering of datasets by SD-map agreement is preserved
(Spearman vs the fitted model: 0.95 nugget -0.2, 0.98 nugget +0.2, 0.86 range x0.5, 0.98 range x2). The absolute level is NOT insensitive: median absolute change in SD-map agreement 0.06 (nugget -0.2), 0.08 (nugget +0.2), 0.13 (range x0.5), 0.11 (range x2); a longer range raises agreement, a shorter one lowers it.
Say in the paper: the ranking of summaries and of datasets is robust to the covariance; the absolute number of realisations needed is not.

**R2 change of support (composites of 5 consecutive withheld samples of one hole; 8 datasets, 3 pairs; seeds 20261500000+): prediction met.**
SD-map agreement higher for composites than points in 8/8 datasets at n=100 and still below the composite mean-map agreement in 8/8.
Median SD agreement point -> composite: n=25 0.38 -> 0.50; n=100 0.53 -> 0.63; n=400 0.65 -> 0.79. Datasets reaching 0.8 at n=400: 1/8 for points, 4/8 for composites.
Averaging to a larger support helps but does not remove the gap. Limitation: a 1-D composite along the hole is not a 3-D block.

**Pooled statistics with project-level cluster bootstrap (11 independent projects: TZcase, 4 BC reports, 6 SARIG projects; 25 datasets; pilot/pooled_project_bootstrap.py):**
- SD-map rank agreement: median 0.41 at n=100 [0.34, 0.64], 0.71 at n=800 [0.52, 0.81]; mean map 0.67 [0.48, 0.84] and 0.87 [0.73, 0.96].
- Ratio SD/mean agreement at n=100: 0.73 [0.68, 0.78] (the most stable single number).
- SD agreement below mean and occupancy agreement at n=100 in 96% of datasets [0.86, 1.00].
- Share of datasets whose SD map reaches 0.8 by n=800: 0.32 [0.14, 0.55]; mean map 0.60 [0.41, 0.82].
- Error capture: mean map exceeds SGS SD map by 0.10 [0.07, 0.15] (median, n=100); analytic SD exceeds SGS SD(100) by 0.05 [0.03, 0.09] (analytic SD higher in 22/25 datasets).
Dropped idea: reproducibility index 4 n CV_sd^2/(kappa-1) from the analytic law: Spearman 0.45 with SD-map agreement on re-estimation data - too weak to claim; no SARIG test run.

## Addendum 9 (2026-12-16): prior-art check (web search snippets only; every item must be opened and its DOI verified before citing)
- "How many realisations" in geostatistics is an old question: Deutsch & Begg, "How Many Realizations Do We Need?" (CCG Annual Report 3, 2001; analytic sampling-error argument for cumulative probabilities); Geiger (2018, Cent. Eur. Geol. 61; variance-decomposition convergence, also cites Geiger et al. 2010); Goovaerts (2000, simulation algorithm, ergodic fluctuations and number of realisations vs flow-property uncertainty); Yakovleva & Quevedo (2020, EAGE). Climate: Wehner (1998, PCMDI Report 47, ensemble size depends on the field analysed). Reservoir: Cremon, Christie & Gerritsen (convergence study, thousands of runs for <10% error).
- Weather/climate: Whitaker & Loughe (1998) spread-skill correlation low even for perfect ensembles; a 2026 subseasonal study (Weather and Climate Dynamics 7, 767) names sampling error as one factor limiting spread reliability, with 100 members insufficient where spread varies little - same mechanism as here. Finite-size corrections N/(N-1), (M+1)/M are standard in forecast verification.
- Not found in these searches: a study of the reproducibility (rank agreement between independent ensembles) of conditional-simulation SD maps across many real drillhole datasets, with a cross-summary comparison, held-out confirmation and a pilot-based extrapolation rule. Absence from three searches is not proof; run a proper scholarly search (OpenAlex/Crossref/Scopus) before claiming novelty.
- Novelty must therefore be stated as: first systematic, pre-registered, multi-deposit evidence on the reproducibility of SD (spread) maps relative to mean/occupancy maps, a practical pilot rule, and the consequence for spread-based error flagging - not "how many realisations" as such.

## Addendum 10 (2026-12-16): variance-reduced estimators (protocol section 12; 8 datasets, 3 pairs, n <= 400, seeds 20261800000+)

Method: Rao-Blackwellised (RB) summaries from the SGS conditional kriging mean/variance at each node (src/rb_summaries.py, engine option return_conditional) and spatial smoothing (SM) of the SD map over the 10 nearest withheld targets.
Median rank agreement between two independent ensembles, n = 25 / 100 / 400:
- mean map: raw 0.59 / 0.81 / 0.91; RB 0.83 / 0.94 / 0.97
- occupancy map: raw 0.62 / 0.85 / 0.95; RB 0.87 / 0.95 / 0.98
- SD map: raw 0.38 / 0.53 / 0.64; SM 0.62 / 0.75 / 0.85; RB 0.74 / 0.84 / 0.92; RB+SM 0.78 / 0.87 / 0.94
Pre-registered predictions: M1 (mean and occupancy, RB(100) >= raw(200)) 8/8 and 8/8 - met; M2 (SD, RB(100) >= raw(200)) 8/8 - met; M3 (SD, RB+SM(100) >= raw(400)) 8/8 - met;
M5 (error capture of RB+SM SD not lower than raw by > 0.02) median +0.046 (0.292 vs 0.251 at n=100) - met;
M4 (RB vs raw same-ensemble correlation >= 0.95 each) NOT met: mean 0.914, occupancy 0.958, SD 0.753, SM vs raw SD 0.80 (as warned in the protocol note, a noisy raw SD map cannot reach 0.95 with anything);
M4b (cross-correlation RB(A) vs raw(B) within 0.05 of the noise-implied value) met: mean -0.007, occupancy -0.004, SD -0.040 (SD close to the limit).
Reading: at n=25 an RB spread map is as reproducible as a raw spread map at n=400 (median 0.74 vs 0.64); the mean map at n=25 as reproducible as raw at n=100.

**Absolute bias (exploratory check on bc_38235_Cu fold 0, 3000 realisations).** Raw sample SD is biased LOW under heavy tails: mean over targets 67 (n=25), 80 (n=100), 106 (n=400), 121 (n=3000, still rising); RB SD 117, 128, 139 (n=25, 100, 400) and 130 with all 3000 rows; quadrature converged (24 nodes 130.2, 64 nodes 130.4, 160 nodes 130.5). Median target kurtosis 599.
On bc_36761_Cu the two differ by 2.5%; mean and occupancy differ by < 0.6% on both datasets (unbiased).
So (i) the ensemble SD reported from a few hundred realisations understates the spread of heavy-tailed grades, by about 45% at n=25 here, which is a second, practical reason to prefer RB; (ii) the M4b SD shortfall is the heterogeneity of this bias across targets.
Caveat: RB/SM estimate the SGS-implied marginal spread, not true uncertainty; M5 shows they are not worse as error flags, not that they are calibrated.

## Addendum 11 (2026-12-16): second algorithm (KCS), 3-D block support, prior art verified

**Second algorithm (protocol section 13; kriging-conditioned spectral simulation; 4 datasets, 2 pairs, n <= 200; seeds 20261900000+).**
S1 met: SD-map agreement below mean and occupancy agreement at n=100 in 4/4 (the result is not specific to SGS). KCS agreement n=100 mean/occ/SD: bc_36761_Cu 0.79/0.84/0.55; bc_38235_Cu 0.64/0.81/0.56; sarig_Teck_Co 0.94/0.93/0.75; tzcase 0.86/0.81/0.34 (SGS SD: 0.48, 0.69, 0.70, 0.36).
S2 met narrowly: observed-to-analytic signal ratio at n=200 for KCS 0.88, 0.65, 0.84, 1.00 (median 0.86, inside 0.85-1.15; 3/4 individually close to or inside, 0.65 for bc_38235_Cu is not) versus SGS 0.55, 0.62, 0.55, 0.75 (median 0.585). The signal gap is therefore mostly (not entirely) due to conditioning on previously simulated nodes.
S3 met but not discriminating: KCS median |error| of the delta-method prediction per dataset 0.051, 0.038, 0.045, 0.007; SGS on the same datasets and n <= 200 0.045, 0.024, 0.074, 0.066. (Larger SGS errors appeared at n >= 400; not testable here since KCS stopped at 200.)
Caveat: 500 random Fourier features, only 4 datasets, 2 pairs.

**3-D block support (protocol section 14; cubic cells of side range/4, >= 5 samples; 8 datasets, 3 pairs; seeds 20262000000+): B1 and B2 met 8/8 each.**
SD-map agreement at n=100, point -> block: bc_36761_Cu 0.45 -> 0.76; tzcase 0.30 -> 0.66; sarig_Teck_Co 0.71 -> 0.82; sarig_OZ_Au 0.72 -> 0.78; sarig_Oxiana_Au 0.56 -> 0.63; bc_38235_Cu 0.65 -> 0.74 (only 24 blocks); bc_37584_Mo 0.33 -> 0.34; sarig_Pasminco_Au 0.03 -> 0.03.
Block SD agreement stays below block mean agreement everywhere (e.g. tzcase 0.66 vs 0.93). At n=400 block SD agreement >= 0.8 in 5/8 datasets (points: 2/8).
Note: sarig_Pasminco_Au agreement is ~0 in this run (0.04 mean map) but 0.3 in the sensitivity and re-estimation runs: with a different fold assignment (the seed also sets the pad folds) the fitted model for this dataset behaves very differently; it is close to a pure nugget and unstable. Report as a limitation, and consider dropping/flagging it.

**Prior art (OpenAlex/Crossref records returned; abstracts read for those marked A):**
- Yakovleva & Quevedo (2020), "How Many Realizations? Uncertainty and Convergence Metrics in Geostatistical Inversion", EAGE, doi 10.3997/2214-4609.202037035 (Crossref record; abstract empty).
- A Hopson (2014), "Assessing the Ensemble Spread-Error Relationship", Mon. Weather Rev., doi 10.1175/mwr-d-12-00111.1: spread-error correlation upper limit depends on the variability of dispersion.
- A Dirkson & Buehner (2025), "The Effect of Ensemble Size on the Mean Squared Error and Spread-Error Relationship", Mon. Weather Rev., doi 10.1175/mwr-d-24-0189.1: removes ensemble-size effects by subtracting average ensemble variance / n.
- A Dirkson & Buehner (2026), Q. J. R. Meteorol. Soc., doi 10.1002/qj.70186: spread-error and rank metrics are insufficient for reliability.
- A Spaeth & Roberts (2026), arXiv 2604.05946: finite-ensemble slope attenuation biases conditional reliability diagnostics (spread-error); proposes corrections. Closest weather-science analogue of the attenuation that noisy SD maps cause here.
- Hofman & Brus (2021), Geoderma 385:114816, "How many sampling points are needed ..." (different question: number of field samples).
- Not retrieved by OpenAlex/Crossref queries: Deutsch & Begg (2001), Geiger (2018), Goovaerts (2000), Wehner (1998) - found earlier only through web-search snippets; obtain and verify before citing.
- No hit for Rao-Blackwellised summaries of sequential Gaussian simulation. Rao-Blackwellisation itself is classical (Gelfand & Smith 1990, JASA - to verify); the contribution is its application to SGS summary maps, with a measured effective gain of 4x or more in ensemble size for spread maps. The engine's own conditional distributions are used, so no extra simulation is needed.

## Addendum 12 (2026-12-16): systematic check of the SD bias (exploratory; pilot/check_sd_bias.py; fold 0 of each of 8 datasets, 1600 realisations, seeds 20262200000+)
Mean over withheld targets of SD(n) / reference, reference = Rao-Blackwellised SD from all 1600 realisations.
| dataset | median target kurtosis | raw n=25 | raw n=100 | raw n=400 | raw n=1600 | RB n=25 | RB n=100 | RB n=400 |
|---|---|---|---|---|---|---|---|---|
| tzcase | 3.5 | 0.97 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 |
| sarig Teck Co | 8.3 | 0.97 | 0.98 | 1.01 | 1.00 | 0.99 | 0.99 | 1.01 |
| bc 37584 Mo | 44 | 0.91 | 0.97 | 0.99 | 1.00 | 0.98 | 1.00 | 0.99 |
| bc 36761 Cu | 72 | 0.79 | 0.94 | 0.98 | 0.99 | 0.96 | 1.02 | 1.00 |
| sarig Oxiana Au | 221 | 0.59 | 0.69 | 0.81 | 0.92 | 0.95 | 0.97 | 0.98 |
| bc 38235 Cu | 509 | 0.37 | 0.59 | 0.76 | 0.94 | 0.81 | 0.90 | 0.94 |
| sarig Pasminco Au | 592 | 0.09 | 0.16 | 0.21 | 0.44 | 0.86 | 0.92 | 0.97 |
| sarig OZ Au | n/a (1% zero-spread targets) | 0.66 | 0.76 | 0.84 | 0.91 | 0.89 | 0.95 | 0.98 |
The raw ensemble SD underestimates the converged spread in proportion to the tail weight (kurtosis): negligible when kurtosis < 10, about 20% too low at n=25 for kurtosis ~70, 40-90% too low for kurtosis > 200 at n=25-100.
The RB SD is within 14% of the converged value at n=25 in all eight datasets. Claim C3 of CLAIM_LEDGER.md is therefore supported on 8 datasets (exploratory; a single fold per dataset).

## Addendum 13 (2026-12-16): held-out batch 2 (14 SARIG datasets, 14 distinct licence areas from 10 companies) and pooled results over 39 datasets
Pre-registered protocol sections 11 and 15; outcome in protocol section 17.
**Ensembles:** H1 12/14, H2 14/14, H4 13/14, H5 -0.85: all met. H3 (ensemble-free prediction error) and H6 (SD map vs mean map for error flagging) again NOT supported (0.101; 4/14). Median n=100 agreement: mean 0.60, occupancy 0.76, SD 0.39.
**Estimators:** Rao-Blackwellised summaries: M1, M2, M3 each 14/14; median n=100 agreement mean map 0.61 -> 0.90, occupancy 0.74 -> 0.94, SD map 0.38 -> 0.83 (RB) and 0.87 (RB + smoothing); n=400 raw SD map 0.49 vs RB 0.91. Error flagging (capture of the largest 10% of errors, n=100): raw SD 0.239, RB 0.305, RB+SM 0.306, so no loss and a gain of 0.045.
**Pooled, 39 datasets / 19 clusters (project-level cluster bootstrap, 4000 draws):** SD-map agreement n=100 0.39 [0.35, 0.55]; n=800 0.67 [0.49, 0.76]; mean map 0.62 [0.50, 0.77] and 0.83 [0.72, 0.94]; ratio SD/mean 0.72 [0.68, 0.77]; SD below mean and occupancy in 92% [0.81, 1.00]; SD >= 0.8 at n=800 in 28% [0.15, 0.42] vs mean map 59% [0.42, 0.75]; capture mean map minus SD map 0.09 [0.05, 0.14]; analytic minus SGS SD 0.05 [0.03, 0.08].
Limits: in one dataset (OZ EL4283 Cu, fitted ranges 70-103 m) no summary is reproducible and in another (Adelaide EL4961 As, ranges 54-155 m) all are weak, probably because the range is short relative to the distance between withheld and training holes (not tested); many SARIG datasets are Au in the same Gawler region; thinning k = 1-2; RB estimates the SGS-implied spread.
