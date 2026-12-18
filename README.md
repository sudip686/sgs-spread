# sgs-spread: check and improve the reproducibility of spread maps from sequential Gaussian simulation

Code, tests, dated study protocol and result files for a study of how reproducible the
summary maps of a sequential Gaussian simulation (SGS) ensemble are (mean, above-threshold
occupancy, spread), and of a remedy: Rao-Blackwellised summaries (computed from the
simulator's own conditional distributions, `src/rb_summaries.py`). A secondary, exploratory rule
predicts the needed ensemble size from two small pilot ensembles (`pilot/exploratory_pilot_rules.py`).

Reproducibility is measured as the rank agreement between two independent ensembles at the same
withheld locations. 39 drillhole datasets are analysed: one graphite dataset (Tanzania), 13 copper,
molybdenum and other variables from public British Columbia assessment reports, and 25 element
datasets from public South Australian drillhole chemistry (SARIG).

## Quick start: the `sgs-spread` tool

The part of this package meant for reuse is a small installable tool, `sgs_spread`, that does two things for a table of
sample coordinates and grades: it checks how reproducible the mean, above-threshold occupancy and spread maps of a
sequential Gaussian simulation are (two independent ensembles at the same targets, Spearman rank agreement), and it
computes Rao-Blackwellised versions of those maps, which are less noisy than plain averages over the same realisations.
It also gives the data-only kriging spread as an ensemble-free benchmark.

```bash
pip install .                       # installs sgs_lite, rb_summaries and sgs_spread (numpy, scipy, pandas)
python examples/quickstart.py       # synthetic illustration
sgs-spread check --samples samples.csv --targets targets.csv --value grade --n-real 100 --out report.json
```
`samples.csv` needs columns `x, y, z` and the grade column; `targets.csv` needs `x, y, z`. In Python:

```python
from sgs_spread import reproducibility_check, summary_maps, kriging_spread, fit_covariance
report = reproducibility_check(xyz, grade, targets, n_real=100)   # report.raw_agreement, report.rb_agreement, report.advice
maps = summary_maps(xyz, grade, targets, n_real=100)              # maps.rb_spread, maps.raw_spread, maps.rb_mean, ...
```
Limits: isotropic exponential covariance fitted to the normal-score semivariogram unless you pass a `CovModel`; point
support; no trend or domains; agreement between two ensembles measures Monte Carlo noise only, not accuracy, and not
the error of the covariance model. The threshold defaults to the median grade and is a reporting threshold, not an
economic cutoff. Tests (`tests/test_sgs_spread.py`) check that `fit_covariance` and `kriging_spread` give the same
numbers as the code used for the paper and that bad inputs are rejected; the tool has not been validated on data
other than those of the paper.

## What is, and is not, in this package

Included: simulator and estimators (`src/`), 70 tests (`tests/`), analysis scripts (`pilot/`),
the dated study protocol and its outcome log (`PROTOCOL_confirmatory.md`), a findings log
(`results_pilot/PILOT_FINDINGS_v2.md`) and every per-dataset summary-statistic file used in the
paper (`results_confirm/`, JSON). The JSON files hold agreement statistics and fitted model
parameters only: no sample coordinates, hole identifiers or grades.

Not included:
* the Tanzanian graphite drillhole data held by Sakariya Mines and Minerals Private Limited, available only subject to owner approval; scripts that use it read its path from the
  environment variable `TZCASE_ASSAY_CSV` and skip it when the variable is not set;
* the British Columbia and South Australian raw data, which are downloaded from the publishers
  (see Data sources). Check each publisher's licence before redistributing any derived table.

## Install and test

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                          # all tests, about 35 s
```
Developed with Python 3.10, numpy 2.2, scipy 1.15, pandas 2.3, scikit-learn 1.7.

## Use the estimators on your own data

```python
from sgs_lite import simulate
from rb_summaries import conditional_moments, rb_summaries   # see the docstrings and tests/test_rb_summaries.py
sim = simulate(xyz_data, values, xyz_targets, model, n_real=100, seed=1, return_conditional=True)
```
`return_conditional=True` additionally returns, for every realisation and target, the kriging mean and
variance at the moment the node is simulated. `rb_summaries` turns these into the mean, occupancy and spread
maps with Gauss-Hermite quadrature through the back-transform and the law of total variance. These estimate the
spread implied by the simulation algorithm, which is not the same thing as the true uncertainty.

## Data sources

* British Columbia Geological Survey GeoFile 2025-11 (Fortin and Silva 2025):
  https://cmscontent.nrs.gov.bc.ca/geoscience/PublicationCatalogue/GeoFile/BCGS_GF2025-11.zip, tables built with `prepare_bcgs.py`.
* South Australian Resources Information Gateway (SARIG) drillhole details and chemistry:
  https://dem-sdp.s3-ap-southeast-2.amazonaws.com/sarig_rs_chem_exp.csv (23 GB, streamed once and filtered by
  `pilot/fetch_sarig_chem.py`), tables built with `pilot/prepare_sarig.py`.

## Order of the analyses

1. `pilot/launch_reest.py`, `launch_sarig.py`, `launch_batch2.py`: split-half ensembles (protocol sections 1-4, 11, 15). Seeds are fixed in the launchers and listed in the protocol.
2. `pilot/evaluate_protocol.py --dirs <result dirs>`: hypotheses H1-H6.
3. `pilot/launch_rb.py`, `evaluate_rb.py`: Rao-Blackwell and smoothing predictions M1-M5.
4. `pilot/launch_sensitivity.py`, `launch_support.py`, `launch_kcs.py`, `launch_block.py`: covariance, support and second-algorithm robustness.
5. `pilot/pooled_project_bootstrap.py`: pooled statistics with a project-level bootstrap.
6. Exploratory analyses (not pre-registered; labelled exploratory in the paper). Scripts 6a to 6g take `<bc_dir> <sarig_dir> <out.json>`, the folders of tables built by `prepare_bcgs.py` and `pilot/prepare_sarig.py`:

   | Script | Question | Output in `results_confirm/` |
   |---|---|---|
   | 6a `pilot/exploratory_pilot_rules.py` | do two 100-realisation pilots predict agreement at larger sizes? | printed tables |
   | 6b `pilot/check_sd_bias.py` | is the raw standard deviation biased low in heavy tails? | `sd_bias.json` |
   | 6c `pilot/cost_matched.py <results_confirm> <out.json>` | does a larger raw ensemble catch up with Rao-Blackwellising? (uses existing results only) | `cost_matched.json` |
   | 6d `pilot/check_rb_vs_analytic.py` | is the Rao-Blackwellised spread the data-only kriging spread, and does it flag errors better? | `rb_vs_analytic.json` |
   | 6e `pilot/synthetic_truth.py ... [replicates] [true]` | accuracy against a known true spread (exponential truths) | `synthetic_truth.json`, `synthetic_truth_known_model.json` |
   | 6e2 `pilot/synthetic_baseline.py ...` | the deterministic data-only kriging spread as an ensemble-free baseline on the same fields (run after 6e) | `synthetic_baseline.json` |
| 6e3 `pilot/synthetic_nongaussian.py <bc_dir> <sarig_dir> <out.json> [replicates] [ranges]` | non-Gaussian truth (thresholded Gaussian high-grade zones) with Monte Carlo true spread at point and composite support; kriging spread and Gaussian-joint baselines | `synthetic_nongaussian.json`; the like-for-like variant (`NG_SGS_NB=60 NG_GJ_NB=20`) gives `synthetic_nongaussian_nb.json` |
| 6f `pilot/synthetic_misspecified.py` | the same with spherical, nested and bimodal-marginal truths | `synthetic_misspecified.json` |
   | 6h `pilot/synthetic_multigeometry.py <bc_dir> <sarig_dir> <sarig_b2_dir> <out_dir> [workers] [--reps R]`, then `pilot/synthetic_intervals.py <out_dir> <summary.json>` | the exponential and non-Gaussian synthetic checks on 24 sample layouts, with cluster-bootstrap intervals over layouts (and over companies, as a sensitivity check) and paired differences (one resumable JSON per field) | `multigeometry_tasks/`, `synthetic_multigeometry_summary.json` |
   | 6i `pilot/timing_table.py <bc_dir> <sarig_dir> <out.json> [<sarig_b2_dir>]` | run times of SGS, the Rao-Blackwellised step, the kriging spread and the joint draw | `timing_table.json` |
   | 6j `pilot/variance_reduction.py <bc_dir> <sarig_dir> <out.json> [pairs]` | antithetic and stratified draws (`simulate(..., normal_scheme=...)`) against Rao-Blackwellised summaries at equal cost | `variance_reduction.json` |
   | 6g `pilot/check_paths.py`, `pilot/partial_agreement.py` | does sharing random paths explain slow noise decay? how much spread agreement is shared with distance and the mean map? | `paths_check.json`, `partial_agreement.json` |

7. `manuscript_figures/make_figures_cg.py <study_dir> <out_dir>`: draws the four manuscript figures and the per-dataset table from the result files (`manuscript_figures/table1_datasets.csv` is the table as used).
   `manuscript_figures/make_figure5_and_abstract.py <results_confirm_dir> <out_dir>` draws Figure 5 and the graphical abstract.

The full run takes several days on three cores. The result files in `results_confirm/` let you re-run steps 2, 3 (evaluation), and 5 without any simulation.
`PROTOCOL_confirmatory.md` lists which predictions failed (H3, H6, and M4) as well as those that held.

## Licence and citation

MIT (see `LICENSE`). Cite via `CITATION.cff` https://doi.org/10.5281/zenodo.25366778.


## Reproducing the main result
Run python verify_matched.py from this directory. Only the Python standard library is needed. Expect 14 paired improvements over raw 400, a median gain of 0.200 and raw and conditional medians of 0.383 and 0.830 at 100. This audit reads the stored summaries without rerunning simulations.

Use manuscript_CG/make_figures_cg.py . output and manuscript_CG/make_figure5_and_abstract.py results_confirm output with Python for vector figures. The main run and estimator run have different fold seeds. Compare ensemble sizes within each run. The historical cost_matched file is an ensemble-size analysis. It does not match elapsed times. The two first-fold analyses use different targets. The protocol is a dated log, with a case identifier substituted throughout this distribution.

## Interpreting a check
Use projected coordinates in consistent units. --value selects the grade field. --threshold defaults to the median for this command, whereas the study used the empirical 38.5th percentile. --seed controls randomisation. --n-real sets draws per ensemble and --out selects the report path. The report gives raw and conditional rank correlations. A low value indicates an unstable ordering under these settings. The guide value of 0.8 is descriptive. A constant map can make correlation undefined. Agreement cannot establish accuracy. Storage grows with targets times draws. Conditional summaries need two further arrays. CPU only, no GPU required.

The MIT licence applies to software. No source assay tables are distributed. Retain source attribution. Contact sudipta.chanda@sakariya.in for restricted data enquiries.
