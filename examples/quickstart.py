"""Check how reproducible the spread map of an SGS ensemble is, on a small synthetic spatially correlated data set.

Run after `pip install .`:   python examples/quickstart.py
The data are made up (an exponential random field with range 80 m and a nugget, 150 samples); how reproducible the maps are depends on
the data and the model, so the numbers printed here are an illustration, not a result. Replace xyz and grade with your own.
"""
import numpy as np

from sgs_spread import reproducibility_check, summary_maps

rng = np.random.default_rng(0)
pts = rng.uniform(0, 300, (350, 3))                       # first 150 are samples, the rest are targets
h = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
cov = 0.8 * np.exp(-3.0 * h / 80.0) + 0.2 * np.eye(len(pts))
field = np.linalg.cholesky(cov + 1e-9 * np.eye(len(pts))) @ rng.standard_normal(len(pts))
xyz, targets = pts[:150], pts[150:]
grade = np.exp(0.9 * field[:150])                         # skewed grades (any units)

report = reproducibility_check(xyz, grade, targets, n_real=100, seed=1)
print("raw agreement :", {k: round(v, 2) for k, v in report.raw_agreement.items()})
print("RB agreement  :", {k: round(v, 2) for k, v in report.rb_agreement.items()})
print(report.advice)

maps = summary_maps(xyz, grade, targets, n_real=100, seed=1)    # the maps themselves
print("Rao-Blackwellised spread at the first three targets:", np.round(maps.rb_spread[:3], 3))
