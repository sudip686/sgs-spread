import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rb_summaries import conditional_moments, knn_smooth, rb_summaries  # noqa: E402
from sgs_lite import CovModel, NormalScore, simulate  # noqa: E402

MODEL = CovModel(ranges_m=(60.0, 60.0, 60.0), nugget=0.2, strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def _case(seed=0, n_data=60, n_t=80):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 100, (n_data, 3))
    val = np.exp(rng.normal(0, 0.9, n_data))
    tgt = rng.uniform(0, 100, (n_t, 3))
    return xyz, val, tgt


def _run(seed, n=400):
    xyz, val, tgt = _case()
    res = simulate(xyz, val, tgt, MODEL, n_real=n, n_paths=5, seed=seed, return_conditional=True, declustering_cell=None)
    nst = NormalScore.fit(val)
    thr = float(np.quantile(val, 0.5))
    return res, nst, thr


def test_return_conditional_does_not_change_the_realisations():
    xyz, val, tgt = _case()
    a = simulate(xyz, val, tgt, MODEL, n_real=50, seed=3, declustering_cell=None)
    b = simulate(xyz, val, tgt, MODEL, n_real=50, seed=3, declustering_cell=None, return_conditional=True)
    assert np.array_equal(a.values, b.values) and a.cond_mean is None and b.cond_mean.shape == a.values.shape


def test_rb_matches_raw_for_large_ensembles_and_is_less_noisy():
    raw_mean, rb_mean, raw_occ, rb_occ, raw_sd, rb_sd = ([] for _ in range(6))
    for seed in range(12):
        res, nst, thr = _run(seed)
        cm = conditional_moments(res.cond_mean, res.cond_var, nst, thr)
        rows = np.arange(100)
        rb = rb_summaries(cm, rows)
        raw_mean.append(res.values[rows].mean(0)); rb_mean.append(rb["mean"])
        raw_occ.append((res.values[rows] > thr).mean(0)); rb_occ.append(rb["occ"])
        raw_sd.append(res.values[rows].std(0)); rb_sd.append(rb["sd"])
    # same expectation: averaged over replicates the two estimators agree
    for raw, rb in ((raw_mean, rb_mean), (raw_occ, rb_occ), (raw_sd, rb_sd)):
        raw, rb = np.array(raw), np.array(rb)
        assert abs((rb.mean(0) - raw.mean(0)).mean()) < 0.05 * raw.mean()
        # less Monte Carlo variance across replicates
        assert rb.var(0, ddof=1).mean() < raw.var(0, ddof=1).mean()


def test_knn_smooth_preserves_constants_and_reduces_noise():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1, (300, 3))
    assert np.allclose(knn_smooth(np.full(300, 2.0), pts, 8), 2.0)
    noisy = 1.0 + 0.1 * rng.standard_normal(300)
    assert knn_smooth(noisy, pts, 8).std() < noisy.std()
