import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import (accuracy_curve, crps_ensemble, accuracy_deviation,  # noqa: E402
                     interval_coverage, pit_values)
from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate  # noqa: E402


def test_axes_orthonormal():
    ax = CovModel().axes()
    assert np.allclose(ax @ ax.T, np.eye(3), atol=1e-12)


def test_normal_score_roundtrip_monotone():
    rng = np.random.default_rng(1)
    v = rng.lognormal(1.0, 0.6, 500)
    nst = NormalScore.fit(v)
    s = nst.forward(np.sort(v))
    assert np.all(np.diff(s) >= -1e-12)
    assert np.allclose(nst.backward(s), np.sort(v), atol=1e-6)


def test_declustering_weights_mean_one_and_downweight_clusters():
    xyz = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0], [900, 900, 0]], float)
    w = cell_decluster_weights(xyz)
    assert w.mean() == pytest.approx(1.0)
    assert w[3] > w[0]


def test_crps_matches_bruteforce_and_perfect_forecast():
    rng = np.random.default_rng(2)
    ens = rng.normal(size=(40, 6))
    obs = rng.normal(size=6)
    brute = np.array([
        np.abs(ens[:, j] - obs[j]).mean()
        - 0.5 * np.abs(ens[:, j][:, None] - ens[:, j][None, :]).mean()
        for j in range(6)
    ])
    assert np.allclose(crps_ensemble(ens, obs), brute)
    assert np.allclose(crps_ensemble(np.full((10, 3), 2.0), np.full(3, 2.0)), 0.0)


def test_accuracy_deviation_zero_when_perfect_and_penalises_overconfidence():
    p = np.linspace(0, 1, 21)
    assert accuracy_deviation(p, p) == pytest.approx(0.0, abs=1e-12)
    over = accuracy_deviation(p, np.maximum(0.0, p - 0.1))
    cons = accuracy_deviation(p, np.minimum(1.0, p + 0.1))
    assert over > cons > 0


def test_simulation_honours_conditioning_data():
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0, 300, (30, 3))
    val = rng.lognormal(1, 0.5, 30)
    res = simulate(xyz, val, xyz[:5], CovModel(), n_real=10, n_paths=2, seed=1,
                   min_neighbors=1, declustering_cell=None)
    assert res.n_fallback == 0
    assert np.allclose(res.values, val[:5], atol=0.05 * val[:5].max())


def test_simulation_is_deterministic_and_does_not_mutate_inputs():
    rng = np.random.default_rng(4)
    xyz = rng.uniform(0, 300, (30, 3))
    val = rng.lognormal(1, 0.5, 30)
    t = rng.uniform(0, 300, (8, 3))
    xyz0, val0 = xyz.copy(), val.copy()
    a = simulate(xyz, val, t, CovModel(), n_real=6, n_paths=2, seed=7)
    b = simulate(xyz, val, t, CovModel(), n_real=6, n_paths=2, seed=7)
    assert np.array_equal(a.values, b.values)
    assert np.array_equal(xyz, xyz0) and np.array_equal(val, val0)


def test_input_validation():
    with pytest.raises(ValueError):
        simulate(np.zeros((0, 3)), np.zeros(0), np.zeros((1, 3)), CovModel())
    with pytest.raises(ValueError):
        simulate(np.zeros((3, 3)), np.zeros(2), np.zeros((1, 3)), CovModel())


@pytest.mark.integration
def test_engine_is_calibrated_when_data_follow_the_model():
    """Data drawn from the same covariance model must give ~nominal coverage."""
    model = CovModel(ranges_m=(120.0, 120.0, 120.0), nugget=0.2)
    n_tot, n_dat = 90, 60
    cov_hits = {0.5: [], 0.8: [], 0.9: []}
    for rep in range(25):
        rng = np.random.default_rng(100 + rep)
        pts = rng.uniform(0, 250, (n_tot, 3))
        d = np.linalg.norm(model.scale(pts)[:, None] - model.scale(pts)[None], axis=2)
        chol = np.linalg.cholesky(model.cov_from_h(d) + 1e-8 * np.eye(n_tot))
        z = 5.0 + 1.5 * (chol @ rng.standard_normal(n_tot))
        res = simulate(pts[:n_dat], z[:n_dat], pts[n_dat:], model, n_real=100,
                       n_paths=5, seed=rep, declustering_cell=None)
        cov = interval_coverage(res.values, z[n_dat:])
        for lv in cov_hits:
            cov_hits[lv].append(cov[lv]["coverage"])
    for lv, hits in cov_hits.items():
        assert abs(np.mean(hits) - lv) < 0.07, (lv, np.mean(hits))
    pit = pit_values(res.values, z[n_dat:])
    p, frac = accuracy_curve(pit)
    assert len(p) == len(frac)


def test_decluster_weights_invariant_to_translation():
    from sgs_lite import cell_decluster_weights
    rng = np.random.default_rng(1)
    xyz = np.column_stack([rng.uniform(0, 900, 300), rng.uniform(0, 5000, 300), rng.uniform(-100, 0, 300)])
    shifted = xyz + np.array([487123.7, -4433000.3, -31.1])
    assert np.allclose(cell_decluster_weights(xyz), cell_decluster_weights(shifted))
