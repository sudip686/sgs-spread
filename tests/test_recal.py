import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recal import (expected_pearson_rho, fit_recalibration, knn_class_probs, scale_ensemble,
                   simulated_spearman, soft_stratified_ensemble)


def _toy(n=300, seed=0):
    r = np.random.default_rng(seed)
    xyz = r.uniform(0, 600, (n, 3)) * np.array([1, 1, 0.1])
    cls = np.where(xyz[:, 0] > 300, "a", "b")
    v = np.where(cls == "a", 4.0, 1.0) + r.normal(0, 0.3, n)
    return xyz, v, cls


def test_probs_sum_to_one_and_follow_geometry():
    xyz, v, cls = _toy()
    lab, p = knn_class_probs(xyz, cls, np.array([[50.0, 300, 0], [550.0, 300, 0]]))
    assert np.allclose(p.sum(1), 1)
    assert lab[p[0].argmax()] == "b" and lab[p[1].argmax()] == "a"


def test_soft_ensemble_shape_and_mixes_classes_near_boundary():
    xyz, v, cls = _toy()
    te = np.array([[300.0, 300, 0], [20.0, 300, 0]])
    e = soft_stratified_ensemble(xyz, v, cls, te, 40, 1, min_n=10).values
    assert e.shape == (40, 2) and np.isfinite(e).all()
    assert e[:, 0].std() > e[:, 1].std()   # boundary target mixes 1% and 4% populations


def test_theory_matches_simulation():
    rng = np.random.default_rng(1)
    s = np.exp(rng.normal(0, 0.1, 4000))
    cv = s.std() / s.mean()
    mean, _ = simulated_spearman(s, 100)
    assert abs(mean - expected_pearson_rho(cv)) < 0.03


def test_theory_limits():
    assert expected_pearson_rho(0.0) == 0.0
    assert abs(expected_pearson_rho(1e6) - (2 / np.pi) ** 0.5) < 1e-3  # Pearson limit is sqrt(2/pi), not 1


def test_recalibration_inflates_overconfident_ensemble():
    r = np.random.default_rng(2)
    obs = r.normal(0, 1, 400)
    ens = r.normal(0, 0.5, (60, 400))     # too narrow by 2x
    k, b, ref = fit_recalibration(ens, obs)
    assert k * 1.0 >= 1.5 or (b != 1.0)
    assert scale_ensemble(ens, k, b, ref).std() > ens.std()
