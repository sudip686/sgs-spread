"""With a complete search neighbourhood the engine must reproduce the exact conditional (kriging) law."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

from sgs_lite import CovModel, NormalScore, simulate  # noqa: E402

MODEL = CovModel(ranges_m=(100.0, 100.0, 100.0), nugget=0.2, strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def _setup(n_data: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 60, (n_data, 3))
    val = np.exp(rng.normal(0.0, 0.8, n_data))  # positive skewed grades
    ns = NormalScore.fit(val)
    return xyz, val, ns.forward(val), ns


def _cov(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(MODEL.scale(a)[:, None, :] - MODEL.scale(b)[None, :, :], axis=2)
    return MODEL.cov_from_h(d)


def _sk(xyz, y, targets):
    """Simple-kriging mean vector and conditional covariance matrix of the targets given all data."""
    c_dd = _cov(xyz, xyz) + 1e-9 * np.eye(len(xyz))
    c_td = _cov(targets, xyz)
    w = np.linalg.solve(c_dd, c_td.T)
    return w.T @ y, _cov(targets, targets) - c_td @ w


def test_single_target_matches_simple_kriging_mean_and_variance():
    xyz, val, y, _ = _setup()
    target = np.array([[30.0, 30.0, 30.0]])
    n = 20000
    res = simulate(xyz, val, target, MODEL, n_real=n, n_paths=1, seed=11, max_neighbors=50, declustering_cell=None)
    m, c = _sk(xyz, y, target)
    g = res.gauss[:, 0]
    assert abs(g.mean() - m[0]) < 4 * np.sqrt(c[0, 0] / n)
    assert abs(g.var() / c[0, 0] - 1.0) < 0.05


def test_two_targets_reproduce_conditional_covariance():
    xyz, val, y, _ = _setup()
    targets = np.array([[28.0, 30.0, 30.0], [34.0, 33.0, 29.0]])
    n = 40000
    res = simulate(xyz, val, targets, MODEL, n_real=n, n_paths=2, seed=5, max_neighbors=50, declustering_cell=None)
    m, c = _sk(xyz, y, targets)
    emp = np.cov(res.gauss.T)
    assert np.allclose(res.gauss.mean(0), m, atol=4 * np.sqrt(np.diag(c) / n))
    assert np.allclose(emp, c, atol=0.03)


@pytest.mark.parametrize("seed", [3, 4])
def test_analytic_limit_matches_ensemble_for_an_isolated_target(seed):
    """The ensemble-free summaries used in the paper are exact for one target with a complete neighbourhood."""
    from angle_analytic_limit import analytic_summaries
    xyz, val, _, _ = _setup(seed=seed)
    target = np.array([[30.0, 30.0, 30.0]])
    thr = float(np.quantile(val, 0.4))
    ana = analytic_summaries(xyz, val, target, thr, model=MODEL, max_nb=50)
    # analytic_summaries uses declustered scores; replicate the same transform in the ensemble run
    res = simulate(xyz, val, target, MODEL, n_real=40000, n_paths=1, seed=21, max_neighbors=50)
    v = res.values[:, 0]
    assert abs(v.mean() - ana["mean"][0]) < 4 * v.std() / np.sqrt(len(v))
    assert abs(v.std() / ana["sd"][0] - 1.0) < 0.03
    assert abs((v > thr).mean() - ana["occ"][0]) < 0.012
