import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kcs_sim import kcs_simulate  # noqa: E402
from sgs_lite import CovModel  # noqa: E402
from test_conditional_moments import MODEL, _setup, _sk  # noqa: E402


def test_kcs_matches_simple_kriging_law_for_a_single_target():
    xyz, val, y, _ = _setup()
    target = np.array([[30.0, 30.0, 30.0]])
    n = 6000
    res = kcs_simulate(xyz, val, target, MODEL, n_real=n, seed=4, max_neighbors=50, declustering_cell=None)
    m, c = _sk(xyz, y, target)
    g = res.gauss[:, 0]
    assert abs(g.mean() - m[0]) < 4 * np.sqrt(c[0, 0] / n)
    assert abs(g.var() / c[0, 0] - 1.0) < 0.08


def test_kcs_reproduces_the_stated_covariance():
    xyz, val, _, _ = _setup()
    t = np.array([[28.0, 30.0, 30.0], [31.0, 30.0, 30.0]])
    res = kcs_simulate(xyz[:1], val[:1], t, MODEL, n_real=8000, seed=2, max_neighbors=1, min_neighbors=1, declustering_cell=None)
    # conditioning on a single far-ish datum leaves most of the prior covariance between the targets
    emp = np.corrcoef(res.gauss.T)[0, 1]
    h = np.linalg.norm(MODEL.scale(t[:1]) - MODEL.scale(t[1:]))
    assert abs(emp - (1 - MODEL.nugget) * np.exp(-3 * h)) < 0.15
