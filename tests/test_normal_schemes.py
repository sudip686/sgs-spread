import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scipy.stats import norm  # noqa: E402

from sgs_lite import CovModel, _normals, simulate  # noqa: E402

MODEL = CovModel(ranges_m=(60.0, 60.0, 60.0), nugget=0.2, strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def _case():
    rng = np.random.default_rng(1)
    return rng.uniform(0, 150, (120, 3)), np.exp(rng.normal(0, 0.9, 120)), rng.uniform(0, 150, (40, 3))


def test_default_scheme_is_iid():
    xyz, val, tgt = _case()
    a = simulate(xyz, val, tgt, MODEL, n_real=20, seed=3)
    b = simulate(xyz, val, tgt, MODEL, n_real=20, seed=3, normal_scheme="iid")
    assert np.array_equal(a.values, b.values)


def test_antithetic_pairs_mirror():
    u = _normals(np.random.default_rng(0), 20, "antithetic")
    assert np.allclose(u[:10], -u[10:]) and abs(u.sum()) < 1e-12


def test_stratified_has_one_draw_per_stratum():
    n = 25
    u = _normals(np.random.default_rng(0), n, "stratified")
    strata = np.sort(np.floor(norm.cdf(u) * n).astype(int))
    assert np.array_equal(strata, np.arange(n))


@pytest.mark.parametrize("scheme", ["antithetic", "stratified"])
def test_other_schemes_run_and_keep_the_marginal_law(scheme):
    xyz, val, tgt = _case()
    far = np.array([[5000.0, 5000.0, 5000.0]])               # no neighbours: the prior N(0, 1) in normal-score space
    sim = simulate(xyz, val, far, MODEL, n_real=4000, n_paths=5, seed=9, normal_scheme=scheme)
    assert abs(sim.gauss.mean()) < 0.06 and abs(sim.gauss.std() - 1.0) < 0.06
    other = simulate(xyz, val, tgt, MODEL, n_real=40, seed=3, normal_scheme=scheme, return_conditional=True)
    assert np.isfinite(other.values).all() and other.cond_var.min() > 0


def test_unknown_scheme_is_rejected():
    xyz, val, tgt = _case()
    with pytest.raises(ValueError, match="normal_scheme"):
        simulate(xyz, val, tgt, MODEL, n_real=10, normal_scheme="sobol")
