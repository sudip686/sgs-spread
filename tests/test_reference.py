"""Tests for the spread-error reference distributions and the buffered section-out folds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import buffered_block_folds  # noqa: E402
from reference import (gaussian_reference, grade_reference, hole_bootstrap_difference, interval,  # noqa: E402
                       spearman, summarise_reference)


def test_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    assert spearman(a, b) == pytest.approx(spearmanr(a, b)[0])


def test_gaussian_reference_zero_for_constant_spread_and_positive_for_variable():
    assert np.isnan(gaussian_reference(np.ones(300), 5, 1)).all()  # constant spread: correlation undefined
    near_const = 1.0 + 1e-6 * np.random.default_rng(9).standard_normal(300)
    assert abs(gaussian_reference(near_const, 100, 1).mean()) < 0.05
    s = np.exp(np.random.default_rng(2).normal(0, 0.8, 400))
    assert gaussian_reference(s, 50, 1).mean() > 0.25


def test_grade_reference_matches_observed_when_truth_is_exchangeable():
    """Truth and pseudo-fields come from the same model, so the observed correlation is not systematically different."""
    rng = np.random.default_rng(3)
    n, m = 600, 40
    s = np.exp(rng.normal(0, 0.5, n))
    mean = rng.normal(0, 1, n)
    draw = lambda: mean + s * rng.standard_normal(n)  # noqa: E731
    obs = [spearman(s, np.abs(mean - draw())) for _ in range(60)]
    ref = grade_reference(s, mean, np.stack([draw() for _ in range(m)]))
    assert abs(np.mean(obs) - ref.mean()) < 0.03


def test_interval_and_bootstrap_shapes():
    rng = np.random.default_rng(4)
    n = 300
    holes = np.repeat(np.arange(30), 10)
    s, mu, y = np.exp(rng.normal(0, 0.4, n)), rng.normal(size=n), rng.normal(size=n)
    pseudo = rng.normal(size=(10, n))
    bo, br = hole_bootstrap_difference(s, mu, y, pseudo, holes, 20, 5)
    assert bo.shape == br.shape == (20,)
    lo, hi = interval(bo)
    assert lo <= hi
    out = summarise_reference([{"spread": s, "mean": mu, "obs": y, "pseudo": pseudo, "holes": holes}], 1, 10)
    assert out["grade_range95"][0] <= out["grade_mean"] <= out["grade_range95"][1]
    assert out["diff_vs_grade_ci95"][0] <= out["diff_vs_grade_ci95"][1]


def test_buffered_block_folds_have_no_leakage():
    rng = np.random.default_rng(6)
    rows = []
    for h in range(40):
        x0, y0 = rng.uniform(0, 2000, 2)
        for k in range(8):
            rows.append((f"h{h}", x0, y0, 100 - 4 * k, 1.0))
    df = pd.DataFrame(rows, columns=["hole_id", "x", "y", "z", "tgc_pct"])
    folds = buffered_block_folds(df, 4, 250.0)
    seen = np.concatenate([f.test_idx for f in folds])
    assert sorted(seen) == list(range(len(df)))  # every sample is withheld exactly once
    xyz = df[["x", "y", "z"]].to_numpy()
    for f in folds:
        assert set(f.train_idx).isdisjoint(f.test_idx)
        assert cKDTree(xyz[f.test_idx]).query(xyz[f.train_idx])[0].min() > 250.0
