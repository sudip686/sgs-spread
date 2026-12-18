"""Rao-Blackwellised ensemble summaries for sequential Gaussian simulation, and spatial smoothing of spread maps.

At every target SGS draws Y ~ N(m, v) with (m, v) the simple-kriging mean and variance given the data and the
already simulated neighbours. Averaging g(Y) over realisations estimates E[g(Y)]; averaging E[g(Y) | m, v] instead
(computed here by Gauss-Hermite quadrature through the back-transform) is unbiased and has smaller Monte Carlo variance
(Rao-Blackwell theorem). Spread uses the law of total variance: Var(Z) = E[Var(Z|m,v)] + Var(E[Z|m,v]).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.spatial import cKDTree
from scipy.stats import norm

from sgs_lite import NormalScore


@dataclass(frozen=True)
class ConditionalMoments:
    """Per-realisation conditional moments of the back-transformed grade, each (n_real, n_targets)."""

    e1: np.ndarray    # E[Z | m, v]
    e2: np.ndarray    # E[Z^2 | m, v]
    p_above: np.ndarray  # P(Z > thr | m, v)


def conditional_moments(cond_mean: np.ndarray, cond_var: np.ndarray, nst: NormalScore, thr: float,
                        n_nodes: int = 24, chunk: int = 40) -> ConditionalMoments:
    x, w = hermegauss(n_nodes)
    w = w / w.sum()
    y_thr = float(nst.forward(np.array([thr]))[0])
    e1, e2, pa = (np.empty_like(cond_mean) for _ in range(3))
    sd = np.sqrt(cond_var)
    for a in range(0, cond_mean.shape[0], chunk):
        sl = slice(a, a + chunk)
        z = nst.backward(cond_mean[sl, :, None] + sd[sl, :, None] * x[None, None, :])
        e1[sl] = z @ w
        e2[sl] = (z * z) @ w
        pa[sl] = norm.sf((y_thr - cond_mean[sl]) / sd[sl])
    return ConditionalMoments(e1, e2, pa)


def rb_summaries(cm: ConditionalMoments, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, above-threshold occupancy and SD maps from the chosen realisations (rows)."""
    n = len(rows)
    e1, e2 = cm.e1[rows], cm.e2[rows]
    mean = e1.mean(0)
    mean_sq = mean ** 2 - e1.var(0, ddof=1) / n if n > 1 else mean ** 2   # unbiased E[Z]^2
    var = np.maximum(e2.mean(0) - mean_sq, 0.0)
    return {"mean": mean, "occ": cm.p_above[rows].mean(0), "sd": np.sqrt(var)}


def knn_smooth(values: np.ndarray, pts_scaled: np.ndarray, k: int) -> np.ndarray:
    """Average each target's value with its k-1 nearest targets (in the model-scaled space)."""
    if k <= 1 or len(values) <= k:
        return values.copy()
    _, idx = cKDTree(pts_scaled).query(pts_scaled, k=k)
    return values[idx].mean(axis=1)
