"""Label-uncertainty-aware stratification, ensemble recalibration and spread-skill theory.

All functions use training data only. Pure NumPy/SciPy so they can be unit-tested.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from metrics import crps_ensemble
from methods import BASE_MODEL, KNN_K, MIN_CLASS_N, Ensemble, sgs_ensemble
from sgs_lite import CovModel, simulate


# ---------------------------------------------------------------- soft class labels
def knn_class_probs(xyz_tr, cls_tr, xyz_te, model: CovModel = BASE_MODEL, k: int = KNN_K):
    """Neighbour-vote class probabilities (anisotropic metric), Laplace-smoothed by 0.5 vote."""
    tree = cKDTree(model.scale(xyz_tr))
    _, nb = tree.query(model.scale(xyz_te), k=min(k, len(xyz_tr)))
    labels, codes = np.unique(cls_tr, return_inverse=True)
    nb = np.atleast_2d(nb)
    counts = np.stack([(codes[nb] == j).sum(axis=1) for j in range(len(labels))], axis=1) + 0.5
    return labels, counts / counts.sum(axis=1, keepdims=True)


def soft_stratified_ensemble(xyz_tr, v_tr, cls_tr, xyz_te, n_real, seed,
                             model: CovModel = BASE_MODEL, min_n: int = MIN_CLASS_N, k: int = KNN_K) -> Ensemble:
    """Each realisation draws its class at every target from the vote probabilities.

    Every class is simulated at all targets from its own training subset (fallback to all
    data when the class is small); the realisation then takes the value of the class it drew,
    so label uncertainty is mixed into the predictive distribution.
    """
    labels, p = knn_class_probs(xyz_tr, cls_tr, xyz_te, model, k)
    sims, n_fb = [], 0
    for j, c in enumerate(labels):
        tr = cls_tr == c
        if tr.sum() < min_n:
            tr = np.ones_like(tr, dtype=bool)
        r = simulate(xyz_tr[tr], v_tr[tr], xyz_te, model, n_real=n_real, seed=seed + 7919 * (j + 1))
        sims.append(r.values)
        n_fb += r.n_fallback
    sims = np.stack(sims)                                   # (n_class, n_real, n_te)
    u = np.random.default_rng([seed, 99]).random((n_real, len(xyz_te)))
    cum = np.cumsum(p, axis=1)                              # (n_te, n_class)
    pick = (u[:, :, None] > cum[None, :, :]).sum(axis=2).clip(max=len(labels) - 1)
    out = np.take_along_axis(sims, pick[None], axis=0)[0]
    return Ensemble(out, n_fb)


# ---------------------------------------------------------------- recalibration
GRID_K = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
GRID_B = (0.0, 0.5, 1.0, 1.5, 2.0)


def scale_ensemble(ens: np.ndarray, k: float, b: float, ref: float) -> np.ndarray:
    """New spread = k * s * (s/ref)^(b-1) with s the ensemble sd; b=1 is a global factor k."""
    mean = ens.mean(axis=0)
    s = np.maximum(ens.std(axis=0), 1e-9)
    f = k * (s / ref) ** (b - 1.0)
    return np.maximum(mean + (ens - mean) * f, 0.0)


def fit_recalibration(ens_oof: np.ndarray, obs_oof: np.ndarray) -> tuple[float, float, float]:
    """Choose (k, b) minimising mean CRPS on out-of-hole predictions; returns (k, b, ref)."""
    ref = float(np.median(ens_oof.std(axis=0)))
    best = (np.inf, 1.0, 1.0)
    for b in GRID_B:
        for k in GRID_K:
            c = float(crps_ensemble(scale_ensemble(ens_oof, k, b, ref), obs_oof).mean())
            if c < best[0]:
                best = (c, k, b)
    return best[1], best[2], ref


def recalibrated_ensemble(xyz_tr, v_tr, holes_tr, xyz_te, base: Ensemble, seed: int,
                          model: CovModel = BASE_MODEL, inner_folds: int = 3, n_inner: int = 40) -> tuple[Ensemble, dict]:
    """Learn a spread correction from hole-grouped inner CV on the training set only."""
    from sklearn.model_selection import GroupKFold

    oof = np.full((n_inner, len(v_tr)), np.nan)
    for i, (a, b) in enumerate(GroupKFold(n_splits=inner_folds).split(xyz_tr, v_tr, holes_tr)):
        oof[:, b] = sgs_ensemble(xyz_tr[a], v_tr[a], xyz_tr[b], n_inner, seed + 31 * i, model).values
    k, b_exp, ref = fit_recalibration(oof, v_tr)
    return Ensemble(scale_ensemble(base.values, k, b_exp, ref), base.n_fallback), {"k": k, "b": b_exp}


# ---------------------------------------------------------------- spread-skill theory
def expected_pearson_rho(cv: float) -> float:
    """corr(s, |e|) for a calibrated Gaussian forecast |e| = s|z| with spread s of coefficient of variation cv.

    Cov(s, s|z|) = sqrt(2/pi) Var(s);  Var(s|z|) = E[s^2] - (2/pi) E[s]^2.
    """
    c = np.sqrt(2.0 / np.pi)
    return float(c * cv / np.sqrt(1.0 - 2.0 / np.pi + cv ** 2))


def simulated_spearman(spread: np.ndarray, n_rep: int = 200, seed: int = 0) -> tuple[float, float]:
    """Mean and sd of Spearman(s, |e|) when errors are exactly calibrated: e = s z, z ~ N(0,1)."""
    rng = np.random.default_rng(seed)
    r = [spearmanr(spread, np.abs(spread * rng.standard_normal(len(spread))))[0] for _ in range(n_rep)]
    return float(np.mean(r)), float(np.std(r))
