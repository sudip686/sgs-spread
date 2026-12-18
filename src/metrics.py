"""Ensemble-forecast calibration and accuracy metrics (pure functions)."""
from __future__ import annotations

import numpy as np

DEFAULT_LEVELS = (0.5, 0.8, 0.9)


def crps_ensemble(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """CRPS per target. ens: (n_real, n_targets); obs: (n_targets,)."""
    ens = np.asarray(ens, float)
    obs = np.asarray(obs, float)
    n = ens.shape[0]
    term1 = np.abs(ens - obs).mean(axis=0)
    s = np.sort(ens, axis=0)
    ranks = np.arange(1, n + 1)[:, None]
    # mean |X - X'| over all ordered pairs via sorted-order identity
    term2 = (2.0 * (2 * ranks - n - 1) * s).sum(axis=0) / (n * n)
    return term1 - 0.5 * term2


def pit_values(ens: np.ndarray, obs: np.ndarray, rng_seed: int = 0) -> np.ndarray:
    """Randomised PIT (handles ties/point masses at the lower bound)."""
    ens = np.asarray(ens, float)
    obs = np.asarray(obs, float)
    below = (ens < obs).mean(axis=0)
    equal = (ens == obs).mean(axis=0)
    u = np.random.default_rng(rng_seed).uniform(size=obs.shape)
    return below + u * equal


def interval_coverage(ens: np.ndarray, obs: np.ndarray, levels=DEFAULT_LEVELS) -> dict:
    """Empirical coverage and mean width of central prediction intervals."""
    out = {}
    for lv in levels:
        lo = np.quantile(ens, (1 - lv) / 2, axis=0)
        hi = np.quantile(ens, 1 - (1 - lv) / 2, axis=0)
        out[lv] = {
            "coverage": float(((obs >= lo) & (obs <= hi)).mean()),
            "mean_width": float((hi - lo).mean()),
        }
    return out


def accuracy_curve(pit: np.ndarray, grid: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """Deutsch accuracy plot: fraction of PIT inside the symmetric p-interval."""
    p = np.linspace(0.0, 1.0, grid)
    frac = np.array([((pit >= (1 - q) / 2) & (pit <= 1 - (1 - q) / 2)).mean() for q in p])
    return p, frac


def accuracy_deviation(p: np.ndarray, frac: np.ndarray) -> float:
    """Weighted mean absolute deviation of the accuracy curve from the 1:1 line.

    Intervals that capture fewer observations than nominal (over-confident,
    frac < p) are weighted 2, conservative ones 1. 0 = perfect; lower is better.
    """
    w = np.where(frac >= p, 1.0, 2.0)
    return float(np.trapezoid(w * np.abs(frac - p), p))


def point_scores(ens: np.ndarray, obs: np.ndarray) -> dict:
    mean = np.asarray(ens).mean(axis=0)
    err = mean - obs
    return {
        "bias": float(err.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae": float(np.abs(err).mean()),
    }


def brier_exceedance(ens: np.ndarray, obs: np.ndarray, threshold: float) -> float:
    prob = (ens > threshold).mean(axis=0)
    return float(((prob - (obs > threshold)) ** 2).mean())


def summarise(ens: np.ndarray, obs: np.ndarray, clim: np.ndarray, threshold: float = 3.0) -> dict:
    """All metrics + CRPS skill vs a climatological (training-distribution) ensemble."""
    crps = float(crps_ensemble(ens, obs).mean())
    crps_clim = float(crps_ensemble(clim, obs).mean())
    pit = pit_values(ens, obs)
    p, frac = accuracy_curve(pit)
    return {
        **point_scores(ens, obs),
        "crps": crps,
        "crps_clim": crps_clim,
        "crpss": 1.0 - crps / crps_clim,
        "brier_gt_threshold": brier_exceedance(ens, obs, threshold),
        "brier_clim": brier_exceedance(clim, obs, threshold),
        "coverage": interval_coverage(ens, obs),
        "accuracy_p": p.tolist(),
        "accuracy_frac": frac.tolist(),
        "n_targets": int(obs.size),
    }
