"""Reference distributions for the spread-error rank correlation.

Three quantities are compared in the paper:

* observed   Spearman(spread, |ensemble mean - withheld assay|)
* Gaussian   the same statistic when errors are exactly e = s z, z ~ N(0, 1), with s the observed spreads
* grade      the same statistic when the "truth" is another conditional realisation of the model
             itself (a pseudo-observed grade field), so spatial dependence between targets and the
             skewness introduced by back-transformation are preserved

All functions are pure NumPy/SciPy.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def gaussian_reference(spread: np.ndarray, n_rep: int = 200, seed: int = 0) -> np.ndarray:
    """Spearman(s, |e|) for e = s z with z ~ N(0,1): one value per replicate."""
    rng = np.random.default_rng(seed)
    s = np.asarray(spread, float)
    return np.array([spearman(s, np.abs(s * rng.standard_normal(len(s)))) for _ in range(n_rep)])


def grade_reference(spread: np.ndarray, mean: np.ndarray, pseudo: np.ndarray) -> np.ndarray:
    """Spearman(s, |mean - pseudo_j|) for each pseudo-observed field j (rows of ``pseudo``)."""
    return np.array([spearman(spread, np.abs(mean - p)) for p in pseudo])


def interval(x: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1.0 - level) / 2.0
    return [float(np.quantile(x, a)), float(np.quantile(x, 1.0 - a))]


def hole_bootstrap_difference(spread, mean, obs, pseudo, holes, n_boot: int, seed: int, n_pseudo_boot: int = 8):
    """Hole-cluster bootstrap of the observed correlation and of observed minus grade reference.

    ``spread``, ``mean``, ``obs`` and ``holes`` have length n; ``pseudo`` is (M, n). Each resample draws
    whole holes with replacement and recomputes all statistics on the resampled rows, so the observed
    correlation and the reference share the same hole sample (paired difference). Only the first
    ``n_pseudo_boot`` pseudo fields are used inside the bootstrap to bound the cost.
    """
    uh = np.unique(holes)
    idx = {h: np.flatnonzero(holes == h) for h in uh}
    rng = np.random.default_rng(seed)
    m = min(n_pseudo_boot, len(pseudo))
    r_obs, r_ref = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([idx[h] for h in rng.choice(uh, size=len(uh), replace=True)])
        s, mu = spread[pick], mean[pick]
        r_obs[b] = spearman(s, np.abs(mu - obs[pick]))
        r_ref[b] = np.mean([spearman(s, np.abs(mu - p[pick])) for p in pseudo[:m]])
    return r_obs, r_ref


def summarise_reference(per_repeat: list[dict], seed: int, n_boot: int = 200) -> dict:
    """Combine repeats. Each entry holds spread, mean, obs, pseudo (M, n), holes for one repeat."""
    out = {"observed": [], "gauss_mean": [], "gauss_all": [], "grade_mean": [], "grade_all": [], "spread_cv": []}
    boots_obs, boots_ref = [], []
    for i, r in enumerate(per_repeat):
        s, mu, y = r["spread"], r["mean"], r["obs"]
        out["observed"].append(spearman(s, np.abs(mu - y)))
        g = gaussian_reference(s, 200, seed + i)
        out["gauss_mean"].append(float(g.mean()))
        out["gauss_all"] += g.tolist()
        ref = grade_reference(s, mu, r["pseudo"])
        out["grade_mean"].append(float(ref.mean()))
        out["grade_all"] += ref.tolist()
        out["spread_cv"].append(float(s.std() / s.mean()))
        bo, br = hole_bootstrap_difference(s, mu, y, r["pseudo"], r["holes"], n_boot, seed + 100 + i)
        boots_obs.append(bo)
        boots_ref.append(br)
    bo, br = np.mean(boots_obs, axis=0), np.mean(boots_ref, axis=0)
    obs = float(np.mean(out["observed"]))
    return {
        "n_repeats": len(per_repeat),
        "spread_cv": float(np.mean(out["spread_cv"])),
        "observed": obs, "observed_ci95": interval(bo),
        "observed_per_repeat": out["observed"],
        "gaussian_mean": float(np.mean(out["gauss_mean"])), "gaussian_range95": interval(np.array(out["gauss_all"])),
        "grade_mean": float(np.mean(out["grade_mean"])), "grade_range95": interval(np.array(out["grade_all"])),
        "diff_vs_grade": float(np.mean(bo - br)), "diff_vs_grade_ci95": interval(bo - br),
        "obs_below_grade_range": bool(obs < interval(np.array(out["grade_all"]))[0]),
        "obs_below_gaussian_range": bool(obs < interval(np.array(out["gauss_all"]))[0]),
    }
