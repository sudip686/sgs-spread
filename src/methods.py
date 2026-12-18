"""Competing and geology-conditioned predictive ensembles, all with one interface.

Every method returns an array of shape (n_real, n_test): an ensemble of plausible
TGC values at each withheld assay, so one scoring pipeline (metrics.summarise)
serves every method. Methods use training data only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate

BASE_MODEL = CovModel(ranges_m=(250.0, 200.0, 20.0))
MIN_CLASS_N = 40  # smallest training subset used for a stratified simulation
KNN_K = 7
LOCAL_SD_K = 12


@dataclass(frozen=True)
class Ensemble:
    values: np.ndarray
    n_fallback: int = 0


def sgs_ensemble(xyz_tr, v_tr, xyz_te, n_real, seed, model: CovModel = BASE_MODEL) -> Ensemble:
    r = simulate(xyz_tr, v_tr, xyz_te, model, n_real=n_real, seed=seed)
    return Ensemble(r.values, r.n_fallback)


def knn_class(xyz_tr, cls_tr, xyz_te, model: CovModel = BASE_MODEL, k: int = KNN_K) -> np.ndarray:
    """Predicted class = majority of the k nearest training samples (anisotropic distance)."""
    tree = cKDTree(model.scale(xyz_tr))
    _, nb = tree.query(model.scale(xyz_te), k=min(k, len(xyz_tr)))
    labels, codes = np.unique(cls_tr, return_inverse=True)
    votes = np.apply_along_axis(lambda r: np.bincount(r, minlength=len(labels)).argmax(),
                                1, codes[np.atleast_2d(nb)])
    return labels[votes]


def stratified_ensemble(xyz_tr, v_tr, cls_tr, xyz_te, cls_te, n_real, seed,
                        model: CovModel = BASE_MODEL, min_n: int = MIN_CLASS_N) -> Ensemble:
    """Simulate each class separately from same-class training data (hard boundaries).

    ``cls_te`` is the true class for an 'oracle' run or ``knn_class`` output for a
    'predicted' run. A class with fewer than ``min_n`` training samples falls back
    to all training data.
    """
    out = np.empty((n_real, len(xyz_te)))
    n_fb = 0
    for j, c in enumerate(np.unique(cls_te)):
        te = cls_te == c
        tr = cls_tr == c
        if tr.sum() < min_n:
            tr = np.ones_like(tr, dtype=bool)
        r = simulate(xyz_tr[tr], v_tr[tr], xyz_te[te], model, n_real=n_real, seed=seed + 7919 * (j + 1))
        out[:, te] = r.values
        n_fb += r.n_fallback
    return Ensemble(out, n_fb)


def sk_gaussian_ensemble(xyz_tr, v_tr, xyz_te, n_real, seed, model: CovModel = BASE_MODEL,
                         max_nb: int = 20) -> Ensemble:
    """Simple kriging in normal-score space with a Gaussian error, no simulation.

    Same covariance, transform and neighbourhood as the SGS engine; the predictive
    distribution is N(kriging mean, kriging variance) back-transformed.
    """
    w = cell_decluster_weights(xyz_tr)
    ns = NormalScore.fit(v_tr, w)
    y = ns.forward(v_tr)
    p_tr, p_te = model.scale(xyz_tr), model.scale(xyz_te)
    tree = cKDTree(p_tr)
    k = min(max_nb, len(p_tr))
    _, nb = tree.query(p_te, k=k)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_real, len(p_te)))
    mu, var = np.zeros(len(p_te)), np.ones(len(p_te))
    for i in range(len(p_te)):
        idx = nb[i]
        h = np.linalg.norm(p_tr[idx][:, None] - p_tr[idx][None], axis=2)
        k_mat = model.cov_from_h(h)
        k_vec = model.cov_from_h(np.linalg.norm(p_tr[idx] - p_te[i], axis=1))
        lam = np.linalg.solve(k_mat + 1e-9 * np.eye(k), k_vec)
        mu[i] = lam @ y[idx]
        var[i] = max(1.0 - lam @ k_vec, 1e-6)
    return Ensemble(ns.backward(mu[None, :] + np.sqrt(var)[None, :] * z))


def local_scale_ensemble(ens: np.ndarray, xyz_tr, v_tr, xyz_te, holes_tr, model: CovModel = BASE_MODEL,
                         k: int = LOCAL_SD_K, clip=(0.5, 2.0)) -> Ensemble:
    """Rescale ensemble spread by the local data variability (heteroscedastic correction).

    s_i = sd of the k nearest training values / its median over training points
    (computed from OTHER holes only, as a withheld hole sees), clipped; deviations from the
    ensemble mean are multiplied by s_i. No parameter is tuned on the withheld data.
    """
    p_tr, p_te = model.scale(xyz_tr), model.scale(xyz_te)
    tree = cKDTree(p_tr)
    _, nb_te = tree.query(p_te, k=min(k, len(p_tr)))
    wide = min(len(p_tr), 6 * k)
    _, nb_all = tree.query(p_tr, k=wide)
    holes_tr = np.asarray(holes_tr)
    sd_tr = np.empty(len(p_tr))
    for i in range(len(p_tr)):
        other = nb_all[i][holes_tr[nb_all[i]] != holes_tr[i]][:k]
        sd_tr[i] = v_tr[other].std() if len(other) > 2 else np.nan
    sd_te = v_tr[nb_te].std(axis=1)
    sd_tr = sd_tr[np.isfinite(sd_tr)]
    s = np.clip(sd_te / np.median(sd_tr), *clip)
    mean = ens.mean(axis=0)
    return Ensemble(np.maximum(mean + (ens - mean) * s, 0.0))


def rf_conformal_ensemble(xyz_tr, v_tr, holes_tr, xyz_te, n_real, seed,
                          model: CovModel = BASE_MODEL, inner_folds: int = 3) -> Ensemble:
    """Random-forest point prediction + empirical residuals from hole-grouped inner CV.

    A distribution-free machine-learning baseline: the ensemble is the prediction plus
    residuals drawn from out-of-hole predictions on the training set.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    def feats(xyz):
        return np.hstack([xyz, model.scale(xyz)])

    def fit(x, y):
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=1,
                                     random_state=seed).fit(x, y)

    x_tr, x_te = feats(xyz_tr), feats(xyz_te)
    resid = np.empty(len(v_tr))
    for a, b in GroupKFold(n_splits=inner_folds).split(x_tr, v_tr, holes_tr):
        resid[b] = v_tr[b] - fit(x_tr[a], v_tr[a]).predict(x_tr[b])
    pred = fit(x_tr, v_tr).predict(x_te)
    rng = np.random.default_rng(seed)
    draws = rng.choice(resid, size=(n_real, len(pred)))
    return Ensemble(np.maximum(pred[None, :] + draws, 0.0))


METHOD_LABELS = {
    "sgs_base": "SGS, geology-aligned covariance (base)",
    "sk_gaussian": "Simple kriging + Gaussian error",
    "rf_conformal": "Random forest + residual ensemble",
    "sgs_localscale": "SGS, spread rescaled by local data variability",
    "sgs_lith_oracle": "SGS stratified by logged lithology (true class)",
    "sgs_lith_pred": "SGS stratified by predicted lithology",
    "sgs_weath_oracle": "SGS stratified by logged weathering (true class)",
    "sgs_weath_pred": "SGS stratified by predicted weathering",
    "sgs_lith_soft": "SGS with class drawn from neighbour-vote probabilities (lithology)",
    "sgs_weath_soft": "SGS with class drawn from neighbour-vote probabilities (weathering)",
    "sgs_recal": "SGS, spread recalibrated from inner hole-grouped CV",
}


def all_methods(df, train_idx, test_idx, n_real: int, seed: int) -> tuple[dict[str, Ensemble], dict]:
    """Run every method on one train/test split. Returns (ensembles, class-prediction accuracy)."""
    from recal import recalibrated_ensemble, soft_stratified_ensemble

    xyz = df[["x", "y", "z"]].to_numpy()
    v = df["tgc_pct"].to_numpy()
    xt, xe = xyz[train_idx], xyz[test_idx]
    vt = v[train_idx]
    base = sgs_ensemble(xt, vt, xe, n_real, seed)
    out = {
        "sgs_base": base,
        "sk_gaussian": sk_gaussian_ensemble(xt, vt, xe, n_real, seed),
        "rf_conformal": rf_conformal_ensemble(xt, vt, df["hole_id"].to_numpy()[train_idx], xe, n_real, seed),
        "sgs_localscale": local_scale_ensemble(base.values, xt, vt, xe, df["hole_id"].to_numpy()[train_idx]),
    }
    out["sgs_recal"], recal_par = recalibrated_ensemble(xt, vt, df["hole_id"].to_numpy()[train_idx], xe, base, seed + 17)
    acc = {"recal_params": recal_par}
    for tag, col in (("lith", "litho_grp"), ("weath", "weath_grp")):
        c = df[col].to_numpy()
        ct, ce = c[train_idx], c[test_idx]
        cp = knn_class(xt, ct, xe)
        out[f"sgs_{tag}_oracle"] = stratified_ensemble(xt, vt, ct, xe, ce, n_real, seed + 11)
        out[f"sgs_{tag}_pred"] = stratified_ensemble(xt, vt, ct, xe, cp, n_real, seed + 13)
        out[f"sgs_{tag}_soft"] = soft_stratified_ensemble(xt, vt, ct, xe, n_real, seed + 19)
        acc[tag] = {"accuracy": float((cp == ce).mean()), "n_correct": int((cp == ce).sum()), "n": int(len(ce)),
                    "majority_rate": float(max((ce == u).mean() for u in np.unique(ce)))}
    return out, acc
