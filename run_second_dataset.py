"""Experiment E: an independent open drillhole dataset (BCGS assessment-report Cu, ppm).

Same verification pipeline as the TZcase study, run on another deposit type. Because the
data are fan/pad drilling, folds are formed from collar clusters (single linkage, --pad-m)
so that neighbouring holes from one pad are withheld together. The covariance model is
refitted inside every outer training fold from the training samples only (no information from withheld
pads), and a grade-ensemble reference for the spread-error correlation is computed per fold.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import least_squares
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from metrics import crps_ensemble, summarise  # noqa: E402
from methods import sk_gaussian_ensemble, sgs_ensemble  # noqa: E402
from recal import expected_pearson_rho, recalibrated_ensemble, simulated_spearman  # noqa: E402
from reference import summarise_reference  # noqa: E402
from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate  # noqa: E402

log = logging.getLogger("second")


def load(path: str, min_samples: int) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d.rename(columns={"hole_id": "hole_id", "v": "tgc_pct"})[["hole_id", "x", "y", "z", "tgc_pct"]].dropna()
    d["hole_id"] = d["hole_id"].astype(str)
    n = d.groupby("hole_id").size()
    return d[d.hole_id.isin(n[n >= min_samples].index)].reset_index(drop=True)


def pad_folds(d: pd.DataFrame, n_folds: int, pad_m: float, seed: int):
    col = d.groupby("hole_id")[["x", "y"]].first()
    lab = fcluster(linkage(col.to_numpy(), "single"), pad_m, "distance")
    pads = pd.Series(lab, index=col.index)
    ids = np.array(sorted(set(lab)))
    shuffled = np.random.default_rng(seed).permutation(ids)
    out = []
    for chunk in np.array_split(shuffled, n_folds):
        te = d.hole_id.map(pads).isin(chunk).to_numpy()
        out.append((np.flatnonzero(~te), np.flatnonzero(te)))
    return out, int(len(ids))


def fit_model(xyz: np.ndarray, v: np.ndarray, max_lag: float = 400.0) -> CovModel:
    """Isotropic exponential (nugget, range) fitted to the normal-score semivariogram, strike/dip frame off."""
    ns = NormalScore.fit(v, cell_decluster_weights(xyz, (50.0, 50.0, 50.0)))
    y = ns.forward(v)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(y), (2, 400000))
    h = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    g = 0.5 * (y[i] - y[j]) ** 2
    bins = np.linspace(0, max_lag, 21)
    c = np.digitize(h, bins)
    hm = np.array([h[c == k].mean() for k in range(1, 21) if (c == k).sum() > 50])
    gm = np.array([g[c == k].mean() for k in range(1, 21) if (c == k).sum() > 50])

    def res(p):
        nug, rng_ = p
        return nug + (1 - nug) * (1 - np.exp(-3 * hm / rng_)) - gm

    sol = least_squares(res, [0.3, 100.0], bounds=([0.0, 10.0], [0.9, 2000.0]))
    nug, rg = sol.x
    return CovModel(ranges_m=(rg, rg, rg), nugget=float(nug), strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--min-samples", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pad-m", type=float, default=50.0)
    ap.add_argument("--n-real", type=int, default=100)
    ap.add_argument("--n-pseudo", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    d = load(a.data, a.min_samples)
    xyz, v, holes = d[["x", "y", "z"]].to_numpy(), d.tgc_pct.to_numpy(), d.hole_id.to_numpy()
    full = fit_model(xyz, v)  # descriptive only: never used to forecast a withheld sample
    res = {"n": int(len(d)), "n_holes": int(d.hole_id.nunique()),
           "model_all_data": {"range_m": full.ranges_m[0], "nugget": full.nugget},
           "skew": float(pd.Series(v).skew()), "repeats": [], "fold_models": []}
    ref_rows = []
    for r in range(a.repeats):
        folds, n_pads = pad_folds(d, a.folds, a.pad_m, a.seed + r)
        res["n_pads"] = n_pads
        names = ("base", "sk", "recal")
        ens = {m: np.full((a.n_real, len(v)), np.nan) for m in names}
        clim = np.full_like(ens["base"], np.nan)
        pseudo = np.full((a.n_pseudo, len(v)), np.nan)
        dist = []
        for k, (tr, te) in enumerate(folds):
            s = a.seed + 1000 * r + k
            model = fit_model(xyz[tr], v[tr])
            res["fold_models"].append({"repeat": r, "fold": k, "range_m": model.ranges_m[0], "nugget": model.nugget})
            b = sgs_ensemble(xyz[tr], v[tr], xyz[te], a.n_real, s, model)
            ens["base"][:, te] = b.values
            ens["sk"][:, te] = sk_gaussian_ensemble(xyz[tr], v[tr], xyz[te], a.n_real, s, model).values
            ens["recal"][:, te] = recalibrated_ensemble(xyz[tr], v[tr], holes[tr], xyz[te], b, s + 17, model)[0].values
            pseudo[:, te] = simulate(xyz[tr], v[tr], xyz[te], model, n_real=a.n_pseudo, n_paths=10, seed=s + 555555).values
            clim[:, te] = np.random.default_rng([s, 5]).choice(v[tr], size=(a.n_real, len(te)))
            from scipy.spatial import cKDTree
            dist.append(cKDTree(xyz[tr]).query(xyz[te])[0])
            log.info("repeat %d fold %d", r, k)
        row = {m: summarise(e, v, clim) for m, e in ens.items()}
        sp = ens["base"].std(axis=0)
        row["spearman"] = float(spearmanr(sp, np.abs(ens["base"].mean(axis=0) - v))[0])
        row["spread_cv"] = float(sp.std() / sp.mean())
        ref_rows.append({"spread": sp, "mean": ens["base"].mean(axis=0), "obs": v, "pseudo": pseudo, "holes": holes})
        row["exp_pearson"] = expected_pearson_rho(row["spread_cv"])
        row["exp_spearman"] = simulated_spearman(sp, 100, a.seed)[0]
        cb = crps_ensemble(ens["base"], v).mean()
        row["gain_sk"] = float(cb - crps_ensemble(ens["sk"], v).mean())
        row["gain_recal"] = float(cb - crps_ensemble(ens["recal"], v).mean())
        row["dist_median_m"] = float(np.median(np.concatenate(dist)))
        res["repeats"].append(row)
    res["reference"] = summarise_reference(ref_rows, a.seed, 200)
    fm = pd.DataFrame(res["fold_models"])
    res["fold_model_summary"] = {"range_m": [float(fm.range_m.min()), float(fm.range_m.max())],
                                 "nugget": [float(fm.nugget.min()), float(fm.nugget.max())]}
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
