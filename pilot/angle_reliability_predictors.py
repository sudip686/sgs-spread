"""Two practical angles on real (TZcase) and synthetic data.

reliability : split-half reproducibility of the spread map. Two independent ensembles of n
              realisations are drawn at the same withheld targets; rho(sA, sB) is the rank
              reproducibility of the spread map at that ensemble size.
predictors  : what ranks the absolute error of the ensemble mean? spread, the mean itself, distance to
              the nearest training sample, local variability of nearby training grades (hole-cluster
              bootstrap for differences).
Local analysis; writes summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_any, make_hole_folds  # noqa: E402
from methods import BASE_MODEL, sgs_ensemble  # noqa: E402
from pilot_core import _partial_spearman  # noqa: E402
from reference import spearman  # noqa: E402
from synthetic import make_truth  # noqa: E402
from pilot_core import SCENARIOS  # noqa: E402

log = logging.getLogger("angles")
NS = (10, 25, 50, 100, 200, 400)
LOCAL_K = 12


def _folds(df, seed):
    return [(f.train_idx, f.test_idx) for f in make_hole_folds(df, 5, seed)]


def reliability(df, seed: int) -> dict:
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    out = {}
    for n in NS:
        sa, sb, ma = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(_folds(df, seed)):
            ea = sgs_ensemble(xyz[tr], y[tr], xyz[te], n, seed + 10 * k).values
            eb = sgs_ensemble(xyz[tr], y[tr], xyz[te], n, seed + 10 * k + 5000).values
            sa[te], sb[te], ma[te] = ea.std(0), eb.std(0), ea.mean(0)
        out[n] = {"rho_ab": spearman(sa, sb), "obs_spread_err": spearman(sa, np.abs(ma - y)),
                  "cv_s": float(sa.std() / sa.mean())}
        log.info("n=%d rho_ab=%.3f", n, out[n]["rho_ab"])
    return out


def predictors(df, seed: int, n_real: int, n_boot: int) -> dict:
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    holes = df["hole_id"].to_numpy()
    cols = {k: np.full(len(y), np.nan) for k in ("s", "mean", "dist", "local_sd")}
    for k, (tr, te) in enumerate(_folds(df, seed)):
        ens = sgs_ensemble(xyz[tr], y[tr], xyz[te], n_real, seed + k).values
        p_tr, p_te = BASE_MODEL.scale(xyz[tr]), BASE_MODEL.scale(xyz[te])
        tree = cKDTree(p_tr)
        d, nb = tree.query(p_te, k=LOCAL_K)
        cols["s"][te], cols["mean"][te] = ens.std(0), ens.mean(0)
        cols["dist"][te] = d[:, 0]
        cols["local_sd"][te] = y[tr][nb].std(axis=1)
    err = np.abs(cols["mean"] - y)
    names = ("s", "mean", "dist", "local_sd")
    res = {"n": int(len(y)), "n_real": n_real}
    res["spearman_with_abs_error"] = {k: spearman(cols[k], err) for k in names}
    res["partial_given_mean"] = {k: _partial_spearman(cols[k], err, cols["mean"]) for k in names if k != "mean"}
    uh = np.unique(holes)
    idx = {h: np.flatnonzero(holes == h) for h in uh}
    rng = np.random.default_rng(seed)
    diffs = {"s-dist": [], "s-local_sd": [], "s-mean": []}
    for _ in range(n_boot):
        pick = np.concatenate([idx[h] for h in rng.choice(uh, len(uh), replace=True)])
        r = {k: spearman(cols[k][pick], err[pick]) for k in names}
        diffs["s-dist"].append(r["s"] - r["dist"])
        diffs["s-local_sd"].append(r["s"] - r["local_sd"])
        diffs["s-mean"].append(r["s"] - r["mean"])
    res["bootstrap_diff_ci95"] = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in diffs.items()}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", default="tzcase_assay_geo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=99001000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load_any(a.data, a.format)
    out = {"tzcase_reliability": reliability(df, a.seed), "tzcase_predictors": predictors(df, a.seed, 100, 300)}
    log.info("tzcase done")
    syn = {}
    for name in ("null_matched", "skew_1.8"):
        rel = [reliability(make_truth(SCENARIOS[name], a.seed + 101 * i), a.seed + i) for i in range(6)]
        syn[name] = {str(n): {k: float(np.mean([r[n][k] for r in rel])) for k in rel[0][n]} for n in NS}
        out[f"synthetic_reliability_{name}"] = syn[name]
        log.info("synthetic %s done", name)
    Path(a.out).write_text(json.dumps(out, indent=1))
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
