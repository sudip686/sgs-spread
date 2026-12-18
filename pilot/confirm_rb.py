"""Protocol section 12: reproducibility of Rao-Blackwellised and smoothed ensemble summaries vs raw summaries.

Per dataset: pad-grouped 5-fold, per-fold fitted covariance, R independent (A, B) pairs of up to 400 SGS realisations that also return the
conditional kriging mean/variance at every node. Raw, RB, SM (smoothed raw SD), RB+SM summaries for nested n. Output: rank agreement between A and B,
RB-vs-raw agreement at n = 400, and the share of the largest errors captured by each SD map. Summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from confirm_run import capture  # noqa: E402
from data import load_any  # noqa: E402
from reference import spearman  # noqa: E402
from rb_summaries import conditional_moments, knn_smooth, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402

log = logging.getLogger("rb")
NS = (25, 50, 100, 200, 400)
K_SMOOTH = 10
VARIANTS = ("raw_mean", "raw_occ", "raw_sd", "rb_mean", "rb_occ", "rb_sd", "sm_sd", "rbsm_sd")


def summaries_for(res, nst, thr, model, targets_xyz, n: int, cm) -> dict[str, np.ndarray]:
    rows = np.round(np.linspace(0, res.values.shape[0] - 1, n)).astype(int)
    v = res.values[rows]
    raw = {"raw_mean": v.mean(0), "raw_occ": (v > thr).mean(0), "raw_sd": v.std(0)}
    rb = rb_summaries(cm, rows)
    pts = model.scale(targets_xyz)
    return {**raw, "rb_mean": rb["mean"], "rb_occ": rb["occ"], "rb_sd": rb["sd"],
            "sm_sd": knn_smooth(raw["raw_sd"], pts, K_SMOOTH), "rbsm_sd": knn_smooth(rb["sd"], pts, K_SMOOTH)}


def _task(args: tuple):
    r, label, k, xyz_tr, y_tr, xyz_te, thr, seed, model = args
    res = simulate(xyz_tr, y_tr, xyz_te, model, n_real=NS[-1], seed=seed, return_conditional=True)
    nst = NormalScore.fit(y_tr, cell_decluster_weights(xyz_tr, (200.0, 200.0, 5.0)))
    cm = conditional_moments(res.cond_mean, res.cond_var, nst, thr)
    return r, label, k, {n: summaries_for(res, nst, thr, model, xyz_te, n, cm) for n in NS}


def stitch(parts, r, label, n, key, folds, n_t):
    arr = np.full(n_t, np.nan)
    for k, (_, te) in enumerate(folds):
        arr[te] = parts[(r, label, k)][n][key]
    return arr


def run_dataset(name: str, df: pd.DataFrame, seed: int, pairs: int, workers: int) -> dict:
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    thr = float(np.quantile(y, 1 - 0.615))
    folds, _ = pad_folds(df, 5, 50.0, seed)
    models = [fit_model(xyz[tr], y[tr]) for tr, _ in folds]
    tasks = [(r, lab, k, xyz[tr], y[tr], xyz[te], thr, seed + 97 * r + 10 * k + off, models[k])
             for r in range(pairs) for lab, off in (("A", 0), ("B", 500000)) for k, (tr, te) in enumerate(folds)]
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, lab, k, out in pool.map(_task, tasks, chunksize=1):
            parts[(r, lab, k)] = out
    n_t = len(y)
    agree = {f"{v}_{n}": float(np.mean([spearman(stitch(parts, r, "A", n, v, folds, n_t), stitch(parts, r, "B", n, v, folds, n_t))
                                         for r in range(pairs)])) for v in VARIANTS for n in NS}
    n_max = NS[-1]
    same = {f"{kind}": float(np.mean([spearman(stitch(parts, r, "A", n_max, f"rb_{kind}", folds, n_t), stitch(parts, r, "A", n_max, f"raw_{kind}", folds, n_t))
                                      for r in range(pairs)])) for kind in ("mean", "occ", "sd")}
    same["sm_vs_raw_sd"] = float(np.mean([spearman(stitch(parts, r, "A", n_max, "sm_sd", folds, n_t), stitch(parts, r, "A", n_max, "raw_sd", folds, n_t))
                                          for r in range(pairs)]))
    cross = {}
    for kind in ("mean", "occ", "sd"):
        obs = float(np.mean([spearman(stitch(parts, r, "A", n_max, f"rb_{kind}", folds, n_t), stitch(parts, r, "B", n_max, f"raw_{kind}", folds, n_t)) for r in range(pairs)]))
        cross[kind] = {"observed": obs, "implied_by_noise": float(np.sqrt(max(agree[f"rb_{kind}_{n_max}"], 0) * max(agree[f"raw_{kind}_{n_max}"], 0)))}
    cap = {}
    for v in ("raw_sd", "sm_sd", "rb_sd", "rbsm_sd"):
        vals = []
        for r in range(pairs):
            err = np.abs(0.5 * (stitch(parts, r, "A", n_max, "raw_mean", folds, n_t) + stitch(parts, r, "B", n_max, "raw_mean", folds, n_t)) - y)
            vals.append(capture(stitch(parts, r, "A", 100, v, folds, n_t), err, r))
        cap[v] = float(np.mean(vals))
    return {"name": name, "n_targets": int(n_t), "pairs": pairs, "agree": agree, "rb_vs_raw_n400": same, "cross_rbA_rawB_n400": cross, "capture_n100": cap}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--tzcase", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.tzcase:
        d = load_any(a.tzcase, "tzcase_assay_geo")
        d["hole_id"] = d["hole_id"].astype(str)
        jobs.append(("tzcase", d[["hole_id", "x", "y", "z", "tgc_pct"]]))
    for item in a.csv:
        name, path = item.split("=", 1)
        jobs.append((name, load(path, 20)))
    for i, (name, df) in enumerate(jobs):
        res = run_dataset(name, df, a.base_seed + 1000 * i, a.pairs, a.workers)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        log.info("%s done", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
