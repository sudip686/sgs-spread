"""Angle: does the number of visiting paths limit the reproducibility of ensemble summaries?

Realisations that share a visiting path share their kriging weights and conditional variances, so an
ensemble of n realisations on P paths is not n independent draws of the spread. This script holds the
ensemble size fixed (``--n-real``) and varies the number of paths P, then measures split-half
reproducibility (two independent ensembles, A and B) of the SD map and the above-threshold occupancy.

Local analysis; writes summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from angle_analytic_limit import analytic_summaries, pearson, top_overlap  # noqa: E402
from data import load_any, make_hole_folds  # noqa: E402
from methods import BASE_MODEL  # noqa: E402
from pilot_core import SCENARIOS  # noqa: E402
from reference import spearman  # noqa: E402
from sgs_lite import simulate  # noqa: E402
from synthetic import make_truth  # noqa: E402

log = logging.getLogger("paths")


def _task(args: tuple) -> tuple[int, int, str, int, dict[str, np.ndarray]]:
    ds, fold, label, n_paths, xyz_tr, y_tr, xyz_te, thr, seed, n_real = args
    v = simulate(xyz_tr, y_tr, xyz_te, BASE_MODEL, n_real=n_real, n_paths=n_paths, seed=seed).values
    return ds, fold, label, n_paths, {"sd": v.std(0), "mean": v.mean(0), "occ": (v > thr).mean(0)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", default="tzcase_assay_geo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=99003000)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--paths", type=int, nargs="*", default=[5, 20, 100, 200])
    ap.add_argument("--fields", type=int, default=3)
    ap.add_argument("--scenarios", nargs="*", default=["null_matched", "skew_1.8"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tzcase = load_any(a.data, a.format)
    prev = float((tzcase["tgc_pct"] > a.threshold).mean())
    sets = [("tzcase", tzcase, a.threshold, a.seed)]
    for name in a.scenarios:
        for i in range(a.fields):
            df = make_truth(SCENARIOS[name], a.seed + 101 * i)
            sets.append((f"{name}_{i}", df, float(np.quantile(df["tgc_pct"], 1.0 - prev)), a.seed + i))
    tasks, meta = [], {}
    for ds, (name, df, thr, seed) in enumerate(sets):
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        folds = [(f.train_idx, f.test_idx) for f in make_hole_folds(df, 5, seed)]
        meta[ds] = (xyz, y, folds, thr)
        for k, (tr, te) in enumerate(folds):
            for label, off in (("A", 0), ("B", 5000)):
                for p in a.paths:
                    tasks.append((ds, k, label, p, xyz[tr], y[tr], xyz[te], thr, seed + 10 * k + off, a.n_real))
    log.info("%d datasets, %d tasks, n_real=%d, paths=%s", len(sets), len(tasks), a.n_real, a.paths)
    parts: dict = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for done, (ds, k, label, p, out) in enumerate(pool.map(_task, tasks, chunksize=1), 1):
            parts[(ds, k, label, p)] = out
            if done % 20 == 0:
                log.info("tasks %d/%d", done, len(tasks))
    results = {}
    for ds, (name, df, thr, seed) in enumerate(sets):
        xyz, y, folds, thr = meta[ds]
        n_t = len(y)
        ana = np.full(n_t, np.nan)
        for k, (tr, te) in enumerate(folds):
            ana[te] = analytic_summaries(xyz[tr], y[tr], xyz[te], thr)["sd"]
        res = {}
        for p in a.paths:
            def stitch(label: str, key: str) -> np.ndarray:
                arr = np.full(n_t, np.nan)
                for k, (_, te) in enumerate(folds):
                    arr[te] = parts[(ds, k, label, p)][key]
                return arr
            sa, sb = stitch("A", "sd"), stitch("B", "sd")
            res[str(p)] = {
                "rho_ab_sd": spearman(sa, sb), "pearson_sd": pearson(sa, sb),
                "top10_overlap_sd": top_overlap(sa, sb),
                "rho_ab_occ": spearman(stitch("A", "occ"), stitch("B", "occ")),
                "rho_ab_mean": spearman(stitch("A", "mean"), stitch("B", "mean")),
                "rho_to_analytic_sd": spearman(0.5 * (sa + sb), ana),
                "cv_sd": float(sa.std() / sa.mean()),
            }
        results[name] = res
        log.info("%s done", name)
    Path(a.out).write_text(json.dumps({"n_real": a.n_real, "results": results}, indent=1))
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
