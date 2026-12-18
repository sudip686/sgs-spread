"""Protocol section 9, R2: reproducibility of ensemble summaries at point support vs composite support.

Composites average k consecutive withheld samples of one hole (per realisation, arithmetic mean of simulated grades), so the
simulated and the observed composite refer to the same interval. Two independent ensembles (A, B) per pair, nested n; rank agreement of the
mean, occupancy and SD maps between A and B at point and composite support. Local analysis; summary statistics only.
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

from angle_analytic_limit import summarise  # noqa: E402
from data import load_any  # noqa: E402
from methods import sgs_ensemble  # noqa: E402
from reference import spearman  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402

log = logging.getLogger("support")
NS = (25, 100, 400)
SUMS = ("mean", "occ", "sd")


def composite_groups(df: pd.DataFrame, te: np.ndarray, k: int) -> list[np.ndarray]:
    """Positions (within ``te``) of k consecutive samples of one hole, ordered by depth (z descending); incomplete groups dropped."""
    t = df.iloc[te][["hole_id", "z"]].assign(pos=np.arange(len(te))).sort_values(["hole_id", "z"], ascending=[True, False])
    t["grp"] = t.groupby("hole_id").cumcount() // k
    out = []
    for _, g in t.groupby(["hole_id", "grp"]):
        if len(g) == k:
            out.append(g["pos"].to_numpy())
    return out


def block_groups(df: pd.DataFrame, te: np.ndarray, side: float, min_n: int = 5) -> list[np.ndarray]:
    """Positions (within ``te``) of the withheld samples falling in each cubic cell of the given side; cells with < min_n samples dropped."""
    xyz = df.iloc[te][["x", "y", "z"]].to_numpy()
    cell = np.floor((xyz - xyz.min(axis=0)) / side).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    return [g for g in np.split(order, bounds) if len(g) >= min_n]


def _task(args: tuple) -> tuple[int, str, int, dict]:
    r, label, k_fold, xyz_tr, y_tr, xyz_te, thr, seed, model, groups, ns = args
    ens = sgs_ensemble(xyz_tr, y_tr, xyz_te, ns[-1], seed, model).values
    comp = np.stack([ens[:, g].mean(axis=1) for g in groups], axis=1) if groups else np.zeros((ens.shape[0], 0))
    out = {}
    for n in ns:
        rows = np.round(np.linspace(0, ns[-1] - 1, n)).astype(int)
        out[n] = {"point": summarise(ens[rows], thr), "comp": summarise(comp[rows], thr)}
    return r, label, k_fold, out


def run_dataset(name: str, df: pd.DataFrame, seed: int, pairs: int, workers: int, comp_k: int, ns: tuple[int, ...], mode: str = "composite") -> dict:
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    thr = float(np.quantile(y, 1 - 0.615))
    folds, _ = pad_folds(df, 5, 50.0, seed)
    models = [fit_model(xyz[tr], y[tr]) for tr, _ in folds]
    groups = [composite_groups(df, te, comp_k) if mode == "composite" else block_groups(df, te, models[k].ranges_m[0] / 4.0)
              for k, (_, te) in enumerate(folds)]
    tasks = [(r, lab, k, xyz[tr], y[tr], xyz[te], thr, seed + 97 * r + 10 * k + off, models[k], groups[k], ns)
             for r in range(pairs) for lab, off in (("A", 0), ("B", 500000)) for k, (tr, te) in enumerate(folds)]
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, lab, k, out in pool.map(_task, tasks, chunksize=1):
            parts[(r, lab, k)] = out
    res = {"name": name, "mode": mode, "k": comp_k, "n_composites": int(sum(len(g) for g in groups)), "n_points": int(len(y)), "pairs": pairs, "rho": {}}
    for sup in ("point", "comp"):
        for n in ns:
            for s in SUMS:
                vals = []
                for r in range(pairs):
                    a = np.concatenate([parts[(r, "A", k)][n][sup][s] for k in range(len(folds))])
                    b = np.concatenate([parts[(r, "B", k)][n][sup][s] for k in range(len(folds))])
                    vals.append(spearman(a, b))
                res["rho"][f"{sup}_{s}_{n}"] = float(np.mean(vals))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--tzcase", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=("composite", "block"), default="composite")
    ap.add_argument("--ns", type=int, nargs="+", default=list(NS))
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
        res = run_dataset(name, df, a.base_seed + 1000 * i, a.pairs, a.workers, a.k, tuple(a.ns), a.mode)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        log.info("%s done: %d composites of %d points", name, res["n_composites"], res["n_points"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
