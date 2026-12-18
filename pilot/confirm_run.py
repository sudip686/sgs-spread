"""Confirmatory run following PROTOCOL_confirmatory.md.

Per dataset: pad-grouped 5-fold, covariance fitted on each training set, R independent ensemble pairs (A, B) of up to
800 realisations, nested n, analytic (ensemble-free) maps and delta-method reliability prediction, error-ranking and
targeting comparisons, and a pad-level bootstrap for pair 0. Writes one JSON per dataset; local analysis, summary
statistics only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from angle_analytic_limit import analytic_summaries, noise_signal, pearson, summarise, top_overlap  # noqa: E402
from data import load_any  # noqa: E402
from kcs_sim import kcs_simulate  # noqa: E402
from methods import sgs_ensemble  # noqa: E402
from pilot_core import _partial_spearman  # noqa: E402
from reference import spearman  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402

log = logging.getLogger("confirm")
NS_ALL: tuple[int, ...] = (10, 25, 50, 100, 200, 400, 800)
SUMS = ("mean", "occ", "sd", "w80")
CRITERIA = ("sd_A", "sd_B", "sd_analytic", "mean", "distance", "local_sd")
TOP = 0.10
PREVALENCE = 0.615


def perturb(m, range_mult: float, nugget_add: float):
    """Misspecified copy of a fitted covariance model (sensitivity runs only)."""
    return replace(m, ranges_m=tuple(r * range_mult for r in m.ranges_m), nugget=float(np.clip(m.nugget + nugget_add, 0.0, 0.9)))


def pad_ids(df: pd.DataFrame, pad_m: float) -> np.ndarray:
    col = df.groupby("hole_id")[["x", "y"]].first()
    lab = pd.Series(fcluster(linkage(col.to_numpy(), "single"), pad_m, "distance"), index=col.index)
    return df.hole_id.map(lab).to_numpy()


def _task(args: tuple) -> tuple[int, str, int, dict[int, dict[str, np.ndarray]]]:
    r, label, k, xyz_tr, y_tr, xyz_te, thr, seed, model, ns, algo = args
    sim = kcs_simulate(xyz_tr, y_tr, xyz_te, model, n_real=ns[-1], seed=seed) if algo == "kcs" else None
    ens = sim.values if sim is not None else sgs_ensemble(xyz_tr, y_tr, xyz_te, ns[-1], seed, model).values
    return r, label, k, {n: summarise(ens[np.round(np.linspace(0, ns[-1] - 1, n)).astype(int)], thr) for n in ns}


def capture(score: np.ndarray, err: np.ndarray, seed: int = 0) -> float:
    """Share of the top-10% largest errors found in the top-10% of targets ranked by ``score`` (random ties)."""
    rng = np.random.default_rng(seed)
    k = max(1, int(np.ceil(TOP * len(err))))
    flag = set(np.lexsort((rng.random(len(score)), -score))[:k].tolist())
    big = set(np.lexsort((rng.random(len(err)), -err))[:k].tolist())
    return len(flag & big) / k


def _stitch(parts: dict, r: int, label: str, n: int, key: str, folds, n_t: int) -> np.ndarray:
    arr = np.full(n_t, np.nan)
    for k, (_, te) in enumerate(folds):
        arr[te] = parts[(r, label, k)][n][key]
    return arr


def per_pair(parts: dict, r: int, folds, n_t: int, ns: tuple[int, ...]) -> dict:
    out: dict = {}
    for n in ns:
        row = {}
        for s in SUMS:
            row[f"rho_{s}"] = spearman(_stitch(parts, r, "A", n, s, folds, n_t), _stitch(parts, r, "B", n, s, folds, n_t))
        sa, sb = (_stitch(parts, r, lab, n, "sd", folds, n_t) for lab in ("A", "B"))
        row["pearson_sd"], row["top10_sd"] = pearson(sa, sb), top_overlap(sa, sb, seed=r)
        row.update({f"ns_{k}": v for k, v in noise_signal(sa, sb).items()})
        out[str(n)] = row
    return out


def criteria_for_pair(parts, r, folds, xyz, y, models, ana_sd, n_t, ns) -> tuple[dict[str, np.ndarray], np.ndarray]:
    mean = 0.5 * (_stitch(parts, r, "A", ns[-1], "mean", folds, n_t) + _stitch(parts, r, "B", ns[-1], "mean", folds, n_t))
    dist, lsd = np.full(n_t, np.nan), np.full(n_t, np.nan)
    for k, (tr, te) in enumerate(folds):
        tree = cKDTree(models[k].scale(xyz[tr]))
        d, nb = tree.query(models[k].scale(xyz[te]), k=12)
        dist[te], lsd[te] = d[:, 0], y[tr][nb].std(axis=1)
    crit = {"sd_A": _stitch(parts, r, "A", 100, "sd", folds, n_t), "sd_B": _stitch(parts, r, "B", 100, "sd", folds, n_t),
            "sd_analytic": ana_sd, "mean": mean, "distance": dist, "local_sd": lsd}
    return crit, np.abs(mean - y)


def error_block(crit: dict, err: np.ndarray, seed: int) -> dict:
    return {"rho_error": {k: spearman(v, err) for k, v in crit.items()},
            "partial_sd_given_mean": _partial_spearman(crit["sd_A"], err, crit["mean"]),
            "capture": {k: capture(v, err, seed) for k, v in crit.items()}}


def pad_bootstrap(pair0: dict, crit: dict, err: np.ndarray, pads: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ids = np.unique(pads)
    by_pad = {p: np.flatnonzero(pads == p) for p in ids}
    reps: dict[str, list[float]] = {k: [] for k in ("rho_sd_100", "rho_mean_100", *(f"cap_{c}" for c in CRITERIA), "cap_sdA_minus_mean",
                                                   "cap_sdA_minus_distance", "rho_sdAnalytic_err_minus_mean_err")}
    for _ in range(n_boot):
        idx = np.concatenate([by_pad[p] for p in rng.choice(ids, len(ids), replace=True)])
        reps["rho_sd_100"].append(spearman(pair0["sdA"][idx], pair0["sdB"][idx]))
        reps["rho_mean_100"].append(spearman(pair0["meanA"][idx], pair0["meanB"][idx]))
        caps = {c: capture(crit[c][idx], err[idx]) for c in CRITERIA}
        for c in CRITERIA:
            reps[f"cap_{c}"].append(caps[c])
        reps["cap_sdA_minus_mean"].append(caps["sd_A"] - caps["mean"])
        reps["cap_sdA_minus_distance"].append(caps["sd_A"] - caps["distance"])
        reps["rho_sdAnalytic_err_minus_mean_err"].append(spearman(crit["sd_analytic"][idx], err[idx]) - spearman(crit["mean"][idx], err[idx]))
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in reps.items()}


def run_dataset(name: str, df: pd.DataFrame, base_seed: int, pairs: int, workers: int, n_boot: int, pad_m: float,
                max_n: int, range_mult: float = 1.0, nugget_add: float = 0.0, algo: str = "sgs") -> dict:
    ns = tuple(n for n in NS_ALL if n <= max_n)
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    thr = float(np.quantile(y, 1.0 - PREVALENCE))
    folds, n_pads = pad_folds(df, 5, pad_m, base_seed)
    models = [perturb(fit_model(xyz[tr], y[tr]), range_mult, nugget_add) for tr, _ in folds]
    tasks = [(r, lab, k, xyz[tr], y[tr], xyz[te], thr, base_seed + 97 * r + 10 * k + off, models[k], ns, algo)
             for r in range(pairs) for lab, off in (("A", 0), ("B", 500000)) for k, (tr, te) in enumerate(folds)]
    parts: dict = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r, lab, k, out in pool.map(_task, tasks, chunksize=1):
            parts[(r, lab, k)] = out
    n_t = len(y)
    ana = {k: np.full(n_t, np.nan) for k in ("mean", "occ", "sd", "w80", "m_ns", "sd_ns", "kurt")}
    for k, (tr, te) in enumerate(folds):
        for key, v in analytic_summaries(xyz[tr], y[tr], xyz[te], thr, models[k]).items():
            ana[key][te] = v
    pair_res = [per_pair(parts, r, folds, n_t, ns) for r in range(pairs)]
    sig = float(np.var(ana["sd"]))
    delta = {str(n): {"signal": sig, "noise": float(np.mean(ana["sd"] ** 2 * (ana["kurt"] - 1) / (4 * n)))} for n in ns}
    for n in ns:
        delta[str(n)]["pearson_pred"] = sig / (sig + delta[str(n)]["noise"])
    errs = []
    for r in range(pairs):
        crit, err = criteria_for_pair(parts, r, folds, xyz, y, models, ana["sd"], n_t, ns)
        errs.append(error_block(crit, err, r))
        if r == 0:
            crit0, err0 = crit, err
    boot = pad_bootstrap({"sdA": crit0["sd_A"], "sdB": crit0["sd_B"], "meanA": _stitch(parts, 0, "A", 100, "mean", folds, n_t),
                          "meanB": _stitch(parts, 0, "B", 100, "mean", folds, n_t)}, crit0, err0, pad_ids(df, pad_m), n_boot, base_seed)
    keys = pair_res[0]["100"].keys()
    agg = {str(n): {k: {"mean": float(np.mean([p[str(n)][k] for p in pair_res])),
                        "lo": float(np.min([p[str(n)][k] for p in pair_res])), "hi": float(np.max([p[str(n)][k] for p in pair_res]))}
                    for k in keys} for n in ns}
    noise = np.array([agg[str(n)]["ns_noise"]["mean"] for n in ns])
    pos = noise > 0
    beta = float(-np.polyfit(np.log(np.array(ns)[pos][1:]), np.log(noise[pos][1:]), 1)[0]) if pos[1:].sum() >= 2 else float("nan")
    return {"name": name, "n_targets": int(n_t), "n_holes": int(df.hole_id.nunique()), "n_pads": int(n_pads), "threshold": thr,
            "skew": float(pd.Series(y).skew()), "fitted_models": [{"range_m": float(m.ranges_m[0]), "nugget": float(m.nugget)} for m in models],
            "pairs": pairs, "pairs_raw": pair_res, "agg": agg, "delta": delta, "kurtosis_median": float(np.median(ana["kurt"])), "beta": beta,
            "analytic": {"rho_sd_err": float(spearman(ana["sd"], np.abs(ana["mean"] - y))), "rho_mean_err": float(spearman(ana["mean"], np.abs(ana["mean"] - y))),
                         "rho_sd_mean": float(spearman(ana["sd"], ana["mean"])), "cv_sd": float(ana["sd"].std() / ana["sd"].mean())},
            "error_ranking": {"rho_error": {c: float(np.mean([e["rho_error"][c] for e in errs])) for c in CRITERIA},
                              "partial_sd_given_mean": float(np.mean([e["partial_sd_given_mean"] for e in errs])),
                              "capture": {c: float(np.mean([e["capture"][c] for e in errs])) for c in CRITERIA}},
            "bootstrap_pair0": boot}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", nargs="*", default=[], help="name=path (columns hole_id,x,y,z,v)")
    ap.add_argument("--tzcase", default=None, help="TZcase assay csv (read locally, never written out)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-seed", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--pad-m", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--algo", choices=("sgs", "kcs"), default="sgs")
    ap.add_argument("--range-mult", type=float, default=1.0)
    ap.add_argument("--nugget-add", type=float, default=0.0)
    ap.add_argument("--max-n", type=int, default=800, help="reduce only for smoke tests; protocol is 800 (needs >=100)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, pd.DataFrame]] = []
    if a.tzcase:
        d = load_any(a.tzcase, "tzcase_assay_geo")
        d["hole_id"] = d["hole_id"].astype(str)
        jobs.append(("tzcase", d[["hole_id", "x", "y", "z", "tgc_pct"]]))
    for item in a.csv:
        name, path = item.split("=", 1)
        jobs.append((name, load(path, 20)))
    for i, (name, df) in enumerate(jobs):
        res = run_dataset(name, df, a.base_seed + 1000 * i, a.pairs, a.workers, a.boot, a.pad_m, a.max_n, a.range_mult, a.nugget_add, a.algo)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        log.info("%s done: %d targets, %d holes, %d pads", name, res["n_targets"], res["n_holes"], res["n_pads"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
