"""Angle: what is the noise-free spread map, how many realisations reach it, and which summaries are stable?

For each withheld fold two independent SGS ensembles (A, B) of ``max_n`` realisations are drawn at the
same targets; nested sub-ensembles of n realisations (evenly spaced rows, so every simulation path is
represented) give the n-dependence. Per n the script reports, for several ensemble summaries
(mean, above-threshold occupancy, SD, 80% interval width), the rank agreement between A and B, the
Pearson agreement of the SD map and its noise/signal split, and the overlap of the top-decile
highest-SD targets.

Analytic limit: with the multi-Gaussian model the pointwise law of a target given the training data is
N(m, v) in normal-score space, m and v coming from simple kriging. The back-transformed SD of that law
(quadrature on a quantile grid) is what an infinite ensemble converges to when the search neighbourhood
is complete. The script measures how close the finite-neighbourhood SGS ensemble gets to it.

Local analysis; writes summary statistics only (no coordinates or assays).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_any, make_hole_folds  # noqa: E402
from methods import BASE_MODEL, sgs_ensemble  # noqa: E402
from pilot_core import SCENARIOS  # noqa: E402
from reference import spearman  # noqa: E402
from sgs_lite import CovModel, NormalScore, cell_decluster_weights  # noqa: E402
from synthetic import make_truth  # noqa: E402

log = logging.getLogger("analytic")
NS: tuple[int, ...] = (10, 25, 50, 100, 200, 400)
SUMMARIES: tuple[str, ...] = ("mean", "occ", "sd", "w80")
GRID = 1000
TOP_FRACTION = 0.10


def summarise(values: np.ndarray, thr: float) -> dict[str, np.ndarray]:
    """Ensemble summaries per target from an (n_real, n_targets) array."""
    q10, q90 = np.quantile(values, [0.1, 0.9], axis=0)
    return {"mean": values.mean(0), "occ": (values > thr).mean(0), "sd": values.std(0), "w80": q90 - q10}


def _ensemble_task(args: tuple) -> tuple[int, int, str, dict[int, dict[str, np.ndarray]]]:
    ds, fold, label, xyz_tr, y_tr, xyz_te, thr, seed, max_n, *rest = args
    model = rest[0] if rest else BASE_MODEL
    ens = sgs_ensemble(xyz_tr, y_tr, xyz_te, max_n, seed, model).values
    out = {}
    for n in NS:
        rows = np.round(np.linspace(0, max_n - 1, n)).astype(int)
        out[n] = summarise(ens[rows], thr)
    return ds, fold, label, out


def analytic_summaries(xyz_tr: np.ndarray, y_tr: np.ndarray, xyz_te: np.ndarray, thr: float,
                       model: CovModel = BASE_MODEL, max_nb: int = 20, min_nb: int = 3) -> dict[str, np.ndarray]:
    """Infinite-ensemble summaries at each target from data-only simple kriging (multi-Gaussian)."""
    nst = NormalScore.fit(y_tr, cell_decluster_weights(xyz_tr, (200.0, 200.0, 5.0)))
    yc = nst.forward(y_tr)
    c_pts, t_pts = model.scale(xyz_tr), model.scale(xyz_te)
    kc = min(max_nb, len(c_pts))
    d_all, i_all = cKDTree(c_pts).query(t_pts, k=kc, distance_upper_bound=1.0)
    z = norm.ppf((np.arange(GRID) + 0.5) / GRID)
    n_t = len(t_pts)
    keys = ("mean", "occ", "sd", "w80", "m_ns", "sd_ns", "kurt")
    out = {k: np.empty(n_t) for k in keys}
    for j in range(n_t):
        ok = np.isfinite(d_all[j])
        if ok.sum() < min_nb:
            m, v = 0.0, 1.0
        else:
            idx = i_all[j][ok]
            pts = c_pts[idx]
            dd = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            kv = model.cov_from_h(np.linalg.norm(pts - t_pts[j], axis=1))
            lam = np.linalg.solve(model.cov_from_h(dd) + 1e-9 * np.eye(len(pts)), kv)
            m, v = float(lam @ yc[idx]), max(1.0 - float(lam @ kv), 1e-9)
        vals = nst.backward(m + np.sqrt(v) * z)
        q10, q90 = np.quantile(vals, [0.1, 0.9])
        out["mean"][j], out["occ"][j], out["sd"][j] = vals.mean(), (vals > thr).mean(), vals.std()
        out["w80"][j], out["m_ns"][j], out["sd_ns"][j] = q90 - q10, m, np.sqrt(v)
        sd_j = float(vals.std())
        out["kurt"][j] = float(((vals - vals.mean()) ** 4).mean() / sd_j ** 4) if sd_j > 0 else 3.0
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def top_overlap(a: np.ndarray, b: np.ndarray, frac: float = TOP_FRACTION, seed: int = 0) -> float:
    """Share of the top ``frac`` targets that two maps both select; ties are broken at random.

    Random tie-breaking matters for discrete summaries such as occupancy: breaking ties by index would
    make two ensembles pick the same tied targets and inflate the overlap.
    """
    rng = np.random.default_rng(seed)
    k = max(1, int(round(frac * len(a))))

    def top(x: np.ndarray) -> set[int]:
        order = np.lexsort((rng.random(len(x)), -x))
        return set(order[:k].tolist())

    return len(top(a) & top(b)) / k


def noise_signal(sa: np.ndarray, sb: np.ndarray) -> dict[str, float]:
    """Split-half estimates: signal = cov(sA,sB); noise (single ensemble) = mean var - signal."""
    sig = float(np.cov(sa, sb)[0, 1])
    noise = float(0.5 * (sa.var(ddof=1) + sb.var(ddof=1)) - sig)
    return {"signal": sig, "noise": noise, "pearson": pearson(sa, sb)}


def required_n(signal: float, noise: float, n_ref: int, target_r: float) -> float:
    """n for which signal/(signal+noise*n_ref/n) reaches target_r, noise assumed ~ 1/n."""
    return float(n_ref * noise * target_r / (signal * (1.0 - target_r)))


def assemble(ds_name: str, df, thr: float, folds, parts: dict, analytic: dict, y_all: np.ndarray) -> dict:
    """Merge per-fold pieces into dataset-level statistics."""
    n_t = len(y_all)

    def stitch(label: str, n: int, key: str) -> np.ndarray:
        arr = np.full(n_t, np.nan)
        for k, (_, te) in enumerate(folds):
            arr[te] = parts[(k, label)][n][key]
        return arr

    res: dict = {"n_targets": int(n_t), "threshold": float(thr), "prevalence": float((y_all > thr).mean()), "by_n": {}}
    ana = {k: np.full(n_t, np.nan) for k in analytic[0]}
    for k, (_, te) in enumerate(folds):
        for key, v in analytic[k].items():
            ana[key][te] = v
    for n in NS:
        row: dict = {}
        for s in SUMMARIES:
            a, b = stitch("A", n, s), stitch("B", n, s)
            row[f"rho_ab_{s}"] = spearman(a, b)
        sa, sb = stitch("A", n, "sd"), stitch("B", n, "sd")
        row["pearson_sd"] = pearson(sa, sb)
        row["pearson_logsd"] = pearson(np.log(sa), np.log(sb))
        row["top10_overlap_sd"] = top_overlap(sa, sb)
        row["top10_overlap_occ"] = top_overlap(stitch("A", n, "occ"), stitch("B", n, "occ"))
        row.update({f"ns_{k}": v for k, v in noise_signal(sa, sb).items()})
        row.update({f"lns_{k}": v for k, v in noise_signal(np.log(sa), np.log(sb)).items()})
        row["cv_sd"] = float(sa.std() / sa.mean())
        for s in SUMMARIES:
            ens_mean = 0.5 * (stitch("A", n, s) + stitch("B", n, s))
            row[f"rho_to_analytic_{s}"] = spearman(ens_mean, ana[s])
        m = 0.5 * (stitch("A", n, "mean") + stitch("B", n, "mean"))
        row["rho_sd_abs_error"] = spearman(0.5 * (sa + sb), np.abs(m - y_all))
        res["by_n"][str(n)] = row
    # Delta-method prediction of split-half reliability of the SD map, from the analytic law only:
    # Var(sample SD at a target) ~ sigma^2 (kurtosis - 1) / (4 n); signal = variance of the analytic SD map.
    sig = float(np.var(ana["sd"]))
    res["delta"] = {}
    for n in NS:
        noise = float(np.mean(ana["sd"] ** 2 * (ana["kurt"] - 1.0) / (4.0 * n)))
        res["delta"][str(n)] = {"signal": sig, "noise": noise, "pearson_pred": sig / (sig + noise)}
    res["analytic_kurtosis_median"] = float(np.median(ana["kurt"]))
    err_an = np.abs(ana["mean"] - y_all)
    res["analytic"] = {
        "rho_sd_abs_error": spearman(ana["sd"], err_an),
        "rho_mean_abs_error": spearman(ana["mean"], err_an),
        "rho_sd_vs_mean": spearman(ana["sd"], ana["mean"]),
        "rho_sd_vs_krig_sd": spearman(ana["sd"], ana["sd_ns"]),
        "rho_sd_vs_krig_mean_ns": spearman(ana["sd"], ana["m_ns"]),
        "cv_sd": float(ana["sd"].std() / ana["sd"].mean()),
    }
    sig_n = {n: res["by_n"][str(n)] for n in (25, 100)}
    res["required_n_from_pilot"] = {
        f"pilot_{n}": {f"r{int(r*100)}": required_n(v["ns_signal"], v["ns_noise"], n, r) for r in (0.8, 0.9, 0.95)}
        for n, v in sig_n.items()
    }
    res["required_n_from_pilot_log"] = {
        f"pilot_{n}": {f"r{int(r*100)}": required_n(v["lns_signal"], v["lns_noise"], n, r) for r in (0.8, 0.9, 0.95)}
        for n, v in sig_n.items()
    }
    res["predicted_pearson_log_from_pilot"] = {
        f"pilot_{n}": {str(m): float(v["lns_signal"] / (v["lns_signal"] + v["lns_noise"] * n / m)) for m in NS}
        for n, v in sig_n.items()
    }
    res["predicted_pearson_from_pilot"] = {
        f"pilot_{n}": {str(m): float(v["ns_signal"] / (v["ns_signal"] + v["ns_noise"] * n / m)) for m in NS}
        for n, v in sig_n.items()
    }
    log.info("%s: assembled", ds_name)
    return res


def build_datasets(a) -> list[tuple[str, object, float, int]]:
    tzcase = load_any(a.data, a.format)
    thr = float(a.threshold)
    prev = float((tzcase["tgc_pct"] > thr).mean())
    sets = [("tzcase", tzcase, thr, a.seed)]
    for name in a.scenarios:
        for i in range(a.fields):
            df = make_truth(SCENARIOS[name], a.seed + 101 * i)
            sets.append((f"{name}_{i}", df, float(np.quantile(df["tgc_pct"], 1.0 - prev)), a.seed + i))
    return sets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", default="tzcase_assay_geo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=99002000)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--scenarios", nargs="*", default=["null_matched", "skew_1.8"])
    ap.add_argument("--fields", type=int, default=4)
    ap.add_argument("--max-n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sets = build_datasets(a)
    tasks, fold_cache = [], {}
    for ds, (name, df, thr, seed) in enumerate(sets):
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        folds = [(f.train_idx, f.test_idx) for f in make_hole_folds(df, 5, seed)]
        fold_cache[ds] = (xyz, y, folds, thr)
        for k, (tr, te) in enumerate(folds):
            for label, off in (("A", 0), ("B", 5000)):
                tasks.append((ds, k, label, xyz[tr], y[tr], xyz[te], thr, seed + 10 * k + off, a.max_n))
    log.info("%d datasets, %d ensemble tasks, workers=%d", len(sets), len(tasks), a.workers)
    parts: dict[int, dict] = {i: {} for i in range(len(sets))}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for done, (ds, k, label, out) in enumerate(pool.map(_ensemble_task, tasks, chunksize=1), 1):
            parts[ds][(k, label)] = out
            if done % 10 == 0:
                log.info("ensembles %d/%d", done, len(tasks))
    results = {}
    for ds, (name, df, thr, seed) in enumerate(sets):
        xyz, y, folds, thr = fold_cache[ds]
        analytic = {k: analytic_summaries(xyz[tr], y[tr], xyz[te], thr) for k, (tr, te) in enumerate(folds)}
        results[name] = assemble(name, df, thr, folds, parts[ds], analytic, y)
        log.info("%s done", name)
    Path(a.out).write_text(json.dumps(results, indent=1))
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
