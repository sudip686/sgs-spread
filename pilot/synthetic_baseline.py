"""EXPLORATORY baseline for the synthetic known-spread case: the deterministic data-only kriging spread.

Regenerates exactly the 24 fields of synthetic_truth.py (same seeds, same folds) and computes, at the withheld targets, the rank correlation with the
true spread of (a) the analytic data-only kriging spread under the fitted covariance, (b) the same under the true covariance, (c) the analytic mean
map under the fitted covariance (a proportional-effect check). No simulation is run. Results for the simulation-based maps are read from the
synthetic_truth json files so that the comparison is run by run.
Usage: python synthetic_baseline.py <bc_dir> <sarig_dir> <synthetic_truth.json> <synthetic_truth_known_model.json> <out.json> [replicates]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
from angle_analytic_limit import analytic_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import CovModel  # noqa: E402
from synthetic_truth import GEOMETRIES, MAX_POINTS, PREVALENCE, SEED0, SETTINGS, SIGMAS, true_conditional  # noqa: E402


def one_field(df, rng_m: float, nugget: float, sigma: float, seed: int) -> dict:
    """Same random draws as synthetic_truth.run_one, then the analytic baselines."""
    rng = np.random.default_rng(seed)
    df = df.drop_duplicates(subset=["x", "y", "z"])
    if len(df) > MAX_POINTS:
        df = df.iloc[np.sort(rng.choice(len(df), MAX_POINTS, replace=False))]
    df = df.reset_index(drop=True)
    xyz = df[["x", "y", "z"]].to_numpy()
    true = CovModel(ranges_m=(rng_m,) * 3, nugget=nugget)
    cov = true.cov_from_h(cdist(xyz, xyz) / rng_m) + 1e-9 * np.eye(len(xyz))
    yg = np.linalg.cholesky(cov) @ rng.standard_normal(len(xyz))
    grade = np.exp(sigma * yg)
    df = df.assign(tgc_pct=grade)
    folds, _ = pad_folds(df, 5, 50.0, seed)
    tr, te = folds[0]
    m_true, v_true = true_conditional(xyz[tr], yg[tr], xyz[te], rng_m, nugget)
    sd_true = np.sqrt((np.exp(sigma**2 * v_true) - 1.0) * np.exp(2 * sigma * m_true + sigma**2 * v_true))
    thr = float(np.quantile(grade[tr], 1.0 - PREVALENCE))
    fitted = fit_model(xyz[tr], grade[tr])
    a_fit = analytic_summaries(xyz[tr], grade[tr], xyz[te], thr, model=fitted)
    a_true = analytic_summaries(xyz[tr], grade[tr], xyz[te], thr, model=true)
    rho = lambda v: float(spearmanr(v, sd_true).statistic)  # noqa: E731
    return {"analytic_fitted": rho(a_fit["sd"]), "analytic_true_model": rho(a_true["sd"]), "analytic_mean_fitted": rho(a_fit["mean"]),
            "analytic_ratio_fitted": float(np.median(a_fit["sd"][sd_true > 0] / sd_true[sd_true > 0]))}


def main() -> int:
    bc_dir, sarig_dir = Path(sys.argv[1]), Path(sys.argv[2])
    fitted_runs = json.loads(Path(sys.argv[3]).read_text())
    known_runs = json.loads(Path(sys.argv[4]).read_text())
    out_path = Path(sys.argv[5])
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    runs, k = [], 0
    for name, kind in GEOMETRIES:
        df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        for sigma in SIGMAS:
            for rng_m, nugget in SETTINGS:
                for rep in range(reps):
                    r = one_field(df, rng_m, nugget, sigma, SEED0 + 1000 * k)
                    f, g = fitted_runs[k], known_runs[k]
                    assert (f["geometry"], f["sigma"], f["true_range"], f["rep"]) == (name, sigma, rng_m, rep), "run order differs from synthetic_truth"
                    r.update(geometry=name, sigma=sigma, true_range=rng_m, rep=rep,
                             raw100=float(np.mean(f["raw"]["100"])), rb100=float(np.mean(f["rb"]["100"])), rb800=float(np.mean(f["rb"]["800"])),
                             rb_pooled=f["rb_pooled_3200"], rb100_known=float(np.mean(g["rb"]["100"])), rb_pooled_known=g["rb_pooled_3200"])
                    runs.append(r)
                    k += 1
                    print(name[:12], sigma, rng_m, "analytic fitted/true/mean", round(r["analytic_fitted"], 2), round(r["analytic_true_model"], 2),
                          round(r["analytic_mean_fitted"], 2), "| RB100", round(r["rb100"], 2), "RB pooled", round(r["rb_pooled"], 2), flush=True)
    out_path.write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
