"""EXPLORATORY synthetic case with a misspecified covariance family or marginal, true conditional spread still exact.

Truth fields are multi-Gaussian (a monotone transform g of a Gaussian field with known covariance), so the true conditional distribution of the
Gaussian value at a target given the training values is exact; the true grade spread follows by Gauss-Hermite quadrature of g.
The pipeline always fits an isotropic EXPONENTIAL covariance and an empirical normal score, so it is misspecified when the truth is:
  spherical   spherical covariance, range 150 m, nugget 0.3, lognormal transform sigma 1
  nested      0.5 exp(range 30 m) + 0.5 exp(range 200 m), nugget 0.2, lognormal transform sigma 1
  step        exponential covariance (150 m, nugget 0.3) with a bimodal marginal g(y) = exp(y) (1 + 3 Phi((y - 0.5)/0.2))
Same outputs as synthetic_truth.py (fitted covariance only). Fields that are not a transform of a Gaussian field are NOT covered.
Usage: python synthetic_misspecified.py <bc_dir> <sarig_dir> <out.json> [replicates]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402
from synthetic_truth import GEOMETRIES, MAX_POINTS, N_ENS, NS, PREVALENCE  # noqa: E402

SEED0 = 20262500000
GRID = 400
Z = norm.ppf((np.arange(GRID) + 0.5) / GRID)


def cov_spherical(h: np.ndarray) -> np.ndarray:
    r = np.minimum(h / 150.0, 1.0)
    return 0.7 * (1.0 - 1.5 * r + 0.5 * r**3)


def cov_nested(h: np.ndarray) -> np.ndarray:
    return 0.8 * (0.5 * np.exp(-3.0 * h / 30.0) + 0.5 * np.exp(-3.0 * h / 200.0))


def cov_exp(h: np.ndarray) -> np.ndarray:
    return 0.7 * np.exp(-3.0 * h / 150.0)


def g_lognormal(y: np.ndarray) -> np.ndarray:
    return np.exp(y)


def g_step(y: np.ndarray) -> np.ndarray:
    return np.exp(y) * (1.0 + 3.0 * norm.cdf((y - 0.5) / 0.2))


TRUTHS = {"spherical": (cov_spherical, g_lognormal), "nested": (cov_nested, g_lognormal), "step": (cov_exp, g_step)}


def full_cov(cfun, xyz_a: np.ndarray, xyz_b: np.ndarray, same: bool) -> np.ndarray:
    """Covariance between two point sets; the nugget (1 - sill) is added on the diagonal of a square matrix only."""
    c = cfun(cdist(xyz_a, xyz_b))
    return c + np.eye(len(xyz_a)) * (1.0 - float(cfun(np.array(0.0)))) if same else c


def run_one(df, kind: str, seed: int) -> dict:
    cfun, gfun = TRUTHS[kind]
    rng = np.random.default_rng(seed)
    df = df.drop_duplicates(subset=["x", "y", "z"])
    if len(df) > MAX_POINTS:
        df = df.iloc[np.sort(rng.choice(len(df), MAX_POINTS, replace=False))]
    df = df.reset_index(drop=True)
    xyz = df[["x", "y", "z"]].to_numpy()
    cov = full_cov(cfun, xyz, xyz, True) + 1e-8 * np.eye(len(xyz))  # diagonal is 1 (sill plus nugget)
    yg = np.linalg.cholesky(cov) @ rng.standard_normal(len(xyz))
    grade = gfun(yg)
    df = df.assign(tgc_pct=grade)
    folds, _ = pad_folds(df, 5, 50.0, seed)
    tr, te = folds[0]
    c_tt = full_cov(cfun, xyz[tr], xyz[tr], True) + 1e-8 * np.eye(len(tr))
    c_te = full_cov(cfun, xyz[te], xyz[tr], False)
    sol = cho_solve(cho_factor(c_tt), c_te.T)
    m_t, v_t = (sol * yg[tr][:, None]).sum(0), np.maximum(1.0 - (c_te * sol.T).sum(1), 1e-9)
    vals = gfun(m_t[:, None] + np.sqrt(v_t)[:, None] * Z[None, :])
    sd_true = vals.std(1)
    thr = float(np.quantile(grade[tr], 1.0 - PREVALENCE))
    model = fit_model(xyz[tr], grade[tr])
    nst = NormalScore.fit(grade[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
    out = {"n_train": int(len(tr)), "n_targets": int(len(te)), "fitted_range": float(model.ranges_m[0]), "fitted_nugget": float(model.nugget),
           "raw": {str(n): [] for n in NS}, "rb": {str(n): [] for n in NS}, "raw_bias": {str(n): [] for n in NS}, "rb_bias": {str(n): [] for n in NS}}
    rb_all = []
    for e in range(N_ENS):
        sim = simulate(xyz[tr], grade[tr], xyz[te], model, n_real=NS[-1], seed=seed + 7919 * (e + 1), return_conditional=True)
        cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
        for n in NS:
            rows = np.round(np.linspace(0, NS[-1] - 1, n)).astype(int)
            est = {"raw": sim.values[rows].std(0, ddof=1), "rb": rb_summaries(cm, rows)["sd"]}
            for key, v in est.items():
                out[key][str(n)].append(float(spearmanr(v, sd_true).statistic))
                out[f"{key}_bias"][str(n)].append(float(np.median(v[sd_true > 0] / sd_true[sd_true > 0])))
        rb_all.append(rb_summaries(cm, np.arange(NS[-1]))["sd"])
    out["rb_pooled_3200"] = float(spearmanr(np.mean(rb_all, 0), sd_true).statistic)
    return out


def main() -> int:
    bc_dir, sarig_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    runs, k = [], 0
    for name, kind_src in GEOMETRIES:
        df = load(str((bc_dir if kind_src == "bc" else sarig_dir) / f"{name}.csv"), 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        for kind in TRUTHS:
            for rep in range(reps):
                r = run_one(df, kind, SEED0 + 1000 * k)
                r.update(geometry=name, truth=kind, rep=rep)
                runs.append(r)
                k += 1
                print(name[:12], kind, "raw25/100/800", [round(float(np.mean(r['raw'][str(n)])), 2) for n in (25, 100, 800)],
                      "rb25/100/800", [round(float(np.mean(r['rb'][str(n)])), 2) for n in (25, 100, 800)], "rbpool", round(r["rb_pooled_3200"], 2),
                      "fit range/nugget", round(r["fitted_range"]), round(r["fitted_nugget"], 2), flush=True)
    out_path.write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
