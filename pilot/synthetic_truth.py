"""EXPLORATORY synthetic case with a known true conditional spread.

A Gaussian field with a known isotropic exponential covariance (range, nugget) is drawn at the sample locations of a real dataset (thinned),
and back-transformed with a lognormal transform exp(sigma * y), which sets the tail weight. Training and withheld targets come from the usual
pad folds (fold 0). The true conditional distribution of the Gaussian value at each target given the training values is exact
(simple kriging with all training points and the true model), so the true spread map of the grade is known in closed form:
Var[exp(sigma Y)] = (exp(sigma^2 v) - 1) exp(2 sigma m + sigma^2 v), Y ~ N(m, v).
The usual pipeline (fitted model, empirical normal score, SGS, raw and Rao-Blackwellised spread) is run on the training grades and compared with it.
Reported per setting and ensemble size n (mean over 4 independent ensembles of 800 realisations): Spearman rank correlation of the estimated
spread map with the true spread map, and the median ratio of estimated to true spread.
Usage: python synthetic_truth.py <bc_dir> <sarig_dir> <out.json> [replicates] [true]   ('true' simulates with the generating model instead of a fitted one)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate  # noqa: E402

GEOMETRIES = (("bc_36761_Cu", "bc"), ("sarig_Oxiana_EL3056_Au", "sarig"))
SIGMAS = (0.5, 1.0, 1.5)
SETTINGS = ((150.0, 0.3), (60.0, 0.4))  # (range m, nugget)
NS = (25, 100, 400, 800)
N_ENS = 4
MAX_POINTS = 2200
SEED0 = 20262400000
PREVALENCE = 0.615


def true_conditional(xyz_tr, y_tr, xyz_te, rng_m: float, nugget: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact simple-kriging mean and variance of the Gaussian value at each target under the true model."""
    h = lambda a, b: cdist(a, b) / rng_m  # noqa: E731
    true = CovModel(ranges_m=(rng_m,) * 3, nugget=nugget)
    c_tt = true.cov_from_h(h(xyz_tr, xyz_tr)) + 1e-9 * np.eye(len(xyz_tr))
    c_te = true.cov_from_h(h(xyz_te, xyz_tr))
    sol = cho_solve(cho_factor(c_tt), c_te.T)
    return (sol * y_tr[:, None]).sum(0), np.maximum(1.0 - (c_te * sol.T).sum(1), 1e-9)


def run_one(df, rng_m: float, nugget: float, sigma: float, seed: int, use_true_model: bool = False) -> dict:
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
    model = true if use_true_model else fit_model(xyz[tr], grade[tr])
    nst = NormalScore.fit(grade[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
    out = {"n_train": int(len(tr)), "n_targets": int(len(te)), "fitted_range": float(model.ranges_m[0]), "fitted_nugget": float(model.nugget),
           "raw": {}, "rb": {}, "raw_bias": {}, "rb_bias": {}}
    for n in NS:
        for key in ("raw", "rb"):
            out[key][str(n)], out[f"{key}_bias"][str(n)] = [], []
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
    use_true = len(sys.argv) > 5 and sys.argv[5] == "true"
    runs = []
    k = 0
    for name, kind in GEOMETRIES:
        df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        for sigma in SIGMAS:
            for rng_m, nugget in SETTINGS:
                for rep in range(reps):
                    r = run_one(df, rng_m, nugget, sigma, SEED0 + 1000 * k, use_true)
                    r.update(geometry=name, sigma=sigma, true_range=rng_m, true_nugget=nugget, rep=rep)
                    runs.append(r)
                    k += 1
                    print(name[:12], sigma, rng_m, nugget, "raw25/100/800", [round(float(np.mean(r['raw'][str(n)])), 2) for n in (25, 100, 800)],
                          "rb25/100/800", [round(float(np.mean(r['rb'][str(n)])), 2) for n in (25, 100, 800)], "rbpool", round(r["rb_pooled_3200"], 2),
                          "bias raw25/rb25", round(float(np.mean(r['raw_bias']['25'])), 2), round(float(np.mean(r['rb_bias']['25'])), 2), flush=True)
    out_path.write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
