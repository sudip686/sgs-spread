"""EXPLORATORY synthetic case with NON-Gaussian dependence and a Monte Carlo true spread, at point and composite support.

Truth model: grade = exp(a + b*I + s*Z2), with I = 1{Z1 > c} (connected high-grade zones from a thresholded Gaussian field Z1, exponential
covariance, range R1, small nugget) and Z2 an independent Gaussian field (range 60 m, nugget 0.3). Fields are drawn at thinned real sample
locations. Training and withheld targets come from the usual pad folds (fold 0).
True conditional distribution given the training grades: when the two grade populations are well separated (b/s large) the grades identify I and
Z2 at the training samples, so the posterior of Z1 is a Gaussian field truncated by the training indicators; it is sampled by Gibbs sampling.
Given a posterior sample of Z1(train), the targets of Z1 and Z2 are Gaussian (simple kriging), so the true point spread is closed form per sample
and is averaged over samples, and the true spread of the mean of a composite (k consecutive withheld samples of one hole) is obtained by Monte Carlo.
Approximation: the indicator at training samples is taken as known (misclassification probability is below 1e-3 for the settings used).
Estimators compared: data-only kriging spread (no ensemble, point level), raw and Rao-Blackwellised ensemble spread; for composites (sizes 3, 5, 10)
the raw spread of the composite mean, the mean of the member point spreads from the analytic, raw and Rao-Blackwellised maps (cheap proxies), and a
Gaussian joint baseline: draws of the k nodes jointly from the multi-Gaussian conditional distribution (fitted model, normal scores, nearest 60 training
samples), back-transformed and averaged, with no sequential simulation.
Environment: NG_SGS_NB (SGS neighbours, default 20) and NG_GJ_NB (joint-draw neighbours, default 60) give the like-for-like variants.
Usage: python synthetic_nongaussian.py <bc_dir> <sarig_dir> <out.json> [replicates] [ranges, comma separated]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from angle_analytic_limit import analytic_summaries  # noqa: E402
from confirm_support import composite_groups  # noqa: E402
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate  # noqa: E402

GEOMETRIES = (("bc_36761_Cu", "bc"), ("sarig_Oxiana_EL3056_Au", "sarig"))
N1 = 0.1                       # Z1 nugget (range varies by field)
Z1_RANGES = (60.0, 100.0, 200.0)
KS = (3, 5, 10)                # composite sizes
GJ_DRAWS = 2000
GJ_NEIGHBOURS = int(os.environ.get("NG_GJ_NB", 60))   # neighbours of the Gaussian joint draw (default 60)
SGS_NEIGHBOURS = int(os.environ.get("NG_SGS_NB", 20))  # SGS search neighbourhood (default 20; 60 for the like-for-like variant)
R2, N2 = 60.0, 0.3             # Z2 range and nugget
A, B, S = 0.0, 2.0, 0.3        # grade = exp(A + B*I + S*Z2)
C_CUT = 0.6745                 # P(Z1 > C_CUT) = 0.25
NS = (25, 100, 400)
N_ENS = 2
MAX_POINTS = 1100
GIBBS_SWEEPS, GIBBS_BURN, GIBBS_THIN = 900, 300, 8
INNER = 40
SEED0 = 20262900000
PREVALENCE = 0.615


def gibbs_truncated(c_tr: np.ndarray, ind: np.ndarray, z0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Posterior samples of the standard Gaussian vector with covariance c_tr truncated to z > C_CUT where ind else z < C_CUT."""
    q = np.linalg.inv(c_tr)
    qd = np.diag(q).copy()
    z = z0.copy()
    qz = q @ z
    lo = np.where(ind, C_CUT, -np.inf)
    hi = np.where(ind, np.inf, C_CUT)
    keep = []
    for sweep in range(GIBBS_SWEEPS):
        u = rng.random(len(z))
        for i in range(len(z)):
            sd = 1.0 / np.sqrt(qd[i])
            mu = z[i] - qz[i] / qd[i]
            a, b = ndtr((lo[i] - mu) / sd), ndtr((hi[i] - mu) / sd)
            new = mu + sd * ndtri(np.clip(a + u[i] * (b - a), 1e-12, 1 - 1e-12))
            new = min(max(new, lo[i]), hi[i])
            if new != z[i]:
                qz += q[:, i] * (new - z[i])
                z[i] = new
        if sweep >= GIBBS_BURN and (sweep - GIBBS_BURN) % GIBBS_THIN == 0:
            keep.append(z.copy())
    return np.array(keep)


def cov_fn(rng_m: float, nugget: float):
    model = CovModel(ranges_m=(rng_m,) * 3, nugget=nugget)
    return lambda a, b: model.cov_from_h(cdist(a, b) / rng_m)


def gaussian_joint_sd(groups, x_tr, y_ns, x_te, model, nst, rng, n_draws: int = GJ_DRAWS) -> np.ndarray:
    """Spread of the composite mean when the k nodes are drawn jointly from the multi-Gaussian conditional distribution (normal-score space)."""
    out = []
    pts_tr = model.scale(x_tr)
    for g in groups:
        ctr = model.scale(x_te[g]).mean(0)
        idx = np.argsort(np.linalg.norm(pts_tr - ctr, axis=1))[:GJ_NEIGHBOURS]
        d, t = pts_tr[idx], model.scale(x_te[g])
        c_dd = model.cov_from_h(np.linalg.norm(d[:, None] - d[None], axis=2)) + 1e-9 * np.eye(len(idx))
        c_td = model.cov_from_h(np.linalg.norm(t[:, None] - d[None], axis=2))
        w = np.linalg.solve(c_dd, c_td.T).T
        mean = w @ y_ns[idx]
        cov = model.cov_from_h(np.linalg.norm(t[:, None] - t[None], axis=2)) - w @ c_td.T
        lc = np.linalg.cholesky(cov + 1e-6 * np.eye(len(g)))
        draws = mean[:, None] + lc @ rng.standard_normal((len(g), n_draws))
        out.append(nst.backward(draws.ravel()).reshape(draws.shape).mean(0).std())
    return np.array(out)


def run_one(df, seed: int, r1: float) -> dict:
    rng = np.random.default_rng(seed)
    df = df.drop_duplicates(subset=["x", "y", "z"])
    if len(df) > MAX_POINTS:
        df = df.iloc[np.sort(rng.choice(len(df), MAX_POINTS, replace=False))]
    df = df.reset_index(drop=True)
    xyz = df[["x", "y", "z"]].to_numpy()
    c1, c2 = cov_fn(r1, N1), cov_fn(R2, N2)
    eye = 1e-9 * np.eye(len(xyz))
    z1 = np.linalg.cholesky(c1(xyz, xyz) + eye) @ rng.standard_normal(len(xyz))
    z2 = np.linalg.cholesky(c2(xyz, xyz) + eye) @ rng.standard_normal(len(xyz))
    ind = z1 > C_CUT
    grade = np.exp(A + B * ind + S * z2)
    df = df.assign(tgc_pct=grade)
    folds, _ = pad_folds(df, 5, 50.0, seed)
    tr, te = folds[0]
    x_tr, x_te = xyz[tr], xyz[te]
    # ---- exact conditional pieces
    k1 = cho_solve(cho_factor(c1(x_tr, x_tr) + 1e-9 * np.eye(len(tr))), c1(x_tr, x_te)).T          # weights for Z1 targets
    k2 = cho_solve(cho_factor(c2(x_tr, x_tr) + 1e-9 * np.eye(len(tr))), c2(x_tr, x_te)).T
    s1 = c1(x_te, x_te) - k1 @ c1(x_tr, x_te)                                                    # conditional covariances of targets
    s2 = c2(x_te, x_te) - k2 @ c2(x_tr, x_te)
    z2_tr = (np.log(grade[tr]) - A - B * ind[tr]) / S
    m2 = k2 @ z2_tr
    samples = gibbs_truncated(c1(x_tr, x_tr) + 1e-9 * np.eye(len(tr)), ind[tr], z1[tr], rng)    # (n_samples, n_train)
    m1 = samples @ k1.T                                                                          # (n_samples, n_targets)
    v1, v2 = np.maximum(np.diag(s1), 1e-9), np.maximum(np.diag(s2), 1e-9)
    p = ndtr((m1 - C_CUT) / np.sqrt(v1)).mean(0)
    l1, l2 = np.exp(S * m2 + S**2 * v2 / 2), np.exp(2 * S * m2 + 2 * S**2 * v2)
    a0, a1 = np.exp(A), np.exp(A + B)
    eg, eg2 = l1 * (a0 * (1 - p) + a1 * p), l2 * (a0**2 * (1 - p) + a1**2 * p)
    sd_true = np.sqrt(np.maximum(eg2 - eg**2, 0.0))
    groups_k, comp_true_k = {}, {}
    for kk in KS:
        groups = composite_groups(df, te, kk)
        comp_true = []
        for g in groups:
            l1c, l2c = np.linalg.cholesky(s1[np.ix_(g, g)] + 1e-9 * np.eye(len(g))), np.linalg.cholesky(s2[np.ix_(g, g)] + 1e-9 * np.eye(len(g)))
            vals = []
            for s in range(len(samples)):
                zz1 = m1[s, g][:, None] + l1c @ rng.standard_normal((len(g), INNER))
                zz2 = m2[g][:, None] + l2c @ rng.standard_normal((len(g), INNER))
                vals.append(np.exp(A + B * (zz1 > C_CUT) + S * zz2).mean(0))
            comp_true.append(np.concatenate(vals).std())
        groups_k[kk], comp_true_k[kk] = groups, np.array(comp_true)
    # ---- pipeline
    thr = float(np.quantile(grade[tr], 1.0 - PREVALENCE))
    model = fit_model(x_tr, grade[tr])
    nst = NormalScore.fit(grade[tr], cell_decluster_weights(x_tr, (200.0, 200.0, 5.0)))
    ana = analytic_summaries(x_tr, grade[tr], x_te, thr, model=model)["sd"]
    rho = lambda v, t: float('nan') if len(v) == 0 else (0.0 if np.ptp(v) == 0 else float(spearmanr(v, t).statistic))  # noqa: E731  (a constant map carries no information: 0; no composites: nan)
    comp_mean = lambda v, groups: np.array([v[g].mean() for g in groups])  # noqa: E731
    out = {"n_train": int(len(tr)), "n_targets": int(len(te)), "range_z1": r1, "fitted_range": float(model.ranges_m[0]), "fitted_nugget": float(model.nugget),
           "high_grade_share": float(ind.mean()),
           "check_mean_p": float(p.mean()), "check_share_high_te": float(ind[te].mean()), "check_brier": float(np.mean((p - ind[te]) ** 2)),
           "check_mean_z2": float(np.mean(((grade[te] - eg) / np.maximum(sd_true, 1e-9)) ** 2)),
           "point": {"analytic": rho(ana, sd_true)}, "comp": {}}
    for key in ("raw", "rb"):
        out["point"][key] = {str(n): [] for n in NS}
    y_ns = nst.forward(grade[tr])
    for kk in KS:
        groups, ct = groups_k[kk], comp_true_k[kk]
        gj = gaussian_joint_sd(groups, x_tr, y_ns, x_te, model, nst, rng)
        rng_eq = np.random.default_rng(seed + 424242)  # separate stream: equal-budget joint draws (100 and 400) leave the other results unchanged
        gj_eq = {d: rho(gaussian_joint_sd(groups, x_tr, y_ns, x_te, model, nst, rng_eq, d), ct) for d in (100, 400)}
        out["comp"][str(kk)] = {"n_composites": int(len(groups)), "analytic_proxy": rho(comp_mean(ana, groups), ct), "gaussian_joint": rho(gj, ct),
                                "gaussian_joint_100": gj_eq[100], "gaussian_joint_400": gj_eq[400],
                                "raw_proxy": {str(n): [] for n in NS}, "rb_proxy": {str(n): [] for n in NS}, "raw_composite": {str(n): [] for n in NS}}
    for e in range(N_ENS):
        sim = simulate(x_tr, grade[tr], x_te, model, n_real=NS[-1], seed=seed + 7919 * (e + 1), return_conditional=True,
                       max_neighbors=SGS_NEIGHBOURS)
        cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
        for n in NS:
            rows = np.round(np.linspace(0, NS[-1] - 1, n)).astype(int)
            est = {"raw": sim.values[rows].std(0, ddof=1), "rb": rb_summaries(cm, rows)["sd"]}
            for key, v in est.items():
                out["point"][key][str(n)].append(rho(v, sd_true))
            for kk in KS:
                groups, ct = groups_k[kk], comp_true_k[kk]
                if len(groups) == 0:   # no composite of this size in this layout: reported as n_composites = 0, nan accuracies
                    continue
                out["comp"][str(kk)]["raw_proxy"][str(n)].append(rho(comp_mean(est["raw"], groups), ct))
                out["comp"][str(kk)]["rb_proxy"][str(n)].append(rho(comp_mean(est["rb"], groups), ct))
                comp_vals = np.stack([sim.values[rows][:, g].mean(1) for g in groups], 1)
                out["comp"][str(kk)]["raw_composite"][str(n)].append(rho(comp_vals.std(0, ddof=1), ct))
    return out


def main() -> int:
    bc_dir, sarig_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    ranges = tuple(float(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 else Z1_RANGES
    runs, k = [], 0
    for name, kind in GEOMETRIES:
        df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        for r1 in ranges:
            for rep in range(reps):
                r = run_one(df, SEED0 + 1000 * k, r1)
                r.update(geometry=name, rep=rep)
                runs.append(r)
                k += 1
                mean = lambda d, n: round(float(np.mean(d[str(n)])), 2)  # noqa: E731
                c5 = r["comp"]["5"]
                print(name[:12], r1, rep, "POINT analytic", round(r["point"]["analytic"], 2), "raw100", mean(r["point"]["raw"], 100), "rb100", mean(r["point"]["rb"], 100),
                      "| COMP5 gj", round(c5["gaussian_joint"], 2), "analytic-proxy", round(c5["analytic_proxy"], 2), "raw-comp100/400",
                      mean(c5["raw_composite"], 100), mean(c5["raw_composite"], 400), flush=True)
                out_path.write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
