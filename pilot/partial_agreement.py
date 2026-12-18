"""EXPLORATORY: how much of the agreement between independent spread maps survives once simple geometric and mean-level components are removed?

Per dataset (fold 0, 100 realisations, three independent pairs A and B; seed family 20262700000+) the rank of each spread map (raw and
Rao-Blackwellised) is regressed on the ranks of covariates and the residuals of A and B are correlated (a partial Spearman agreement).
Covariate sets: (1) the data-only kriging spread (analytic infinite-ensemble spread), (2) 1 plus distance to the nearest training sample,
(3) 2 plus the data-only kriging mean map, (4) 2 plus the Rao-Blackwellised mean map of a third independent ensemble C. The mean covariates must
not be built from A or B themselves: regressing both on a variable made from the same two ensembles forces negative partial correlations.
Plain agreement is reported alongside.
Usage: python partial_agreement.py <bc_dir> <sarig_dir> <out.json> [pairs]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from angle_analytic_limit import analytic_summaries  # noqa: E402
from data import load_any  # noqa: E402
from launch_sensitivity import DATASETS, TZCASE  # noqa: E402
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402

N_REAL = 100
SEED0 = 20262700000


def residual(rank_y: np.ndarray, covariates: list[np.ndarray]) -> np.ndarray:
    """Residual of a rank vector after least-squares regression on the rank vectors of the covariates."""
    x = np.column_stack([np.ones(len(rank_y))] + [rankdata(c) for c in covariates])
    beta, *_ = np.linalg.lstsq(x, rank_y, rcond=None)
    return rank_y - x @ beta


def partial_agreement(a: np.ndarray, b: np.ndarray, covariates: list[np.ndarray]) -> float:
    if not covariates:
        return float(spearmanr(a, b).statistic)
    ra, rb = residual(rankdata(a), covariates), residual(rankdata(b), covariates)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pairs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    res = []
    for i, (name, kind) in enumerate(DATASETS):
        if kind is None:
            if TZCASE is None:
                continue
            df = load_any(str(TZCASE), "tzcase_assay_geo")
            df["hole_id"] = df["hole_id"].astype(str)
            df = df[["hole_id", "x", "y", "z", "tgc_pct"]]
        else:
            df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        thr = float(np.quantile(y, 1 - 0.615))
        seed = SEED0 + 10000 * i
        folds, _ = pad_folds(df, 5, 50.0, seed)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        ana_all = analytic_summaries(xyz[tr], y[tr], xyz[te], thr)
        ana, ana_mean = ana_all["sd"], ana_all["mean"]
        dist = cKDTree(xyz[tr]).query(xyz[te])[0]
        acc = {f"{k}_{s}": [] for k in ("raw", "rb") for s in ("plain", "p_analytic", "p_analytic_dist", "p_dist_amean", "p_dist_cmean")}
        for r in range(pairs):
            maps = {}
            for lab, off in (("A", 0), ("B", 5000), ("C", 9000)):
                sim = simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, seed=seed + 100 * r + off, return_conditional=True)
                cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
                rbs = rb_summaries(cm, np.arange(N_REAL))
                maps[lab] = {"raw": sim.values.std(0, ddof=1), "rb": rbs["sd"], "mean": rbs["mean"]}
            sets = {"plain": [], "p_analytic": [ana], "p_analytic_dist": [ana, dist], "p_dist_amean": [ana, dist, ana_mean],
                    "p_dist_cmean": [ana, dist, maps["C"]["mean"]]}
            for k in ("raw", "rb"):
                for s, cov in sets.items():
                    acc[f"{k}_{s}"].append(partial_agreement(maps["A"][k], maps["B"][k], cov))
        row = {"name": name, "targets": int(len(te)), **{k: float(np.nanmean(v)) for k, v in acc.items()}}
        res.append(row)
        print(name[:24].ljust(24), *(f"{k}={row[k]:.2f}" for k in acc), flush=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
