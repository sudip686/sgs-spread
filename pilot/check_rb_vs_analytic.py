"""EXPLORATORY control: is the Rao-Blackwellised (RB) spread map just the deterministic analytic spread or distance to data?

Per dataset, fold 0, 400 realisations (seed family 20262300000+). Reports Spearman correlations between the maps over the withheld
targets and the capture of the 10% largest errors for each map, so that the reproducibility gain can be set against what the maps are worth.
Usage: python check_rb_vs_analytic.py <bc_dir> <sarig_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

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

N_REAL = 400
SEED0 = 20262300000


def capture(score: np.ndarray, err: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(frac * len(err)))
    flagged = set(np.argsort(-score, kind="stable")[:k])
    large = np.argsort(-err, kind="stable")[:k]
    return float(np.mean([i in flagged for i in large]))


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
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
        seed = SEED0 + 1000 * i
        folds, _ = pad_folds(df, 5, 50.0, seed)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        sim = simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, seed=seed, return_conditional=True)
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
        rb = rb_summaries(cm, np.arange(N_REAL))
        raw_sd = sim.values.std(0, ddof=1)
        ana = analytic_summaries(xyz[tr], y[tr], xyz[te], thr)
        dist = cKDTree(xyz[tr]).query(xyz[te])[0]
        err = np.abs(sim.values.mean(0) - y[te])
        row = {
            "name": name, "targets": int(len(te)),
            "rho_rb_vs_analytic": rho(rb["sd"], ana["sd"]), "rho_rb_vs_distance": rho(rb["sd"], dist),
            "rho_analytic_vs_distance": rho(ana["sd"], dist), "rho_raw_vs_analytic": rho(raw_sd, ana["sd"]),
            "capture_raw_sd": capture(raw_sd, err), "capture_rb_sd": capture(rb["sd"], err),
            "capture_analytic_sd": capture(ana["sd"], err), "capture_mean_map": capture(sim.values.mean(0), err),
            "capture_distance": capture(dist, err),
        }
        res.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
