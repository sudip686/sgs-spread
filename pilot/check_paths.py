"""EXPLORATORY: does sharing random paths between realisations explain the slow decay of Monte Carlo noise?

In the main runs the realisations of an ensemble are split among 5 random visiting orders. Realisations on one path are not independent,
which could make noise fall more slowly than 1/n. Here ensembles of 100 realisations are run with 5, 20 and 100 paths (100 = every realisation
has its own path) on fold 0 of three datasets, two independent ensembles A and B per replicate, and the agreement between A and B is reported
for the raw and the Rao-Blackwellised spread map (Spearman). Seed family 20262600000+.
Usage: python check_paths.py <bc_dir> <sarig_dir> <out.json> [replicates]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402

DATASETS = (("bc_36761_Cu", "bc"), ("bc_37584_Mo", "bc"), ("sarig_Oxiana_EL3056_Au", "sarig"))
PATHS = (5, 20, 100)
N_REAL = 100
SEED0 = 20262600000


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    res = []
    for i, (name, kind) in enumerate(DATASETS):
        df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        thr = float(np.quantile(y, 1 - 0.615))
        seed = SEED0 + 10000 * i
        folds, _ = pad_folds(df, 5, 50.0, seed)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        row = {"name": name, "targets": int(len(te))}
        for npth in PATHS:
            raw_r, rb_r = [], []
            for r in range(reps):
                sd = {}
                for lab, off in (("A", 0), ("B", 5000)):
                    sim = simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, n_paths=npth, seed=seed + 100 * r + off + npth,
                                   return_conditional=True)
                    cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
                    sd[lab] = (sim.values.std(0, ddof=1), rb_summaries(cm, np.arange(N_REAL))["sd"])
                raw_r.append(float(spearmanr(sd["A"][0], sd["B"][0]).statistic))
                rb_r.append(float(spearmanr(sd["A"][1], sd["B"][1]).statistic))
            row[f"paths_{npth}"] = {"raw": float(np.mean(raw_r)), "rb": float(np.mean(rb_r))}
        res.append(row)
        print(name, {k: {a: round(b, 2) for a, b in v.items()} for k, v in row.items() if k.startswith("paths")}, flush=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
