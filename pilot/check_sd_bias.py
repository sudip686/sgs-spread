"""EXPLORATORY: absolute bias of the raw ensemble SD versus the Rao-Blackwellised SD as a function of n (fold 0 of each dataset, 1600 realisations).

Reference value per dataset: RB SD from all 1600 realisations. Reports mean over withheld targets of SD(n)/reference, for raw and RB.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data import load_any  # noqa: E402
from launch_sensitivity import DATASETS, TZCASE  # noqa: E402
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402

NS = (25, 100, 400, 1600)


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = []
    for i, (name, kind) in enumerate(DATASETS):
        if kind is None:
            df = load_any(str(TZCASE.resolve()), "tzcase_assay_geo")
            df["hole_id"] = df["hole_id"].astype(str)
            df = df[["hole_id", "x", "y", "z", "tgc_pct"]]
        else:
            df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        thr = float(np.quantile(y, 1 - 0.615))
        seed = 20262200000 + 1000 * i
        folds, _ = pad_folds(df, 5, 50.0, seed)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        sim = simulate(xyz[tr], y[tr], xyz[te], model, n_real=NS[-1], seed=seed, return_conditional=True)
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
        ref = rb_summaries(cm, np.arange(NS[-1]))["sd"]
        pos = ref > 0
        sim_vals = sim.values[:, pos]
        ref = ref[pos]
        cm = type(cm)(cm.e1[:, pos], cm.e2[:, pos], cm.p_above[:, pos])
        kk = ((sim_vals - sim_vals.mean(0)) ** 4).mean(0) / sim_vals.var(0) ** 2
        row = {"name": name, "share_targets_zero_spread": float(1 - pos.mean()), "kurtosis_median": float(np.nanmedian(kk[np.isfinite(kk)]))}
        for n in NS:
            rows = np.round(np.linspace(0, NS[-1] - 1, n)).astype(int)
            row[f"raw_{n}"] = float(np.mean(sim_vals[rows].std(0, ddof=1) / ref))
            row[f"rb_{n}"] = float(np.mean(rb_summaries(cm, rows)["sd"] / ref))
        res.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
