"""EXPLORATORY: is Rao-Blackwellising better than other standard ways of reducing Monte Carlo noise in an SGS ensemble?

Per development dataset (fold 0, 100 realisations, three independent pairs A and B; seed family 20263700000+), the agreement (Spearman rank
correlation) between maps from A and B is computed for the mean, above-threshold occupancy and spread maps from:
  raw_iid         plain average over 100 independent realisations (the usual ensemble)
  raw_antithetic  normals come in +u / -u pairs within a random path (50 pairs)
  raw_stratified  normals stratified within a path at every node (one draw per stratum of the normal distribution)
  raw_iid_125     plain average over 125 realisations (the cost of 100 realisations plus a 25% Rao-Blackwell overhead)
  rb_iid          Rao-Blackwellised summaries from 100 iid realisations
  rb_stratified   Rao-Blackwellised summaries from 100 stratified realisations
Antithetic and stratified realisations are each still draws from the correct model; they are no longer independent of each other.
Usage: python variance_reduction.py <bc_dir> <sarig_dir> <out.json> [pairs]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data import load_any  # noqa: E402
from launch_sensitivity import DATASETS, TZCASE  # noqa: E402
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402

N_REAL = 100
SEED0 = 20263700000
PREVALENCE = 0.615
VARIANTS = (("raw_iid", "iid", N_REAL, False), ("raw_antithetic", "antithetic", N_REAL, False), ("raw_stratified", "stratified", N_REAL, False),
            ("raw_iid_125", "iid", 125, False), ("rb_iid", "iid", N_REAL, True), ("rb_stratified", "stratified", N_REAL, True))


def maps_for(xyz_tr, y_tr, xyz_te, model, nst, thr, scheme: str, n: int, rb: bool, seed: int) -> dict:
    sim = simulate(xyz_tr, y_tr, xyz_te, model, n_real=n, seed=seed, return_conditional=rb, normal_scheme=scheme)
    if rb:
        s = rb_summaries(conditional_moments(sim.cond_mean, sim.cond_var, nst, thr), np.arange(n))
        return {"mean": s["mean"], "occ": s["occ"], "sd": s["sd"]}
    v = sim.values
    return {"mean": v.mean(0), "occ": (v > thr).mean(0), "sd": v.std(0, ddof=1)}


def rho(a, b) -> float:
    return 0.0 if np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a, b).statistic)


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pairs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    res = []
    for i, (name, kind) in enumerate(DATASETS):
        if kind is None:
            if TZCASE is None or not Path(TZCASE).exists():
                continue
            df = load_any(str(TZCASE), "tzcase_assay_geo")
            df["hole_id"] = df["hole_id"].astype(str)
            df = df[["hole_id", "x", "y", "z", "tgc_pct"]]
        else:
            df = load(str((bc_dir if kind == "bc" else sarig_dir) / f"{name}.csv"), 20)
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        thr = float(np.quantile(y, 1 - PREVALENCE))
        seed = SEED0 + 10000 * i
        folds, _ = pad_folds(df, 5, 50.0, seed)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        agree = {v[0]: {"mean": [], "occ": [], "sd": []} for v in VARIANTS}
        for r in range(pairs):
            for label, scheme, n, rb in VARIANTS:
                a = maps_for(xyz[tr], y[tr], xyz[te], model, nst, thr, scheme, n, rb, seed + 100 * r)
                b = maps_for(xyz[tr], y[tr], xyz[te], model, nst, thr, scheme, n, rb, seed + 100 * r + 5000)
                for q in ("mean", "occ", "sd"):
                    agree[label][q].append(rho(a[q], b[q]))
        res.append({"dataset": name, "n_targets": int(len(te)), "agreement": {k: {q: float(np.mean(x)) for q, x in d.items()} for k, d in agree.items()}})
        print(name[:24], {k: round(v["sd"], 2) for k, v in res[-1]["agreement"].items()}, flush=True)
        out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
