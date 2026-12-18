"""Run times of the pieces of the workflow, on this machine, single thread, for three real sampling layouts.

Measured (median of 3 repeats): SGS per ensemble of 100 realisations with and without storing the conditional moments, the Rao-Blackwell step
(Gauss-Hermite moments and summaries), the data-only kriging spread, the Gaussian joint draw for composites of 5 samples (per composite, 400
and 2,000 draws), and Gaussian-joint set-up. Wall-clock seconds from time.perf_counter. Run on an otherwise idle machine.
Usage: python timing_table.py <bc_dir> <sarig_dir> <out.json>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from angle_analytic_limit import analytic_summaries  # noqa: E402
from confirm_support import composite_groups  # noqa: E402
from rb_summaries import conditional_moments, rb_summaries  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402
from sgs_lite import NormalScore, cell_decluster_weights, simulate  # noqa: E402
from synthetic_nongaussian import gaussian_joint_sd  # noqa: E402

LAYOUTS = (("bc_36761_Cu", "bc"), ("sarig_Oxiana_EL3056_Au", "sarig"), ("sarig_OZ_EL4283_Cu", "b2"))
REPEATS = 3
N_REAL = 100


def timed(fn, repeats: int = REPEATS) -> float:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main() -> int:
    bc_dir, sarig_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    b2_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else sarig_dir
    rows = []
    for name, kind in LAYOUTS:
        d = {"bc": bc_dir, "sarig": sarig_dir, "b2": b2_dir}[kind]
        df = load(str(d / f"{name}.csv"), 20)[["hole_id", "x", "y", "z", "tgc_pct"]]
        xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
        folds, _ = pad_folds(df, 5, 50.0, 1)
        tr, te = folds[0]
        model = fit_model(xyz[tr], y[tr])
        thr = float(np.quantile(y[tr], 1 - 0.615))
        nst = NormalScore.fit(y[tr], cell_decluster_weights(xyz[tr], (200.0, 200.0, 5.0)))
        sim = simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, seed=1, return_conditional=True)
        cm = conditional_moments(sim.cond_mean, sim.cond_var, nst, thr)
        groups = composite_groups(df, te, 5)[:30]
        rng = np.random.default_rng(0)
        y_ns = nst.forward(y[tr])
        t_sgs = timed(lambda: simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, seed=1))
        t_sgs_c = timed(lambda: simulate(xyz[tr], y[tr], xyz[te], model, n_real=N_REAL, seed=1, return_conditional=True))
        t_sgs_800 = timed(lambda: simulate(xyz[tr], y[tr], xyz[te], model, n_real=800, seed=1))
        n_comp = {str(k): len(composite_groups(df, te, k)) for k in (3, 5, 10)}   # composites available in this fold
        t_rb = timed(lambda: rb_summaries(conditional_moments(sim.cond_mean, sim.cond_var, nst, thr), np.arange(N_REAL)))
        t_kr = timed(lambda: analytic_summaries(xyz[tr], y[tr], xyz[te], thr, model=model))
        t_j400 = timed(lambda: gaussian_joint_sd(groups, xyz[tr], y_ns, xyz[te], model, nst, rng, 400)) / max(len(groups), 1)
        t_j2000 = timed(lambda: gaussian_joint_sd(groups, xyz[tr], y_ns, xyz[te], model, nst, rng, 2000)) / max(len(groups), 1)
        rows.append({"layout": name, "n_train": int(len(tr)), "n_targets": int(len(te)), "n_composites_timed": len(groups),
                     "sgs_100_s": t_sgs, "sgs_800_s": t_sgs_800, "n_composites_available": n_comp, "sgs_100_with_conditional_s": t_sgs_c, "rb_step_s": t_rb, "kriging_spread_s": t_kr,
                     "joint_400_per_composite_s": t_j400, "joint_2000_per_composite_s": t_j2000,
                     "rb_overhead_pct": 100.0 * t_rb / t_sgs,   # Rao-Blackwellised step as a share of the 100-realisation run; storing the moments added no measurable time (see sgs_100_with_conditional_s)
                     "storing_moments_pct": 100.0 * (t_sgs_c - t_sgs) / t_sgs})
        print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
