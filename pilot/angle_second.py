"""Run the reproducibility / analytic-limit angle on a second real dataset (BC copper, open data).

Folds and the covariance model follow ``run_second_dataset.py``: holes within ``--pad-m`` form a pad and
whole pads are withheld; an isotropic exponential model is fitted to the normal-score semivariogram of each
training set. The occupancy threshold is the grade quantile that gives the same above-threshold prevalence as
the TZcase run, so the two datasets are comparable (it is not an economic threshold).
Local analysis; writes summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "src"))
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))

from angle_analytic_limit import NS, _ensemble_task, analytic_summaries, assemble  # noqa: E402
from run_second_dataset import fit_model, load, pad_folds  # noqa: E402

log = logging.getLogger("second_angle")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prevalence", type=float, default=0.615)
    ap.add_argument("--min-samples", type=int, default=20)
    ap.add_argument("--pad-m", type=float, default=50.0)
    ap.add_argument("--max-n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=99004000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load(a.data, a.min_samples)
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    thr = float(np.quantile(y, 1.0 - a.prevalence))
    folds, n_pads = pad_folds(df, 5, a.pad_m, a.seed)
    models = [fit_model(xyz[tr], y[tr]) for tr, _ in folds]
    log.info("%d samples, %d holes, %d pads, threshold %.1f, fitted ranges %s", len(df), df.hole_id.nunique(), n_pads,
             thr, [round(m.ranges_m[0]) for m in models])
    tasks = [(0, k, label, xyz[tr], y[tr], xyz[te], thr, a.seed + 10 * k + off, a.max_n, models[k])
             for k, (tr, te) in enumerate(folds) for label, off in (("A", 0), ("B", 5000))]
    parts: dict = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for _, k, label, out in pool.map(_ensemble_task, tasks, chunksize=1):
            parts[(k, label)] = out
    analytic = {k: analytic_summaries(xyz[tr], y[tr], xyz[te], thr, models[k]) for k, (tr, te) in enumerate(folds)}
    res = assemble("copper", df, thr, folds, parts, analytic, y)
    res["fitted_models"] = [{"range_m": float(m.ranges_m[0]), "nugget": float(m.nugget)} for m in models]
    res["n_holes"], res["n_pads"] = int(df.hole_id.nunique()), int(n_pads)
    Path(a.out).write_text(json.dumps({"copper": res}, indent=1))
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
