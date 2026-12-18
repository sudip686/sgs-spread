"""Pilot on real drillhole data: same Monte Carlo references as the synthetic pilot (sample support only).

Local analysis only: writes summary statistics, never raw assays.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import buffered_block_folds, load_any, make_hole_folds  # noqa: E402
from methods import BASE_MODEL, sgs_ensemble  # noqa: E402
from pilot_core import row_from_arrays  # noqa: E402
from sgs_lite import simulate  # noqa: E402

log = logging.getLogger("pilot_real")


def splits(design: str, df, seed: int, repeat: int):
    if design == "grouped":
        return [(f.train_idx, f.test_idx) for f in make_hole_folds(df, 5, seed + repeat)]
    if design == "blocked":
        return [(f.train_idx, f.test_idx) for f in buffered_block_folds(df, 5, 250.0)]
    raise ValueError(design)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", default="tzcase_assay_geo")
    ap.add_argument("--design", choices=["grouped", "blocked"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-real", type=int, default=100)
    ap.add_argument("--n-pseudo", type=int, default=100)
    ap.add_argument("--seed", type=int, default=88001000)
    ap.add_argument("--label", default="tzcase")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load_any(a.data, a.format)
    y_all = df["tgc_pct"].to_numpy()
    xyz = df[["x", "y", "z"]].to_numpy()
    rows, t0 = [], time.time()
    for r in range(a.repeats if a.design == "grouped" else 1):
        f_all = np.full((a.n_real, len(df)), np.nan)
        p_all = np.full((a.n_pseudo, len(df)), np.nan)
        for k, (tr, te) in enumerate(splits(a.design, df, a.seed, r)):
            s = a.seed + 1000 * r + k
            f_all[:, te] = sgs_ensemble(xyz[tr], y_all[tr], xyz[te], a.n_real, s, BASE_MODEL).values
            p_all[:, te] = simulate(xyz[tr], y_all[tr], xyz[te], BASE_MODEL, n_real=a.n_pseudo, n_paths=10,
                                    seed=s + 555555).values
            log.info("%s repeat %d fold %d done (%.0f s)", a.design, r, k, time.time() - t0)
        scored = ~np.isnan(f_all[0])
        rows.append(row_from_arrays(f"{a.label}_{a.design}", a.seed + r, f_all[:, scored], p_all[:, scored],
                                    y_all[scored], (1,)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}))
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
