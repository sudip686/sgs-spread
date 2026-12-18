"""Run the synthetic pilot (arms A-E) and write per-field rows to results_pilot/.

Example (about 40% of the full synthetic study's reference effort):
    python pilot/run_pilot.py --fields null_matched=40 mis_shape=12 ... --workers 4
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pilot_core import SCENARIOS, run_field

log = logging.getLogger("pilot")
SEED0 = 77001000  # fresh seeds: disjoint from the study's 20261210 + 101 i


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fields", nargs="+", required=True, help="scenario=count pairs")
    ap.add_argument("--n-real", type=int, default=40)
    ap.add_argument("--n-pseudo", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)  # project memory: synthetic runs use <= 4 workers
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    jobs = []
    for pair in a.fields:
        name, count = pair.split("=")
        if name not in SCENARIOS:
            raise SystemExit(f"unknown scenario {name}; choose from {sorted(SCENARIOS)}")
        base = SEED0 + 1000 * sorted(SCENARIOS).index(name)
        jobs += [(name, base + 101 * i, a.n_real, a.n_pseudo) for i in range(int(count))]

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(run_field, jobs)):
            rows.append(r)
            if i % 5 == 0:
                log.info("%d/%d fields, %.0f s", i + 1, len(jobs), time.time() - t0)
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}))
    log.info("done: %d fields in %.0f s", len(rows), time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
