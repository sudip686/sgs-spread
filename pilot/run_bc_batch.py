"""Prepare several (assessment report, element) tables from the BCGS GeoFile 2025-11 GeoPackage and run the
reproducibility angle (angle_second.main) on each.

Datasets are counted by assessment report: several elements of one report share the same holes, so they are
variants of one dataset, not independent ones. Repeated determinations of a sample are reduced to their
maximum and coordinates are projected from the collar along azimuth and dip (no downhole survey), exactly as in
prepare_bcgs.py. Values flagged below detection are kept at the detection limit and their share is reported.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import angle_second  # noqa: E402

log = logging.getLogger("bc_batch")
PPM = 2


def build_table(gpkg: Path, ar_number: int, analyte: str) -> tuple[pd.DataFrame, float]:
    q = f"""select s.sample_id, s.hole_id, s.from_depth, s.to_depth, d.abundance, c.easting, c.northing,
            c.azimuth, c.dip, c.elevation, c.ar_number
            from determin d join sample s using(sample_id) join collar c using(hole_id)
            join code_analytes a on a.analyte_code=d.analyte_code
            where a.analyte_abbr='{analyte}' and d.unit_code={PPM} and c.ar_number={int(ar_number)}"""
    with sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True) as con:
        d = pd.read_sql(q, con)
    d["cens"] = d.abundance.astype(str).str.contains("<")
    d["v"] = pd.to_numeric(d.abundance.astype(str).str.replace("[<>]", "", regex=True), errors="coerce")
    d = d.groupby("sample_id", as_index=False).agg({**{k: "first" for k in d.columns if k not in ("sample_id", "v", "cens")},
                                                    "v": "max", "cens": "max"})
    d = d[d.v.notna() & d.azimuth.notna() & d.dip.notna()]
    mid = (d.from_depth + d.to_depth) / 2
    az, dp = np.radians(d.azimuth), np.radians(-d.dip)
    out = pd.DataFrame({"sample_id": d.sample_id, "hole_id": d.hole_id, "v": d.v,
                        "x": d.easting + mid * np.cos(dp) * np.sin(az),
                        "y": d.northing + mid * np.cos(dp) * np.cos(az),
                        "z": d.elevation.fillna(0) - mid * np.sin(dp)})
    return out.reset_index(drop=True), float(d.cens.mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="items like 37584:Cu")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, pair in enumerate(a.pairs):
        ar, el = pair.split(":")
        tab, cens = build_table(Path(a.gpkg), int(ar), el)
        csv, js = work / f"bc_{ar}_{el}.csv", work / f"res_{ar}_{el}.json"
        tab.to_csv(csv, index=False)
        angle_second.main(["--data", str(csv), "--out", str(js), "--workers", str(a.workers), "--seed", str(99005000 + 1000 * i)])
        r = json.loads(js.read_text())["copper"]
        r.update({"report": int(ar), "element": el, "frac_below_dl": cens,
                  "skew": float(tab.v.skew()), "n_samples": int(len(tab))})
        results[pair] = r
        log.info("%s done: %d samples %d holes", pair, len(tab), tab.hole_id.nunique())
    Path(a.out).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
