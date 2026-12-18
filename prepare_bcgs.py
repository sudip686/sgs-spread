"""Extract copper (ppm) assays of one assessment report from the BCGS GeoFile 2025-11 GeoPackage.

Source: Fortin and Silva (2025), British Columbia Geological Survey GeoFile 2025-11
(https://cmscontent.nrs.gov.bc.ca/geoscience/PublicationCatalogue/GeoFile/BCGS_GF2025-11.zip).
Sample coordinates are projected from the collar along azimuth and dip (no downhole survey).
Repeated determinations of one sample are reduced to their maximum. Writes a CSV for
run_second_dataset.py; the raw database is not redistributed here.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

CU_ANALYTE, PPM_UNIT = 75, 2
QUERY = f"""select s.sample_id, s.hole_id, s.from_depth, s.to_depth, d.abundance, c.easting, c.northing,
 c.azimuth, c.dip, c.elevation, c.ar_number
 from determin d join sample s using(sample_id) join collar c using(hole_id)
 where d.analyte_code={CU_ANALYTE} and d.unit_code={PPM_UNIT}"""


def build(gpkg: Path, ar_number: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True) as con:
        d = pd.read_sql(QUERY, con)
    d = d[d.ar_number.astype(str) == str(ar_number)].copy()
    d["v"] = pd.to_numeric(d.abundance.str.replace("[<>]", "", regex=True), errors="coerce")
    d = d.groupby("sample_id", as_index=False).agg({**{k: "first" for k in d.columns if k not in ("sample_id", "v")}, "v": "max"})
    d = d[d.v.notna() & d.azimuth.notna() & d.dip.notna()]
    mid = (d.from_depth + d.to_depth) / 2
    az, dp = np.radians(d.azimuth), np.radians(-d.dip)  # negative dip points downward
    d["x"] = d.easting + mid * np.cos(dp) * np.sin(az)
    d["y"] = d.northing + mid * np.cos(dp) * np.cos(az)
    d["z"] = d.elevation.fillna(0) - mid * np.sin(dp)
    return d[["sample_id", "hole_id", "v", "x", "y", "z"]].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--ar-number", default="36761")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = build(Path(a.gpkg), a.ar_number)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} samples, {out.hole_id.nunique()} holes -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
