"""Turn filtered SARIG chemistry rows into per-project, per-element drillhole tables (hole_id,x,y,z,v) following the protocol.

Rules (PROTOCOL_confirmatory.md, section 1): keep projects/elements with >= 30 holes, >= 2,000 samples and >= 200 distinct values;
the two elements with most samples per project among Cu, Pb, Zn, Au, U, Ag, Ni, Co, As, Mo; ppm units; '<x' values kept at x and counted;
repeated determinations of one sample reduced to their maximum; sample midpoint projected from the collar along inclination/azimuth
(SARIG convention: inclination negative downwards); holes with missing orientation or outside the modal UTM zone dropped.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("prep_sarig")
ELEMENTS = ("Cu", "Pb", "Zn", "Au", "U", "Ag", "Ni", "Co", "As", "Mo")
MIN_HOLES, MIN_SAMPLES, MIN_DISTINCT = 30, 2000, 200
MAX_SAMPLES = 25000  # compute cap: every k-th sample by depth within each hole, all holes kept


def clean_values(chem: pd.DataFrame) -> pd.DataFrame:
    v = chem["VALUE"].astype(str).str.strip()
    cens = v.str.startswith("<")
    num = pd.to_numeric(v.str.lstrip("<>").str.strip(), errors="coerce")
    scale = np.where(chem["UNIT"].str.strip() == "%", 1e4, np.where(chem["UNIT"].str.strip() == "ppm", 1.0, np.nan))
    out = chem.assign(v=num * scale, below_dl=cens)
    return out[np.isfinite(out["v"]) & (out["v"] > 0)]


def collar_xyz(samples: pd.DataFrame) -> pd.DataFrame:
    s = samples.copy()
    s = s[s["INCLINATION"].notna() & s["AZIMUTH"].notna() & s["ELEVATION_M"].notna()]
    zone = s.groupby("project")["ZONE_GDA2020_dh"].agg(lambda z: z.mode().iat[0])
    s = s[s["ZONE_GDA2020_dh"] == s["project"].map(zone)]
    d = 0.5 * (s["DH_DEPTH_FROM"] + s["DH_DEPTH_TO"])
    inc, az = np.radians(s["INCLINATION"]), np.radians(s["AZIMUTH"])
    s = s.assign(x=s["EASTING_GDA2020_dh"] + d * np.cos(inc) * np.sin(az),
                 y=s["NORTHING_GDA2020_dh"] + d * np.cos(inc) * np.cos(az),
                 z=s["ELEVATION_M"] + d * np.sin(inc))
    return s[["SAMPLE_NO", "DRILLHOLE_NUMBER", "project", "x", "y", "z"]]


def thin_along_holes(d: pd.DataFrame, cap: int = MAX_SAMPLES) -> tuple[pd.DataFrame, int]:
    """Keep every k-th sample by depth within each hole, k = ceil(n / cap); all holes are kept. Returns (table, k)."""
    k = int(np.ceil(len(d) / cap))
    if k <= 1:
        return d, 1
    d = d.sort_values(["DRILLHOLE_NUMBER", "z"], ascending=[True, False])
    rank = d.groupby("DRILLHOLE_NUMBER").cumcount()
    return d[(rank % k) == 0], k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--chem", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top-k", type=int, default=2, help="elements per project (batch 1: 2; batch 2: 1)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    geo = collar_xyz(pd.read_pickle(a.samples))
    chem = pd.read_csv(a.chem, dtype={"VALUE": str, "UNIT": str, "CHEM_CODE": str})
    chem = clean_values(chem[chem["CHEM_CODE"].isin(ELEMENTS)])
    chem = chem.groupby(["SAMPLE_NO", "CHEM_CODE"], as_index=False).agg(v=("v", "max"), below_dl=("below_dl", "max"))
    tab = chem.merge(geo, on="SAMPLE_NO", how="inner")
    manifest = []
    for proj, g in tab.groupby("project"):
        stats = g.groupby("CHEM_CODE").agg(samples=("v", "size"), holes=("DRILLHOLE_NUMBER", "nunique"), distinct=("v", "nunique"),
                                           below=("below_dl", "mean"))
        ok = stats[(stats.holes >= MIN_HOLES) & (stats.samples >= MIN_SAMPLES) & (stats.distinct >= MIN_DISTINCT)]
        for el in ok.sort_values("samples", ascending=False).index[: a.top_k]:
            d, k_thin = thin_along_holes(g[g.CHEM_CODE == el])
            name = f"sarig_{proj}_{el}"
            d.assign(hole_id=d["DRILLHOLE_NUMBER"].astype(int).astype(str), v=d["v"])[["hole_id", "x", "y", "z", "v"]].to_csv(out / f"{name}.csv", index=False)
            manifest.append({"name": name, "samples_eligible": int(ok.loc[el, "samples"]), "holes_eligible": int(ok.loc[el, "holes"]),
                             "thinning_k": k_thin, "samples_used": int(len(d)), "holes_used": int(d.DRILLHOLE_NUMBER.nunique()),
                             "below_dl_share_eligible": float(ok.loc[el, "below"])})
        for el in stats.index.difference(ok.index):
            log.info("dropped %s %s: %s", proj, el, stats.loc[el].round(3).to_dict()) if el in ELEMENTS else None
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("wrote %d datasets", len(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
