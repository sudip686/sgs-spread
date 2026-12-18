"""Composite loading and grouped (hole-out) fold construction."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("hole_id", "x", "y", "z", "tgc_pct")


@dataclass(frozen=True)
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_holes: tuple[str, ...]


def load_composites(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"composite file missing columns: {missing}")
    df = df.loc[:, list(REQUIRED)].dropna().reset_index(drop=True)
    if (df["tgc_pct"] < 0).any():
        raise ValueError("negative TGC values in composites")
    return df


TZCASE_EXPORT_MAP = {"BHID": "hole_id", "X": "x", "Y": "y", "Z": "z", "TGC_%": "tgc_pct"}


def load_tzcase_export(path: str | Path) -> pd.DataFrame:
    """Load the mining-software 2 m composite export (DH_Comp_2m.csv).

    Maps BHID/X/Y/Z/TGC_% to the study schema and keeps the interval length
    (``length_m``) for reference. Composite lengths vary (about 1.3-9.7 m).
    """
    raw = pd.read_csv(path, low_memory=False)
    missing = [c for c in TZCASE_EXPORT_MAP if c not in raw.columns]
    if missing:
        raise ValueError(f"export missing columns: {missing}")
    df = raw.rename(columns=TZCASE_EXPORT_MAP)
    df["length_m"] = raw["INTERVAL"] if "INTERVAL" in raw.columns else np.nan
    df = df.loc[:, [*REQUIRED, "length_m"]].dropna(subset=list(REQUIRED)).reset_index(drop=True)
    df["hole_id"] = df["hole_id"].astype(str)
    if (df["tgc_pct"] < 0).any():
        raise ValueError("negative TGC values in composites")
    return df


ASSAY_TGC_COL = "Graphitic Carbon (TGC%)"
BDL_SUBSTITUTION = 0.5  # below-detection values "<d" are set to d * 0.5


def parse_tgc(values: pd.Series) -> tuple[pd.Series, int]:
    """Numeric TGC with "<d" (below detection) -> d/2. Returns (values, n_substituted)."""
    txt = values.astype(str).str.strip()
    bdl = txt.str.startswith("<")
    num = pd.to_numeric(txt.where(~bdl, txt.str.lstrip("<")), errors="coerce")
    num = num.where(~bdl, num * BDL_SUBSTITUTION)
    return num, int(bdl.sum())


def load_tzcase_assays(path: str | Path) -> pd.DataFrame:
    """Load ALL assay intervals (DH_Assay.csv), not the wireframe-restricted composites.

    The mining-software composite file only contains intervals inside the 3% TGC
    wireframes, which pre-selects the grade population; the assay table keeps every
    hole and every sampled interval. Coordinates are the interval midpoints supplied
    with the export; ``length_m`` is the sampled interval.
    """
    raw = pd.read_csv(path, low_memory=False)
    need = ["BHID", "X", "Y", "Z", ASSAY_TGC_COL]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise ValueError(f"assay export missing columns: {missing}")
    tgc, n_bdl = parse_tgc(raw[ASSAY_TGC_COL])
    df = pd.DataFrame({"hole_id": raw["BHID"].astype(str), "x": raw["X"], "y": raw["Y"],
                       "z": raw["Z"], "tgc_pct": tgc,
                       "length_m": raw["INTERVAL"] if "INTERVAL" in raw.columns else np.nan})
    n_before = len(df)
    df = df.dropna(subset=list(REQUIRED)).reset_index(drop=True)
    if (df["tgc_pct"] < 0).any():
        raise ValueError("negative TGC values in assays")
    df.attrs.update(n_below_detection=n_bdl, n_dropped_missing=n_before - len(df))
    return df


GRAPHITIC_TOKENS = ("GRSC", "SAP", "SPRL")  # graphitic schist and its saprolite
WEATHERED_TOKENS = ("CW", "HW")  # completely / highly weathered
LAST_VALID_DATE = pd.Timestamp("2025-12-31")  # export is dated 2026-01-06; later dates are typos


def litho_group(litho: pd.Series) -> pd.Series:
    """'graphitic' if the logged lithology contains a graphitic-schist/saprolite code."""
    up = litho.fillna("").astype(str).str.upper()
    # whole-token match on codes such as "GRSC2", "SAPR", "MRBL,GRSC1" (prefix of a token)
    hit = up.apply(lambda t: any(tok.startswith(GRAPHITIC_TOKENS) for tok in re.split(r"[^A-Z0-9]+", t)))
    return hit.map({True: "graphitic", False: "other"})


def weathering_group(weath: pd.Series) -> pd.Series:
    """'weathered' for CW/HW tokens (including mixed codes such as MW-HW), 'fresh' for any other
    logged code, and 'unlogged' where no weathering was logged (kept separate, never called fresh)."""
    up = weath.fillna("").astype(str).str.upper().str.strip()
    hit = up.apply(lambda t: any(tok in WEATHERED_TOKENS for tok in re.split(r"[^A-Z0-9]+", t)))
    out = hit.map({True: "weathered", False: "fresh"})
    return out.where(up != "", "unlogged")


def _weathering_at(assay: pd.DataFrame, geology: pd.DataFrame) -> pd.Series:
    """Weathering code logged at each assay mid-depth (NaN if no logged interval covers it)."""
    for hole, g in geology.groupby("BHID"):
        g = g.sort_values("FROM")
        if (g["FROM"].to_numpy()[1:] < g["TO"].to_numpy()[:-1] - 1e-6).any():
            raise ValueError(f"overlapping geology intervals in hole {hole}")
    out = pd.Series(np.nan, index=assay.index, dtype=object)
    mid = (assay["FROM"] + assay["TO"]) / 2.0
    for hole, g in geology.groupby("BHID"):
        g = g.sort_values("FROM")
        rows = assay.index[assay["BHID"] == hole]
        pos = np.searchsorted(g["FROM"].to_numpy(), mid.loc[rows].to_numpy(), side="right") - 1
        ok = (pos >= 0)
        pos = np.clip(pos, 0, len(g) - 1)
        inside = ok & (mid.loc[rows].to_numpy() <= g["TO"].to_numpy()[pos])
        out.loc[rows[inside]] = g["WEATHERING"].to_numpy()[pos[inside]]
    return out


def load_tzcase_assays_geo(path: str | Path) -> pd.DataFrame:
    """All assays plus logged lithology group, weathering group and hole start date.

    ``path`` is DH_Assay.csv; DH_Geology.csv and DH_Collar.csv are read from the same folder.
    Start dates later than ``LAST_VALID_DATE`` are treated as typos and set to NaT.
    """
    path = Path(path)
    base = load_tzcase_assays(path)
    raw = pd.read_csv(path, low_memory=False)
    keep = raw.index[raw[["BHID", "X", "Y", "Z"]].notna().all(axis=1)
                     & parse_tgc(raw[ASSAY_TGC_COL])[0].notna()]
    raw = raw.loc[keep].reset_index(drop=True)
    geology = pd.read_csv(path.parent / "DH_Geology.csv", low_memory=False)
    collar = pd.read_csv(path.parent / "DH_Collar.csv")
    df = base.copy()
    df["litho_grp"] = litho_group(raw["LITHO"]).to_numpy()
    df["weath_grp"] = weathering_group(_weathering_at(raw, geology)).to_numpy()
    dates = pd.to_datetime(collar["START_DATE"], unit="D", origin="1899-12-30")
    dates = dates.where(dates <= LAST_VALID_DATE)
    df["start_date"] = df["hole_id"].map(dict(zip(collar["BHID"].astype(str), dates)))
    df.attrs.update(base.attrs)
    return df


def load_released(path: str | Path) -> pd.DataFrame:
    """Anonymised public release: hole_id, x, y, z, tgc_pct, litho_grp, weath_grp, drill_order."""
    df = pd.read_csv(path)
    need = [*REQUIRED, "litho_grp", "weath_grp", "drill_order"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"released file missing columns: {missing}")
    df["hole_id"] = df["hole_id"].astype(str)
    return df


def load_any(path: str | Path, fmt: str = "study") -> pd.DataFrame:
    if fmt == "study":
        return load_composites(path)
    if fmt == "tzcase_export":
        return load_tzcase_export(path)
    if fmt == "tzcase_assay":
        return load_tzcase_assays(path)
    if fmt == "tzcase_assay_geo":
        return load_tzcase_assays_geo(path)
    if fmt == "released":
        return load_released(path)
    raise ValueError(f"unknown format: {fmt}")


def make_hole_folds(df: pd.DataFrame, n_folds: int, seed: int) -> list[Fold]:
    """Assign whole holes to folds; no hole is ever in both train and test."""
    holes = np.array(sorted(df["hole_id"].unique()))
    if not 2 <= n_folds <= len(holes):
        raise ValueError("n_folds must be between 2 and the number of holes")
    shuffled = np.random.default_rng(seed).permutation(holes)
    folds = []
    for chunk in np.array_split(shuffled, n_folds):
        test_mask = df["hole_id"].isin(chunk).to_numpy()
        folds.append(Fold(
            train_idx=np.flatnonzero(~test_mask),
            test_idx=np.flatnonzero(test_mask),
            test_holes=tuple(sorted(chunk)),
        ))
    return folds


def distance_to_nearest(train_xyz: np.ndarray, query_xyz: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return cKDTree(train_xyz).query(query_xyz, k=1)[0]


def buffered_block_folds(df: pd.DataFrame, n_blocks: int, buffer_m: float, axis: str = "y") -> list[Fold]:
    """Leave-section-out folds with a spatial buffer.

    Holes are ordered by the mean ``axis`` coordinate of their samples (``y`` = northing, i.e. along
    strike for a north-striking body) and cut into ``n_blocks`` contiguous groups of equal hole count.
    Each block is withheld in turn; training samples closer than ``buffer_m`` (Euclidean, 3-D) to any
    withheld sample are also removed, so no training datum lies within the buffer of a test datum.
    """
    from scipy.spatial import cKDTree

    pos = df.groupby("hole_id")[axis].mean().sort_values(kind="mergesort")
    if not 2 <= n_blocks <= len(pos):
        raise ValueError("n_blocks must be between 2 and the number of holes")
    xyz = df[["x", "y", "z"]].to_numpy()
    folds = []
    for chunk in np.array_split(pos.index.to_numpy(), n_blocks):
        test_mask = df["hole_id"].isin(chunk).to_numpy()
        te = np.flatnonzero(test_mask)
        d = cKDTree(xyz[te]).query(xyz)[0]
        tr = np.flatnonzero(~test_mask & (d > buffer_m))
        folds.append(Fold(train_idx=tr, test_idx=te, test_holes=tuple(sorted(chunk))))
    return folds
