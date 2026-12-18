"""Baselines, local rescaling, stratified (geology-conditioned) simulation, geology loaders."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from data import (_weathering_at, litho_group, load_tzcase_assays_geo,  # noqa: E402
                  weathering_group)
from methods import (knn_class, local_scale_ensemble, rf_conformal_ensemble,  # noqa: E402
                     sgs_ensemble, sk_gaussian_ensemble, stratified_ensemble)


@pytest.fixture(scope="module")
def two_class():
    rng = np.random.default_rng(3)
    n = 400
    xyz = np.column_stack([rng.uniform(0, 600, n), rng.uniform(0, 600, n), rng.uniform(0, 40, n)])
    cls = np.where(xyz[:, 0] < 300, "A", "B")
    val = np.where(cls == "A", 1.0, 8.0) + rng.normal(0, 0.4, n)
    return xyz, val, cls


def test_litho_and_weathering_groups():
    assert list(litho_group(pd.Series(["GRSC", "GRSC,QFR", "SAPR", "QFR", None, "KH"]))) == \
        ["graphitic", "graphitic", "graphitic", "other", "other", "other"]
    assert list(weathering_group(pd.Series(["CW", "HW", "MW-HW", "MW", "SW", "UW", None]))) == \
        ["weathered", "weathered", "weathered", "fresh", "fresh", "fresh", "unlogged"]


def test_weathering_lookup_by_midpoint():
    assay = pd.DataFrame({"BHID": ["H1", "H1", "H2"], "FROM": [0.0, 5.0, 0.0], "TO": [2.0, 7.0, 1.0]})
    geo = pd.DataFrame({"BHID": ["H1", "H1"], "FROM": [0.0, 4.0], "TO": [4.0, 9.0], "WEATHERING": ["CW", "SW"]})
    out = _weathering_at(assay, geo)
    assert out.iloc[0] == "CW" and out.iloc[1] == "SW" and pd.isna(out.iloc[2])


def test_geo_loader_joins_and_drops_bad_dates(tmp_path):
    pd.DataFrame({"BHID": ["H1", "H1", "H2"], "FROM": [0, 2, 0], "TO": [2, 4, 2], "INTERVAL": [2, 2, 2],
                  "LITHO": ["GRSC", "QFR", "SAPR"], "Graphitic Carbon (TGC%)": ["4.0", "<0.05", "5.5"],
                  "X": [0, 0, 100], "Y": [0, 0, 0], "Z": [0, -2, 0]}).to_csv(tmp_path / "DH_Assay.csv", index=False)
    pd.DataFrame({"BHID": ["H1", "H1", "H2"], "FROM": [0, 2, 0], "TO": [2, 4, 2],
                  "WEATHERING": ["HW", "SW", "SW"]}).to_csv(tmp_path / "DH_Geology.csv", index=False)
    pd.DataFrame({"BHID": ["H1", "H2"], "START_DATE": [45400, 46567]}).to_csv(tmp_path / "DH_Collar.csv", index=False)
    df = load_tzcase_assays_geo(tmp_path / "DH_Assay.csv")
    assert list(df.litho_grp) == ["graphitic", "other", "graphitic"]
    assert list(df.weath_grp) == ["weathered", "fresh", "fresh"]
    assert df.loc[df.hole_id == "H1", "start_date"].notna().all()
    assert df.loc[df.hole_id == "H2", "start_date"].isna().all()  # 2027 date is a typo
    assert df.tgc_pct.iloc[1] == pytest.approx(0.025)


def test_knn_class_recovers_clusters(two_class):
    xyz, _, cls = two_class
    pred = knn_class(xyz[:300], cls[:300], xyz[300:])
    assert (pred == cls[300:]).mean() > 0.9


def test_stratified_oracle_uses_class_specific_data(two_class):
    xyz, val, cls = two_class
    tr, te = np.arange(300), np.arange(300, 400)
    oracle = stratified_ensemble(xyz[tr], val[tr], cls[tr], xyz[te], cls[te], 30, 1).values
    flipped = np.where(cls[te] == "A", "B", "A")
    wrong = stratified_ensemble(xyz[tr], val[tr], cls[tr], xyz[te], flipped, 30, 1).values
    err_o = np.abs(oracle.mean(0) - val[te]).mean()
    err_w = np.abs(wrong.mean(0) - val[te]).mean()
    assert err_o < 1.0 < err_w  # wrong domain labels are far worse: categorical error matters


def test_stratified_small_class_falls_back_to_all_data(two_class):
    xyz, val, cls = two_class
    c = cls.copy()
    c[:5] = "C"  # tiny class: fewer than min_n training samples
    out = stratified_ensemble(xyz[5:300], val[5:300], c[5:300], xyz[:5], c[:5], 10, 1)
    assert out.values.shape == (10, 5) and np.isfinite(out.values).all()


def test_sk_gaussian_matches_sgs_mean(two_class):
    xyz, val, _ = two_class
    tr, te = np.arange(300), np.arange(300, 400)
    sk = sk_gaussian_ensemble(xyz[tr], val[tr], xyz[te], 200, 1).values
    sg = sgs_ensemble(xyz[tr], val[tr], xyz[te], 200, 1).values
    assert np.corrcoef(sk.mean(0), sg.mean(0))[0, 1] > 0.95


def test_local_scale_preserves_mean_and_nonnegativity(two_class):
    xyz, val, _ = two_class
    tr, te = np.arange(300), np.arange(300, 400)
    ens = sgs_ensemble(xyz[tr], val[tr], xyz[te], 100, 1).values
    out = local_scale_ensemble(ens, xyz[tr], val[tr], xyz[te], np.arange(300) // 10).values
    assert (out >= 0).all() and out.shape == ens.shape
    assert np.abs(out.mean() - ens.mean()) < 0.25


def test_rf_ensemble_shape_and_inputs_not_mutated(two_class):
    xyz, val, _ = two_class
    holes = np.repeat(np.arange(40), 10)[:300].astype(str)
    snap = (xyz.copy(), val.copy())
    out = rf_conformal_ensemble(xyz[:300], val[:300], holes, xyz[300:], 20, 1).values
    assert out.shape == (20, 100) and (out >= 0).all()
    assert np.array_equal(snap[0], xyz) and np.array_equal(snap[1], val)
