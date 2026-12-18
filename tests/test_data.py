import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import (distance_to_nearest, load_any, load_composites,  # noqa: E402
                  load_tzcase_assays, load_tzcase_export, make_hole_folds, parse_tgc)  # noqa: E402


@pytest.fixture
def df():
    n = 80
    return pd.DataFrame({"hole_id": np.repeat([f"H{i}" for i in range(8)], 10),
                         "x": np.arange(n, dtype=float), "y": 0.0, "z": 0.0,
                         "tgc_pct": np.linspace(0, 9, n)})


def test_folds_never_share_a_hole_and_cover_every_composite_once(df):
    folds = make_hole_folds(df, n_folds=4, seed=1)
    seen = np.concatenate([f.test_idx for f in folds])
    assert sorted(seen) == list(range(len(df)))
    for f in folds:
        train_holes = set(df.hole_id.iloc[f.train_idx])
        assert train_holes.isdisjoint(f.test_holes)


def test_folds_deterministic_and_validated(df):
    a = make_hole_folds(df, 4, seed=5)
    b = make_hole_folds(df, 4, seed=5)
    assert all(np.array_equal(x.test_idx, y.test_idx) for x, y in zip(a, b))
    with pytest.raises(ValueError):
        make_hole_folds(df, 1, seed=0)
    with pytest.raises(ValueError):
        make_hole_folds(df, 99, seed=0)


def test_load_composites_validates(tmp_path, df):
    ok = tmp_path / "ok.csv"
    df.to_csv(ok, index=False)
    assert len(load_composites(ok)) == len(df)
    bad = tmp_path / "bad.csv"
    df.drop(columns="z").to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_composites(bad)
    neg = tmp_path / "neg.csv"
    df.assign(tgc_pct=-1.0).to_csv(neg, index=False)
    with pytest.raises(ValueError):
        load_composites(neg)


def test_distance_to_nearest():
    d = distance_to_nearest(np.array([[0, 0, 0.0]]), np.array([[3, 4, 0.0]]))
    assert d[0] == pytest.approx(5.0)


def test_load_tzcase_export_maps_columns(tmp_path):
    raw = pd.DataFrame({"BHID": ["TGDD1001", "TGDD1001"], "INTERVAL": [2.5, 2.0],
                        "TGC_%": [4.2, 0.3], "X": [1.0, 2.0], "Y": [3.0, 4.0], "Z": [5.0, 6.0],
                        "LITHO": ["SAP", "KH"]})
    p = tmp_path / "comp.csv"
    raw.to_csv(p, index=False)
    out = load_any(p, "tzcase_export")
    assert list(out.columns) == ["hole_id", "x", "y", "z", "tgc_pct", "length_m"]
    assert out.tgc_pct.tolist() == [4.2, 0.3] and out.length_m.tolist() == [2.5, 2.0]
    with pytest.raises(ValueError):
        load_any(p, "nope")
    raw.drop(columns="BHID").to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_tzcase_export(p)


def test_parse_tgc_below_detection_is_half_limit():
    vals, n = parse_tgc(pd.Series(["4.2", "<0.05", " 3.1 ", "<0.1"]))
    assert vals.tolist() == [4.2, 0.025, 3.1, 0.05] and n == 2


def test_load_tzcase_assays_keeps_all_rows_and_flags_bdl(tmp_path):
    raw = pd.DataFrame({"BHID": ["A", "A", "B"], "INTERVAL": [2.0, 2.0, 2.4],
                        "Graphitic Carbon (TGC%)": ["5.0", "<0.05", "1.5"],
                        "X": [1.0, 2.0, 3.0], "Y": [1.0, 2.0, 3.0], "Z": [1.0, 2.0, 3.0]})
    p = tmp_path / "a.csv"
    raw.to_csv(p, index=False)
    out = load_any(p, "tzcase_assay")
    assert len(out) == 3 and out.tgc_pct.tolist() == [5.0, 0.025, 1.5]
    assert out.attrs["n_below_detection"] == 1
    raw.drop(columns="X").to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_tzcase_assays(p)
