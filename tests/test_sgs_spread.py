import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

import sgs_spread as ss  # noqa: E402
from sgs_lite import CovModel  # noqa: E402

MODEL = CovModel(ranges_m=(60.0, 60.0, 60.0), nugget=0.2, strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def _case(seed=0, n_data=120, n_t=90):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 150, (n_data, 3))
    val = np.exp(rng.normal(0, 0.9, n_data)) + 0.01 * rng.random(n_data)
    tgt = rng.uniform(0, 150, (n_t, 3))
    return xyz, val, tgt


def test_fit_covariance_matches_the_study_code():
    from run_second_dataset import fit_model
    xyz, val, _ = _case(1, n_data=400)
    a, b = ss.fit_covariance(xyz, val), fit_model(xyz, val)
    assert a.ranges_m == b.ranges_m and a.nugget == b.nugget


def test_kriging_spread_matches_the_study_code():
    from angle_analytic_limit import analytic_summaries
    xyz, val, tgt = _case(2)
    thr = float(np.median(val))
    mine = ss.kriging_spread(xyz, val, tgt, thr, MODEL)
    ref = analytic_summaries(xyz, val, tgt, thr, MODEL)
    np.testing.assert_allclose(mine["spread"], ref["sd"])
    np.testing.assert_allclose(mine["mean"], ref["mean"])
    np.testing.assert_allclose(mine["occupancy"], ref["occ"])


def test_summary_maps_shapes_and_ranges():
    xyz, val, tgt = _case(3)
    m = ss.summary_maps(xyz, val, tgt, model=MODEL, n_real=40, seed=5)
    for name in ("raw_mean", "raw_occupancy", "raw_spread", "rb_mean", "rb_occupancy", "rb_spread", "rb_spread_smoothed"):
        arr = getattr(m, name)
        assert arr.shape == (len(tgt),) and np.isfinite(arr).all()
    assert ((m.rb_occupancy >= 0) & (m.rb_occupancy <= 1)).all()
    assert (m.rb_spread >= 0).all()
    assert m.threshold == pytest.approx(np.median(val))


def test_rb_mean_close_to_raw_mean():
    xyz, val, tgt = _case(4)
    m = ss.summary_maps(xyz, val, tgt, model=MODEL, n_real=100, seed=7)
    assert np.corrcoef(m.raw_mean, m.rb_mean)[0, 1] > 0.9


def test_reproducibility_check_is_deterministic_and_rb_not_worse_for_spread():
    xyz, val, tgt = _case(5)
    r1 = ss.reproducibility_check(xyz, val, tgt, model=MODEL, n_real=60, seed=11)
    r2 = ss.reproducibility_check(xyz, val, tgt, model=MODEL, n_real=60, seed=11)
    assert r1 == r2
    for d in (r1.raw_agreement, r1.rb_agreement):
        assert all(-1.0 <= v <= 1.0 for v in d.values())
    assert r1.rb_agreement["spread"] >= r1.raw_agreement["spread"]
    assert r1.n_targets == len(tgt) and isinstance(r1.advice, str) and "agreement" in r1.advice.lower()


def test_report_serialises_to_json():
    xyz, val, tgt = _case(6)
    r = ss.reproducibility_check(xyz, val, tgt, model=MODEL, n_real=30, seed=2)
    assert json.loads(json.dumps(r.to_dict()))["n_real"] == 30


@pytest.mark.parametrize("bad", ["nan", "shape", "few", "ties", "nreal"])
def test_bad_inputs_are_rejected_with_clear_errors(bad):
    xyz, val, tgt = _case(7)
    if bad == "nan":
        val = val.copy(); val[3] = np.nan
    elif bad == "shape":
        xyz = xyz[:, :2]
    elif bad == "few":
        xyz, val = xyz[:10], val[:10]
    elif bad == "ties":
        val = np.round(val * 0 + 1.0, 0)
    elif bad == "nreal":
        with pytest.raises(ValueError, match="n_real"):
            ss.summary_maps(xyz, val, tgt, model=MODEL, n_real=2)
        return
    with pytest.raises(ValueError):
        ss.summary_maps(xyz, val, tgt, model=MODEL, n_real=20)


def test_advice_branches():
    assert "mostly reproducible" in ss._advice(0.9, 0.95, 100)
    assert "use the Rao-Blackwellised" in ss._advice(0.5, 0.8, 100)
    assert "do not rank" in ss._advice(0.4, 0.5, 100)


def test_cli_roundtrip(tmp_path):
    import pandas as pd
    xyz, val, tgt = _case(8)
    pd.DataFrame({"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "grade": val}).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame({"x": tgt[:, 0], "y": tgt[:, 1], "z": tgt[:, 2]}).to_csv(tmp_path / "t.csv", index=False)
    out = tmp_path / "r.json"
    rc = ss.main(["check", "--samples", str(tmp_path / "s.csv"), "--targets", str(tmp_path / "t.csv"),
                  "--n-real", "30", "--out", str(out)])
    assert rc == 0 and json.loads(out.read_text())["n_targets"] == len(tgt)
    assert ss.main(["check", "--samples", str(tmp_path / "missing.csv"), "--targets", str(tmp_path / "t.csv"),
                    "--out", str(out)]) == 2
