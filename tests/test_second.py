import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from run_second_dataset import fit_model, pad_folds  # noqa: E402


def _holes(n_pads=6, per_pad=3, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for p in range(n_pads):
        cx, cy = r.uniform(0, 3000, 2)
        for h in range(per_pad):
            for k in range(8):
                rows.append((f"P{p}H{h}", cx + r.normal(0, 5), cy + r.normal(0, 5), -5.0 * k, r.lognormal(0, 1)))
    return pd.DataFrame(rows, columns=["hole_id", "x", "y", "z", "tgc_pct"])


def test_pad_folds_withhold_whole_pads():
    d = _holes()
    folds, n_pads = pad_folds(d, 3, 50.0, 1)
    assert n_pads == 6
    pad = d.hole_id.str[:2]
    for tr, te in folds:
        assert not set(pad.iloc[tr]) & set(pad.iloc[te])
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(d)))


def test_fit_model_recovers_range_order_of_magnitude():
    r = np.random.default_rng(3)
    xyz = np.column_stack([r.uniform(0, 1500, 800), r.uniform(0, 1500, 800), r.uniform(0, 50, 800)])
    c = np.exp(-3 * np.linalg.norm(xyz[:, None] - xyz[None], axis=2) / 300.0)
    v = np.exp(np.linalg.cholesky(0.8 * c + 0.2 * np.eye(800)) @ r.standard_normal(800))
    m = fit_model(xyz, v)
    assert 100 < m.ranges_m[0] < 900 and 0.0 <= m.nugget <= 0.6
