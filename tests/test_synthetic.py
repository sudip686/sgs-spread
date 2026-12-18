import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from synthetic import Scenario, make_truth


def test_shape_and_determinism():
    a = make_truth(Scenario("t", n_holes=20), 1)
    b = make_truth(Scenario("t", n_holes=20), 1)
    assert a.hole_id.nunique() == 20 and len(a) == 200
    assert a.equals(b)
    assert (a.tgc_pct > 0).all()


def test_nugget_controls_short_range_variability():
    def lag_corr(n):
        d = make_truth(Scenario("t", n_holes=60, nugget=n), 3)
        g = np.log(d.tgc_pct.to_numpy()).reshape(-1, 10)
        return np.corrcoef(g[:, :-1].ravel(), g[:, 1:].ravel())[0, 1]
    assert lag_corr(0.05) > lag_corr(0.8) + 0.2


def test_domains_have_contrast():
    d = make_truth(Scenario("t", n_holes=60, domain_range_m=300, domain_shift=1.5), 4)
    m = d.groupby("dom").tgc_pct.median()
    assert m["in"] > 1.5 * m["out"]


def test_preferential_enriches_high_values():
    hi = make_truth(Scenario("t", n_holes=60, preferential=2.0), 5).tgc_pct.mean()
    lo = make_truth(Scenario("t", n_holes=60, preferential=0.0), 5).tgc_pct.mean()
    assert hi > lo
