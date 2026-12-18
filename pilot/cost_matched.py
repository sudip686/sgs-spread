"""EXPLORATORY: what does a larger raw ensemble buy compared with Rao-Blackwellising (RB)?

Uses existing second-batch results only (no new simulation):
  results_confirm/sarig_b2  raw agreement of 10 pairs up to 800 realisations
  results_confirm/rb_b2     raw and RB agreement of 3 pairs up to 400 realisations (independent seeds)
Per dataset the raw spread-map agreement curve r(n) is described by 1/r - 1 = c n^(-beta) (r = S/(S+N), noise N(n) = c' n^-beta),
fitted by least squares on log(1/r - 1) against log n over n = 25..800 where 0.02 < r < 0.98. Beta = 1 is the independent-draw law.
Reported: marginal gain per doubling, noise exponent, the raw ensemble size that matches RB at 100 (inside 100..800 by interpolation,
beyond 800 by the fitted curve, flagged as extrapolation) and the size a raw ensemble needs to reach 0.8 and 0.9.
Usage: python cost_matched.py <results_confirm_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

NS_RAW = (25, 50, 100, 200, 400, 800)
MAP_KEYS = {"spread": "sd", "mean": "mean", "occupancy": "occ"}


def fit_curve(ns: np.ndarray, r: np.ndarray) -> tuple[float, float, float]:
    """Return (log c, beta, rms residual of log(1/r-1)); beta is the noise decay exponent."""
    ok = (r > 0.02) & (r < 0.98)
    if ok.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    x, z = np.log(ns[ok]), np.log(1.0 / r[ok] - 1.0)
    slope, icpt = np.polyfit(x, z, 1)
    return float(icpt), float(-slope), float(np.sqrt(np.mean((z - (icpt + slope * x)) ** 2)))


def n_for(target: float, icpt: float, beta: float) -> float:
    """Ensemble size at which the fitted curve reaches `target` agreement."""
    if not np.isfinite(beta) or beta <= 0:
        return float("nan")
    return float(np.exp((icpt - np.log(1.0 / target - 1.0)) / beta))


def main() -> int:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for f in sorted((root / "sarig_b2").glob("*.json")):
        raw = json.loads(f.read_text())
        rbf = root / "rb_b2" / f.name
        if not rbf.exists() or "agg" not in raw:
            continue
        rb = json.loads(rbf.read_text())["agree"]
        row = {"name": raw["name"]}
        for label, key in MAP_KEYS.items():
            r = np.array([raw["agg"][str(n)][f"rho_{key}"]["mean"] for n in NS_RAW])
            icpt, beta, rms = fit_curve(np.array(NS_RAW, float), r)
            rb100 = rb[f"rb_{key}_100"]
            row[label] = {
                "raw": dict(zip(map(str, NS_RAW), r.round(3))), "beta": beta, "fit_rms": rms,
                "rb_100": rb100, "rb_400": rb[f"rb_{key}_400"], "raw_100": float(r[2]), "raw_800": float(r[-1]),
                "n_raw_to_match_rb100": n_for(rb100, icpt, beta) if rb100 < 0.98 else float("inf"),
                "n_raw_for_0.8": n_for(0.8, icpt, beta), "n_raw_for_0.9": n_for(0.9, icpt, beta),
            }
        rows.append(row)

    def med(label: str, fn) -> float:
        v = np.array([fn(r[label]) for r in rows], float)
        return float(np.nanmedian(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")

    summary = {"datasets": len(rows)}
    for label in MAP_KEYS:
        gains = {f"{a}->{b}": float(np.median([r[label]["raw"][str(b)] - r[label]["raw"][str(a)] for r in rows]))
                 for a, b in ((100, 200), (200, 400), (400, 800))}
        beta_v = np.array([r[label]["beta"] for r in rows], float)
        summary[label] = {
            "median_gain_per_doubling": gains,
            "median_beta": float(np.nanmedian(beta_v)), "beta_below_1_share": float(np.mean(beta_v[np.isfinite(beta_v)] < 1)),
            "median_raw_100": med(label, lambda x: x["raw_100"]), "median_raw_800": med(label, lambda x: x["raw_800"]),
            "median_rb_100": med(label, lambda x: x["rb_100"]),
            "share_rb100_ge_raw800": float(np.mean([r[label]["rb_100"] >= r[label]["raw_800"] for r in rows])),
            "median_n_raw_to_match_rb100": med(label, lambda x: x["n_raw_to_match_rb100"]),
            "median_n_raw_for_0.8": med(label, lambda x: x["n_raw_for_0.8"]),
            "median_n_raw_for_0.9": med(label, lambda x: x["n_raw_for_0.9"]),
            "share_n_raw_for_0.9_over_10000": float(np.mean([r[label]["n_raw_for_0.9"] > 10000 for r in rows])),
        }
    out.write_text(json.dumps({"summary": summary, "per_dataset": rows}, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
