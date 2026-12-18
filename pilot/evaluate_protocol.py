"""Evaluate the pre-specified hypotheses H1-H6 of PROTOCOL_confirmatory.md on a directory of confirm_run JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load(dirs: list[str]) -> list[dict]:
    return [json.loads(p.read_text()) for d in dirs for p in sorted(Path(d).glob("*.json")) if p.name != "manifest.json"]


def h1_h2(res: list[dict]) -> pd.DataFrame:
    rows = []
    for r in res:
        a = r["agg"]["100"]
        rows.append({"name": r["name"], "mean": a["rho_mean"]["mean"], "occ": a["rho_occ"]["mean"], "sd": a["rho_sd"]["mean"],
                     "sd_lo": a["rho_sd"]["lo"], "sd_hi": a["rho_sd"]["hi"]})
    t = pd.DataFrame(rows)
    t["h1"] = (t.sd < t["mean"]) & (t.sd < t.occ)
    t["h2"] = t.sd < 0.70
    return t


def h3(res: list[dict]) -> pd.DataFrame:
    rows = []
    for r in res:
        kap = r["kurtosis_median"]
        for n, d in r["delta"].items():
            if int(n) < 25:
                continue
            obs = r["agg"][n]["pearson_sd"]["mean"]
            rows.append({"name": r["name"], "n": int(n), "x": int(n) / kap, "pred": d["pearson_pred"], "obs": obs, "err": d["pearson_pred"] - obs})
    return pd.DataFrame(rows)


def h4(res: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"name": r["name"], "sd_err": r["analytic"]["rho_sd_err"], "mean_err": r["analytic"]["rho_mean_err"],
                          "diff": abs(r["analytic"]["rho_sd_err"] - r["analytic"]["rho_mean_err"])} for r in res])


def h6(res: list[dict]) -> pd.DataFrame:
    rows = []
    for r in res:
        b, c = r["bootstrap_pair0"], r["error_ranking"]["capture"]
        rows.append({"name": r["name"], "cap_sd": c["sd_A"], "cap_mean": c["mean"], "cap_dist": c["distance"],
                     "ci_sd_minus_mean": b["cap_sdA_minus_mean"], "ci_sd_minus_dist": b["cap_sdA_minus_distance"],
                     "h6": not (b["cap_sdA_minus_mean"][0] > 0 or b["cap_sdA_minus_distance"][0] > 0)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--label", default="datasets")
    a = ap.parse_args()
    res = load(a.dirs)
    print(f"== {a.label}: {len(res)} datasets ==")
    t12 = h1_h2(res)
    print(f"H1 (SD agreement below mean and occupancy at n=100): {t12.h1.sum()}/{len(t12)} = {t12.h1.mean():.2f}  (support >= 0.80)")
    print(f"H2 (SD agreement < 0.70 at n=100): {t12.h2.sum()}/{len(t12)} = {t12.h2.mean():.2f}  (support >= 0.80)")
    print(f"   n=100 agreement: median mean-map {t12['mean'].median():.2f}, occupancy {t12.occ.median():.2f}, SD {t12.sd.median():.2f} (range {t12.sd.min():.2f}-{t12.sd.max():.2f})")
    t3 = h3(res)
    e = t3.err.abs()
    big, small = t3[t3.x > 3], t3[t3.x <= 3]
    print(f"H3 median|err| all n>=25: {e.median():.3f} (<=0.06: {e.median() <= 0.06}); n/kappa>3: {big.err.abs().median():.3f} over {len(big)} points (<=0.04: {big.err.abs().median() <= 0.04});"
          f" n/kappa<=3 predicted>observed in {(small.err > 0).mean():.2f} of {len(small)} points (>=0.60: {(small.err > 0).mean() >= 0.6})")
    t4 = h4(res)
    print(f"H4 |analytic SD-error rho - mean-error rho| <= 0.05: {(t4['diff'] <= 0.05).sum()}/{len(t4)} = {(t4['diff'] <= 0.05).mean():.2f} (support >= 0.80)")
    skew = np.array([r["skew"] for r in res]); beta = np.array([r["beta"] for r in res]); ok = np.isfinite(beta)
    rho, p = spearmanr(beta[ok], skew[ok])
    print(f"H5 Spearman(beta, skew) = {rho:+.2f} (p={p:.3f}, n={ok.sum()}); supported if negative")
    t6 = h6(res)
    print(f"H6 SD no better than mean and distance at capturing largest errors: {t6.h6.sum()}/{len(t6)} = {t6.h6.mean():.2f} (support >= 0.80)")
    print("   median capture (chance 0.10): SD %.2f, analytic SD %.2f, mean %.2f, distance %.2f, local SD %.2f" % tuple(
        np.median([r["error_ranking"]["capture"][c] for r in res]) for c in ("sd_A", "sd_analytic", "mean", "distance", "local_sd")))
    pd.set_option("display.width", 200)
    print(t12.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
