"""EXPLORATORY (post hoc, after seeing H3 fail): can a short ensemble pilot predict SD-map reliability at larger n?

Parameter-free rules, evaluated on every ensemble pair: given one pair (A, B) of n_p realisations, predict the Pearson agreement of two SD maps
built from n > n_p realisations and compare with the mean observed over the other pairs of the same dataset.
  1/n rule : N(n) = N_p * n_p / n, S = S_p                          (pilot noise assumed to decay as Monte Carlo 1/n)
  hybrid   : N(n) = mean_i sigma_i^2 (kappa_i - 1) / (4 n), S = S_p (noise from the target-law kurtosis, signal from the pilot)
  delta    : analytic signal and noise, no pilot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NS_PRED = ("200", "400", "800")


def rows_for(r: dict, group: str, n_p: str) -> list[dict]:
    out = []
    pr = r["pairs_raw"]
    for p in range(len(pr)):
        S, N = pr[p][n_p]["ns_signal"], pr[p][n_p]["ns_noise"]
        if S <= 0 or N <= 0:
            continue
        for n in NS_PRED:
            truth = float(np.mean([pr[q][n]["pearson_sd"] for q in range(len(pr)) if q != p]))
            dn = r["delta"][n]["noise"]
            out.append({"group": group, "name": r["name"], "n_p": int(n_p), "n": int(n), "truth": truth,
                        "one_over_n": S / (S + N * int(n_p) / int(n)), "hybrid": S / (S + dn), "delta": r["delta"][n]["pearson_pred"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", nargs="+", required=True, help="label=dir")
    a = ap.parse_args()
    rows = []
    for g in a.groups:
        label, d = g.split("=", 1)
        for f in sorted(Path(d).glob("*.json")):
            r = json.loads(f.read_text())
            for n_p in ("25", "100"):
                rows += rows_for(r, label, n_p)
    t = pd.DataFrame(rows)
    for m in ("one_over_n", "hybrid", "delta"):
        t[f"e_{m}"] = t[m] - t.truth
    pd.set_option("display.width", 200)
    for n_p, g in t.groupby("n_p"):
        print(f"\n--- pilot size n_p = {n_p} (pairs x datasets x n in 200/400/800) ---")
        s = g.groupby("group")[["e_one_over_n", "e_hybrid", "e_delta"]].agg(lambda x: np.median(np.abs(x))).round(3)
        s["bias_1/n"], s["bias_hyb"] = g.groupby("group").e_one_over_n.median().round(3), g.groupby("group").e_hybrid.median().round(3)
        print("median |error|:\n", s.to_string())
        p90 = g.groupby("group")[["e_one_over_n", "e_hybrid", "e_delta"]].agg(lambda x: np.quantile(np.abs(x), 0.9)).round(3)
        print("90th percentile |error|:\n", p90.to_string())
    g = t[t.n_p == 100]
    print("\nshare of predictions within 0.10 of truth (n_p=100):")
    print(g.groupby("group")[["e_one_over_n", "e_hybrid", "e_delta"]].agg(lambda x: (np.abs(x) <= 0.10).mean()).round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
