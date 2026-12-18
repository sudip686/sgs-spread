"""Evaluate protocol section 12 (M1-M5, M4b) from results_confirm/rb/*.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results_confirm/rb"
res = [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]
A = pd.DataFrame({r["name"]: r["agree"] for r in res}).T
print(f"{len(res)} datasets\n")
for v in ("raw_mean", "rb_mean", "raw_occ", "rb_occ", "raw_sd", "sm_sd", "rb_sd", "rbsm_sd"):
    print(f"{v:9s} agreement n=25/50/100/200/400 (median over datasets):", [round(A[f'{v}_{n}'].median(), 2) for n in (25, 50, 100, 200, 400)])


def count(a, b):
    return int((A[a] >= A[b]).sum())


print("\nM1 mean map RB(100) >= raw(200): %d/%d (need >=6); occupancy: %d/%d (need >=6)" % (count("rb_mean_100", "raw_mean_200"), len(A), count("rb_occ_100", "raw_occ_200"), len(A)))
print("M2 SD map RB(100) >= raw(200): %d/%d (need >=5)" % (count("rb_sd_100", "raw_sd_200"), len(A)))
print("M3 SD map RB+SM(100) >= raw(400): %d/%d (need >=5)" % (count("rbsm_sd_100", "raw_sd_400"), len(A)))
same = pd.DataFrame({r["name"]: r["rb_vs_raw_n400"] for r in res}).T
print("M4 RB vs raw same-ensemble correlation, mean over datasets:", same.mean().round(3).to_dict(), "(need >=0.95 each; SM vs raw SD >=0.90)")
cr = {k: np.mean([r["cross_rbA_rawB_n400"][k]["observed"] - r["cross_rbA_rawB_n400"][k]["implied_by_noise"] for r in res]) for k in ("mean", "occ", "sd")}
print("M4b cross-correlation RB(A) vs raw(B) minus noise-implied value, mean over datasets:", {k: round(v, 3) for k, v in cr.items()}, "(need |.|<=0.05)")
cap = pd.DataFrame({r["name"]: r["capture_n100"] for r in res}).T
print("M5 capture of largest errors at n=100 (median over datasets):", cap.median().round(3).to_dict(), "; RB+SM minus raw median:", round(float((cap.rbsm_sd - cap.raw_sd).median()), 3), "(need >= -0.02)")
pd.set_option("display.width", 200)
print("\nper dataset, n=100 agreement:\n", A[["raw_mean_100", "rb_mean_100", "raw_occ_100", "rb_occ_100", "raw_sd_100", "rb_sd_100", "rbsm_sd_100", "raw_sd_400"]].round(2).to_string())
