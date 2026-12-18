"""Summarise pilot rows: size (matched null), power (misspecified), reference decomposition, support."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest

STATS = ("spearman", "ss_slope", "cov80", "pit_var", "crps", "z2", "pit_s", "z2_ratio", "mean_err", "pspear")
REFS = ("gauss", "lnorm", "marg", "coher")
SUPPORTS = (1, 2, 5, 10)
ALPHA = 0.05


def load(path: str) -> pd.DataFrame:
    rows = json.loads(Path(path).read_text())["rows"]
    recs = []
    for r in rows:
        for sup in SUPPORTS:
            for ref in REFS:
                for st in STATS:
                    obs, refmean, u, p = r[f"k{sup}|{ref}|{st}"]
                    recs.append({"scenario": r["scenario"], "seed": r["seed"], "k": sup, "ref": ref, "stat": st,
                                 "obs": obs, "refmean": refmean, "u": u, "p": p,
                                 "cv": r["spread_cv"], "rho_sm": r["rho_spread_mean"]})
    return pd.DataFrame(recs)


def rej(g: pd.Series) -> float:
    return float((g < ALPHA).mean())


def main(path: str) -> None:
    d = load(path)
    n = d.groupby("scenario")["seed"].nunique()
    print("fields per scenario:\n", n.to_string(), "\n")

    null = d[d.scenario == "null_matched"]
    nn = n["null_matched"]
    print(f"== ARM A: size under the matched null (nominal {ALPHA}; n={nn}, MC se ~{np.sqrt(ALPHA*(1-ALPHA)/nn):.3f})")
    t = null.groupby(["k", "ref", "stat"]).agg(size=("p", rej), mean_u=("u", "mean"),
                                               ks_p=("u", lambda x: kstest(x, "uniform").pvalue)).round(3)
    print(t.xs(1, level="k").to_string(), "\n")

    print("== ARM A: existing-paper style check (obs inside central 95% of reference), spearman, by support")
    ins = null[null.stat == "spearman"].assign(inside=lambda x: ((x.u >= 0.025) & (x.u <= 0.975)))
    print(ins.groupby(["k", "ref"])["inside"].mean().unstack().round(3).to_string(), "\n")

    print("== ARM B/C: power (reject rate at alpha, k=1, ref=coher) by scenario x statistic")
    pw = d[(d.k == 1) & (d.ref == "coher")].groupby(["scenario", "stat"])["p"].apply(rej).unstack().round(2)
    print(pw.to_string(), "\n")

    print("== ARM B/C: same, ref=gauss (what the submitted paper's Gaussian reference would do)")
    pw = d[(d.k == 1) & (d.ref == "gauss")].groupby(["scenario", "stat"])["p"].apply(rej).unstack().round(2)
    print(pw.to_string(), "\n")

    print("== ARM D: what separates the Gaussian reference from the coherent one? mean reference spearman")
    s = d[(d.k == 1) & (d.stat == "spearman")]
    m = s.groupby(["scenario", "ref"])[["obs", "refmean"]].mean().round(3)
    print(m.unstack("ref").to_string())
    ref_means = s.pivot_table(index=["scenario", "seed"], columns="ref", values="refmean")
    print("\ncorr across fields of coher vs marg reference means:", round(float(ref_means.corr().loc["coher", "marg"]), 3))
    print("mean(marg - coher) =", round(float((ref_means["marg"] - ref_means["coher"]).mean()), 4),
          "| mean(gauss - coher) =", round(float((ref_means["gauss"] - ref_means["coher"]).mean()), 4))
    obs = s[s.ref == "coher"].set_index(["scenario", "seed"])
    print("corr(rho(s,mean), ref spearman) across null fields:",
          round(float(np.corrcoef(obs.loc["null_matched"]["rho_sm"], obs.loc["null_matched"]["refmean"])[0, 1]), 3))
    print("corr(observed, coherent-ref mean) across ALL fields:",
          round(float(np.corrcoef(obs["obs"], obs["refmean"])[0, 1]), 3), "\n")

    print("== ARM E: support (ref=coher). size under null / mean power over misspecified scenarios")
    for st in ("spearman", "ss_slope", "cov80", "crps", "z2"):
        sub = d[(d.ref == "coher") & (d.stat == st)]
        size = sub[sub.scenario == "null_matched"].groupby("k")["p"].apply(rej)
        pwr = sub[sub.scenario != "null_matched"].groupby(["scenario", "k"])["p"].apply(rej).unstack().mean()
        print(f"{st:9s} size {size.round(3).to_dict()}  mean power {pwr.round(2).to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_pilot/pilot_synth_v1.json")
