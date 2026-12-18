"""Pooled headline statistics with a cluster bootstrap over independent projects (TZcase; 4 BC reports; 6 SARIG projects)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DIRS = {"reest2": "results_confirm/reest2", "sarig": "results_confirm/sarig", "sarig_b2": "results_confirm/sarig_b2"}
# Different companies, same licence area and overlapping extent (no shared holes): treated as one cluster.
MERGED = {"sarig_Challenger_EL4468_Au": "sarig_EL4468", "sarig_Dominion_EL4468_Au": "sarig_EL4468"}


def project_of(name: str) -> str:
    if name in MERGED:
        return MERGED[name]
    if name == "tzcase":
        return "tzcase"
    if name.startswith("bc_"):
        return "bc_" + name.split("_")[1]
    return "sarig_" + name.split("_")[1]


def load() -> pd.DataFrame:
    rows = []
    for lab, d in DIRS.items():
        for f in sorted(Path(d).glob("*.json")):
            r = json.loads(f.read_text())
            row = {"set": lab, "name": r["name"], "project": project_of(r["name"]), "skew": r["skew"], "kurt": r["kurtosis_median"]}
            for n in ("100", "400", "800"):
                for s in ("mean", "occ", "sd"):
                    row[f"{s}{n}"] = r["agg"][n][f"rho_{s}"]["mean"]
            row["capture_sd"], row["capture_mean"] = r["error_ranking"]["capture"]["sd_A"], r["error_ranking"]["capture"]["mean"]
            row["capture_an"] = r["error_ranking"]["capture"]["sd_analytic"]
            row["h1"] = (row["sd100"] < row["mean100"]) and (row["sd100"] < row["occ100"])
            rows.append(row)
    return pd.DataFrame(rows)


STATS = {
    "median SD-map agreement, n=100": lambda d: d.sd100.median(),
    "median SD-map agreement, n=800": lambda d: d.sd800.median(),
    "median mean-map agreement, n=100": lambda d: d.mean100.median(),
    "median mean-map agreement, n=800": lambda d: d.mean800.median(),
    "median ratio SD/mean agreement, n=100": lambda d: (d.sd100 / d.mean100).median(),
    "share with SD agreement < mean and occupancy (n=100)": lambda d: d.h1.mean(),
    "share with SD agreement >= 0.8 at n=800": lambda d: (d.sd800 >= 0.8).mean(),
    "share with mean-map agreement >= 0.8 at n=800": lambda d: (d.mean800 >= 0.8).mean(),
    "median error capture, mean map minus SD map (n=100)": lambda d: (d.capture_mean - d.capture_sd).median(),
    "median error capture, analytic SD minus SGS SD (n=100)": lambda d: (d.capture_an - d.capture_sd).median(),
}


def main() -> int:
    d = load()
    groups = {p: g for p, g in d.groupby("project")}
    keys = list(groups)
    rng = np.random.default_rng(20261600)
    print(f"{len(d)} datasets in {len(keys)} projects")
    for name, fn in STATS.items():
        est = float(fn(d))
        boot = [float(fn(pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)]))) for _ in range(4000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        print(f"{name:58s} {est:6.2f}  95% project-bootstrap CI [{lo:.2f}, {hi:.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
