"""Draw Figures 1-4 and write Table 1 of the Computers & Geosciences manuscript from the files in results_confirm/.

Usage: python make_figures_cg.py <study_dir> <out_dir>
Only summary statistics are read (no sample data). Figure widths follow the usual Elsevier sizes (90 mm, 140 mm, 190 mm).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
from exploratory_pilot_rules import rows_for  # noqa: E402

MM = 1 / 25.4
NS = ("10", "25", "50", "100", "200", "400", "800")
COL = {"mean": "#0072B2", "occ": "#009E73", "sd": "#D55E00"}  # colour-blind-safe (Okabe-Ito)
LAB = {"mean": "Mean map", "occ": "Occupancy map", "sd": "Spread map"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600})


def load_ensembles(study: Path) -> pd.DataFrame:
    rows = []
    for grp in ("reest2", "sarig", "sarig_b2"):
        for f in sorted((study / "results_confirm" / grp).glob("*.json")):
            r = json.loads(f.read_text())
            row = {"group": grp, "name": r["name"], "holes": r["n_holes"], "targets": r["n_targets"], "pads": r["n_pads"]}
            for n in NS:
                for s in ("mean", "occ", "sd"):
                    row[f"{s}_{n}"] = r["agg"][n][f"rho_{s}"]["mean"]
            rows.append(row)
    return pd.DataFrame(rows)


def fig1(d: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(90 * MM, 72 * MM))
    x = np.array([int(n) for n in NS])
    for s in ("mean", "occ", "sd"):
        m = d[[f"{s}_{n}" for n in NS]]
        ax.fill_between(x, m.quantile(0.1), m.quantile(0.9), color=COL[s], alpha=0.15, lw=0)
        ax.plot(x, m.median(), color=COL[s], lw=1.6, marker="o", ms=3, label=LAB[s])
    ax.set_xscale("log")
    ax.set_xticks(x, [str(n) for n in NS])
    ax.set_xlabel("Realisations per ensemble")
    ax.set_ylabel("Agreement between independent ensembles\n(Spearman correlation)")
    ax.set_ylim(0, 1)
    ax.axhline(0.8, color="0.6", lw=0.6, ls=":")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Median and 10-90% range over {len(d)} datasets", loc="left")
    fig.tight_layout()
    fig.savefig(out / "figure1_agreement_vs_n.pdf")
    plt.close(fig)


def load_rb(study: Path, grp: str) -> pd.DataFrame:
    res = [json.loads(p.read_text()) for p in sorted((study / "results_confirm" / grp).glob("*.json"))]
    return pd.DataFrame({r["name"]: r["agree"] for r in res}).T


def fig2(study: Path, out: Path) -> None:
    A = load_rb(study, "rb_b2")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM), gridspec_kw={"width_ratios": [1.15, 1]})
    ns = [25, 50, 100, 200, 400]
    for s in ("mean", "occ", "sd"):
        a1.plot(ns, [A[f"raw_{s}_{n}"].median() for n in ns], color=COL[s], ls="--", marker="o", ms=3, lw=1.2)
        a1.plot(ns, [A[f"rb_{s}_{n}"].median() for n in ns], color=COL[s], ls="-", marker="o", ms=3, lw=1.8, label=LAB[s])
    a1.plot(ns, [A[f"rbsm_sd_{n}"].median() for n in ns], color=COL["sd"], ls="-", marker="s", ms=3, lw=1.0, alpha=0.6, label="Spread map, smoothed")
    a1.set_xscale("log")
    a1.set_xticks(ns, [str(n) for n in ns])
    a1.minorticks_off()
    a1.set_ylim(0, 1)
    a1.set_xlabel("Realisations per ensemble")
    a1.set_ylabel("Agreement (Spearman correlation)")
    a1.set_title("(a) Median of 14 held-out datasets; dashed raw, solid Rao-Blackwellised", loc="left", fontsize=7)
    a1.legend(frameon=False, loc="lower right")
    a2.scatter(A["raw_sd_400"], A["rb_sd_100"], s=14, color=COL["sd"], zorder=3)
    a2.plot([0, 1], [0, 1], color="0.5", lw=0.7)
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1)
    a2.set_xlabel("Raw spread map, 400 realisations")
    a2.set_ylabel("Rao-Blackwellised spread map,\n100 realisations")
    a2.set_title("(b) One point per dataset; above the line = better with 4x fewer", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figure2_rao_blackwell_gain.pdf")
    plt.close(fig)


def fig3(study: Path, out: Path) -> None:
    r = json.loads((study / "results_confirm" / "sd_bias.json").read_text())
    fig, ax = plt.subplots(figsize=(90 * MM, 72 * MM))
    k = np.array([x["kurtosis_median"] for x in r])
    for n, mk in ((25, "o"), (100, "s"), (400, "^")):
        ax.scatter(k, [x[f"raw_{n}"] for x in r], marker=mk, s=20, facecolors=COL["sd"], edgecolors=COL["sd"], label=f"Raw, n = {n}")
        ax.scatter(k, [x[f"rb_{n}"] for x in r], marker=mk, s=20, facecolors="none", edgecolors=COL["mean"], label=f"Rao-Blackwellised, n = {n}")
    ax.axhline(1, color="0.5", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Median kurtosis of the conditional distributions of the targets")
    ax.set_ylabel("Mean spread / converged spread")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, ncol=2, fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "figure3_spread_bias.pdf")
    plt.close(fig)


def fig4(study: Path, out: Path) -> pd.DataFrame:
    rows = []
    for grp, lab in (("reest2", "Re-estimation set"), ("sarig", "Held-out batch 1"), ("sarig_b2", "Held-out batch 2")):
        for f in sorted((study / "results_confirm" / grp).glob("*.json")):
            rows += rows_for(json.loads(f.read_text()), lab, "100")
    d = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(140 * MM, 68 * MM), sharex=True, sharey=True)
    colours = {"Re-estimation set": "#0072B2", "Held-out batch 1": "#E69F00", "Held-out batch 2": "#D55E00"}
    for ax, col, t in zip(axs, ("one_over_n", "delta"), ("(a) Two pilots of 100 realisations", "(b) No pilot (analytic)")):
        for lab, g in d.groupby("group"):
            ax.scatter(g[col], g["truth"], s=5, alpha=0.5, color=colours[lab], label=lab, lw=0)
        ax.plot([0, 1], [0, 1], color="0.4", lw=0.7)
        ax.fill_between([0, 1], [-0.1, 0.9], [0.1, 1.1], color="0.5", alpha=0.12, lw=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted agreement (Pearson, spread map)")
        ax.set_title(t, loc="left", fontsize=7.5)
    axs[0].set_ylabel("Observed agreement (Pearson)\nat 200-800 realisations")
    axs[0].legend(frameon=False, loc="upper left", markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "figure4_pilot_rule.pdf")
    plt.close(fig)
    return d


def table1(d: pd.DataFrame, out: Path) -> None:
    def source(r: pd.Series) -> str:
        return "Private graphite" if r["name"] == "tzcase" else ("British Columbia" if r["name"].startswith("bc_") else "South Australia")
    t = d.assign(source=d.apply(source, axis=1))[["name", "source", "holes", "targets", "pads", "mean_100", "occ_100", "sd_100", "sd_800"]]
    t.round(2).to_csv(out / "table1_datasets.csv", index=False)
    s = t.groupby("source").agg(datasets=("name", "size"), holes_median=("holes", "median"), targets_median=("targets", "median"),
                                sd_100_median=("sd_100", "median"), mean_100_median=("mean_100", "median")).round(2)
    s.to_csv(out / "table1_summary_by_source.csv")


def main() -> int:
    study, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load_ensembles(study)
    fig1(d, out)
    fig2(study, out)
    fig3(study, out)
    p = fig4(study, out)
    table1(d, out)
    ok = p[p.n_p == 100]
    for g, s in ok.groupby("group"):
        print(g, "share within 0.10: pilot 1/n %.2f, no pilot %.2f" % ((np.abs(s.truth - s.one_over_n) <= 0.1).mean(), (np.abs(s.truth - s.delta) <= 0.1).mean()))
    print(len(d), "datasets; files in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
