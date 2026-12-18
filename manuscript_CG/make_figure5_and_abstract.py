"""Figure 5 (accuracy against a known spread) and the graphical abstract, drawn from the saved result files.

Usage: python make_figure5_and_abstract.py <results_confirm_dir> <out_dir>
Reads synthetic_multigeometry_summary.json (24 sample layouts; made by pilot/synthetic_intervals.py) and the second-batch summary numbers given below
(0.61, 0.38 and 0.83 are medians over the 14 second-batch datasets, Section 3.2 of the manuscript).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GREY, BLUE, ORANGE = "#8c8c8c", "#2b6cb0", "#d9822b"
BATCH2 = {"mean_raw": 0.61, "spread_raw": 0.38, "spread_rb": 0.83}  # Section 3.2, 100 realisations


def med(values) -> float:
    return float(np.median(values))


def load_numbers(res: Path) -> dict:
    """Medians and 95% cluster-bootstrap intervals over 24 sample layouts, from synthetic_multigeometry_summary.json."""
    summ = json.loads((res / "synthetic_multigeometry_summary.json").read_text())
    ex = {r["label"]: r for r in summ["exp_levels"]}
    ng = {r["label"]: r for r in summ["ng_levels"]}
    v = lambda r: (r["median"], r["ci95"][0], r["ci95"][1])  # noqa: E731
    return {
        "n": (summ["n_exp_fields"], summ["n_ng_fields"], summ["exp_layouts"]),
        "exp": {"raw": [v(ex[f"raw{n}"]) for n in (25, 100, 800)], "rb": [v(ex[f"rb{n}"]) for n in (25, 100, 800)],
                "rb_pooled": v(ex["rb_pooled"]), "kriging": v(ex["krig"])},
        "ng_point": {"raw": [v(ng["point raw100"]), v(ng["point raw400"])], "rb": [v(ng["point rb100"]), v(ng["point rb400"])], "kriging": v(ng["point krig"])},
        "ng_comp": {k: {"sgs100": v(ng[f"sgs100_k{k}"]), "sgs400": v(ng[f"sgs400_k{k}"]), "joint": v(ng[f"joint400_k{k}"])} for k in ("3", "5", "10")},
    }


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def figure5(d: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    ax = axes[0]
    err = lambda t: [[t[0] - t[1]], [t[2] - t[0]]]  # noqa: E731
    for key, col, mk, lab, dx in (("raw", GREY, "o--", "SGS raw", 0.93), ("rb", BLUE, "o-", "SGS Rao-Blackwellised", 1.07)):
        m = [t[0] for t in d["exp"][key]]
        ax.plot([25 * dx, 100 * dx, 800 * dx], m, mk, color=col, label=lab)
        for x, t in zip((25, 100, 800), d["exp"][key]):
            ax.errorbar([x * dx], [t[0]], yerr=err(t), color=col, capsize=2, lw=0.8)
    ax.errorbar([3200], [d["exp"]["rb_pooled"][0]], yerr=err(d["exp"]["rb_pooled"]), fmt="s", color=BLUE, capsize=2, lw=0.8)
    k = d["exp"]["kriging"]
    ax.axhline(k[0], color=ORANGE, lw=1.5, label="Data-only kriging spread")
    ax.axhspan(k[1], k[2], color=ORANGE, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 800, 3200])
    ax.set_xticklabels(["25", "100", "800", "3,200\npooled"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Realisations", fontsize=8)
    ax.set_ylabel("Rank correlation with true spread", fontsize=8)
    ax.set_title("(a) Exponential truth,\nsingle locations", fontsize=8, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax = axes[1]
    labels = ["raw\n100", "RB\n100", "raw\n400", "RB\n400", "kriging"]
    trip = [d["ng_point"]["raw"][0], d["ng_point"]["rb"][0], d["ng_point"]["raw"][1], d["ng_point"]["rb"][1], d["ng_point"]["kriging"]]
    ax.bar(range(5), [t[0] for t in trip], color=[GREY, BLUE, GREY, BLUE, ORANGE], width=0.7,
           yerr=[[t[0] - t[1] for t in trip], [t[2] - t[0] for t in trip]], error_kw={"lw": 0.8, "capsize": 2})
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel("SGS raw / SGS Rao-Blackwellised (RB)\nand realisations", fontsize=7)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("(b) Non-Gaussian truth,\nsingle locations", fontsize=8, loc="left")
    ax = axes[2]
    x = np.arange(3)
    w = 0.26
    for i, (key, lab, col) in enumerate((("sgs100", "SGS raw, 100", GREY), ("sgs400", "SGS raw, 400", "#4d4d4d"), ("joint", "Gaussian joint draw, 400", ORANGE))):
        tr = [d["ng_comp"][k][key] for k in ("3", "5", "10")]
        ax.bar(x + (i - 1) * w, [t[0] for t in tr], w, color=col, label=lab, yerr=[[t[0] - t[1] for t in tr], [t[2] - t[0] for t in tr]], error_kw={"lw": 0.8, "capsize": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels(["k = 3", "k = 5", "k = 10"], fontsize=8)
    ax.set_xlabel("Composite size (samples)", fontsize=8)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("(c) Non-Gaussian truth,\ncomposites", fontsize=8, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    for a in axes:
        style(a)
    fig.tight_layout()
    fig.savefig(out / "figure5_accuracy_against_known_spread.pdf", dpi=600)
    plt.close(fig)


def graphical_abstract(d: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.28, 5.31))
    panels = (
        ("1  Spread maps from 100 realisations\nare noisy (agreement of two ensembles)", ["Mean\n(raw)", "Spread\n(raw)", "Spread\n(RB)"],
         [BATCH2["mean_raw"], BATCH2["spread_raw"], BATCH2["spread_rb"]], [GREY, GREY, BLUE], "14 held-out drillhole datasets", "Agreement (rank correlation)"),
        ("2  Reproducible is not accurate\n(single locations, known spread)", ["SGS raw\n100", "SGS RB\n100", "Kriging\nspread"],
         [d["exp"]["raw"][1][0], d["exp"]["rb"][1][0], d["exp"]["kriging"][0]], [GREY, BLUE, ORANGE], "432 synthetic fields, 24 layouts", "Rank correlation with true spread"),
        ("3  Non-Gaussian truth, composites\nof 5 samples (known spread)", ["SGS raw\n100", "SGS raw\n400", "Gaussian\njoint draw\n(400 draws)"],
         [d["ng_comp"]["5"]["sgs100"][0], d["ng_comp"]["5"]["sgs400"][0], d["ng_comp"]["5"]["joint"][0]], [GREY, "#4d4d4d", ORANGE], "216 synthetic fields, 24 layouts", "Rank correlation with true spread"),
    )
    for ax, (title, labels, vals, cols, note, ylab) in zip(axes, panels):
        ax.bar(range(3), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=15)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=13)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel(ylab, fontsize=11)
        ax.set_title(title, fontsize=13, loc="left")
        ax.text(0.02, 0.985, note, transform=ax.transAxes, ha="left", va="top", fontsize=11, color="#555555")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=12)
    fig.suptitle("Check SGS spread maps for noise, repair them with Rao-Blackwellised (RB) summaries,\nand compare them with kriging-based spreads", fontsize=15, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "graphical_abstract.pdf", dpi=300)
    plt.close(fig)


def main() -> int:
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load_numbers(res)
    figure5(d, out)
    graphical_abstract(d, out)
    print(json.dumps(d, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
