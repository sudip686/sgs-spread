"""EXPLORATORY: summaries of the multi-geometry synthetic runs with intervals that respect the dependence between fields.

Fields drawn on the same sampling layout (geometry) share their sample positions, so they are not independent. Intervals are therefore a cluster
bootstrap: geometries are resampled with replacement (all fields of a drawn geometry come along) and the statistic is recomputed (5,000 resamples,
percentile 95% interval). Statistics are medians over fields of the rank correlation with the true spread, and medians of paired differences
between estimators on the same field. Also given: the share of fields and the number of geometries (by their median difference) in which the first
estimator is ahead.
Usage: python synthetic_intervals.py <tasks_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 5000
SEED = 20263900000


def zero_if_nan(x: float) -> float:
    """A constant kriging map (no sample within the search range of any target) is undefined for rank correlation and carries no information: 0."""
    return 0.0 if x != x else float(x)


def mean_of(d: dict, n) -> float:
    return float(np.mean(d[str(n)]))


def collect(tasks_dir: Path) -> tuple[dict, dict, list]:
    exp, ng, failed = [], [], []
    for f in sorted(tasks_dir.glob("*.json")):
        d = json.loads(f.read_text())
        if "error" in d:
            failed.append({"task": f.stem, "geometry": d["task"].get("geometry"), "error": d["error"]})
            continue
        r, t = d["result"], d["task"]
        if t["kind"] == "exp":
            row = {"geometry": t["geometry"], "krig_defined": r["baseline"]["analytic_fitted"] == r["baseline"]["analytic_fitted"], "krig": zero_if_nan(r["baseline"]["analytic_fitted"]), "krig_true_cov": zero_if_nan(r["baseline"]["analytic_true_model"]),
                   "rb_pooled": r["rb_pooled_3200"], "ratio_rb25": float(np.median(r["rb_bias"]["25"])),
                   "sigma": t["sigma"], "range": t["range"]}
            for n in (25, 100, 400, 800):
                row[f"raw{n}"], row[f"rb{n}"] = mean_of(r["raw"], n), mean_of(r["rb"], n)
                row[f"ratio_raw{n}"], row[f"ratio_rb{n}"] = float(np.median(r["raw_bias"][str(n)])), float(np.median(r["rb_bias"][str(n)]))
            exp.append(row)
        else:
            row = {"geometry": t["geometry"], "krig": r["point"]["analytic"], "range_z1": t["range_z1"],
                   "calib_z2": r["check_mean_z2"], "brier": r["check_brier"]}
            for n in (25, 100, 400):
                row[f"raw{n}"], row[f"rb{n}"] = mean_of(r["point"]["raw"], n), mean_of(r["point"]["rb"], n)
            for k in ("3", "5", "10"):
                c = r["comp"][k]
                row[f"joint2000_k{k}"], row[f"joint400_k{k}"], row[f"joint100_k{k}"] = c["gaussian_joint"], c["gaussian_joint_400"], c["gaussian_joint_100"]
                row[f"sgs100_k{k}"], row[f"sgs400_k{k}"] = mean_of(c["raw_composite"], 100), mean_of(c["raw_composite"], 400)
                row[f"n_comp_k{k}"] = c["n_composites"]
            ng.append(row)
    return exp, ng, failed


def boot_median(values: np.ndarray, geoms: np.ndarray, rng: np.random.Generator) -> list[float]:
    names = np.unique(geoms)
    by = {g: values[geoms == g] for g in names}
    stats = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(names, len(names), replace=True)
        stats[b] = np.median(np.concatenate([by[g] for g in pick]))
    return [float(x) for x in np.percentile(stats, [2.5, 97.5])]


def summarise(rows: list[dict], label: str, expr, rng) -> dict:
    """expr(row) -> value (an accuracy or a paired difference)."""
    geoms = np.array([r["geometry"] for r in rows])
    v = np.array([expr(r) for r in rows], float)
    ok = np.isfinite(v)
    v, geoms = v[ok], geoms[ok]
    per_geom = {g: float(np.median(v[geoms == g])) for g in np.unique(geoms)}
    return {"label": label, "median": float(np.median(v)), "ci95": boot_median(v, geoms, rng), "n_fields": int(len(v)), "n_geometries": len(per_geom),
            "share_fields_positive": float(np.mean(v > 0)), "geometries_positive": int(sum(x > 0 for x in per_geom.values()))}


def main() -> int:
    tasks_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    exp, ng, failed = collect(tasks_dir)
    rng = np.random.default_rng(SEED)
    res = {"n_exp_fields": len(exp), "n_ng_fields": len(ng), "failed": failed, "exp_levels": [], "exp_diffs": [], "ng_levels": [], "ng_diffs": []}
    for key in ("raw25", "raw100", "raw800", "rb25", "rb100", "rb800", "rb_pooled", "krig", "krig_true_cov"):
        res["exp_levels"].append(summarise(exp, key, lambda r, k=key: r[k], rng))
    for a, b, lab in (("krig", "rb100", "kriging - RB 100"), ("krig", "rb800", "kriging - RB 800"), ("krig", "rb_pooled", "kriging - RB pooled 3200"),
                      ("rb100", "raw100", "RB 100 - raw 100"), ("rb25", "raw25", "RB 25 - raw 25"), ("rb100", "raw800", "RB 100 - raw 800")):
        res["exp_diffs"].append(summarise(exp, lab, lambda r, a=a, b=b: r[a] - r[b], rng))
    for key in ("krig", "raw25", "raw100", "raw400", "rb25", "rb100", "rb400"):
        res["ng_levels"].append(summarise(ng, "point " + key, lambda r, k=key: r[k], rng))
    for a, b, lab in (("krig", "rb100", "kriging - RB 100"), ("krig", "rb400", "kriging - RB 400"), ("rb100", "raw100", "RB 100 - raw 100")):
        res["ng_diffs"].append(summarise(ng, "point " + lab, lambda r, a=a, b=b: r[a] - r[b], rng))
    for k in ("3", "5", "10"):
        for key in (f"sgs100_k{k}", f"sgs400_k{k}", f"joint100_k{k}", f"joint400_k{k}", f"joint2000_k{k}"):
            res["ng_levels"].append(summarise(ng, key, lambda r, kk=key: r[kk], rng))
        for a, b, lab in ((f"joint100_k{k}", f"sgs100_k{k}", f"k={k}: joint 100 draws - SGS 100"), (f"joint400_k{k}", f"sgs400_k{k}", f"k={k}: joint 400 draws - SGS 400"),
                          (f"joint2000_k{k}", f"sgs400_k{k}", f"k={k}: joint 2000 draws - SGS 400")):
            res["ng_diffs"].append(summarise(ng, lab, lambda r, a=a, b=b: r[a] - r[b], rng))
    groups = {}
    for gname, keyf in (("sigma", lambda r: r["sigma"]), ("range_m", lambda r: r["range"])):
        for val in sorted({keyf(r) for r in exp}):
            sub = [r for r in exp if keyf(r) == val]
            groups[f"{gname}={val}"] = {k: float(np.nanmedian([r[k] for r in sub])) for k in ("raw100", "rb100", "rb800", "rb_pooled", "krig", "ratio_raw25", "ratio_rb25", "ratio_raw800", "ratio_rb800")} | {"n_fields": len(sub)}
    for val in sorted({r["range_z1"] for r in ng}):
        sub = [r for r in ng if r["range_z1"] == val]
        groups[f"ng_range_z1={val}"] = {k: float(np.nanmedian([r[k] for r in sub])) for k in ("krig", "rb100", "rb400", "sgs400_k5", "joint400_k5")} | {"n_fields": len(sub)}
    res["groups"] = groups
    # sensitivity 1: only fields whose kriging map was defined (no constant map scored 0)
    dfn = [r for r in exp if r["krig_defined"]]
    res["sens_defined_kriging"] = [summarise(dfn, lab, lambda r, a=a, b=b: r[a] - r[b], rng)
                                   for a, b, lab in (("krig", "rb100", "kriging - RB 100"), ("krig", "rb800", "kriging - RB 800"), ("krig", "rb_pooled", "kriging - RB pooled 3200"))]
    res["sens_defined_kriging_n_dropped"] = len(exp) - len(dfn)
    # sensitivity 2: cluster by company (SARIG: second name token; BC: the report number) instead of by layout, since layouts of one company are not independent
    company = lambda g: "_".join(g.split("_")[:2])  # noqa: E731
    exp_c = [dict(r, geometry=company(r["geometry"])) for r in exp]
    ng_c = [dict(r, geometry=company(r["geometry"])) for r in ng]
    sens = []
    for a, b, lab in (("krig", "rb100", "kriging - RB 100"), ("krig", "rb800", "kriging - RB 800"), ("rb100", "raw100", "RB 100 - raw 100")):
        sens.append(summarise(exp_c, "exp: " + lab, lambda r, a=a, b=b: r[a] - r[b], rng))
    for a, b, lab in (("krig", "rb100", "kriging - RB 100"), ("krig", "rb400", "kriging - RB 400")):
        sens.append(summarise(ng_c, "ng point: " + lab, lambda r, a=a, b=b: r[a] - r[b], rng))
    for k in ("3", "5", "10"):
        for n in (100, 400):
            sens.append(summarise(ng_c, f"ng k={k}: joint {n} draws - SGS {n}", lambda r, n=n, k=k: r[f"joint{n}_k{k}"] - r[f"sgs{n}_k{k}"], rng))
    res["sens_company_clusters"] = sens
    res["n_company_clusters"] = len({r["geometry"] for r in exp_c})
    res["exp_share_rb_pooled_below_0.1"] = float(np.mean([r["rb_pooled"] < 0.1 for r in exp]))
    res["exp_share_krig_below_0.1"] = float(np.mean([r["krig"] < 0.1 for r in exp]))
    res["exp_layouts"], res["ng_layouts"] = len({r["geometry"] for r in exp}), len({r["geometry"] for r in ng})
    res["ng_check"] = {"median_mean_z2": float(np.median([r["calib_z2"] for r in ng])), "median_brier": float(np.median([r["brier"] for r in ng]))}
    out.write_text(json.dumps(res, indent=1))
    for sect in ("exp_levels", "exp_diffs", "ng_levels", "ng_diffs"):
        print("==", sect)
        for s in res[sect]:
            print(f"{s['label']:34s} median {s['median']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]  fields>0 {s['share_fields_positive']:.2f}  "
                  f"geoms>0 {s['geometries_positive']}/{s['n_geometries']}  n={s['n_fields']}")
    print("== groups")
    for k, v in groups.items():
        print(k, {kk: round(vv, 2) for kk, vv in v.items()})
    print("share rb_pooled<0.1:", round(res["exp_share_rb_pooled_below_0.1"], 3), "share krig<0.1:", round(res["exp_share_krig_below_0.1"], 3))
    print("== sensitivity: defined kriging only, dropped", res["sens_defined_kriging_n_dropped"])
    for x in res["sens_defined_kriging"]:
        print(x["label"], round(x["median"], 3), [round(c, 3) for c in x["ci95"]], x["n_fields"], x["geometries_positive"], "/", x["n_geometries"])
    print("== sensitivity: company clusters", res["n_company_clusters"])
    for x in sens:
        print(f"{x['label']:40s} {x['median']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] clusters>0 {x['geometries_positive']}/{x['n_geometries']}")
    print("failed fields:", len(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
