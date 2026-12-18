"""sgs_spread: check how reproducible the summary maps of a sequential Gaussian simulation (SGS) are, and make less noisy ones.

Three things are offered, all from a table of sample coordinates and grades:

* ``summary_maps``: mean, above-threshold occupancy and spread maps from one SGS ensemble, both raw (average over the
  realisations) and Rao-Blackwellised (average of the conditional expectations that SGS computes at every node).
* ``reproducibility_check``: runs two independent ensembles at the same targets and reports the Spearman rank agreement
  between their maps, raw and Rao-Blackwellised. Agreement measures Monte Carlo noise, not accuracy.
* ``kriging_spread``: the data-only simple-kriging spread (an ensemble-free map under a multi-Gaussian model), as a
  benchmark to compare simulated spread maps with.

Command line: ``sgs-spread check --samples samples.csv --targets targets.csv --out report.json``.

The spread maps describe the model the simulator implies, not the uncertainty of a real deposit.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import norm, spearmanr

from rb_summaries import conditional_moments, knn_smooth, rb_summaries
from sgs_lite import CovModel, NormalScore, cell_decluster_weights, simulate

GRID = 1000                  # quadrature points for the data-only kriging summaries
DECLUSTER_CELL = (200.0, 200.0, 5.0)
FIT_CELL = (50.0, 50.0, 50.0)
SPREAD_AGREEMENT_GUIDE = 0.70  # the paper's rule of thumb: below this, a spread ranking is mostly Monte Carlo noise


def _check_inputs(xyz: np.ndarray, values: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, values, targets = np.asarray(xyz, float), np.asarray(values, float), np.asarray(targets, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("sample coordinates must have shape (n, 3)")
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("target coordinates must have shape (m, 3)")
    if values.shape != (len(xyz),):
        raise ValueError("values must be a vector with one grade per sample")
    if len(xyz) < 20:
        raise ValueError("at least 20 samples are needed to fit a covariance model")
    if not (np.isfinite(xyz).all() and np.isfinite(values).all() and np.isfinite(targets).all()):
        raise ValueError("coordinates and grades must be finite (remove missing values first)")
    if np.unique(values).size < 10:
        raise ValueError("at least 10 distinct grades are needed for a normal-score transform")
    return xyz, values, targets


def fit_covariance(xyz: np.ndarray, values: np.ndarray, max_lag: float = 400.0) -> CovModel:
    """Isotropic exponential model (nugget and range) fitted to the normal-score semivariogram of the samples."""
    xyz, values = np.asarray(xyz, float), np.asarray(values, float)
    ns = NormalScore.fit(values, cell_decluster_weights(xyz, FIT_CELL))
    y = ns.forward(values)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(y), (2, 400000))
    h = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    g = 0.5 * (y[i] - y[j]) ** 2
    bins = np.linspace(0, max_lag, 21)
    c = np.digitize(h, bins)
    keep = [k for k in range(1, 21) if (c == k).sum() > 50]
    if len(keep) < 3:
        raise ValueError("too few distance classes with enough sample pairs to fit a semivariogram; "
                         "pass a covariance model explicitly")
    hm = np.array([h[c == k].mean() for k in keep])
    gm = np.array([g[c == k].mean() for k in keep])

    def residual(p):
        nug, rg = p
        return nug + (1 - nug) * (1 - np.exp(-3 * hm / rg)) - gm

    sol = least_squares(residual, [0.3, 100.0], bounds=([0.0, 10.0], [0.9, 2000.0]))
    nug, rg = sol.x
    return CovModel(ranges_m=(rg, rg, rg), nugget=float(nug), strike_deg=0.0, dip_deg=0.0, dip_dir_deg=90.0)


def kriging_spread(xyz: np.ndarray, values: np.ndarray, targets: np.ndarray, threshold: float,
                   model: CovModel, max_neighbors: int = 20, min_neighbors: int = 3) -> dict[str, np.ndarray]:
    """Data-only simple-kriging mean, occupancy and spread at each target, back-transformed (no simulation).

    Nodes with fewer than ``min_neighbors`` samples inside the search range use the prior (mean 0, variance 1).
    """
    nst = NormalScore.fit(values, cell_decluster_weights(xyz, DECLUSTER_CELL))
    yc = nst.forward(values)
    c_pts, t_pts = model.scale(xyz), model.scale(targets)
    k = min(max_neighbors, len(c_pts))
    d_all, i_all = cKDTree(c_pts).query(t_pts, k=k, distance_upper_bound=1.0)
    z = norm.ppf((np.arange(GRID) + 0.5) / GRID)
    out = {name: np.empty(len(t_pts)) for name in ("mean", "occupancy", "spread")}
    for j in range(len(t_pts)):
        ok = np.isfinite(d_all[j])
        if ok.sum() < min_neighbors:
            m, v = 0.0, 1.0
        else:
            idx = i_all[j][ok]
            pts = c_pts[idx]
            dd = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            kv = model.cov_from_h(np.linalg.norm(pts - t_pts[j], axis=1))
            lam = np.linalg.solve(model.cov_from_h(dd) + 1e-9 * np.eye(len(pts)), kv)
            m, v = float(lam @ yc[idx]), max(1.0 - float(lam @ kv), 1e-9)
        vals = nst.backward(m + np.sqrt(v) * z)
        out["mean"][j], out["occupancy"][j], out["spread"][j] = vals.mean(), (vals > threshold).mean(), vals.std()
    return out


@dataclass(frozen=True)
class SummaryMaps:
    """Summary maps at the targets from one ensemble. ``rb_*`` are Rao-Blackwellised, ``raw_*`` plain averages."""

    raw_mean: np.ndarray
    raw_occupancy: np.ndarray
    raw_spread: np.ndarray
    rb_mean: np.ndarray
    rb_occupancy: np.ndarray
    rb_spread: np.ndarray
    rb_spread_smoothed: np.ndarray   # rb_spread averaged with its nearest targets (smooth_k), if smooth_k > 1
    n_real: int
    n_fallback: int                  # node visits that had too few neighbours and used the prior
    threshold: float
    model: CovModel


def summary_maps(xyz: np.ndarray, values: np.ndarray, targets: np.ndarray, threshold: float | None = None,
                 model: CovModel | None = None, n_real: int = 100, seed: int = 1, smooth_k: int = 10,
                 max_neighbors: int = 20) -> SummaryMaps:
    """One SGS ensemble and its raw and Rao-Blackwellised summary maps at ``targets``.

    ``threshold`` defaults to the median grade; it is a reporting threshold, not an economic cutoff.
    ``model`` defaults to an isotropic exponential model fitted to the samples (``fit_covariance``).
    """
    xyz, values, targets = _check_inputs(xyz, values, targets)
    if n_real < 5:
        raise ValueError("n_real must be at least 5")
    thr = float(np.median(values)) if threshold is None else float(threshold)
    mdl = fit_covariance(xyz, values) if model is None else model
    res = simulate(xyz, values, targets, mdl, n_real=n_real, n_paths=min(5, n_real), seed=seed,
                   max_neighbors=max_neighbors, return_conditional=True)
    nst = NormalScore.fit(values, cell_decluster_weights(xyz, DECLUSTER_CELL))
    cm = conditional_moments(res.cond_mean, res.cond_var, nst, thr)
    rb = rb_summaries(cm, np.arange(n_real))
    v = res.values
    return SummaryMaps(
        raw_mean=v.mean(0), raw_occupancy=(v > thr).mean(0), raw_spread=v.std(0),
        rb_mean=rb["mean"], rb_occupancy=rb["occ"], rb_spread=rb["sd"],
        rb_spread_smoothed=knn_smooth(rb["sd"], mdl.scale(targets), smooth_k),
        n_real=n_real, n_fallback=int(res.n_fallback), threshold=thr, model=mdl)


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


@dataclass(frozen=True)
class ReproducibilityReport:
    """Spearman rank agreement between two independent ensembles at the same targets (1 = identical ranking)."""

    n_real: int
    n_targets: int
    threshold: float
    raw_agreement: dict[str, float]
    rb_agreement: dict[str, float]
    kriging_vs_rb_spread: float      # rank correlation of the data-only kriging spread with ensemble A's RB spread
    n_fallback: int
    advice: str

    def to_dict(self) -> dict:
        return asdict(self)


def reproducibility_check(xyz: np.ndarray, values: np.ndarray, targets: np.ndarray, threshold: float | None = None,
                          model: CovModel | None = None, n_real: int = 100, seed: int = 1, smooth_k: int = 10,
                          max_neighbors: int = 20) -> ReproducibilityReport:
    """Run two independent ensembles (seeds ``seed`` and ``seed + 1``) and report how well their maps agree.

    Agreement between two ensembles of the same model measures Monte Carlo noise. It says nothing about whether
    either map is right. The covariance model is the same for both, so its error is not part of the measure.
    """
    xyz, values, targets = _check_inputs(xyz, values, targets)
    thr = float(np.median(values)) if threshold is None else float(threshold)
    mdl = fit_covariance(xyz, values) if model is None else model
    a = summary_maps(xyz, values, targets, thr, mdl, n_real, seed, smooth_k, max_neighbors)
    b = summary_maps(xyz, values, targets, thr, mdl, n_real, seed + 1, smooth_k, max_neighbors)
    raw = {"mean": _rho(a.raw_mean, b.raw_mean), "occupancy": _rho(a.raw_occupancy, b.raw_occupancy),
           "spread": _rho(a.raw_spread, b.raw_spread)}
    rbm = {"mean": _rho(a.rb_mean, b.rb_mean), "occupancy": _rho(a.rb_occupancy, b.rb_occupancy),
           "spread": _rho(a.rb_spread, b.rb_spread), "spread_smoothed": _rho(a.rb_spread_smoothed, b.rb_spread_smoothed)}
    krig = kriging_spread(xyz, values, targets, thr, mdl, max_neighbors)
    advice = _advice(raw["spread"], rbm["spread"], n_real)
    return ReproducibilityReport(
        n_real=n_real, n_targets=len(targets), threshold=thr, raw_agreement=raw, rb_agreement=rbm,
        kriging_vs_rb_spread=_rho(krig["spread"], a.rb_spread), n_fallback=a.n_fallback + b.n_fallback, advice=advice)


def _advice(raw_spread: float, rb_spread: float, n_real: int) -> str:
    g = SPREAD_AGREEMENT_GUIDE
    if raw_spread >= g:
        return (f"Raw spread-map agreement {raw_spread:.2f} is at or above {g:.2f}: the ranking of locations by spread "
                f"is mostly reproducible at {n_real} realisations. This is not evidence that it is accurate.")
    if rb_spread >= g:
        return (f"Raw spread-map agreement {raw_spread:.2f} is below {g:.2f} but the Rao-Blackwellised spread "
                f"({rb_spread:.2f}) is not: use the Rao-Blackwellised spread map rather than the raw one. "
                "Reproducibility is not accuracy.")
    return (f"Spread-map agreement is below {g:.2f} for both raw ({raw_spread:.2f}) and Rao-Blackwellised "
            f"({rb_spread:.2f}) maps at {n_real} realisations: do not rank locations by spread without more "
            "realisations or a different benchmark, such as the data-only kriging spread. "
            "The 0.70 guide is a rule of thumb from the paper, not a standard.")


def _read_table(path: str, columns: list[str]) -> np.ndarray:
    import pandas as pd  # imported here so the library functions do not need pandas
    df = pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; found {list(df.columns)}")
    return df[columns].to_numpy(float)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sgs-spread", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    chk = sub.add_parser("check", help="two independent ensembles; report rank agreement of the summary maps")
    chk.add_argument("--samples", required=True, help="CSV with columns x, y, z and the grade column")
    chk.add_argument("--targets", required=True, help="CSV with columns x, y, z")
    chk.add_argument("--value", default="grade", help="grade column name in the samples file (default: grade)")
    chk.add_argument("--threshold", type=float, default=None, help="reporting threshold (default: median grade)")
    chk.add_argument("--n-real", type=int, default=100)
    chk.add_argument("--seed", type=int, default=1)
    chk.add_argument("--out", required=True, help="JSON report to write")
    a = ap.parse_args(argv)
    try:
        s = _read_table(a.samples, ["x", "y", "z", a.value])
        t = _read_table(a.targets, ["x", "y", "z"])
        rep = reproducibility_check(s[:, :3], s[:, 3], t, a.threshold, None, a.n_real, a.seed)
    except (ValueError, OSError) as exc:
        print(f"sgs-spread: {exc}", file=sys.stderr)
        return 2
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep.to_dict(), fh, indent=2)
    print(rep.advice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
