"""Pilot (exploratory, ~40% scale): Monte Carlo verification tests for geostatistical ensembles.

Idea. Given the forecast ensemble F built from training data, and the withheld truth y, any statistic
T(F, y) can be referred to its distribution when "truth" is replaced by a pseudo-field drawn from the
fitted model. If the model is exactly right, y is exchangeable with those pseudo-fields, so the rank of
T(F, y) among T(F, pseudo_j) is uniform (a Monte Carlo test with exact finite-M size).

Three reference families are built from the SAME pseudo-fields so that features can be separated:
  gauss  : y* = mean + s z, z ~ N(0,1)                  (symmetric, independent targets)
  marg   : each target drawn independently from the pseudo marginals (skewed, no dependence)
  coher  : whole pseudo-realisations                      (skewed + spatial dependence)

Support: composites of k consecutive samples inside a withheld hole (truth known exactly).

Nothing here modifies the study code or its results; outputs go to results_pilot/.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import make_hole_folds  # noqa: E402
from methods import BASE_MODEL, sgs_ensemble  # noqa: E402
from reference import spearman  # noqa: E402
from sgs_lite import simulate  # noqa: E402
from synthetic import SAMPLES_PER_HOLE, Scenario, make_truth  # noqa: E402

STATS = ("spearman", "ss_slope", "cov80", "pit_var", "crps", "z2", "pit_s", "z2_ratio", "mean_err", "pspear")
REFS = ("gauss", "lnorm", "marg", "coher")
SUPPORTS = (1, 2, 5, 10)

SCENARIOS = {
    "null_matched": Scenario("null_matched", cov="exponential"),
    "mis_shape": Scenario("mis_shape"),                                    # spherical truth, exponential engine
    "mis_range_short": Scenario("mis_range_short", cov="exponential", range_scale=0.4),
    "mis_range_long": Scenario("mis_range_long", cov="exponential", range_scale=2.5),
    "mis_nugget": Scenario("mis_nugget", cov="exponential", nugget=0.5),
    "mis_nonstat": Scenario("mis_nonstat", cov="exponential", nonstationary=True),
    "mis_pref": Scenario("mis_pref", cov="exponential", preferential=1.5),
    # step 2: dose-response in skewness (matched model) and non-Gaussian dependence (unmodelled domains)
    "skew_0.2": Scenario("skew_0.2", cov="exponential", sigma_ln=0.2),
    "skew_0.5": Scenario("skew_0.5", cov="exponential", sigma_ln=0.5),
    "skew_1.3": Scenario("skew_1.3", cov="exponential", sigma_ln=1.3),
    "skew_1.8": Scenario("skew_1.8", cov="exponential", sigma_ln=1.8),
    "mixture_300": Scenario("mixture_300", cov="exponential", domain_range_m=300.0, domain_shift=1.5),
    "mixture_100": Scenario("mixture_100", cov="exponential", domain_range_m=100.0, domain_shift=1.5),
}


@dataclass(frozen=True)
class _Forecast:
    """Everything that depends on the forecast ensemble only (computed once per support)."""

    f: np.ndarray
    mean: np.ndarray
    s: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    term2: np.ndarray

    @staticmethod
    def build(f: np.ndarray) -> "_Forecast":
        n = f.shape[0]
        srt = np.sort(f, axis=0)
        ranks = np.arange(1, n + 1)[:, None]
        lo, hi = np.quantile(f, [0.1, 0.9], axis=0)
        return _Forecast(f, f.mean(0), np.maximum(f.std(0), 1e-9), lo, hi,
                         (2.0 * (2 * ranks - n - 1) * srt).sum(0) / (n * n))

    def stats(self, y: np.ndarray) -> dict:
        err = self.mean - y
        order = np.argsort(self.s)
        bins = np.array_split(order, 10)
        sbar = np.array([self.s[b].mean() for b in bins])
        rm = np.array([np.sqrt(np.mean(err[b] ** 2)) for b in bins])
        pit = (self.f < y).mean(0) + 0.5 * (self.f == y).mean(0)
        return {
            "spearman": spearman(self.s, np.abs(err)),
            "ss_slope": float(np.polyfit(np.log(sbar), np.log(np.maximum(rm, 1e-9)), 1)[0]),
            "cov80": float(((y >= self.lo) & (y <= self.hi)).mean()),
            "pit_var": float(pit.var()),
            "crps": float((np.abs(self.f - y).mean(0) - 0.5 * self.term2).mean()),
            "z2": float(np.mean((err / self.s) ** 2)),
            # spread-conditional statistics: do standardised errors still depend on the spread?
            "pit_s": spearman(self.s, np.abs(pit - 0.5)),
            # does spread rank errors beyond what the forecast mean (grade level) already does?
            "mean_err": spearman(self.mean, np.abs(err)),
            "pspear": _partial_spearman(self.s, np.abs(err), self.mean),
            "z2_ratio": float(np.log(np.mean(err[bins[-1]] ** 2 / self.s[bins[-1]] ** 2)
                                     / np.mean(err[bins[0]] ** 2 / self.s[bins[0]] ** 2))),
        }


def _partial_spearman(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Spearman(a, b) with the rank effect of c removed (first-order partial rank correlation)."""
    r_ab, r_ac, r_bc = spearman(a, b), spearman(a, c), spearman(b, c)
    den = np.sqrt(max(1e-12, (1 - r_ac ** 2) * (1 - r_bc ** 2)))
    return float((r_ab - r_ac * r_bc) / den)


def _composite(a: np.ndarray, k: int) -> np.ndarray:
    """Average k consecutive samples inside each hole (last axis is the sample axis)."""
    if k == 1:
        return a
    return a.reshape(*a.shape[:-1], -1, k).mean(-1)


def mc_rank(obs: float, ref: np.ndarray) -> tuple[float, float]:
    """(u, p): mid-rank position of obs in ref (uniform under the null) and two-sided MC p-value."""
    m = len(ref)
    u = float(((ref < obs).sum() + 0.5 * (ref == obs).sum()) / m)
    lo = (1 + (ref <= obs).sum()) / (m + 1)
    hi = (1 + (ref >= obs).sum()) / (m + 1)
    return u, float(min(1.0, 2.0 * min(lo, hi)))


def _reference_fields(fc: _Forecast, pseudo: np.ndarray, rng) -> dict:
    m, n = pseudo.shape
    idx = rng.integers(0, m, size=(m, n))
    tau2 = np.log1p((fc.s / fc.mean) ** 2)  # lognormal moment match: needs only forecast mean and spread
    return {
        "lnorm": fc.mean * np.exp(np.sqrt(tau2) * rng.standard_normal((m, n)) - tau2 / 2.0),
        "gauss": fc.mean + fc.s * rng.standard_normal((m, n)),
        "marg": pseudo[idx, np.arange(n)],
        "coher": pseudo,
    }


def run_field(args: tuple) -> dict:
    """One synthetic deposit: forecast, pseudo-fields, then every statistic x reference x support."""
    name, seed, n_real, n_pseudo = args
    sc = SCENARIOS[name]
    df = make_truth(sc, seed)
    xyz, y = df[["x", "y", "z"]].to_numpy(), df["tgc_pct"].to_numpy()
    n = len(y)
    f_all = np.full((n_real, n), np.nan)
    p_all = np.full((n_pseudo, n), np.nan)
    for k, fold in enumerate(make_hole_folds(df, 5, seed)):
        tr, te = fold.train_idx, fold.test_idx
        f_all[:, te] = sgs_ensemble(xyz[tr], y[tr], xyz[te], n_real, seed + k).values
        p_all[:, te] = simulate(xyz[tr], y[tr], xyz[te], BASE_MODEL, n_real=n_pseudo, n_paths=10,
                                seed=seed + k + 555555).values
    if n % SAMPLES_PER_HOLE:
        raise ValueError("expected whole holes of 10 samples")
    return row_from_arrays(name, seed, f_all, p_all, y, SUPPORTS)


def row_from_arrays(name: str, seed: int, f_all: np.ndarray, p_all: np.ndarray, y: np.ndarray,
                    supports: tuple[int, ...]) -> dict:
    """Every statistic x reference x support for one forecast/pseudo/truth triple."""
    rng = np.random.default_rng([seed, 4242])
    row = {"scenario": name, "seed": seed, "n_targets": int(len(y))}
    for sup in supports:
        fk, pk, yk = _composite(f_all, sup), _composite(p_all, sup), _composite(y, sup)
        fc = _Forecast.build(fk)
        obs = fc.stats(yk)
        if sup == 1:
            tau = np.sqrt(np.log1p((fc.s / fc.mean) ** 2))
            row["spread_cv"] = float(fc.s.std() / fc.s.mean())
            row["rho_spread_mean"] = spearman(fc.s, fc.mean)
            row["var_log_mean"] = float(np.var(np.log(fc.mean)))
            row["tau_mean"] = float(tau.mean())
            row["skew_obs"] = float(((y - y.mean()) ** 3).mean() / y.std() ** 3)
        for ref, fields in _reference_fields(fc, pk, rng).items():
            ref_stats = [fc.stats(p) for p in fields]
            for st in STATS:
                r = np.array([d[st] for d in ref_stats])
                u, p = mc_rank(obs[st], r)
                row[f"k{sup}|{ref}|{st}"] = [obs[st], float(r.mean()), u, p]
    return row
