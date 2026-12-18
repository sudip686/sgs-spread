"""Synthetic deposits with known truth, generated independently of the SGS engine.

Truth is drawn by Cholesky factorisation of a (spherical or exponential) covariance on the
sample points, then mapped to a skewed grade by a lognormal transform. Switches: nugget,
hole count, non-stationary variance, preferential drilling, domains with a mean contrast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sgs_lite import CovModel

N_POOL_HOLES = 360
SAMPLES_PER_HOLE = 10
STEP_M = 4.0
EXTENT = (1500.0, 1000.0)


@dataclass(frozen=True)
class Scenario:
    name: str
    n_holes: int = 80
    nugget: float = 0.2            # truth nugget fraction of Gaussian variance
    cov: str = "spherical"          # "spherical" (misspecified vs engine) or "exponential" (matched shape)
    nonstationary: bool = False     # smooth multiplicative change of Gaussian sd (0.5x to 1.7x)
    preferential: float = 0.0       # beta: hole selection prob ~ exp(beta * mean hole latent)
    domain_range_m: float = 0.0     # 0 = no domains; else correlation length of the domain field
    domain_shift: float = 0.0       # Gaussian-unit mean contrast inside the domain
    domain_thick_m: float = 25.0    # vertical correlation length of the domain field (thin layers when small)
    sigma_ln: float = 0.9           # lognormal sigma of the grade transform
    range_scale: float = 1.0        # truth ranges relative to engine ranges (250/200/20 m)


def _cov_matrix(p: np.ndarray, kind: str, nugget: float) -> np.ndarray:
    h = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    if kind == "exponential":
        c = np.exp(-3.0 * h)
    else:
        hh = np.minimum(h / 1.0, 1.0)
        c = 1.0 - 1.5 * hh + 0.5 * hh ** 3
    c = (1.0 - nugget) * c
    c[np.diag_indices_from(c)] = 1.0
    return c


def _chol_sample(p: np.ndarray, kind: str, nugget: float, rng) -> np.ndarray:
    c = _cov_matrix(p, kind, nugget)
    l = np.linalg.cholesky(c + 1e-8 * np.eye(len(p)))
    return l @ rng.standard_normal(len(p))


def make_truth(sc: Scenario, seed: int) -> pd.DataFrame:
    """One synthetic deposit: hole_id, x, y, z, tgc_pct (+ true 'dom' label)."""
    rng = np.random.default_rng([seed, 7])
    model = CovModel(ranges_m=tuple(r * sc.range_scale for r in (250.0, 200.0, 20.0)))
    cx = rng.uniform(0, EXTENT[0], N_POOL_HOLES)
    cy = rng.uniform(0, EXTENT[1], N_POOL_HOLES)
    k = np.arange(SAMPLES_PER_HOLE)
    xyz = np.column_stack([np.repeat(cx, SAMPLES_PER_HOLE), np.repeat(cy, SAMPLES_PER_HOLE),
                           np.tile(-STEP_M * k, N_POOL_HOLES)])
    hole = np.repeat(np.arange(N_POOL_HOLES), SAMPLES_PER_HOLE)
    p = model.scale(xyz)
    g = _chol_sample(p, sc.cov, sc.nugget, rng)
    if sc.nonstationary:
        phase = rng.uniform(0, 2 * np.pi, 2)
        s = 1.1 + 0.6 * np.sin(2 * np.pi * xyz[:, 0] / EXTENT[0] + phase[0]) * np.cos(2 * np.pi * xyz[:, 1] / EXTENT[1] + phase[1])
        g = g * s
    dom = np.zeros(len(g), int)
    if sc.domain_range_m > 0:
        dm = CovModel(ranges_m=(sc.domain_range_m, sc.domain_range_m, sc.domain_thick_m), nugget=0.0)
        dfield = _chol_sample(dm.scale(xyz), "exponential", 0.0, rng)
        dom = (dfield > 0.3).astype(int)
        g = g + sc.domain_shift * dom
    grade = np.exp(-0.2 + sc.sigma_ln * g)
    keep = np.arange(N_POOL_HOLES)
    if sc.preferential > 0:
        hm = pd.Series(g).groupby(hole).mean().to_numpy()
        w = np.exp(sc.preferential * (hm - hm.mean()) / hm.std())
        keep = rng.choice(N_POOL_HOLES, size=sc.n_holes, replace=False, p=w / w.sum())
    else:
        keep = rng.choice(N_POOL_HOLES, size=sc.n_holes, replace=False)
    m = np.isin(hole, keep)
    out = pd.DataFrame({"hole_id": [f"S{h:04d}" for h in hole[m]], "x": xyz[m, 0], "y": xyz[m, 1],
                        "z": xyz[m, 2], "tgc_pct": grade[m], "dom": np.where(dom[m] == 1, "in", "out")})
    return out.reset_index(drop=True)
