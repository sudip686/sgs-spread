"""Kriging-conditioned spectral simulation (KCS): a second, structurally different conditional simulation algorithm.

An unconditional Gaussian field with covariance C(h) = (1 - nugget) exp(-3 h) + nugget [h = 0] (h in the model-scaled space) is generated
from random Fourier features and conditioned by simple kriging (residual method): Z_c(x) = SK(x) + [Z_u(x) - sum_k lambda_k Z_u(x_k)].
Targets are not conditioned on each other's simulated values, so the marginal law at each target is the kriging law N(m, v).
The spectral density of exp(-3 r) in 3-D is proportional to (9 + k^2)^-2, a multivariate Cauchy with scale 3.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from sgs_lite import CovModel, NormalScore, SimResult, cell_decluster_weights


def _sk_weights(c_pts, t_pts, model: CovModel, max_nb: int, min_nb: int):
    kc = min(max_nb, len(c_pts))
    d, idx = cKDTree(c_pts).query(t_pts, k=kc, distance_upper_bound=1.0)
    d, idx = d.reshape(len(t_pts), kc), idx.reshape(len(t_pts), kc)
    n_t = len(t_pts)
    lam = np.zeros((n_t, kc))
    nbr = np.zeros((n_t, kc), dtype=np.int64)
    ok_node = np.zeros(n_t, dtype=bool)
    for j in range(n_t):
        ok = np.isfinite(d[j])
        if ok.sum() < min_nb:
            continue
        sel = idx[j][ok]
        pts = c_pts[sel]
        kmat = model.cov_from_h(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2))
        kv = model.cov_from_h(np.linalg.norm(pts - t_pts[j], axis=1))
        w = np.linalg.solve(kmat + 1e-9 * np.eye(len(pts)), kv)
        lam[j, : len(sel)], nbr[j, : len(sel)] = w, sel
        ok_node[j] = True
    return lam, nbr, ok_node


def kcs_simulate(cond_xyz, cond_val, targets_xyz, model: CovModel, n_real: int = 100, seed: int = 1337, max_neighbors: int = 20,
                 min_neighbors: int = 3, n_features: int = 500,
                 declustering_cell: tuple[float, float, float] | None = (200.0, 200.0, 5.0)) -> SimResult:
    cond_xyz, targets_xyz = np.asarray(cond_xyz, float), np.asarray(targets_xyz, float)
    w = None if declustering_cell is None else cell_decluster_weights(cond_xyz, declustering_cell)
    nst = NormalScore.fit(cond_val, w)
    y = nst.forward(cond_val)
    c_pts, t_pts = model.scale(cond_xyz), model.scale(targets_xyz)
    lam, nbr, ok_node = _sk_weights(c_pts, t_pts, model, max_neighbors, min_neighbors)
    mean_sk = np.einsum("tk,tk->t", lam, y[nbr])
    all_pts = np.vstack([c_pts, t_pts]).astype(np.float32)
    n_c = len(c_pts)
    rng = np.random.default_rng(seed)
    sd_nug, sd_str = np.sqrt(model.nugget), np.sqrt(1.0 - model.nugget)
    gauss = np.empty((n_real, len(t_pts)))
    for r in range(n_real):
        omega = 3.0 * rng.standard_normal((n_features, 3)) / np.abs(rng.standard_normal((n_features, 1)))  # multivariate Cauchy, scale 3
        phase = rng.uniform(0.0, 2.0 * np.pi, n_features)
        zu = sd_str * np.sqrt(2.0 / n_features) * np.cos(all_pts @ omega.T.astype(np.float32) + phase.astype(np.float32)).sum(axis=1)
        zu = zu + sd_nug * rng.standard_normal(len(all_pts))
        resid = zu[n_c:] - np.einsum("tk,tk->t", lam, zu[nbr])
        g = mean_sk + resid
        g[~ok_node] = rng.standard_normal((~ok_node).sum())
        gauss[r] = g
    return SimResult(values=nst.backward(gauss), gauss=gauss, n_fallback=int((~ok_node).sum()) * n_real,
                     meta={"algorithm": "kcs", "n_real": n_real, "seed": seed, "n_features": n_features})
