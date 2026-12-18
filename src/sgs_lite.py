"""Compact sequential Gaussian simulation (SGS) at arbitrary target points.

Design notes
------------
* Simple kriging in normal-score space, exponential covariance with practical
  range (C(h) = (1 - nugget) * exp(-3 h) + nugget * [h == 0]) in an
  anisotropic frame (strike / down-dip / plane-normal).
* Several random paths are used; within one path all realisations share the
  visiting order, so kriging weights are solved once per node and applied to a
  vector of realisations. Values still use independent normal draws.
* Nodes with fewer than ``min_neighbors`` neighbours fall back to the
  zero-mean, unit-variance Gaussian (documented fallback, never silent: the
  count is returned).
* No function mutates its inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtri

NORMAL_SCHEMES = ("iid", "antithetic", "stratified")


def _normals(rng: np.random.Generator, n: int, scheme: str) -> np.ndarray:
    """Standard normal draws for the ``n`` realisations of one path at one node.

    iid: independent draws (default). antithetic: the second half mirrors the first (+u, -u). stratified: exactly one draw from each of ``n``
    equal-probability strata of the normal distribution, randomly assigned to realisations. Each draw is N(0, 1) in every scheme; only the
    dependence between realisations differs.
    """
    if scheme == "iid":
        return rng.standard_normal(n)
    if scheme == "antithetic":
        half = rng.standard_normal((n + 1) // 2)
        return np.concatenate([half, -half])[:n]
    return ndtri((rng.permutation(n) + rng.random(n)) / n)


@dataclass(frozen=True)
class CovModel:
    """Anisotropic exponential model in the strike/down-dip/normal frame."""

    ranges_m: tuple[float, float, float] = (250.0, 200.0, 20.0)
    nugget: float = 0.20
    strike_deg: float = 0.0
    dip_deg: float = 30.0
    dip_dir_deg: float = 90.0

    def axes(self) -> np.ndarray:
        """Orthonormal rows: strike, down-dip, plane-normal (E, N, Up)."""
        s = np.radians(self.strike_deg)
        u1 = np.array([np.sin(s), np.cos(s), 0.0])
        a, d = np.radians(self.dip_dir_deg), np.radians(self.dip_deg)
        u2 = np.array([np.sin(a) * np.cos(d), np.cos(a) * np.cos(d), -np.sin(d)])
        u3 = np.cross(u1, u2)
        return np.vstack([u1, u2, u3 / np.linalg.norm(u3)])

    def scale(self, xyz: np.ndarray) -> np.ndarray:
        """Map coordinates to a frame where the model is isotropic, range 1."""
        return (np.asarray(xyz, float) @ self.axes().T) / np.asarray(self.ranges_m)

    def cov_from_h(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, float)
        c = (1.0 - self.nugget) * np.exp(-3.0 * h)
        return np.where(h == 0.0, 1.0, c)


@dataclass(frozen=True)
class NormalScore:
    """Weighted normal-score transform fitted on training data only."""

    values: np.ndarray
    scores: np.ndarray

    @staticmethod
    def fit(values: np.ndarray, weights: np.ndarray | None = None) -> "NormalScore":
        from scipy.stats import norm

        v = np.asarray(values, float)
        w = np.ones_like(v) if weights is None else np.asarray(weights, float)
        order = np.argsort(v, kind="mergesort")
        v, w = v[order], w[order]
        cw = np.cumsum(w) / w.sum()
        p = cw - 0.5 * w / w.sum()
        return NormalScore(values=v, scores=norm.ppf(np.clip(p, 1e-6, 1 - 1e-6)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        # ties in values collapse to the mean score (np.interp needs increasing xp)
        uv, inv = np.unique(self.values, return_inverse=True)
        us = np.bincount(inv, weights=self.scores) / np.bincount(inv)
        return np.interp(np.asarray(x, float), uv, us)

    def backward(self, y: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(y, float), self.scores, self.values)


def cell_decluster_weights(xyz: np.ndarray, cell=(200.0, 200.0, 5.0)) -> np.ndarray:
    """Cell-declustering weights (inverse occupancy of each cell).

    The cell grid is anchored at the data minimum, so the weights are invariant to
    a translation of the coordinates (required for results to survive anonymisation).
    """
    pts = np.asarray(xyz, float)
    idx = np.floor((pts - pts.min(axis=0)) / np.asarray(cell)).astype(np.int64)
    _, inv, cnt = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv.ravel()]
    return w * len(w) / w.sum()


@dataclass(frozen=True)
class SimResult:
    values: np.ndarray            # (n_real, n_targets) back-transformed
    gauss: np.ndarray             # (n_real, n_targets) normal-score space
    n_fallback: int               # target-node visits that used the fallback
    meta: dict = field(default_factory=dict)
    cond_mean: np.ndarray | None = None  # (n_real, n_targets) kriging mean given the simulated neighbours (normal-score space)
    cond_var: np.ndarray | None = None   # (n_real, n_targets) kriging variance given the simulated neighbours


def simulate(
    cond_xyz: np.ndarray,
    cond_val: np.ndarray,
    targets_xyz: np.ndarray,
    model: CovModel,
    n_real: int = 100,
    n_paths: int = 5,
    seed: int = 1337,
    max_neighbors: int = 20,
    min_neighbors: int = 3,
    search_scale: float = 1.0,
    declustering_cell: tuple[float, float, float] | None = (200.0, 200.0, 5.0),
    return_conditional: bool = False,
    normal_scheme: str = "iid",
) -> SimResult:
    """Conditional SGS at ``targets_xyz`` given conditioning composites."""
    cond_xyz = np.asarray(cond_xyz, float)
    targets_xyz = np.asarray(targets_xyz, float)
    if cond_xyz.ndim != 2 or cond_xyz.shape[1] != 3 or len(cond_xyz) == 0:
        raise ValueError("cond_xyz must be a non-empty (n, 3) array")
    if len(cond_xyz) != len(cond_val):
        raise ValueError("cond_xyz and cond_val length mismatch")
    if n_paths < 1 or n_real < n_paths:
        raise ValueError("need 1 <= n_paths <= n_real")
    if normal_scheme not in NORMAL_SCHEMES:
        raise ValueError(f"normal_scheme must be one of {NORMAL_SCHEMES}")

    w = None if declustering_cell is None else cell_decluster_weights(cond_xyz, declustering_cell)
    nst = NormalScore.fit(cond_val, w)
    y_cond = nst.forward(cond_val)
    c_pts = model.scale(cond_xyz)
    t_pts = model.scale(targets_xyz)

    nb = _neighbour_tables(c_pts, t_pts, max_neighbors, search_scale)
    per_path = np.array_split(np.arange(n_real), n_paths)
    gauss = np.empty((n_real, len(targets_xyz)))
    c_mean = np.empty_like(gauss) if return_conditional else None
    c_var = np.empty_like(gauss) if return_conditional else None
    n_fallback = 0
    for k, rows in enumerate(per_path):
        rng = np.random.default_rng([seed, k])
        buf = None if not return_conditional else (np.empty((len(rows), len(targets_xyz))), np.empty(len(targets_xyz)))
        g, nf = _one_path(c_pts, y_cond, t_pts, model, len(rows), rng,
                          max_neighbors, min_neighbors, nb, buf, normal_scheme)
        gauss[rows] = g
        if return_conditional:
            c_mean[rows], c_var[rows] = buf[0], buf[1][None, :]
        n_fallback += nf
    return SimResult(
        values=nst.backward(gauss), gauss=gauss, n_fallback=n_fallback,
        meta={"n_real": n_real, "n_paths": n_paths, "seed": seed,
              "ranges_m": model.ranges_m, "nugget": model.nugget,
              "max_neighbors": max_neighbors, "min_neighbors": min_neighbors},
        cond_mean=c_mean, cond_var=c_var,
    )


@dataclass(frozen=True)
class _Tables:
    d_c: np.ndarray   # (n_t, kc) distances to conditioning data, inf = none
    i_c: np.ndarray   # (n_t, kc) indices into conditioning data
    d_t: np.ndarray   # (n_t, kt) distances to other targets, inf = none
    i_t: np.ndarray   # (n_t, kt) indices into targets


def _neighbour_tables(c_pts, t_pts, max_nb, search) -> _Tables:
    """Precompute candidate neighbours once (shared by all paths).

    Simulated-node neighbours are drawn from the ``4 * max_nb`` nearest targets
    of each node (filtered to those already visited), which keeps the search
    O(log n) per node instead of scanning every simulated node.
    """
    n_t = len(t_pts)
    kc = min(max_nb, len(c_pts))
    d_c, i_c = cKDTree(c_pts).query(t_pts, k=kc, distance_upper_bound=search)
    d_c, i_c = d_c.reshape(n_t, kc), i_c.reshape(n_t, kc)
    kt = min(4 * max_nb + 1, n_t)
    d_t, i_t = cKDTree(t_pts).query(t_pts, k=kt, distance_upper_bound=search)
    return _Tables(d_c, i_c, d_t.reshape(n_t, kt), i_t.reshape(n_t, kt))


def _one_path(c_pts, y_cond, t_pts, model, n_rows, rng, max_nb, min_nb, nb, cond_buf=None, scheme="iid"):
    n_t = len(t_pts)
    order = rng.permutation(n_t)
    visited = np.zeros(n_t, dtype=bool)
    out = np.empty((n_rows, n_t))
    n_fallback = 0
    for node in order:
        p = t_pts[node]
        ok_c = np.isfinite(nb.d_c[node])
        ci, cd = nb.i_c[node][ok_c], nb.d_c[node][ok_c]
        ti_all, td_all = nb.i_t[node], nb.d_t[node]
        ok_t = np.isfinite(td_all)
        ti_all, td_all = ti_all[ok_t], td_all[ok_t]
        keep_t = visited[ti_all]
        ti, td = ti_all[keep_t], td_all[keep_t]
        d_all = np.concatenate([cd, td])
        sel = np.argsort(d_all)[:max_nb]
        if len(sel) < min_nb:
            n_fallback += 1
            out[:, node] = _normals(rng, n_rows, scheme)
            if cond_buf is not None:
                cond_buf[0][:, node], cond_buf[1][node] = 0.0, 1.0
        else:
            from_c = sel < len(cd)
            c_sel = ci[sel[from_c]]
            t_sel = ti[sel[~from_c] - len(cd)]
            pts = np.vstack([c_pts[c_sel], t_pts[t_sel]])
            vals = np.vstack([
                np.broadcast_to(y_cond[c_sel], (n_rows, len(c_sel))).T,
                out[:, t_sel].T,
            ])
            dd = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            kmat = model.cov_from_h(dd)
            k_vec = model.cov_from_h(np.linalg.norm(pts - p, axis=1))
            lam = np.linalg.solve(kmat + 1e-9 * np.eye(len(pts)), k_vec)
            mean = lam @ vals
            var = max(1.0 - float(lam @ k_vec), 1e-9)
            out[:, node] = mean + np.sqrt(var) * _normals(rng, n_rows, scheme)
            if cond_buf is not None:
                cond_buf[0][:, node], cond_buf[1][node] = mean, var
        visited[node] = True
    return out, n_fallback
