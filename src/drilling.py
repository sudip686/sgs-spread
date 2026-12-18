"""Virtual infill-drilling experiment: grid, hole-selection rules, evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metrics import brier_exceedance, crps_ensemble


@dataclass(frozen=True)
class Grid:
    cols_xy: np.ndarray      # (n_cols, 2)
    z_levels: np.ndarray     # (n_z,) absolute z, or offsets below z_top if z_top is set
    z_top: np.ndarray | None = None   # (n_cols,) collar elevation per column (topographic grid)

    @property
    def n_cols(self) -> int:
        return len(self.cols_xy)

    def nodes(self) -> np.ndarray:
        """All nodes, column-major: node = col * n_z + k."""
        xy = np.repeat(self.cols_xy, len(self.z_levels), axis=0)
        if self.z_top is None:
            z = np.tile(self.z_levels, self.n_cols)
        else:
            z = (self.z_top[:, None] + self.z_levels[None, :]).ravel()
        return np.column_stack([xy, z])

    def col_of_node(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_cols), len(self.z_levels))


def build_grid(xyz: np.ndarray, col_step: float = 50.0, z_step: float = 4.0) -> Grid:
    xs = np.arange(xyz[:, 0].min(), xyz[:, 0].max() + 1e-9, col_step)
    ys = np.arange(xyz[:, 1].min(), xyz[:, 1].max() + 1e-9, col_step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    zs = np.arange(np.floor(xyz[:, 2].min()), np.ceil(xyz[:, 2].max()) + 1e-9, z_step)
    return Grid(np.column_stack([gx.ravel(), gy.ravel()]), zs)


def build_grid_topo(collars_xyz: np.ndarray, col_step: float = 100.0, depth: float = 96.0,
                    z_step: float = 8.0, max_dist: float = 150.0) -> Grid:
    """Topography-following grid: columns near drilling, z measured below the
    nearest collar elevation (constant number of levels per column)."""
    from scipy.spatial import cKDTree

    c = np.asarray(collars_xyz, float)
    xs = np.arange(c[:, 0].min(), c[:, 0].max() + 1e-9, col_step)
    ys = np.arange(c[:, 1].min(), c[:, 1].max() + 1e-9, col_step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cols = np.column_stack([gx.ravel(), gy.ravel()])
    d, i = cKDTree(c[:, :2]).query(cols)
    keep = d <= max_dist
    offsets = -z_step * np.arange(1, int(depth // z_step) + 1, dtype=float)
    return Grid(cols[keep], offsets, c[i[keep], 2])


def column_stats(ens: np.ndarray, grid: Grid, threshold: float) -> dict[str, np.ndarray]:
    """Per-column mean of node-wise spread (P90-P10), P(>t) and p(1-p)."""
    n_z = len(grid.z_levels)
    spread = np.quantile(ens, 0.9, axis=0) - np.quantile(ens, 0.1, axis=0)
    prob = (ens > threshold).mean(axis=0)

    def per_col(v: np.ndarray) -> np.ndarray:
        return v.reshape(grid.n_cols, n_z).mean(axis=1)

    col_mean = ens.reshape(ens.shape[0], grid.n_cols, n_z).mean(axis=2)
    reducible = np.quantile(col_mean, 0.9, axis=0) - np.quantile(col_mean, 0.1, axis=0)
    return {"spread": per_col(spread), "prob": per_col(prob),
            "ambiguity": per_col(prob * (1.0 - prob)),
            "reducible_spread": reducible}


def eligible_columns(grid: Grid, collars_xy: np.ndarray, min_dist: float) -> np.ndarray:
    d = np.linalg.norm(grid.cols_xy[:, None, :] - collars_xy[None, :, :], axis=2).min(axis=1)
    return d >= min_dist


def select_holes(score: np.ndarray, grid: Grid, eligible: np.ndarray, k: int,
                 min_sep: float) -> list[int]:
    """Greedy top-k by score with a minimum plan separation between new holes."""
    avail = eligible.copy()
    chosen: list[int] = []
    for _ in range(k):
        if not avail.any():
            break
        masked = np.where(avail, score, -np.inf)
        best = int(np.argmax(masked))
        if not np.isfinite(masked[best]):
            break  # rule has no qualifying column left (e.g. persistence rule)
        chosen.append(best)
        near = np.linalg.norm(grid.cols_xy - grid.cols_xy[best], axis=1) < min_sep
        avail &= ~near
    return chosen


def rule_scores(stats: dict[str, np.ndarray], grid: Grid, collars_xy: np.ndarray) -> dict:
    """Score per candidate column for each deterministic rule (higher = drill)."""
    dist = np.linalg.norm(grid.cols_xy[:, None, :] - collars_xy[None], axis=2).min(axis=1)
    return {
        "high_spread": stats["spread"],
        # spread of the column-MEAN grade: excludes nugget noise drilling cannot remove
        "reducible_spread": stats["reducible_spread"],
        "threshold_ambiguity": stats["ambiguity"],
        "persistence_confirm": stats["prob"],  # highest P(>threshold): confirm best ground
        "space_filling": dist,
    }


def local_mask(grid: Grid, col_of: np.ndarray, eval_cols: np.ndarray, hole_cols: list[int],
               radius: float) -> np.ndarray:
    """Node mask: evaluation columns within ``radius`` (plan) of any new hole."""
    if not hole_cols:
        return np.zeros(len(col_of), dtype=bool)
    d = np.linalg.norm(grid.cols_xy[:, None, :] - grid.cols_xy[hole_cols][None], axis=2).min(axis=1)
    near_cols = np.flatnonzero(d <= radius)
    return np.isin(col_of, np.intersect1d(near_cols, eval_cols))


def local_relative_gain(before: np.ndarray, after: np.ndarray, truth: np.ndarray,
                        mask: np.ndarray) -> dict:
    """1 - after/before for CRPS and RMSE over the same local nodes (positive = better)."""
    if not mask.any():
        return {"crps_local_rel": float("nan"), "rmse_local_rel": float("nan"), "n_local": 0}
    t = truth[mask]
    c0 = crps_ensemble(before[:, mask], t).mean()
    c1 = crps_ensemble(after[:, mask], t).mean()
    r0 = np.sqrt(((before[:, mask].mean(axis=0) - t) ** 2).mean())
    r1 = np.sqrt(((after[:, mask].mean(axis=0) - t) ** 2).mean())
    return {"crps_local_rel": float(1 - c1 / c0), "rmse_local_rel": float(1 - r1 / r0),
            "n_local": int(mask.sum())}


def evaluate(ens: np.ndarray, truth: np.ndarray, node_mask: np.ndarray, threshold: float,
             n_z: int) -> dict:
    e, t = ens[:, node_mask], truth[node_mask]
    err = e.mean(axis=0) - t
    # column-support (whole-hole average) scores: mask selects whole columns
    e_col = e.reshape(e.shape[0], -1, n_z).mean(axis=2)
    t_col = t.reshape(-1, n_z).mean(axis=1)
    col_err = e_col.mean(axis=0) - t_col
    return {
        "rmse_col": float(np.sqrt((col_err ** 2).mean())),
        "crps_col": float(crps_ensemble(e_col, t_col).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "crps": float(crps_ensemble(e, t).mean()),
        "brier": brier_exceedance(e, t, threshold),
        "mean_spread": float((np.quantile(e, 0.9, axis=0) - np.quantile(e, 0.1, axis=0)).mean()),
    }
