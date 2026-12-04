"""
Cluster visualization for K-Means (matplotlib, headless-safe: every function RETURNS a Figure
so the GUI can embed it (Tkinter/PyQt canvas, st.pyplot) or save it with `save_fig`).

    plot_clusters(X, centers, labels)         scatter coloured by cluster + centers (PCA to 2-D if d > 2)
    plot_convergence(history)                 inertia and center shift per iteration
    plot_center_trajectories(history, X)      how the centers moved from the initial to the final position
    plot_mode_comparison(X, {mode: centers})  final centers of the three modes on top of the data
    plot_elbow(ks, inertias)                  choosing K
    plot_worker_timeline(task_records)        which worker ran which task and when (one iteration)

Large datasets (1,000,000 points) are subsampled for DRAWING only; the computation always uses all points.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from algorithms.kmeans import predict

MODE_STYLE = {"sequential": ("o", "tab:blue"), "multiprocessing": ("s", "tab:orange"),
              "distributed": ("^", "tab:green")}


def save_fig(fig, path: str, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _subsample(X: np.ndarray, labels: Optional[np.ndarray], max_points: int, seed: int = 0):
    if len(X) <= max_points:
        return X, labels
    idx = np.sort(np.random.default_rng(seed).choice(len(X), size=max_points, replace=False))
    return X[idx], (labels[idx] if labels is not None else None)


class _Projector:
    """Projects d-dimensional data to 2-D with PCA (SVD) when d > 2; identity otherwise."""

    def __init__(self, X: np.ndarray):
        self.d = X.shape[1]
        if self.d > 2:
            sample = X[np.random.default_rng(0).choice(len(X), size=min(len(X), 50_000), replace=False)]
            self.mean = sample.mean(axis=0)
            _, s, vt = np.linalg.svd(sample - self.mean, full_matrices=False)
            self.comp = vt[:2]
            self.var = (s[:2] ** 2) / (s ** 2).sum()

    def __call__(self, A: np.ndarray) -> np.ndarray:
        if self.d == 1:
            return np.column_stack([A[:, 0], np.zeros(len(A))])
        if self.d == 2:
            return A
        return (A - self.mean) @ self.comp.T

    def axis_labels(self):
        if self.d <= 2:
            return ("feature 0", "feature 1" if self.d == 2 else "")
        return (f"PC1 ({self.var[0]*100:.0f}% variance)", f"PC2 ({self.var[1]*100:.0f}% variance)")


def plot_clusters(X: np.ndarray, centers: np.ndarray, labels: Optional[np.ndarray] = None,
                  title: str = "K-Means clusters", max_points: int = 30_000, ax=None):
    if labels is None:
        labels = predict(X, centers)
    Xs, ls = _subsample(X, labels, max_points)
    proj = _Projector(X)
    P, C = proj(Xs), proj(centers)
    fig, ax = (plt.subplots(figsize=(7, 6)) if ax is None else (ax.figure, ax))
    ax.scatter(P[:, 0], P[:, 1], c=ls, s=4, alpha=0.55, cmap="tab10", linewidths=0, rasterized=True)
    ax.scatter(C[:, 0], C[:, 1], c="black", marker="X", s=140, edgecolors="white", linewidths=1.2,
               label="centers", zorder=5)
    xl, yl = proj.axis_labels()
    ax.set(xlabel=xl, ylabel=yl, title=f"{title}  (K={len(centers)}, {len(X):,} points"
                                       f"{', sample drawn' if len(X) > max_points else ''})")
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    return fig


def plot_convergence(history: Dict[str, list], title: str = "Convergence"):
    it = np.arange(1, len(history["inertia"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(it, history["inertia"], "o-")
    ax[0].set(xlabel="iteration", ylabel="inertia (sum of squared distances)", title="Inertia per iteration")
    ax[1].semilogy(it, np.maximum(history["shift"], 1e-16), "s-", color="tab:red")
    ax[1].set(xlabel="iteration", ylabel="max center shift (log)", title="Center movement per iteration")
    for a in ax:
        a.grid(alpha=.3)
    fig.suptitle(f"{title} - converged after {len(it)} iterations")
    fig.tight_layout()
    return fig


def plot_center_trajectories(history: Dict[str, list], X: Optional[np.ndarray] = None,
                             title: str = "Movement of the centers", max_points: int = 15_000):
    traj = np.array(history["centers"])                      # (iterations+1, K, d)
    proj = _Projector(X) if X is not None else _Projector(traj.reshape(-1, traj.shape[-1]))
    fig, ax = plt.subplots(figsize=(7, 6))
    if X is not None:
        Xs, _ = _subsample(X, None, max_points)
        P = proj(Xs)
        ax.scatter(P[:, 0], P[:, 1], s=3, color="lightgray", alpha=.5, linewidths=0, rasterized=True)
    for j in range(traj.shape[1]):
        path = proj(traj[:, j, :])
        ax.plot(path[:, 0], path[:, 1], "-", lw=1.4, color=f"C{j % 10}")
        ax.scatter(*path[0], marker="o", s=50, color=f"C{j % 10}", edgecolors="k", zorder=4)
        ax.scatter(*path[-1], marker="X", s=130, color=f"C{j % 10}", edgecolors="k", zorder=5)
    ax.plot([], [], "ko", label="initial"), ax.plot([], [], "kX", label="final")
    xl, yl = proj.axis_labels()
    ax.set(xlabel=xl, ylabel=yl, title=title)
    ax.grid(alpha=.25)
    ax.legend()
    return fig


def plot_mode_comparison(X: np.ndarray, centers_by_mode: Dict[str, np.ndarray],
                         title: str = "Final centers: three modes", max_points: int = 15_000):
    """If the three modes are correct the markers coincide exactly."""
    proj = _Projector(X)
    Xs, _ = _subsample(X, None, max_points)
    P = proj(Xs)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(P[:, 0], P[:, 1], s=3, color="lightgray", alpha=.5, linewidths=0, rasterized=True)
    for i, (mode, C) in enumerate(centers_by_mode.items()):
        mk, col = MODE_STYLE.get(mode, ("o", f"C{i}"))
        Q = proj(C)
        ax.scatter(Q[:, 0], Q[:, 1], marker=mk, s=230 - 55 * i, facecolors="none", edgecolors=col,
                   linewidths=2, label=mode, zorder=4 + i)
    xl, yl = proj.axis_labels()
    ax.set(xlabel=xl, ylabel=yl, title=title)
    ax.grid(alpha=.25)
    ax.legend()
    return fig


def plot_elbow(ks: Sequence[int], inertias: Sequence[float], title: str = "Elbow method"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, inertias, "o-")
    ax.set(xlabel="K", ylabel="inertia", title=title, xticks=list(ks))
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


def plot_worker_timeline(task_records: List[dict], iteration: int = 1, title: str = "Worker timeline"):
    """Gantt chart of ONE iteration: one row per worker, one bar per task."""
    recs = [r for r in task_records if r["iteration"] == iteration and r["ok"]]
    workers = sorted({r["worker"] for r in recs})
    fig, ax = plt.subplots(figsize=(10, 0.6 * max(len(workers), 2) + 1.5))
    for r in recs:
        y = workers.index(r["worker"])
        ax.barh(y, r["end"] - r["start"], left=r["start"], color=f"C{r['task_id'] % 10}",
                edgecolor="white", linewidth=.4)
    ax.set(yticks=range(len(workers)), yticklabels=workers, xlabel="time (s)",
           title=f"{title} (iteration {iteration}, {len(recs)} tasks)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    return fig
