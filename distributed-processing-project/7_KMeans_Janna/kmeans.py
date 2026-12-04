"""
Problem 1 - Large-scale K-Means clustering (written from scratch, NumPy only).

The SAME class runs in Sequential, Multi-Core and Distributed mode because it
follows the engine's `Algorithm` contract for ITERATIVE algorithms:

    init_state(data)                    pick K initial centers (same for all modes)
    split(data, chunk_size)             cut the points into chunks (= tasks)
    process_chunk(chunk, state)         [parallel]  assign each point of the chunk
                                        to its nearest center and return the
                                        PARTIAL SUMS: (count per cluster,
                                        sum of points per cluster, inertia)
    update(state, partials)             [main process] add the partial sums up,
                                        compute the new centers, test convergence

Only small arrays (K x d) travel back from the workers, never the points.

Design decisions (explained in the report)
------------------------------------------
* Distances use ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 (one matrix product)
  instead of a (n, K, d) broadcast, so memory per task is O(chunk * K), not
  O(chunk * K * d).  Each chunk is processed in sub-blocks of `block` points to
  keep that memory bounded even for a 50,000-point chunk.
* Empty cluster: the center is kept where it was (documented, deterministic,
  identical in every mode and identical to scikit-learn's Lloyd behaviour for
  non-degenerate data).
* Partial sums are combined in task order (the engine passes `partials` sorted
  by task id), so the floating point result is bit-identical in every mode
  when the same chunk size is used.
* Convergence: max over clusters of ||new_center - old_center|| <= tol.
  With tol = 0 the algorithm stops only when no center moves at all
  (= assignments no longer change), which is what scikit-learn's Lloyd does.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from algorithms.base import Algorithm


# --------------------------------------------------------------------------- #
# Initialisation (shared by every mode -> "all modes start from the same centers")
# --------------------------------------------------------------------------- #
def init_centers(data: np.ndarray, k: int, seed: int = 0, method: str = "kmeans++") -> np.ndarray:
    """Return K initial centers (K x d, float64). Deterministic for a given seed.

    method = "random"   : K distinct random points of the dataset
    method = "kmeans++" : D^2 sampling (Arthur & Vassilvitskii) - better, fewer iterations
    """
    n = len(data)
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of points ({n}), got {k}")
    rng = np.random.default_rng(seed)
    if method == "random":
        idx = rng.choice(n, size=k, replace=False)
        return np.array(data[idx], dtype=np.float64, copy=True)
    if method != "kmeans++":
        raise ValueError("init method must be 'random' or 'kmeans++'")

    centers = np.empty((k, data.shape[1]), dtype=np.float64)
    centers[0] = data[rng.integers(n)]
    d2 = _sq_dist_to_point(data, centers[0])
    for j in range(1, k):
        total = d2.sum()
        if total <= 0:                                  # all remaining points coincide with a center
            idx = rng.integers(n)
        else:
            idx = int(np.searchsorted(np.cumsum(d2), rng.random() * total))
            idx = min(idx, n - 1)
        centers[j] = data[idx]
        d2 = np.minimum(d2, _sq_dist_to_point(data, centers[j]))
    return centers


def _sq_dist_to_point(data: np.ndarray, p: np.ndarray, block: int = 200_000) -> np.ndarray:
    out = np.empty(len(data), dtype=np.float64)
    for s in range(0, len(data), block):
        diff = data[s:s + block] - p
        out[s:s + block] = np.einsum("ij,ij->i", diff, diff)
    return out


# --------------------------------------------------------------------------- #
# The numerical kernel (runs inside the workers)
# --------------------------------------------------------------------------- #
def assign_labels(points: np.ndarray, centers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest center of every point.  Returns (labels, squared distance to that center)."""
    c_sq = np.einsum("ij,ij->i", centers, centers)              # ||c||^2          (K,)
    x_sq = np.einsum("ij,ij->i", points, points)                # ||x||^2          (n,)
    d2 = x_sq[:, None] - 2.0 * (points @ centers.T) + c_sq[None, :]
    labels = d2.argmin(axis=1)
    best = d2[np.arange(len(points)), labels]
    np.maximum(best, 0.0, out=best)                             # kill tiny negative rounding errors
    return labels, best


def partial_sums(points: np.ndarray, centers: np.ndarray, block: int = 20_000):
    """(counts[K], sums[K, d], inertia) of one chunk - the only thing sent back."""
    k, d = centers.shape
    counts = np.zeros(k, dtype=np.int64)
    sums = np.zeros((k, d), dtype=np.float64)
    inertia = 0.0
    for s in range(0, len(points), block):
        blk = points[s:s + block]
        labels, best = assign_labels(blk, centers)
        counts += np.bincount(labels, minlength=k)
        for dim in range(d):
            sums[:, dim] += np.bincount(labels, weights=blk[:, dim], minlength=k)
        inertia += float(best.sum())
    return counts, sums, inertia


def inertia_of(data: np.ndarray, centers: np.ndarray, block: int = 200_000) -> float:
    """Sum of squared distances of every point to its nearest center (final quality measure)."""
    return float(sum(assign_labels(data[s:s + block], centers)[1].sum()
                     for s in range(0, len(data), block)))


def predict(data: np.ndarray, centers: np.ndarray, block: int = 200_000) -> np.ndarray:
    return np.concatenate([assign_labels(data[s:s + block], centers)[0]
                           for s in range(0, len(data), block)]) if len(data) else np.empty(0, dtype=np.int64)


# --------------------------------------------------------------------------- #
# The Algorithm (engine contract)
# --------------------------------------------------------------------------- #
class KMeans(Algorithm):
    name = "K-Means"
    description = ("Lloyd's K-Means. Workers assign the points of their chunk to the nearest "
                   "center and return partial sums; the main process merges them into new centers.")
    iterative = True

    def __init__(self, k: int = 3, max_iter: int = 100, tol: float = 1e-4, seed: int = 0,
                 init: str = "kmeans++", initial_centers: Optional[np.ndarray] = None):
        """
        initial_centers : if given, used as-is (this is how the same starting point is
                          forced on all modes, and on scikit-learn in the tests).
        """
        self.k, self.max_iter, self.tol = int(k), int(max_iter), float(tol)
        self.seed, self.init = int(seed), init
        self.initial_centers = None if initial_centers is None else np.array(initial_centers, dtype=np.float64)
        if self.initial_centers is not None and len(self.initial_centers) != self.k:
            raise ValueError("initial_centers must have exactly k rows")

    # ---- engine hooks ------------------------------------------------------ #
    def split(self, data: np.ndarray, chunk_size: int) -> List[np.ndarray]:
        chunk_size = max(1, int(chunk_size))
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    def init_state(self, data: np.ndarray) -> dict:
        c0 = self.initial_centers.copy() if self.initial_centers is not None \
            else init_centers(data, self.k, self.seed, self.init)
        return {"centers": c0, "inertia": float("inf"), "shift": float("inf"),
                "n_points": 0, "history": {"inertia": [], "shift": [], "centers": [c0.copy()]}}

    def process_chunk(self, chunk: np.ndarray, state: dict = None):
        return partial_sums(chunk, state["centers"])

    def update(self, state: dict, partials: List[Any]):
        counts = np.sum([p[0] for p in partials], axis=0)
        sums = np.sum([p[1] for p in partials], axis=0)
        inertia = float(sum(p[2] for p in partials))
        old = state["centers"]
        new = old.copy()
        nz = counts > 0                                         # empty clusters keep their old center
        new[nz] = sums[nz] / counts[nz, None]
        shift = float(np.linalg.norm(new - old, axis=1).max())
        hist = state["history"]
        hist = {"inertia": hist["inertia"] + [inertia], "shift": hist["shift"] + [shift],
                "centers": hist["centers"] + [new.copy()]}
        new_state = {"centers": new, "inertia": inertia, "shift": shift,
                     "n_points": int(counts.sum()), "history": hist,
                     "empty_clusters": int((~nz).sum())}
        return new_state, shift <= self.tol

    def result(self, state: dict) -> dict:
        return {"centers": state["centers"], "inertia": state["inertia"],
                "n_points": state["n_points"], "shift": state["shift"],
                "empty_clusters": state.get("empty_clusters", 0), "history": state["history"]}
