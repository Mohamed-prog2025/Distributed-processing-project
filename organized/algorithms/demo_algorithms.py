"""
Small demo algorithms used to build and test the engine WITHOUT waiting for the
real K-Means / Graph / Monte Carlo implementations of the teammates.

They also serve as templates showing how to implement the interface.
(The real K-Means must be written manually by Ganna - DemoKMeans here is only
a test fixture for the iterative code path of the engine.)
"""
from __future__ import annotations

import numpy as np

from algorithms.base import Algorithm


# --------------------------------------------------------------------------- #
# 1) Monte Carlo estimation of pi  (single-pass, uniform tasks)
# --------------------------------------------------------------------------- #
class MonteCarloPi(Algorithm):
    name = "Monte Carlo Pi (demo)"
    description = "Estimate pi by sampling random points in the unit square."

    def __init__(self, seed: int = 0):
        self.seed = seed

    def split(self, data, chunk_size):
        # `data` = total number of samples; chunk_size = samples per task
        total = int(data)
        chunks = []
        for idx, start in enumerate(range(0, total, chunk_size)):
            chunks.append((min(chunk_size, total - start), self.seed, idx))
        return chunks

    def process_chunk(self, chunk, state=None):
        n, seed, idx = chunk
        rng = np.random.default_rng([seed, idx])   # independent stream per chunk
        inside, remaining = 0, n
        while remaining > 0:
            b = min(remaining, 1_000_000)
            x, y = rng.random(b), rng.random(b)
            inside += int(np.count_nonzero(x * x + y * y <= 1.0))
            remaining -= b
        return inside, n

    def combine(self, partials):
        inside = sum(p[0] for p in partials)
        total = sum(p[1] for p in partials)
        return {"pi": 4.0 * inside / total if total else float("nan"), "samples": total}


# --------------------------------------------------------------------------- #
# 2) Uneven workload (single-pass, tasks with very different cost)
#    Used to demonstrate static vs dynamic scheduling and load balancing.
# --------------------------------------------------------------------------- #
class UnevenWorkload(Algorithm):
    name = "Uneven workload (demo)"
    description = "Item i costs more as i grows, so late chunks are much heavier."

    def __init__(self, n_items: int = 4800, skew: float = 8.0, unit: int = 20_000):
        self.n_items, self.skew, self.unit = n_items, skew, unit

    def _cost(self, a, b):
        i = np.arange(a, b)
        return float(np.sum(1.0 + self.skew * (i / self.n_items) ** 2))

    def split(self, data, chunk_size):
        return [(a, min(a + chunk_size, self.n_items)) for a in range(0, self.n_items, chunk_size)]

    def estimate_cost(self, chunk):
        return self._cost(*chunk)

    def process_chunk(self, chunk, state=None):
        k = int(self.unit * self._cost(*chunk))
        total, done = 0.0, 0
        while done < k:
            b = min(k - done, 1_000_000)
            total += float(np.sqrt(np.arange(done, done + b, dtype=np.float64)).sum())
            done += b
        return total

    def combine(self, partials):
        return {"checksum": float(sum(partials))}


# --------------------------------------------------------------------------- #
# 3) Distance / assignment step on a point cloud (single-pass, data heavy)
#    Used for the chunk-size experiment (real data travels to the workers).
# --------------------------------------------------------------------------- #
def make_blobs(n: int, d: int = 2, k: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10, 10, size=(k, d))
    labels = rng.integers(0, k, size=n)
    return centers[labels] + rng.normal(0, 1.0, size=(n, d))


def _assign(chunk: np.ndarray, centers: np.ndarray):
    d2 = ((chunk[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    k = centers.shape[0]
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    sums = np.zeros_like(centers)
    for dim in range(centers.shape[1]):
        sums[:, dim] = np.bincount(labels, weights=chunk[:, dim], minlength=k)
    inertia = float(d2[np.arange(len(chunk)), labels].sum())
    return counts, sums, inertia


class DistanceAssign(Algorithm):
    name = "Distance/assignment step (demo)"
    description = "One K-Means assignment pass with fixed centers."

    def __init__(self, k: int = 8, d: int = 2, seed: int = 0):
        self.centers = np.random.default_rng(seed).uniform(-10, 10, size=(k, d))

    def split(self, data, chunk_size):
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    def process_chunk(self, chunk, state=None):
        return _assign(chunk, self.centers)

    def combine(self, partials):
        counts = sum(p[0] for p in partials)
        sums = sum(p[1] for p in partials)
        inertia = sum(p[2] for p in partials)
        return {"counts": counts.tolist(), "inertia": inertia}


# --------------------------------------------------------------------------- #
# 4) Iterative demo (tests the iterative path of the engine)
#    NOT the project's K-Means - Ganna writes the real one.
# --------------------------------------------------------------------------- #
class DemoKMeans(Algorithm):
    name = "Demo K-Means (engine test fixture)"
    iterative = True

    def __init__(self, k: int = 4, max_iter: int = 30, tol: float = 1e-4, seed: int = 0):
        self.k, self.max_iter, self.tol, self.seed = k, max_iter, tol, seed

    def split(self, data, chunk_size):
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    def init_state(self, data):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(data), size=self.k, replace=False)
        return {"centers": data[idx].copy(), "inertia": float("inf"), "shift": float("inf")}

    def process_chunk(self, chunk, state=None):
        return _assign(chunk, state["centers"])

    def update(self, state, partials):
        counts = sum(p[0] for p in partials)
        sums = sum(p[1] for p in partials)
        inertia = sum(p[2] for p in partials)
        new = state["centers"].copy()
        nz = counts > 0
        new[nz] = sums[nz] / counts[nz, None]
        shift = float(np.linalg.norm(new - state["centers"], axis=1).max())
        return {"centers": new, "inertia": inertia, "shift": shift}, shift < self.tol

    def result(self, state):
        return {"centers": state["centers"], "inertia": state["inertia"]}
