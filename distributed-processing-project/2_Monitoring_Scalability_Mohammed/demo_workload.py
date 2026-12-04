"""TEMPORARY Monte Carlo workload, only to test this part.
Replace simulate() and make_tasks() with Badr's real functions.
"""
import numpy as np

BLOCK = 100_000   # fixed memory per task


def simulate(n, seed_seq):
    rng = np.random.default_rng(seed_seq)
    weights = np.array([0.5, 0.3, 0.2])
    mean = np.array([0.08, 0.05, 0.03])
    std = np.array([0.20, 0.10, 0.05])
    total, losses = 0.0, 0
    for start in range(0, n, BLOCK):
        size = min(BLOCK, n - start)
        returns = rng.normal(mean, std, size=(size, 3)) @ weights
        total += float(returns.sum())
        losses += int((returns < 0).sum())
    return total, losses, n


def split_even(total, chunk_size):
    sizes = [chunk_size] * (total // chunk_size)
    if total % chunk_size:
        sizes.append(total % chunk_size)
    return sizes


def split_skewed(total, n_chunks):
    """Deliberately unequal chunks (big first) to create a visible imbalance."""
    weights = [(n_chunks - i) ** 2 for i in range(n_chunks)]
    sizes = [total * w // sum(weights) for w in weights]
    sizes[0] += total - sum(sizes)
    return [s for s in sizes if s]


def tasks_from_sizes(sizes, seed=42):
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))   # one stream per chunk
    return [(i, n, (n, seeds[i])) for i, n in enumerate(sizes)]
