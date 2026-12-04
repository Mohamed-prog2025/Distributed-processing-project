"""
Dataset preparation & preprocessing for the K-Means problem.

    generate_blobs(n, d, k_true, ...)   synthetic Gaussian clusters (reproducible, seeded)
    load_dataset(path, ...)             CSV / TSV / TXT / NPY / NPZ  -> clean float64 matrix
    preprocess(X, ...)                  numeric-only, NaN/inf handling, optional scaling
    save_dataset / dataset_info         helpers for the GUI "Configure & Run" screen
    prepare(...)                        one call used by the GUI/experiments: load OR generate, then clean

Why preprocessing matters for K-Means
-------------------------------------
* K-Means uses Euclidean distance: NaN/inf would poison every sum -> rows with
  missing values are dropped (or imputed with the column mean).
* Features on very different scales dominate the distance -> optional
  standardisation (z-score) or min-max scaling.
* NumPy float64 + C-contiguous memory: chunks are cheap views and partial sums
  are accurate (no float32 round-off differences between modes).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def generate_blobs(n: int, d: int = 2, k_true: int = 5, seed: int = 0, cluster_std: float = 1.0,
                   center_box: float = 10.0, return_labels: bool = False):
    """n points around k_true random centers (Gaussian noise). Fully reproducible from `seed`.

    Memory friendly: generated in blocks so a 1,000,000-point dataset never needs temporaries
    larger than the result itself.
    """
    if n < 1 or d < 1 or k_true < 1:
        raise ValueError("n, d and k_true must be >= 1")
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-center_box, center_box, size=(k_true, d))
    labels = rng.integers(0, k_true, size=n)
    X = np.empty((n, d), dtype=np.float64)
    block = 250_000
    for s in range(0, n, block):
        lab = labels[s:s + block]
        X[s:s + block] = centers[lab] + rng.normal(0.0, cluster_std, size=(len(lab), d))
    return (X, labels) if return_labels else X


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_dataset(path: str, delimiter: Optional[str] = None, columns: Optional[List[str]] = None,
                 max_rows: Optional[int] = None) -> Tuple[np.ndarray, List[str]]:
    """Load numeric data. Returns (raw matrix possibly containing NaN, column names).

    .npy/.npz -> array; .csv/.tsv/.txt -> pandas (non numeric columns are dropped, with a report).
    `columns` selects columns by name for text files.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        X = np.load(path)
        X = X[:max_rows] if max_rows else X
        return _as_2d(X), [f"x{i}" for i in range(_as_2d(X).shape[1])]
    if ext == ".npz":
        z = np.load(path)
        key = "X" if "X" in z.files else z.files[0]
        X = _as_2d(z[key])[:max_rows] if max_rows else _as_2d(z[key])
        return X, [f"x{i}" for i in range(X.shape[1])]
    import pandas as pd
    sep = delimiter or ("\t" if ext == ".tsv" else None)
    df = pd.read_csv(path, sep=sep, engine="python" if sep is None else "c", nrows=max_rows)
    if columns:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"columns not found in file: {missing}")
        df = df[columns]
    num = df.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in num.columns if num[c].notna().any()]        # drop 100% non-numeric columns (names, ids as text)
    if not keep:
        raise ValueError("the file has no numeric column")
    return num[keep].to_numpy(dtype=np.float64), [str(c) for c in keep]


def _as_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array (points x features), got shape {X.shape}")
    return X


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
@dataclass
class PrepReport:
    rows_in: int = 0
    rows_out: int = 0
    rows_dropped_nan: int = 0
    rows_imputed: int = 0
    constant_columns: List[str] = field(default_factory=list)
    scaling: str = "none"
    mean: Optional[np.ndarray] = None       # to map centers back to the original units
    scale: Optional[np.ndarray] = None

    def summary(self) -> str:
        s = (f"{self.rows_in:,} rows in -> {self.rows_out:,} out "
             f"(dropped {self.rows_dropped_nan:,} with NaN/inf, imputed {self.rows_imputed:,}); scaling={self.scaling}")
        if self.constant_columns:
            s += f"; constant columns (no information): {self.constant_columns}"
        return s


def preprocess(X: np.ndarray, columns: Optional[List[str]] = None, missing: str = "drop",
               scaling: str = "standard", subsample: Optional[int] = None,
               seed: int = 0) -> Tuple[np.ndarray, PrepReport]:
    """Clean a raw matrix for K-Means.

    missing  : "drop"  remove rows containing NaN/inf   |  "mean" replace them by the column mean
    scaling  : "standard" (z-score) | "minmax" ([0,1]) | "none"
    subsample: keep a random subset of this many rows (seeded) - e.g. to get exactly 100,000 points
    """
    if missing not in ("drop", "mean"):
        raise ValueError("missing must be 'drop' or 'mean'")
    if scaling not in ("standard", "minmax", "none"):
        raise ValueError("scaling must be 'standard', 'minmax' or 'none'")
    X = np.array(_as_2d(X), dtype=np.float64, copy=True)
    rep = PrepReport(rows_in=len(X), scaling=scaling)
    bad = ~np.isfinite(X)
    if bad.any():
        if missing == "drop":
            keep = ~bad.any(axis=1)
            rep.rows_dropped_nan = int((~keep).sum())
            X = X[keep]
        else:
            Xm = np.where(bad, np.nan, X)
            col_mean = np.nanmean(Xm, axis=0)
            col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
            rep.rows_imputed = int(bad.any(axis=1).sum())
            X = np.where(bad, col_mean[None, :], X)
    if len(X) == 0:
        raise ValueError("no usable rows left after cleaning")
    if subsample is not None and subsample < len(X):
        idx = np.sort(np.random.default_rng(seed).choice(len(X), size=subsample, replace=False))
        X = X[idx]

    std = X.std(axis=0)
    names = columns or [f"x{i}" for i in range(X.shape[1])]
    rep.constant_columns = [names[i] for i in np.flatnonzero(std == 0)]
    if scaling == "standard":
        rep.mean, rep.scale = X.mean(axis=0), np.where(std == 0, 1.0, std)
        X = (X - rep.mean) / rep.scale
    elif scaling == "minmax":
        lo, hi = X.min(axis=0), X.max(axis=0)
        rep.mean, rep.scale = lo, np.where(hi - lo == 0, 1.0, hi - lo)
        X = (X - lo) / rep.scale
    rep.rows_out = len(X)
    return np.ascontiguousarray(X), rep


def inverse_scale(centers: np.ndarray, rep: PrepReport) -> np.ndarray:
    """Map centers computed on scaled data back to the original units."""
    if rep.scaling == "none" or rep.mean is None:
        return centers
    return centers * rep.scale + rep.mean


# --------------------------------------------------------------------------- #
# Convenience for the GUI / experiments
# --------------------------------------------------------------------------- #
def prepare(source: str = "generate", path: Optional[str] = None, n: int = 100_000, d: int = 2,
            k_true: int = 5, seed: int = 0, cluster_std: float = 1.0, scaling: str = "none",
            missing: str = "drop", subsample: Optional[int] = None, columns: Optional[List[str]] = None):
    """Load OR generate, then clean. Returns (X, PrepReport, true_labels_or_None)."""
    labels = None
    if source == "generate":
        X, labels = generate_blobs(n, d, k_true, seed, cluster_std, return_labels=True)
        names = None
    elif source == "load":
        if not path:
            raise ValueError("path is required when source='load'")
        X, names = load_dataset(path, columns=columns)
    else:
        raise ValueError("source must be 'generate' or 'load'")
    X, rep = preprocess(X, names, missing=missing, scaling=scaling, subsample=subsample, seed=seed)
    if labels is not None and len(labels) != len(X):
        labels = None
    return X, rep, labels


def save_dataset(path: str, X: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, X)
    else:
        np.savetxt(path, X, delimiter=",", header=",".join(f"x{i}" for i in range(X.shape[1])), comments="")


def dataset_info(X: np.ndarray) -> Dict[str, float]:
    return {"points": len(X), "features": X.shape[1], "size_mb": round(X.nbytes / 1048576, 2),
            "min": float(X.min()), "max": float(X.max()), "mean": float(X.mean())}
