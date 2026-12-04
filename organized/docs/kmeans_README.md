# Problem 1 – K-Means clustering (Ganna's part)

K-Means written from scratch (NumPy only) on top of the team's Execution Engine.
The same `KMeans` class runs in **Sequential**, **Multi-core** and **Distributed (Dask)** mode.

## Install & run
```bash
pip install -r requirements.txt

python -m unittest tests.test_kmeans -v      # correctness tests (Dask tests auto-skip if dask is missing)
python run_kmeans_tests.py                   # same tests + PASS/FAIL table -> results/kmeans/kmeans_tests.(csv|md)
python run_kmeans_experiments.py --quick     # 1-2 min sanity run
python run_kmeans_experiments.py             # full run: 10k / 100k / 1M points, K = 3,5,8
```
On Windows every script already has the required `if __name__ == "__main__":` guard.

## What was added (new files only – nothing existing was modified)

| Task                              | File                                      |
|-----------------------------------|-------------------------------------------|
| K-Means sequential / multi-core / distributed | `algorithms/kmeans.py`        |
| Dataset preparation & preprocessing | `algorithms/kmeans_data.py`             |
| Cluster visualization             | `algorithms/kmeans_viz.py`                |
| Correctness testing               | `tests/test_kmeans.py`, `run_kmeans_tests.py` |
| Performance testing               | `run_kmeans_experiments.py`               |
| Dependencies                      | `requirements.txt` (new, project root)    |

## How the three modes work
`algorithms/kmeans.py` implements the engine contract (`algorithms/base.py`), so the *engine* provides the three modes:

| Step | Where | What |
|------|-------|------|
| `init_state` | main | K initial centers (k-means++ or random, seeded) – or `initial_centers=` given by the caller. **Identical for all modes.** |
| `split` | main | cut the points into chunks of `chunk_size` (last chunk may be smaller) |
| `process_chunk` | workers (processes / Dask workers) | nearest center of each point → returns only `(count[K], sum[K,d], inertia)` |
| `update` | main | add the partial sums → new centers; converged when max center shift ≤ `tol` |

* Sequential: engine runs all chunks in the main process (the reference result).
* Multi-core: `ProcessPoolExecutor`. Distributed: Dask `LocalCluster`.
* Partials are combined in task order → with the same chunk size the three modes give **bit-identical** centers.
* Empty cluster → the center stays where it was (same rule in every mode).

Using it from code / the GUI:
```python
from engine import ExecutionEngine
from algorithms.kmeans import KMeans, init_centers
from algorithms.kmeans_data import prepare

X, report, _ = prepare("generate", n=1_000_000, d=2, k_true=5, seed=1, scaling="standard")
# or: prepare("load", path="my_data.csv")
c0   = init_centers(X, k=5, seed=2)                       # same start for all modes
algo = KMeans(k=5, tol=1e-4, max_iter=100, initial_centers=c0)
out  = ExecutionEngine().run(algo, X, mode="distributed", n_workers=4, chunk_size=50_000)
out.result["centers"], out.result["inertia"], out.metrics.iterations, out.metrics.total_time
```

## Dataset preparation (`kmeans_data.py`)
`generate_blobs` (seeded synthetic clusters, up to 1M+ points) · `load_dataset` (CSV/TSV/NPY/NPZ, text columns dropped) ·
`preprocess` (drop or mean-impute NaN/inf, z-score or min-max scaling, constant-column warning, seeded subsample) ·
`inverse_scale` (centers back to original units) · `prepare` (load-or-generate in one call, for the GUI).

## Correctness tests (project section 8) – `tests/test_kmeans.py`
Same final centers + same iteration count in all modes · all 5 scheduling strategies · match scikit-learn from the same
initial centers (centers, labels, inertia) · chunk size that does not divide N (no point lost/duplicated) ·
1 worker · more workers than chunks · tiny datasets (12 points, K = N, 1 point) · 1,000,000 points (`KMEANS_LARGE=1`) ·
empty cluster · identical points · deterministic init · fault tolerance (failed task retried, worker killed → result still
correct; Dask crash test runs only when Dask is installed) · Stop button · 9 dataset-preparation tests.

## Performance experiments – `run_kmeans_experiments.py` → `results/kmeans/`
| Id | Question | Output |
|----|----------|--------|
| K1 | time, quality (inertia), iterations for N × K × mode | `k1_time_quality.csv`, `k1_execution_time.png` (chart 1), `k1_quality_iterations.png` |
| K2 | speedup S(n), efficiency E(n), scalability | `k2_scalability.csv`, `k2_speedup_efficiency.png` (chart 2), `k2_worker_timeline.png` (chart 4) |
| K3 | chunk size 100 / 1k / 10k / 50k | `k3_chunk_size.csv`, `k3_chunk_size.png` (chart 3) |
| K4 | communication overhead, Dask scatter on/off | `k4_communication.csv`, `k4_communication.png` |
| K5 | cluster visualization | `k5_clusters*.png`, `k5_convergence.png`, `k5_center_trajectories.png`, `k5_mode_comparison.png`, `k5_elbow.png` |

Every CSV row also contains peak RAM, overhead %, worker utilization, load imbalance and a `same_as_sequential` check.
Visualization functions in `kmeans_viz.py` return matplotlib `Figure`s, so the GUI can embed them directly.

## Notes for the report
* Speedup < 1 on small data is expected: each iteration ships the chunks to the workers (pickling) and the work per
  point is tiny. Speedup appears for large N and large K·d, and with Dask scatter (K4).
* K-Means is **iterative**: iteration i+1 needs the centers of iteration i, so the iterations cannot run in parallel –
  only the work *inside* one iteration. This is the part that cannot be parallelized (Amdahl).
* The experiments were NOT executed with Dask in the authoring sandbox (Dask not installed) – run them on your machine
  and take the numbers for the report from your own `results/kmeans/` folder.
