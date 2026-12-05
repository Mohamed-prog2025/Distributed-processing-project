# Distributed Processing Final Project

One execution engine (sequential / multi-core / Dask-distributed) that runs several
algorithms — K-Means, graph BFS & degree centrality, Monte Carlo — plus monitoring,
load-balancing and scalability experiments.

## Project layout

```
engine/                  Execution engine: modes, scheduling, metrics, tasks   (Judy)
algorithms/              Algorithms that plug into the engine (base.py = the contract)
    kmeans*.py                K-Means                                          (Janna)
    graph.py, bfs.py,
    degree_centrality.py,
    graph_visualization.py    Graph, BFS, Degree Centrality                    (Mariam)
    demo_algorithms.py        Demo algorithms used by the engine tests         (Judy)
monte_carlo/             Monte Carlo: sequential + multi-core (Badr), distributed (Amir)
monitoring_scalability/  Monitoring, load balancing, scalability                (Mohammed)
experiments/             Runnable experiment / test-report scripts
tests/                   Unit tests
results/                 Saved CSV + PNG results, one folder per part
docs/                    Per-part explanations (Arabic) and notes
fault_tolerance/         Pending — Basmala Elsayed
pagerank/                Pending — Mohamed Magdy
gui/                     Pending — Tasneem
results_charts/          Pending — Basmala Nagdy
```

## Setup

```bash
pip install -r requirements.txt
pip install pytest          # only for running the tests
```

## Run (from the repository root)

```bash
# tests
python -m pytest tests monitoring_scalability -q

# engine experiments
python -m experiments.run_experiments --quick

# K-Means experiments + test report
python -m experiments.run_kmeans_experiments --quick
python -m experiments.run_kmeans_tests

# Monte Carlo
python monte_carlo/monte_carlo_badr.py
python monte_carlo/monte_carlo_amir.py --quick     # NOTE: overwrites results/monte_carlo_amir

# Monitoring / scalability (Mohammed) — run from inside its folder
cd monitoring_scalability
python run_experiments.py scalability
```

> `--quick` and full runs rewrite the files in `results/`. Commit or copy results you want to keep first.

## Team

| Folder / part | Owner | Status |
|---|---|---|
| `engine/`, `algorithms/demo_algorithms.py` | Judy | Uploaded |
| `fault_tolerance/` | Basmala Elsayed | Pending |
| `monitoring_scalability/` | Mohammed | Uploaded |
| `monte_carlo/monte_carlo_badr.py` | Badr | Uploaded |
| `monte_carlo/monte_carlo_amir.py` | Amir | Uploaded |
| `algorithms/` graph files | Mariam | Uploaded |
| `pagerank/` | Mohamed Magdy | Pending |
| `algorithms/kmeans*.py` | Janna | Uploaded |
| `results_charts/` | Basmala Nagdy | Uploaded |
| `gui/` | Tasneem | Pending |
