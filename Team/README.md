# Distributed Processing Final Project

## What is in this repository

- **`0_...` to `9_...` (member folders)** — each member's work exactly as submitted. Use them to see **who did what** (for the discussion). They are not meant to be run directly. See `OWNERS.md`.
- **`organized/`** — the same code arranged as one runnable project (shared `engine/` and `algorithms/` packages, tests, results). **Run everything from here.**

## How to run (in this order)

```bash
pip install -r requirements.txt
pip install pytest
cd organized

# 1. check everything works
python -m pytest tests monitoring_scalability -q

# 2. execution engine experiments (Judy)
python -m experiments.run_experiments --quick

# 3. K-Means (Janna)
python -m experiments.run_kmeans_tests
python -m experiments.run_kmeans_experiments --quick

# 4. Monte Carlo: Badr (sequential + multi-core), then Amir (distributed)
python monte_carlo/monte_carlo_badr.py
python monte_carlo/monte_carlo_amir.py --quick

# 5. Monitoring / scalability (Mohammed) - run from inside its folder
cd monitoring_scalability
python run_experiments.py scalability
```

Runs rewrite files in `organized/results/`; copy results you want to keep first.
