import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import os
import sys
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "monte_carlo_badr")

INITIAL_INVESTMENT = 100_000
ASSETS = ["Stock_A", "Stock_B", "Gold"]
WEIGHTS = np.array([0.50, 0.30, 0.20])
MEAN_RETURNS = np.array([0.10, 0.07, 0.04])
VOLATILITY = np.array([0.20, 0.12, 0.06])
CORRELATION = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
COVARIANCE = np.outer(VOLATILITY, VOLATILITY) * CORRELATION


def generate_chunk_tasks(n_simulations, chunk_size, seed=42):
    if n_simulations <= 0 or chunk_size <= 0:
        raise ValueError("n_simulations and chunk_size must be greater than zero")
    n_chunks = (n_simulations + chunk_size - 1) // chunk_size
    children = np.random.SeedSequence(seed).spawn(n_chunks)
    return [(min(chunk_size, n_simulations - i * chunk_size),
             int(child.generate_state(1)[0]))
            for i, child in enumerate(children)]


def process_chunk_task(task):
    size, chunk_seed = task
    rng = np.random.default_rng(chunk_seed)
    scenarios = rng.multivariate_normal(MEAN_RETURNS, COVARIANCE, size=size)
    return scenarios @ WEIGHTS


def calculate_final_values(returns):
    return INITIAL_INVESTMENT * (1 + returns)


def calculate_risk_metrics(returns):
    p1 = np.percentile(returns, 1)
    return {
        "Average Return": float(np.mean(returns)),
        "Probability of Loss": float(np.mean(returns < 0)),
        "VaR 95%": float(-np.percentile(returns, 5)),
        "Expected Shortfall 1%": float(-np.mean(returns[returns <= p1])),
    }


def _result(mode, chunks, start, chunk_size, workers):
    returns = np.concatenate(chunks)
    metrics = calculate_risk_metrics(returns)
    return {
        "mode": mode,
        "simulations": len(returns),
        "chunk_size": chunk_size,
        "workers": workers,
        "execution_time": time.perf_counter() - start,
        "risk_metrics": metrics,
        "portfolio_returns": returns,
    }


def run_sequential(n_simulations, chunk_size, seed=42):
    start = time.perf_counter()
    tasks = generate_chunk_tasks(n_simulations, chunk_size, seed)
    chunks = [process_chunk_task(t) for t in tasks]
    return _result("Sequential", chunks, start, chunk_size, 1)


def run_multicore(n_simulations, chunk_size, seed=42, n_workers=2):
    if n_workers <= 0:
        raise ValueError("n_workers must be greater than zero")
    start = time.perf_counter()
    tasks = generate_chunk_tasks(n_simulations, chunk_size, seed)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        chunks = list(executor.map(process_chunk_task, tasks))
    return _result("Multi-core", chunks, start, chunk_size, n_workers)


def correctness_tests(quick=False):
    # (simulations, chunk_size, workers)
    cases = [(100_000, 50_000, 2),
             (100_003, 10_000, 2),   # uneven chunks
             (100_000, 10_000, 1),   # one worker
             (1_000, 500, 4),        # more workers than chunks
             (100, 100, 2)]          # very small
    if not quick:
        cases.append((10_000_000, 50_000, 2))
    for n, size, workers in cases:
        s = run_sequential(n, size)
        m = run_multicore(n, size, n_workers=workers)
        assert len(s["portfolio_returns"]) == len(m["portfolio_returns"]) == n
        assert np.array_equal(s["portfolio_returns"], m["portfolio_returns"])
        assert s["risk_metrics"] == m["risk_metrics"]
        print(f"PASS  n={n:,} chunk={size:,} workers={workers}")

    # Compare with theory (portfolio return is normally distributed)
    mu = MEAN_RETURNS @ WEIGHTS
    sigma = np.sqrt(WEIGHTS @ COVARIANCE @ WEIGHTS)
    probability_of_loss = 0.5 * (1 + math.erf(-mu / (sigma * math.sqrt(2))))
    expected = {"Average Return": mu, "Probability of Loss": probability_of_loss, "VaR 95%": 1.644854 * sigma - mu,
                "Expected Shortfall 1%": 2.665214 * sigma - mu}
    got = run_sequential(1_000_000, 50_000)["risk_metrics"]
    for name, value in expected.items():
        assert abs(got[name] - value) < 0.002, name
        print(f"PASS  {name}: simulated={got[name]:.5f} theory={value:.5f}")


def benchmark(n, size, workers, reps):
    seq, mc = [], []
    for _ in range(reps):
        seq.append(run_sequential(n, size)["execution_time"])
        mc.append(run_multicore(n, size, n_workers=workers)["execution_time"])
    s, m = float(np.mean(seq)), float(np.mean(mc))
    return {"simulations": n, "chunk_size": size, "workers": workers,
            "sequential_s": s, "sequential_std_s": float(np.std(seq, ddof=1)),
            "multicore_s": m, "multicore_std_s": float(np.std(mc, ddof=1)),
            "speedup": s / m, "efficiency": s / m / workers}


def save_csv(name, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{name}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_figure(title):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    name = title.lower().replace(" ", "_")
    plt.savefig(os.path.join(RESULTS_DIR, f"{name}.png"), dpi=150)


def print_table(title, rows):
    print(f"\n{title}")
    print("-" * len(title))
    for row in rows:
        print(" | ".join(
            f"{k}: {float(v):.4f}" if isinstance(v, float) else f"{k}: {v:,}"
            for k, v in row.items()))


def show_plot(title, x, series, xlabel, ylabel, logx=False):
    plt.figure(figsize=(7, 4))
    plt.title(title)
    for label, y in series.items():
        plt.plot(x, y, marker="o", label=label)
    if logx:
        plt.xscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_figure(title)
    plt.show()


def main():
    quick = "--quick" in sys.argv
    n = 100_000 if quick else 1_000_000
    reps = 3 if quick else 5
    cores = os.cpu_count() or 2

    correctness_tests(quick)

    sizes = [100, 1_000, 10_000, 50_000]
    rows = [benchmark(n, c, 2, reps) for c in sizes]
    print_table("Chunk Size Experiment", rows)
    save_csv("chunk_size", rows)
    show_plot("Chunk Size Experiment", sizes,
              {"Sequential": [r["sequential_s"] for r in rows],
               "Multi-core": [r["multicore_s"] for r in rows]},
              "Chunk size", "Time (s)", logx=True)

    workers = sorted({1, 2, 4, cores})
    rows = [benchmark(n, 50_000, w, reps) for w in workers]
    print_table("Workers Experiment", rows)
    save_csv("workers", rows)
    show_plot("Speedup and Efficiency", workers,
              {"Speedup": [r["speedup"] for r in rows],
               "Efficiency": [r["efficiency"] for r in rows]},
              "Workers", "Value")

    # Scalability (time) and accuracy vs number of simulations (project section 5)
    totals = [10_000, 100_000] if quick else [100_000, 1_000_000, 10_000_000]
    rows = [benchmark(t, 50_000, 2, 3) for t in totals]
    print_table("Scalability Experiment", rows)
    save_csv("scalability", rows)

    mu = MEAN_RETURNS @ WEIGHTS
    sigma = np.sqrt(WEIGHTS @ COVARIANCE @ WEIGHTS)
    true_var = 1.644854 * sigma - mu
    rows = []
    for t in totals:
        metrics = run_sequential(t, 50_000)["risk_metrics"]
        rows.append({"simulations": t, **metrics,
                     "VaR_abs_error": abs(metrics["VaR 95%"] - true_var)})
    print_table("Accuracy vs Simulations", rows)
    save_csv("accuracy", rows)

    # Basic visualization of the distribution
    res = run_sequential(n, 50_000)
    m = res["risk_metrics"]
    plt.figure(figsize=(7, 4))
    plt.hist(res["portfolio_returns"], bins=100)
    plt.axvline(0, color="black", label="Break-even")
    plt.axvline(-m["VaR 95%"], color="red", label="VaR 95%")
    plt.axvline(-m["Expected Shortfall 1%"], color="purple",
                label="Expected Shortfall 1%")
    plt.xlabel("Portfolio return")
    plt.ylabel("Scenarios")
    plt.legend()
    plt.tight_layout()
    plt.title("Distribution of Portfolio Returns")
    plt.tight_layout()
    save_figure("Distribution of Portfolio Returns")
    plt.show()
    print(f"Average final value: {calculate_final_values(res['portfolio_returns']).mean():,.2f}")
    print(f"VaR 95% in money: {m['VaR 95%'] * INITIAL_INVESTMENT:,.2f}")
    print("CPU cores:", cores)
    print("CSV files and charts saved in the results folder")


if __name__ == "__main__":
    main()
