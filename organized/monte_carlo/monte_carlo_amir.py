"""
monte_carlo_amir.py
===================
AMIR's part of the project: Monte Carlo - Distributed (Dask).

Colour code used everywhere in this file, in the printed output, in the CSV
files and in the charts:
    [BADR] = Badr's work (Sequential, Multi-core).  We only IMPORT it. Not changed.
    [AMIR] = Amir's work (Distributed with Dask, experiments, comparison).

Amir's 5 tasks and where they are in this file:
    Task 1  Monte Carlo Distributed ......... Section 2  (run_distributed)
    Task 2  Integration ..................... Section 3  (run_simulation)
    Task 3  Performance Testing ............. Section 4  (time, speedup, efficiency, memory, utilization)
    Task 4  Chunk Size Experiment (Dask) .... Section 5  (run_experiments)
    Task 5  Compare with other modes ........ Section 6  (tables + charts)

How to run (from inside the MonteCarlo_Amir folder):
    python monte_carlo_amir.py --quick     <- small and fast, use it first
    python monte_carlo_amir.py             <- full experiments (takes several minutes)
    python monte_carlo_amir.py --mode distributed --sims 1000000 --chunk 50000 --workers 4
"""

import argparse
import contextlib
import csv
import os
import sys
import threading
import time

import numpy as np
import psutil
import matplotlib
matplotlib.use("Agg")                      # charts are saved as PNG files (no pop-up window)
import matplotlib.pyplot as plt
from dask.distributed import Client, LocalCluster, get_worker

# ----------------------------------------------------------------------------
# Section 1: [BADR] imports - we reuse Badr's code, we do NOT copy or edit it.
# This guarantees the SAME maths in all three modes, so the comparison is fair.
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
BADR_FOLDER = HERE   # Badr's file lives in the same folder (monte_carlo/)
sys.path.insert(0, BADR_FOLDER)
# The Dask workers are separate processes, they must also find Badr's file:
os.environ["PYTHONPATH"] = BADR_FOLDER + os.pathsep + os.environ.get("PYTHONPATH", "")

from monte_carlo_badr import (            # [BADR]
    generate_chunk_tasks,                  # [BADR] splits N simulations into chunk tasks
    process_chunk_task,                    # [BADR] runs ONE chunk (the Monte Carlo maths)
    _result,                               # [BADR] joins chunks + calculates risk metrics + time
    run_sequential,                        # [BADR] Mode 1
    run_multicore,                         # [BADR] Mode 2
    benchmark,                             # [BADR] times Sequential and Multi-core
)

RESULTS_FOLDER = os.path.join(HERE, "..", "results", "monte_carlo_amir")
STARTUP_TIMES = []                         # [AMIR] time to start each Dask cluster


# ----------------------------------------------------------------------------
# Section 2: [AMIR] Task 1 - Monte Carlo Distributed with Dask
# ----------------------------------------------------------------------------
def timed_chunk_task(task):
    """[AMIR] Runs on a Dask worker.
    It calls Badr's process_chunk_task (same maths) and also records
    which worker ran it and how many seconds it took (for worker utilization)."""
    start = time.perf_counter()
    returns = process_chunk_task(task)                 # [BADR] the real calculation
    seconds = time.perf_counter() - start
    return returns, str(get_worker().name), seconds


def run_distributed(client, n_simulations, chunk_size, seed=42, n_workers=2):
    """[AMIR] Mode 3: send every chunk as a task to the Dask workers.
    Same steps as Badr's run_multicore, only the executor is different."""
    start = time.perf_counter()

    # 1) split the work into chunk tasks (Badr's function, same seeds => same numbers)
    tasks = generate_chunk_tasks(n_simulations, chunk_size, seed)

    # 2) send all tasks to the Dask scheduler, it gives them to free workers
    #    pure=False = "always really run it, never reuse an old result"
    futures = client.map(timed_chunk_task, tasks, pure=False)

    # 3) wait and collect the results (client.map keeps the original order)
    outputs = client.gather(futures)
    parallel_time = time.perf_counter() - start

    # 4) Badr's _result joins the chunks and calculates the risk metrics
    chunks = [out[0] for out in outputs]
    result = _result("Distributed", chunks, start, chunk_size, n_workers)

    # 5) worker statistics: how busy was each worker?
    busy_seconds, tasks_done = {}, {}
    for _, worker_name, seconds in outputs:
        busy_seconds[worker_name] = busy_seconds.get(worker_name, 0) + seconds
        tasks_done[worker_name] = tasks_done.get(worker_name, 0) + 1
    result["tasks_per_worker"] = tasks_done
    result["worker_utilization"] = sum(busy_seconds.values()) / (n_workers * parallel_time)
    return result


@contextlib.contextmanager
def dask_cluster(n_workers):
    """[AMIR] Starts a Dask cluster (scheduler + workers) on this computer.
    One thread per worker, so 1 worker = 1 process, like Multi-core."""
    start = time.perf_counter()
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True)
    client = Client(cluster)
    client.wait_for_workers(n_workers)
    run_distributed(client, 1_000, 100, n_workers=n_workers)   # warm-up (workers import numpy etc.)
    startup = time.perf_counter() - start
    STARTUP_TIMES.append({"workers": n_workers, "startup_s": startup})
    print(f"[AMIR] Dask cluster with {n_workers} worker(s) started in {startup:.2f}s")
    try:
        yield client
    finally:
        client.close()
        cluster.close()


# ----------------------------------------------------------------------------
# Section 3: [AMIR] Task 2 - Integration (one function, three modes)
# ----------------------------------------------------------------------------
def run_simulation(mode, n_simulations, chunk_size, seed=42, n_workers=2, client=None):
    """[AMIR] The user chooses the mode, the system runs it and returns the results.
    mode = "sequential" | "multicore" | "distributed"
    Every mode returns the same dictionary (mode, simulations, execution_time,
    risk_metrics, portfolio_returns, ...), so the GUI can treat them the same way."""
    mode = mode.lower()
    if mode == "sequential":
        return run_sequential(n_simulations, chunk_size, seed)                  # [BADR]
    if mode == "multicore":
        return run_multicore(n_simulations, chunk_size, seed, n_workers)        # [BADR]
    if mode == "distributed":
        if client is not None:                                                  # [AMIR]
            return run_distributed(client, n_simulations, chunk_size, seed, n_workers)
        with dask_cluster(n_workers) as temporary_client:
            return run_distributed(temporary_client, n_simulations, chunk_size, seed, n_workers)
    raise ValueError("mode must be sequential, multicore or distributed")


# ----------------------------------------------------------------------------
# Section 4: [AMIR] Task 3 - Performance Testing tools
# (execution time comes from the results, speedup/efficiency are calculated in
#  combine_rows, memory and worker utilization are measured here)
# ----------------------------------------------------------------------------
class MemoryMonitor:
    """[AMIR] Measures the PEAK memory (MB) of this program + all its child
    processes (multi-core processes or Dask workers) while the code inside
    'with MemoryMonitor():' is running."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.peak = 0.0

    def _total_mb(self):
        me = psutil.Process()
        total = 0
        for process in [me] + me.children(recursive=True):
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total / 1024 ** 2

    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._total_mb())
            time.sleep(self.interval)

    def __enter__(self):
        self._stop = threading.Event()
        self.peak = self._total_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._total_mb())


def badr_measurements(n, size, workers, reps):
    """[BADR] times + [AMIR] memory, for Sequential and Multi-core.
    These run BEFORE any Dask cluster exists, so the memory numbers are clean."""
    row = benchmark(n, size, workers, reps)                      # [BADR] his function, untouched
    with MemoryMonitor() as monitor:                             # [AMIR]
        run_sequential(n, size)
    row["memory_sequential_mb"] = monitor.peak
    with MemoryMonitor() as monitor:
        run_multicore(n, size, n_workers=workers)
    row["memory_multicore_mb"] = monitor.peak
    return row


def amir_measurements(client, n, size, workers, reps):
    """[AMIR] time (mean of reps), memory and worker utilization for Distributed."""
    times, utilizations = [], []
    for _ in range(reps):                                        # timing runs: no monitor, fair
        result = run_distributed(client, n, size, n_workers=workers)
        times.append(result["execution_time"])
        utilizations.append(result["worker_utilization"])
    with MemoryMonitor() as monitor:                             # one extra run for memory
        run_distributed(client, n, size, n_workers=workers)
    return {"distributed_s": float(np.mean(times)),
            "distributed_std_s": float(np.std(times, ddof=1)) if reps > 1 else 0.0,
            "memory_distributed_mb": monitor.peak,
            "worker_utilization": float(np.mean(utilizations))}


def combine_rows(badr_row, amir_row):
    """[AMIR] One row = one experiment setting with the three modes side by side.
    Speedup    = Sequential time / mode time
    Efficiency = Speedup / number of workers"""
    seq, multi, dist = badr_row["sequential_s"], badr_row["multicore_s"], amir_row["distributed_s"]
    workers = badr_row["workers"]
    times = {"Sequential": seq, "Multi-core": multi, "Distributed": dist}
    return {
        "simulations": badr_row["simulations"],
        "chunk_size": badr_row["chunk_size"],
        "workers": workers,
        "sequential_badr_s": seq,
        "sequential_badr_std_s": badr_row["sequential_std_s"],
        "multicore_badr_s": multi,
        "multicore_badr_std_s": badr_row["multicore_std_s"],
        "distributed_amir_s": dist,
        "distributed_amir_std_s": amir_row["distributed_std_s"],
        "speedup_multicore_badr": seq / multi,
        "speedup_distributed_amir": seq / dist,
        "efficiency_multicore_badr": seq / multi / workers,
        "efficiency_distributed_amir": seq / dist / workers,
        "memory_sequential_badr_mb": badr_row["memory_sequential_mb"],
        "memory_multicore_badr_mb": badr_row["memory_multicore_mb"],
        "memory_distributed_amir_mb": amir_row["memory_distributed_mb"],
        "worker_utilization_amir": amir_row["worker_utilization"],
        "fastest": min(times, key=times.get),
    }


# ----------------------------------------------------------------------------
# Correctness: Distributed must give EXACTLY the same numbers as Sequential
# (same style as Badr's correctness_tests)
# ----------------------------------------------------------------------------
def correctness_tests_distributed(quick=False):
    """[AMIR] Distributed vs Sequential: same returns, same risk metrics."""
    cases = [(100_000, 50_000, 2),
             (100_003, 10_000, 2),    # uneven chunks
             (100_000, 10_000, 1),    # one worker
             (1_000, 500, 4),         # more workers than chunks
             (100, 100, 2)]           # very small
    if not quick:
        cases.append((10_000_000, 50_000, 2))
    for n, size, workers in cases:
        sequential = run_sequential(n, size)                                  # [BADR]
        with dask_cluster(workers) as client:
            distributed = run_distributed(client, n, size, n_workers=workers) # [AMIR]
        assert len(distributed["portfolio_returns"]) == n
        assert np.array_equal(sequential["portfolio_returns"], distributed["portfolio_returns"])
        assert sequential["risk_metrics"] == distributed["risk_metrics"]
        print(f"PASS  [AMIR] Distributed == Sequential  n={n:,} chunk={size:,} workers={workers}")


# ----------------------------------------------------------------------------
# Section 5: [AMIR] Task 4 - the experiments (Chunk size, Workers, Scalability)
# Same settings as Badr's experiments, so every row can be compared.
# ----------------------------------------------------------------------------
def run_experiments(quick=False):
    n = 100_000 if quick else 1_000_000
    reps = 3 if quick else 5
    cores = os.cpu_count() or 2
    chunk_sizes = [100, 1_000, 10_000, 50_000]
    worker_counts = sorted({1, 2, 4, cores})
    totals = [10_000, 100_000] if quick else [100_000, 1_000_000, 10_000_000]

    # ---- Phase A: [BADR] modes (+ memory). No Dask cluster is running yet.
    print("\nPhase A: running [BADR] Sequential and Multi-core ...")
    chunk_badr = [badr_measurements(n, c, 2, reps) for c in chunk_sizes]
    worker_badr = [badr_measurements(n, 50_000, w, reps) for w in worker_counts]
    scale_badr = [badr_measurements(t, 50_000, 2, 3) for t in totals]

    # ---- Phase B: [AMIR] Distributed
    print("\nPhase B: running [AMIR] Distributed (Dask) ...")
    with dask_cluster(2) as client:
        chunk_amir = [amir_measurements(client, n, c, 2, reps) for c in chunk_sizes]
        scale_amir = [amir_measurements(client, t, 50_000, 2, 3) for t in totals]
    worker_amir = []
    for w in worker_counts:
        with dask_cluster(w) as client:
            worker_amir.append(amir_measurements(client, n, 50_000, w, reps))

    # ---- Phase C: put the three modes side by side
    return {
        "chunk_size": [combine_rows(b, a) for b, a in zip(chunk_badr, chunk_amir)],
        "workers": [combine_rows(b, a) for b, a in zip(worker_badr, worker_amir)],
        "scalability": [combine_rows(b, a) for b, a in zip(scale_badr, scale_amir)],
    }


# ----------------------------------------------------------------------------
# Section 6: [AMIR] Task 5 - tables, CSV files, charts, short conclusions
# ----------------------------------------------------------------------------
def save_csv(name, rows):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    with open(os.path.join(RESULTS_FOLDER, f"{name}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_chart(name):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, f"{name}.png"), dpi=150)
    plt.close()


def print_rows(title, rows, columns):
    print(f"\n{title}")
    print("-" * len(title))
    print(" | ".join(columns))
    for row in rows:
        print(" | ".join(f"{row[c]:.4f}" if isinstance(row[c], float) else f"{row[c]:,}"
                         if isinstance(row[c], int) else str(row[c]) for c in columns))


def comparison_table(base_row):
    """[AMIR] The final table: Metric x Mode (for the main experiment setting)."""
    return [
        {"Metric": "Execution Time (s)", "Sequential (Badr)": base_row["sequential_badr_s"],
         "Multi-core (Badr)": base_row["multicore_badr_s"],
         "Distributed (Amir)": base_row["distributed_amir_s"]},
        {"Metric": "Speedup", "Sequential (Badr)": 1.0,
         "Multi-core (Badr)": base_row["speedup_multicore_badr"],
         "Distributed (Amir)": base_row["speedup_distributed_amir"]},
        {"Metric": "Efficiency", "Sequential (Badr)": 1.0,
         "Multi-core (Badr)": base_row["efficiency_multicore_badr"],
         "Distributed (Amir)": base_row["efficiency_distributed_amir"]},
        {"Metric": "Peak Memory (MB)", "Sequential (Badr)": base_row["memory_sequential_badr_mb"],
         "Multi-core (Badr)": base_row["memory_multicore_badr_mb"],
         "Distributed (Amir)": base_row["memory_distributed_amir_mb"]},
        {"Metric": "Worker Utilization", "Sequential (Badr)": "-", "Multi-core (Badr)": "-",
         "Distributed (Amir)": base_row["worker_utilization_amir"]},
    ]


def make_charts(results):
    chunk, workers, scale = results["chunk_size"], results["workers"], results["scalability"]
    labels = {"sequential_badr_s": "Sequential (Badr)", "multicore_badr_s": "Multi-core (Badr)",
              "distributed_amir_s": "Distributed (Amir)"}

    # 1) chunk size effect on time
    plt.figure(figsize=(7, 4))
    for key, label in labels.items():
        plt.plot([r["chunk_size"] for r in chunk], [r[key] for r in chunk], marker="o", label=label)
    plt.xscale("log"); plt.yscale("log")
    plt.title("Chunk Size Experiment - all modes"); plt.xlabel("Chunk size")
    plt.ylabel("Time (s, log scale)"); plt.grid(True, alpha=0.3); plt.legend()
    save_chart("chunk_size_comparison")

    # 2) speedup and efficiency vs workers
    plt.figure(figsize=(10, 4))
    for i, (metric, title) in enumerate([("speedup", "Speedup"), ("efficiency", "Efficiency")]):
        plt.subplot(1, 2, i + 1)
        x = [r["workers"] for r in workers]
        plt.plot(x, [r[f"{metric}_multicore_badr"] for r in workers], marker="o", label="Multi-core (Badr)")
        plt.plot(x, [r[f"{metric}_distributed_amir"] for r in workers], marker="o", label="Distributed (Amir)")
        plt.title(f"{title} vs Workers"); plt.xlabel("Workers"); plt.ylabel(title)
        plt.grid(True, alpha=0.3); plt.legend()
    save_chart("speedup_efficiency_comparison")

    # 3) scalability: time vs number of simulations
    plt.figure(figsize=(7, 4))
    for key, label in labels.items():
        plt.plot([r["simulations"] for r in scale], [r[key] for r in scale], marker="o", label=label)
    plt.xscale("log"); plt.yscale("log")
    plt.title("Scalability - all modes"); plt.xlabel("Simulations")
    plt.ylabel("Time (s, log scale)"); plt.grid(True, alpha=0.3); plt.legend()
    save_chart("scalability_comparison")

    # 4) memory of the three modes (main experiment, 2 workers)
    base = [r for r in workers if r["workers"] == 2][0]
    plt.figure(figsize=(6, 4))
    plt.bar(["Sequential\n(Badr)", "Multi-core\n(Badr)", "Distributed\n(Amir)"],
            [base["memory_sequential_badr_mb"], base["memory_multicore_badr_mb"],
             base["memory_distributed_amir_mb"]], color=["tab:blue", "tab:orange", "tab:green"])
    plt.title("Peak Memory (program + child processes)"); plt.ylabel("MB")
    save_chart("memory_comparison")

    # 5) worker utilization of Distributed
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.bar([str(r["workers"]) for r in workers], [r["worker_utilization_amir"] for r in workers], color="tab:green")
    plt.title("Worker Utilization vs Workers (Amir)"); plt.xlabel("Workers"); plt.ylabel("Utilization (0-1)")
    plt.subplot(1, 2, 2)
    plt.bar([str(r["chunk_size"]) for r in chunk], [r["worker_utilization_amir"] for r in chunk], color="tab:green")
    plt.title("Worker Utilization vs Chunk Size (Amir)"); plt.xlabel("Chunk size"); plt.ylabel("Utilization (0-1)")
    save_chart("worker_utilization")


def print_conclusions(results):
    """[AMIR] Short automatic answers to the questions of Task 5."""
    chunk, workers, scale = results["chunk_size"], results["workers"], results["scalability"]
    print("\nConclusions (from the numbers above)")
    print("------------------------------------")
    for key, name in [("multicore_badr_s", "Multi-core (Badr)"), ("distributed_amir_s", "Distributed (Amir)")]:
        best_chunk = min(chunk, key=lambda r: r[key])["chunk_size"]
        best_workers = min(workers, key=lambda r: r[key])["workers"]
        print(f"{name}: best chunk size = {best_chunk:,}, best number of workers = {best_workers}")
    for row in scale:
        print(f"{row['simulations']:,} simulations -> fastest mode: {row['fastest']}")
    wins = [r["simulations"] for r in scale if r["distributed_amir_s"] < r["sequential_badr_s"]]
    if wins:
        print(f"Distributed beats Sequential starting from {min(wins):,} simulations")
    else:
        print("Distributed did not beat Sequential in the tested sizes (overhead is bigger than the gain)")
    if STARTUP_TIMES:
        average = np.mean([s["startup_s"] for s in STARTUP_TIMES])
        print(f"Dask cluster start-up costs about {average:.1f}s (paid once, NOT inside the timings)")


def report(results):
    base = [r for r in results["workers"] if r["workers"] == 2][0]
    table = comparison_table(base)
    print(f"\nFinal comparison ({base['simulations']:,} simulations, chunk {base['chunk_size']:,}, 2 workers)")
    print("-" * 70)
    for row in table:
        print(" | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()))

    columns = ["simulations", "chunk_size", "workers", "sequential_badr_s", "multicore_badr_s",
               "distributed_amir_s", "speedup_distributed_amir", "fastest"]
    print_rows("Chunk Size Experiment (all modes)", results["chunk_size"], columns)
    print_rows("Workers Experiment (all modes)", results["workers"], columns)
    print_rows("Scalability Experiment (all modes)", results["scalability"], columns)

    save_csv("comparison_table", table)
    save_csv("chunk_size_all_modes", results["chunk_size"])
    save_csv("workers_all_modes", results["workers"])
    save_csv("scalability_all_modes", results["scalability"])
    save_csv("cluster_startup", STARTUP_TIMES)
    make_charts(results)
    print_conclusions(results)
    print(f"\nCSV files and charts saved in: {RESULTS_FOLDER}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Monte Carlo - Distributed (Amir)")
    parser.add_argument("--quick", action="store_true", help="small fast version of everything")
    parser.add_argument("--mode", choices=["sequential", "multicore", "distributed"],
                        help="run ONE simulation in the chosen mode (integration demo)")
    parser.add_argument("--sims", type=int, default=1_000_000)
    parser.add_argument("--chunk", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.mode:                                   # single run through the integration function
        result = run_simulation(args.mode, args.sims, args.chunk, n_workers=args.workers)
        print(f"Mode: {result['mode']}  simulations: {result['simulations']:,}  "
              f"time: {result['execution_time']:.3f}s")
        for name, value in result["risk_metrics"].items():
            print(f"  {name}: {value:.5f}")
        return

    correctness_tests_distributed(args.quick)       # 1) is it correct?
    results = run_experiments(args.quick)           # 2) experiments
    report(results)                                 # 3) comparison, CSV, charts


if __name__ == "__main__":
    main()
