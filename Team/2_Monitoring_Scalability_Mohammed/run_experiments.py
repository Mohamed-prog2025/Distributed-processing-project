"""Command line entry point for the three experiments.

  python run_experiments.py scalability
  python run_experiments.py balance --mode dask --workers 4
  python run_experiments.py failure --workers 4          (Dask only)
"""
import argparse
import os

# one math thread per process, otherwise NumPy threads distort the speedup
os.environ.setdefault("OMP_NUM_THREADS", "1")
import platform
import threading
import time

import psutil

import plots
from backends import open_backend
from demo_workload import simulate, split_even, split_skewed, tasks_from_sizes
from load_balancing import worker_stats
from monitoring import write_csv
from scalability import measure, scalability_experiment


def save_machine_info(out):
    write_csv(os.path.join(out, "machine.csv"), [{
        "os": platform.platform(), "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version()}])


def run_scalability(a):
    rows = scalability_experiment(
        simulate, lambda n: tasks_from_sizes(split_even(n, a.chunk)),
        a.sizes, a.worker_list, a.modes, a.reps)
    write_csv(os.path.join(a.out, "scalability.csv"), rows)
    plots.save(plots.scalability_figure(rows), os.path.join(a.out, "scalability.png"))


def run_balance(a):
    tasks = tasks_from_sizes(split_skewed(a.size, a.workers * 4))
    with open_backend("sequential") as b:
        _, expected, _ = measure(b, simulate, tasks, "auto", 1)
    rows = []
    for label, strategy in (("before", "contiguous"), ("after", "lpt")):
        with open_backend(a.mode, a.workers, strategy) as b:
            avg, _, mon = measure(b, simulate, tasks, strategy, a.reps, expected)
        rows.append({"case": label, "strategy": strategy, **avg})
        print(f"{label:<6} {strategy:<10} time={avg['time_s']:.3f}s "
              f"imbalance={avg['imbalance']:.2f} utilization={avg['utilization']:.2f}")
        mon.export_csv(a.out, f"{label}_")
        write_csv(os.path.join(a.out, f"{label}_per_worker.csv"),
                  worker_stats(mon.records, mon.wall_time, a.workers))
        plots.save(plots.timeline_figure(mon, f"{label}: {strategy}"),
                   os.path.join(a.out, f"{label}_timeline.png"))
    write_csv(os.path.join(a.out, "load_balancing.csv"), rows)


def kill_one_worker(client, delay):
    """Test helper: hard-kills one Dask worker process after `delay` seconds."""
    time.sleep(delay)
    address, pid = sorted(client.run(os.getpid).items())[0]
    print(f"killing worker {address} (pid {pid})")
    psutil.Process(pid).kill()


def run_failure(a):
    tasks = tasks_from_sizes(split_even(a.size, a.chunk))
    with open_backend("sequential") as b:
        expected, _, _ = b.run(simulate, tasks)
    with open_backend("dask", a.workers, dashboard_address=":8787") as b:
        print("dashboard:", b.client.dashboard_link)
        killer = threading.Thread(target=kill_one_worker, args=(b.client, a.kill_after))
        killer.start()
        results, wall, mon = b.run(simulate, tasks, "auto")
        killer.join()
        moved = mon.rescheduled_tasks(b.last_run_prefix)
    lost = [e for e in mon.events if e["event"] == "worker_lost"]
    print(f"time={wall:.2f}s  workers lost={len(lost)}  rescheduled={len(moved)}  "
          f"failed={len(mon.failures)}  correct={results == expected}")
    if not lost:
        print("No failure seen: increase --size or decrease --kill-after.")
    mon.export_csv(a.out, "failure_")
    if moved:
        write_csv(os.path.join(a.out, "failure_rescheduled.csv"), moved)
    plots.save(plots.timeline_figure(mon, "Worker failure and recovery"),
               os.path.join(a.out, "failure_timeline.png"))


def main():
    cores = os.cpu_count()
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["scalability", "balance", "failure"])
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=min(4, cores))
    p.add_argument("--worker-list", type=int, nargs="+",
                   default=sorted({1, 2, 4, cores}))
    p.add_argument("--modes", nargs="+", default=["multicore", "dask"],
                   choices=["multicore", "dask"])
    p.add_argument("--mode", default="dask", choices=["multicore", "dask"])
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[100_000, 1_000_000, 10_000_000])
    p.add_argument("--size", type=int, help="balance / failure experiments")
    p.add_argument("--chunk", type=int, help="scalability / failure experiments")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--kill-after", type=float, default=1.0)
    a = p.parse_args()
    # the failure run must last long enough for a worker to die in the middle
    failure = a.experiment == "failure"
    a.size = a.size or (200_000_000 if failure else 10_000_000)
    a.chunk = a.chunk or (1_000_000 if failure else 50_000)
    os.makedirs(a.out, exist_ok=True)
    save_machine_info(a.out)
    {"scalability": run_scalability, "balance": run_balance, "failure": run_failure}[a.experiment](a)


if __name__ == "__main__":   # required for multiprocessing and Dask on Windows
    main()
