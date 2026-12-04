"""Scalability experiment: speedup, efficiency, overhead, memory and balance."""
from statistics import mean

from backends import open_backend
from load_balancing import balance_summary


def measure(backend, func, tasks, strategy, reps, expected=None):
    """Repeats a run and averages it. Checks that no task is lost or changed.

    One extra warm-up run comes first and is not counted.
    """
    runs = []
    for rep in range(reps + 1):
        results, wall, monitor = backend.run(func, tasks, strategy)
        if len(results) != len(tasks):
            raise RuntimeError(f"{len(monitor.failures)} failed: {monitor.failures[:3]}")
        if expected is not None and results != expected:
            raise AssertionError(f"{backend.mode}: results differ from sequential")
        if rep == 0:
            continue
        summary = balance_summary(monitor.records, wall, backend.n_workers)
        runs.append({"time_s": wall, "peak_ram_mb": monitor.peak_ram_mb, **summary})
    average = {k: mean(r[k] for r in runs) for k in runs[0]}
    average["time_min_s"] = min(r["time_s"] for r in runs)
    average["time_max_s"] = max(r["time_s"] for r in runs)
    return average, results, monitor


def scalability_experiment(func, make_tasks, sizes, worker_counts,
                           modes=("multicore", "dask"), reps=3, strategy="auto", log=print):
    """make_tasks(size) must return the same task list every time for a given size."""
    rows = []
    for size in sizes:
        tasks = make_tasks(size)
        with open_backend("sequential") as backend:
            base, expected, _ = measure(backend, func, tasks, "auto", reps)
        t1 = base["time_s"]
        rows.append(_row(size, "sequential", 1, base, t1))
        log(f"size={size:>10,}  sequential        {t1:.3f}s")
        for mode in modes:
            for n in worker_counts:
                with open_backend(mode, n, strategy) as backend:
                    avg, _, _ = measure(backend, func, tasks, strategy, reps, expected)
                rows.append(_row(size, mode, n, avg, t1))
                log(f"size={size:>10,}  {mode:<9} n={n:<3} {avg['time_s']:.3f}s  "
                    f"S={rows[-1]['speedup']:.2f}  E={rows[-1]['efficiency']:.2f}  "
                    f"(min {avg['time_min_s']:.3f}, max {avg['time_max_s']:.3f})")
    return rows


def _row(size, mode, n, avg, t1):
    speedup = t1 / avg["time_s"]
    return {
        "size": size, "mode": mode, "workers": n, **avg,
        "speedup": speedup, "efficiency": speedup / n,
        # estimate: time outside the busiest worker's computation
        # (sending tasks, scheduling, collecting results)
        "overhead_s": max(avg["time_s"] - avg["max_busy_s"], 0.0),
    }
