"""
Runs the experiments that belong to the Execution Engine part of the report:

  E1  Execution modes + scalability   : sequential vs multiprocessing vs Dask,
                                        different numbers of workers
                                        -> time, speedup, efficiency
  E2  Task scheduling                 : static / static_rr / static_lpt /
                                        dynamic / dynamic_lpt on a skewed workload
                                        -> time, load imbalance, worker utilization
  E3  Chunk-size optimisation         : 100 / 1,000 / 10,000 / 50,000 points per chunk
                                        -> time, overhead, payload, tasks, RAM

Usage (from the project root):
    python -m experiments.run_experiments                # full run
    python -m experiments.run_experiments --quick        # small/fast run (sanity check)
    python -m experiments.run_experiments --workers 1,2,4,8 --reps 5

Outputs go to ./results : CSV files, PNG charts and one JSON per run.
(On Windows the `if __name__ == "__main__":` guard below is REQUIRED.)
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms.demo_algorithms import DistanceAssign, MonteCarloPi, UnevenWorkload, make_blobs
from engine import ExecutionEngine, efficiency, speedup


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def median(xs):
    return statistics.median(xs)


def summarize(runs):
    """Median of the numeric metrics over the repetitions."""
    m = [r.metrics for r in runs]
    base = m[0].flat()
    out = dict(base)
    for k in ("total_time", "parallel_time", "split_time", "combine_time", "prepare_time",
              "avg_worker_utilization_pct", "load_imbalance", "overhead_pct", "overhead_time",
              "avg_cpu_percent", "peak_mem_mb", "avg_mem_mb", "task_time_mean", "task_time_max"):
        out[k] = round(median([getattr(x, k) for x in m]), 6)
    out["reps"] = len(runs)
    out["times_all"] = ";".join(f"{x.total_time:.4f}" for x in m)
    return out


def run_reps(session, algo, data, reps, **kw):
    runs = [session.run(algo, data, **kw) for _ in range(reps)]
    bad = [r for r in runs if r.status != "completed"]
    if bad:
        raise RuntimeError(f"run failed: {bad[0].error}")
    return runs


# =========================================================================== #
def exp_modes(eng, out, workers, reps, quick):
    print("\n=== E1  modes + scalability (Monte Carlo pi) ===", flush=True)
    algo = MonteCarloPi(seed=42)
    total, cs = (8_000_000, 500_000) if quick else (240_000_000, 2_000_000)
    rows, ref = [], None
    with eng.session("sequential") as s:
        runs = run_reps(s, algo, total, reps, chunk_size=cs)
        ref = runs[0].result
        row = summarize(runs)
        row.update(speedup=1.0, efficiency=1.0)
        rows.append(row)
        t_seq = row["total_time"]
        print(f"  sequential        time={t_seq:.3f}s", flush=True)
    for mode in ("multiprocessing", "distributed"):
        for n in workers:
            with eng.session(mode, n) as s:
                runs = run_reps(s, algo, total, reps, chunk_size=cs, scheduling="dynamic")
                assert runs[0].result == ref, "results differ between modes!"
                row = summarize(runs)
                spd = speedup(t_seq, row["total_time"])
                row.update(speedup=round(spd, 3), efficiency=round(efficiency(spd, n), 3))
                rows.append(row)
                print(f"  {mode:16s} n={n}  time={row['total_time']:.3f}s  speedup={spd:.2f}  "
                      f"eff={row['efficiency']:.2f}  startup={row['startup_time']:.2f}s", flush=True)
    write_csv(os.path.join(out, "e1_modes_scalability.csv"), rows)

    # ---- charts
    seq = rows[0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for mode, mark in (("multiprocessing", "o-"), ("distributed", "s-")):
        sel = [r for r in rows if r["mode"] == mode]
        ns = [r["n_workers"] for r in sel]
        ax[0].plot(ns, [r["total_time"] for r in sel], mark, label=mode)
        ax[1].plot(ns, [r["speedup"] for r in sel], mark, label=mode)
        ax[2].plot(ns, [r["efficiency"] for r in sel], mark, label=mode)
    ax[0].axhline(seq["total_time"], color="gray", ls="--", label="sequential")
    ax[1].plot(workers, workers, ":", color="gray", label="ideal")
    ax[2].axhline(1.0, color="gray", ls=":", label="ideal")
    for a, t in zip(ax, ("Execution time (s)", "Speedup", "Parallel efficiency")):
        a.set_title(t)
        a.set_xlabel("workers")
        a.set_xticks(workers)
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"E1 - Monte Carlo pi, {total:,} samples, chunk={cs:,}  (cores on this machine: {os.cpu_count()})")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e1_modes_scalability.png"), dpi=130)
    plt.close(fig)
    return rows


def exp_scheduling(eng, out, n, reps, quick):
    print(f"\n=== E2  scheduling (skewed workload, {n} workers) ===", flush=True)
    algo = UnevenWorkload(n_items=2400 if quick else 4800, skew=8.0, unit=8_000 if quick else 20_000)
    cs = 50 if quick else 100
    scheds = ["static", "static_rr", "static_lpt", "dynamic", "dynamic_lpt"]
    with eng.session("sequential") as s:
        base = run_reps(s, algo, None, 1, chunk_size=cs)[0]
    t_seq = base.metrics.total_time
    print(f"  sequential reference: {t_seq:.3f}s", flush=True)
    rows = []
    for mode in ("multiprocessing", "distributed"):
        with eng.session(mode, n) as s:
            for sc in scheds:
                runs = run_reps(s, algo, None, reps, chunk_size=cs, scheduling=sc)
                assert abs(runs[0].result["checksum"] - base.result["checksum"]) < 1e-3 * abs(base.result["checksum"])
                row = summarize(runs)
                row["speedup"] = round(speedup(t_seq, row["total_time"]), 3)
                rows.append(row)
                print(f"  {mode:16s} {sc:12s} time={row['total_time']:.3f}s  imbalance={row['load_imbalance']:.2f}  "
                      f"util={row['avg_worker_utilization_pct']:.0f}%", flush=True)
                if sc in ("static", "dynamic"):   # keep one detailed run (task timeline) for the report
                    runs[0].metrics.save_json(os.path.join(out, f"e2_{mode}_{sc}.json"))
    write_csv(os.path.join(out, "e2_scheduling.csv"), rows)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = range(len(scheds))
    w = 0.38
    for i, mode in enumerate(("multiprocessing", "distributed")):
        sel = [r for r in rows if r["mode"] == mode]
        ax[0].bar([j + (i - .5) * w for j in x], [r["total_time"] for r in sel], w, label=mode)
        ax[1].bar([j + (i - .5) * w for j in x], [r["load_imbalance"] for r in sel], w, label=mode)
        ax[2].bar([j + (i - .5) * w for j in x], [r["avg_worker_utilization_pct"] for r in sel], w, label=mode)
    for a, t in zip(ax, ("Execution time (s)", "Load imbalance (max/mean busy, 1 = perfect)",
                         "Avg worker utilization (%)")):
        a.set_title(t, fontsize=10)
        a.set_xticks(list(x))
        a.set_xticklabels(scheds, rotation=20)
        a.grid(alpha=.3, axis="y")
        a.legend()
    fig.suptitle(f"E2 - Task scheduling on a skewed workload ({n} workers, chunk={cs} items)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e2_scheduling.png"), dpi=130)
    plt.close(fig)
    return rows


def exp_chunks(eng, out, n, reps, quick):
    print(f"\n=== E3  chunk size ({n} workers) ===", flush=True)
    npts = 100_000 if quick else 400_000
    data = make_blobs(npts, d=2, k=8, seed=1)
    algo = DistanceAssign(k=8, d=2, seed=2)
    sizes = [100, 1_000, 10_000, 50_000]
    rows = []
    with eng.session("sequential") as s:
        base = run_reps(s, algo, data, reps, chunk_size=10_000)
        row = summarize(base)
        row["speedup"] = 1.0
        rows.append(row)
        t_seq = row["total_time"]
        ref = base[0].result
        print(f"  sequential (chunk=10,000) time={t_seq:.3f}s", flush=True)
    for mode in ("multiprocessing", "distributed"):
        with eng.session(mode, n) as s:
            for cs in sizes:
                runs = run_reps(s, algo, data, reps, chunk_size=cs, scheduling="dynamic")
                assert runs[0].result["counts"] == ref["counts"]
                row = summarize(runs)
                row["speedup"] = round(speedup(t_seq, row["total_time"]), 3)
                rows.append(row)
                print(f"  {mode:16s} chunk={cs:>6,}  tasks={row['n_tasks']:>5}  time={row['total_time']:.3f}s  "
                      f"overhead={row['overhead_pct']:.0f}%  util={row['avg_worker_utilization_pct']:.0f}%  "
                      f"payload={row['payload_mb']:.1f}MB", flush=True)
    write_csv(os.path.join(out, "e3_chunk_size.csv"), rows)

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    for mode, mark in (("multiprocessing", "o-"), ("distributed", "s-")):
        sel = [r for r in rows if r["mode"] == mode]
        xs = [r["chunk_size"] for r in sel]
        ax[0].plot(xs, [r["total_time"] for r in sel], mark, label=mode)
        ax[1].plot(xs, [r["overhead_pct"] for r in sel], mark, label=mode)
        ax[2].plot(xs, [r["avg_worker_utilization_pct"] for r in sel], mark, label=mode)
        ax[3].plot(xs, [r["peak_mem_mb"] for r in sel], mark, label=mode)
    ax[0].axhline(t_seq, color="gray", ls="--", label="sequential")
    for a, t in zip(ax, ("Total time (s)", "Overhead (% of worker time)", "Worker utilization (%)",
                         "Peak RAM, all processes (MB)")):
        a.set_title(t, fontsize=10)
        a.set_xscale("log")
        a.set_xlabel("chunk size (points)")
        a.set_xticks(sizes)
        a.set_xticklabels([f"{s:,}" for s in sizes], fontsize=8)
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"E3 - Chunk size, {npts:,} points, {n} workers")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e3_chunk_size.png"), dpi=130)
    plt.close(fig)
    return rows


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", default=None, help="e.g. 1,2,4,8 (default: 1,2,4 capped by 2x cores)")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out", default=os.path.join("results", "engine"))
    ap.add_argument("--only", default="1,2,3", help="which experiments to run, e.g. 2,3")
    args = ap.parse_args()

    cores = os.cpu_count() or 1
    workers = [int(x) for x in args.workers.split(",")] if args.workers else \
        [w for w in (1, 2, 4, 8) if w <= max(2 * cores, 2)]
    reps = args.reps or (2 if args.quick else 3)
    os.makedirs(args.out, exist_ok=True)
    n_main = max(2, min(cores, max(workers)))          # worker count for E2/E3
    only = {int(x) for x in args.only.split(",")}

    eng = ExecutionEngine()
    t0 = time.time()
    if 1 in only:
        exp_modes(eng, args.out, workers, reps, args.quick)
    if 2 in only:
        exp_scheduling(eng, args.out, n_main, reps, args.quick)
    if 3 in only:
        exp_chunks(eng, args.out, n_main, reps, args.quick)
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {args.out}/", flush=True)


if __name__ == "__main__":
    main()
