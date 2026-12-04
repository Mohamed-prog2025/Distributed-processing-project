"""
Performance testing + visualization for Problem 1 (K-Means).  Section 3 "Required experiments"
and section 7 "Performance evaluation" of the project.

  K1  time & quality   : N = 10,000 / 100,000 / 1,000,000 points  x  three values of K
                         x  sequential / multi-core / Dask      -> time, speedup, iterations to converge,
                         inertia (clustering quality), peak RAM, and a "same answer as sequential?" check
  K2  scalability      : speedup S(n) and efficiency E(n) against the number of workers, for every dataset size
                         (+ the worker timeline chart of the largest run)
  K3  chunk size       : 100 / 1,000 / 10,000 / 50,000 points per chunk -> time, overhead, utilization, RAM
  K4  communication    : Dask with and without scatter (data shipped once vs every iteration),
                         payload size and overhead share
  K5  visualization    : clusters, convergence curves, trajectories of the centers, three-mode comparison,
                         elbow curve  (PNG files)

Usage (from the project root):
    python -m experiments.run_kmeans_experiments --quick                    # ~1-2 minutes, small sizes (sanity check)
    python -m experiments.run_kmeans_experiments                            # full run: 10k / 100k / 1M points
    python -m experiments.run_kmeans_experiments --workers 1,2,4,8 --reps 5 --dims 8
    python -m experiments.run_kmeans_experiments --only 1,5                 # only some experiments

Outputs go to ./results/kmeans : CSV files + PNG charts.
If `dask`/`distributed` is not installed the Dask rows are skipped with a warning (everything else runs).
(On Windows the `if __name__ == "__main__":` guard below is REQUIRED.)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.kmeans import KMeans, init_centers, inertia_of, predict
from algorithms.kmeans_data import generate_blobs
from algorithms import kmeans_viz as viz
from engine import ExecutionEngine, efficiency, speedup
from experiments.run_experiments import summarize
import csv

HAVE_DASK = importlib.util.find_spec("distributed") is not None
PAR_MODES = ["multiprocessing"] + (["distributed"] if HAVE_DASK else [])
COLORS = {"multiprocessing": "tab:orange", "distributed": "tab:green", "sequential": "tab:blue"}


# --------------------------------------------------------------------------- #
def write_csv(path, rows):
    """CSV writer that accepts rows with different columns (union of all keys)."""
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def auto_chunk(n: int) -> int:
    """~16 tasks per iteration, between 1,000 and 50,000 points per chunk."""
    return int(min(50_000, max(1_000, n // 16)))


def run_reps(session, algo, data, reps, **kw):
    runs = [session.run(algo, data, **kw) for _ in range(reps)]
    bad = [r for r in runs if r.status != "completed"]
    if bad:
        raise RuntimeError(f"run failed: {bad[0].error}")
    return runs


def row_from(runs, N, K, d, init_time, ref=None):
    r = summarize(runs)
    res = runs[0].result
    r.update(N=N, K=K, d=d, init_time=round(init_time, 4), inertia=res["inertia"],
             iterations=runs[0].metrics.iterations,
             points_counted=res["n_points"], empty_clusters=res["empty_clusters"])
    if ref is not None:
        r["same_as_sequential"] = bool(np.allclose(res["centers"], ref["centers"], rtol=1e-9, atol=1e-9)
                                       and runs[0].metrics.iterations == ref["iterations"])
    else:
        r["same_as_sequential"] = True
    return r


def make_problem(N, K, d, seed=1, k_true=8, cluster_std=2.0):
    """Same dataset for every K (it depends on N only): 8 overlapping Gaussian clusters, so that
    different K really give different quality and iteration counts."""
    X = generate_blobs(N, d=d, k_true=k_true, seed=seed, cluster_std=cluster_std)
    t = time.perf_counter()
    c0 = init_centers(X, K, seed=seed + 1)
    return X, c0, time.perf_counter() - t


def warn_no_dask():
    if not HAVE_DASK:
        print("  [!] dask/distributed not installed: skipping the Dask (distributed) rows. "
              "Run `pip install -r requirements.txt` to include them.", flush=True)


# =========================================================================== #
# K1 - execution time, quality, iterations: sizes x K x modes
# =========================================================================== #
def exp_time_quality(eng, out, sizes, ks, n_workers, reps, d):
    print(f"\n=== K1  time & quality  (sizes={sizes}, K={ks}, workers={n_workers}, d={d}) ===", flush=True)
    warn_no_dask()
    rows = []
    for N in sizes:
        cs = auto_chunk(N)
        for K in ks:
            X, c0, t_init = make_problem(N, K, d)
            algo = KMeans(k=K, tol=1e-4, max_iter=100, initial_centers=c0)
            with eng.session("sequential") as s:
                runs = run_reps(s, algo, X, reps, chunk_size=cs)
            ref = {"centers": runs[0].result["centers"], "iterations": runs[0].metrics.iterations}
            row = row_from(runs, N, K, d, t_init)
            row.update(speedup=1.0, efficiency=1.0)
            rows.append(row)
            t_seq = row["total_time"]
            print(f"  N={N:>9,} K={K:<2} sequential         time={t_seq:7.3f}s iters={row['iterations']:<3} "
                  f"inertia={row['inertia']:.4g}", flush=True)
            for mode in PAR_MODES:
                with eng.session(mode, n_workers) as s:
                    runs = run_reps(s, algo, X, reps, chunk_size=cs, scheduling="dynamic")
                row = row_from(runs, N, K, d, t_init, ref)
                spd = speedup(t_seq, row["total_time"])
                row.update(speedup=round(spd, 3), efficiency=round(efficiency(spd, n_workers), 3))
                rows.append(row)
                print(f"  N={N:>9,} K={K:<2} {mode:16s} time={row['total_time']:7.3f}s speedup={spd:5.2f} "
                      f"iters={row['iterations']:<3} same={row['same_as_sequential']}", flush=True)
    write_csv(os.path.join(out, "k1_time_quality.csv"), rows)

    # chart 1: execution time of the three modes (one panel per K)
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4.4), squeeze=False)
    modes = ["sequential"] + PAR_MODES
    w = 0.8 / len(modes)
    for ax, K in zip(axes[0], ks):
        for i, mode in enumerate(modes):
            ys = [next(r["total_time"] for r in rows if r["N"] == N and r["K"] == K and r["mode"] == mode)
                  for N in sizes]
            ax.bar([j + (i - (len(modes) - 1) / 2) * w for j in range(len(sizes))], ys, w,
                   label=mode, color=COLORS[mode])
        ax.set_yscale("log")
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{N:,}" for N in sizes])
        ax.set(title=f"K = {K}", xlabel="points", ylabel="total time (s, log)")
        ax.grid(alpha=.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle(f"K-Means execution time of the three modes  ({n_workers} workers, d={d})")
    fig.tight_layout()
    viz.save_fig(fig, os.path.join(out, "k1_execution_time.png"))

    # chart: quality + iterations
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for N in sizes:
        sel = [r for r in rows if r["N"] == N and r["mode"] == "sequential"]
        ax[0].plot([r["K"] for r in sel], [r["inertia"] / N for r in sel], "o-", label=f"N={N:,}")
        ax[1].plot([r["K"] for r in sel], [r["iterations"] for r in sel], "o-", label=f"N={N:,}")
    ax[0].set(xlabel="K", ylabel="inertia per point", title="Clustering quality (lower = tighter clusters)")
    ax[1].set(xlabel="K", ylabel="iterations to converge", title="Iterations needed to converge")
    for a in ax:
        a.set_xticks(ks)
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    viz.save_fig(fig, os.path.join(out, "k1_quality_iterations.png"))
    bad = [r for r in rows if not r["same_as_sequential"]]
    if bad:
        print(f"  [!] {len(bad)} run(s) did NOT reproduce the sequential result - investigate!", flush=True)
    return rows


# =========================================================================== #
# K2 - speedup / efficiency vs workers (+ worker timeline)
# =========================================================================== #
def exp_scalability(eng, out, sizes, K, workers, reps, d):
    print(f"\n=== K2  scalability (sizes={sizes}, K={K}, workers={workers}) ===", flush=True)
    rows, timeline_run = [], None
    for N in sizes:
        cs = auto_chunk(N)
        X, c0, t_init = make_problem(N, K, d)
        algo = KMeans(k=K, tol=1e-4, max_iter=100, initial_centers=c0)
        with eng.session("sequential") as s:
            runs = run_reps(s, algo, X, reps, chunk_size=cs)
        ref = {"centers": runs[0].result["centers"], "iterations": runs[0].metrics.iterations}
        row = row_from(runs, N, K, d, t_init)
        row.update(speedup=1.0, efficiency=1.0)
        rows.append(row)
        t_seq = row["total_time"]
        print(f"  N={N:>9,} sequential time={t_seq:.3f}s", flush=True)
        for mode in PAR_MODES:
            for n in workers:
                with eng.session(mode, n) as s:
                    runs = run_reps(s, algo, X, reps, chunk_size=cs, scheduling="dynamic")
                row = row_from(runs, N, K, d, t_init, ref)
                spd = speedup(t_seq, row["total_time"])
                row.update(speedup=round(spd, 3), efficiency=round(efficiency(spd, n), 3))
                rows.append(row)
                print(f"  N={N:>9,} {mode:16s} n={n} time={row['total_time']:7.3f}s speedup={spd:5.2f} "
                      f"eff={row['efficiency']:.2f} overhead={row['overhead_pct']:.0f}% "
                      f"util={row['avg_worker_utilization_pct']:.0f}%", flush=True)
                if N == max(sizes) and n == max(workers) and mode == PAR_MODES[-1]:
                    timeline_run = runs[0]
    write_csv(os.path.join(out, "k2_scalability.csv"), rows)

    # chart 2: speedup and efficiency against the number of workers
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {"multiprocessing": "-", "distributed": "--"}
    for i, N in enumerate(sizes):
        for mode in PAR_MODES:
            sel = [r for r in rows if r["N"] == N and r["mode"] == mode]
            kw = dict(ls=styles[mode], marker="o", color=f"C{i}", label=f"{mode}, N={N:,}")
            ax[0].plot([r["n_workers"] for r in sel], [r["speedup"] for r in sel], **kw)
            ax[1].plot([r["n_workers"] for r in sel], [r["efficiency"] for r in sel], **kw)
    ax[0].plot(workers, workers, ":", color="gray", label="ideal")
    ax[1].axhline(1.0, ls=":", color="gray", label="ideal")
    ax[0].set(title="Speedup  S(n) = T_seq / T(n)", xlabel="workers", ylabel="speedup")
    ax[1].set(title="Parallel efficiency  E(n) = S(n) / n", xlabel="workers", ylabel="efficiency")
    for a in ax:
        a.set_xticks(workers)
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.suptitle(f"K-Means scalability (K={K}, d={d}, cores on this machine: {os.cpu_count()})")
    fig.tight_layout()
    viz.save_fig(fig, os.path.join(out, "k2_speedup_efficiency.png"))

    # chart 4: worker timeline of the biggest parallel run (one iteration)
    if timeline_run is not None:
        m = timeline_run.metrics
        fig = viz.plot_worker_timeline(m.task_records, iteration=1,
                                       title=f"K-Means worker timeline ({m.mode}, {m.n_workers} workers, "
                                             f"chunk={m.chunk_size:,})")
        viz.save_fig(fig, os.path.join(out, "k2_worker_timeline.png"))
        m.save_json(os.path.join(out, "k2_timeline_run.json"))
    return rows


# =========================================================================== #
# K3 - chunk size
# =========================================================================== #
def exp_chunks(eng, out, N, K, n_workers, reps, d, sizes=(100, 1_000, 10_000, 50_000), iters=5):
    print(f"\n=== K3  chunk size (N={N:,}, K={K}, {n_workers} workers, {iters} fixed iterations) ===", flush=True)
    X, c0, t_init = make_problem(N, K, d)
    algo = KMeans(k=K, tol=-1.0, max_iter=iters, initial_centers=c0)     # tol<0: always exactly `iters` iterations
    rows = []
    with eng.session("sequential") as s:
        runs = run_reps(s, algo, X, reps, chunk_size=10_000)
    ref = {"centers": runs[0].result["centers"], "iterations": runs[0].metrics.iterations}
    row = row_from(runs, N, K, d, t_init)
    row.update(speedup=1.0)
    rows.append(row)
    t_seq = row["total_time"]
    print(f"  sequential (chunk=10,000) time={t_seq:.3f}s", flush=True)
    for mode in PAR_MODES:
        with eng.session(mode, n_workers) as s:
            for cs in sizes:
                runs = run_reps(s, algo, X, reps, chunk_size=cs, scheduling="dynamic")
                row = row_from(runs, N, K, d, t_init)
                row["same_as_sequential"] = bool(np.allclose(runs[0].result["centers"], ref["centers"],
                                                             rtol=1e-6, atol=1e-6))
                row["speedup"] = round(speedup(t_seq, row["total_time"]), 3)
                rows.append(row)
                print(f"  {mode:16s} chunk={cs:>6,} tasks={row['n_tasks']:>5} time={row['total_time']:7.3f}s "
                      f"overhead={row['overhead_pct']:.0f}% util={row['avg_worker_utilization_pct']:.0f}% "
                      f"payload={row['payload_mb']:.1f}MB peakRAM={row['peak_mem_mb']:.0f}MB", flush=True)
    write_csv(os.path.join(out, "k3_chunk_size.csv"), rows)

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    for mode in PAR_MODES:
        sel = [r for r in rows if r["mode"] == mode]
        xs = [r["chunk_size"] for r in sel]
        kw = dict(marker="o", color=COLORS[mode], label=mode)
        ax[0].plot(xs, [r["total_time"] for r in sel], **kw)
        ax[1].plot(xs, [r["overhead_pct"] for r in sel], **kw)
        ax[2].plot(xs, [r["avg_worker_utilization_pct"] for r in sel], **kw)
        ax[3].plot(xs, [r["peak_mem_mb"] for r in sel], **kw)
    ax[0].axhline(t_seq, color="gray", ls="--", label="sequential")
    for a, t in zip(ax, ("Total time (s)", "Overhead (% of worker time)", "Worker utilization (%)",
                         "Peak RAM, all processes (MB)")):
        a.set_title(t, fontsize=10)
        a.set_xscale("log")
        a.set_xlabel("chunk size (points)")
        a.set_xticks(list(sizes))
        a.set_xticklabels([f"{s:,}" for s in sizes], fontsize=8)
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"K-Means - effect of chunk size ({N:,} points, K={K}, {n_workers} workers)")
    fig.tight_layout()
    viz.save_fig(fig, os.path.join(out, "k3_chunk_size.png"))
    return rows


# =========================================================================== #
# K4 - communication overhead (Dask scatter on/off)
# =========================================================================== #
def exp_communication(eng, out, N, K, n_workers, reps, d, iters=10):
    print(f"\n=== K4  communication overhead (N={N:,}, K={K}, {n_workers} workers) ===", flush=True)
    X, c0, t_init = make_problem(N, K, d)
    algo = KMeans(k=K, tol=-1.0, max_iter=iters, initial_centers=c0)
    cs = auto_chunk(N)
    rows = []
    with eng.session("sequential") as s:
        base = run_reps(s, algo, X, reps, chunk_size=cs)
    row = row_from(base, N, K, d, t_init)
    row["variant"] = "sequential"
    rows.append(row)
    t_seq = row["total_time"]
    variants = [("multiprocessing", False, "multiprocessing (data re-sent every iteration)")]
    if HAVE_DASK:
        variants += [("distributed", False, "dask (data re-sent every iteration)"),
                     ("distributed", True, "dask + scatter (data shipped once)")]
    for mode, scatter, label in variants:
        with eng.session(mode, n_workers) as s:
            runs = run_reps(s, algo, X, reps, chunk_size=cs, scheduling="dynamic", dask_scatter=scatter)
        row = row_from(runs, N, K, d, t_init)
        row["variant"] = label
        row["speedup"] = round(speedup(t_seq, row["total_time"]), 3)
        # estimate of the time spent communicating, relative to computing
        compute = row["task_time_mean"] * row["n_tasks"] * row["iterations"]
        row["comm_est_s"] = round(max(0.0, row["parallel_time"] * n_workers - compute) / n_workers, 4)
        row["compute_s_per_worker"] = round(compute / n_workers, 4)
        rows.append(row)
        print(f"  {label:48s} time={row['total_time']:7.3f}s payload/iter={row['payload_mb']:.1f}MB "
              f"overhead={row['overhead_pct']:.0f}%  comm~{row['comm_est_s']:.2f}s vs compute~{row['compute_s_per_worker']:.2f}s",
              flush=True)
    write_csv(os.path.join(out, "k4_communication.csv"), rows)

    par = [r for r in rows if r["variant"] != "sequential"]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    names = [r["variant"].replace(" (", "\n(") for r in par]
    ax.bar(names, [r["compute_s_per_worker"] for r in par], label="computing (per worker)", color="tab:blue")
    ax.bar(names, [r["comm_est_s"] for r in par], bottom=[r["compute_s_per_worker"] for r in par],
           label="communication + waiting (estimate)", color="tab:red")
    ax.set(ylabel="seconds", title=f"Compute vs communication ({N:,} points, {iters} iterations, {n_workers} workers)")
    ax.legend()
    ax.grid(alpha=.3, axis="y")
    plt.setp(ax.get_xticklabels(), fontsize=8)
    fig.tight_layout()
    viz.save_fig(fig, os.path.join(out, "k4_communication.png"))
    return rows


# =========================================================================== #
# K5 - cluster visualization
# =========================================================================== #
def exp_visualization(eng, out, N, K, d, n_workers):
    print(f"\n=== K5  visualization (N={N:,}, K={K}, d={d}) ===", flush=True)
    X, true_labels = generate_blobs(N, d=d, k_true=K, seed=1, return_labels=True)
    c0 = init_centers(X, K, seed=2, method="kmeans++")
    algo = KMeans(k=K, tol=1e-6, max_iter=100, initial_centers=c0)
    cs = auto_chunk(N)
    results = {}
    for mode in ["sequential"] + PAR_MODES:
        results[mode] = eng.run(algo, X, mode=mode, n_workers=n_workers, chunk_size=cs)
    seq = results["sequential"].result
    viz.save_fig(viz.plot_clusters(X, seq["centers"], title="K-Means clusters (final)"),
                 os.path.join(out, "k5_clusters.png"))
    viz.save_fig(viz.plot_clusters(X, c0, title="Before clustering (initial centers, k-means++)"),
                 os.path.join(out, "k5_clusters_initial.png"))
    viz.save_fig(viz.plot_convergence(seq["history"], f"K-Means K={K}"), os.path.join(out, "k5_convergence.png"))
    viz.save_fig(viz.plot_center_trajectories(seq["history"], X), os.path.join(out, "k5_center_trajectories.png"))
    viz.save_fig(viz.plot_mode_comparison(X, {m: r.result["centers"] for m, r in results.items()}),
                 os.path.join(out, "k5_mode_comparison.png"))
    ks = list(range(2, 11))
    sub = X[: min(len(X), 50_000)]
    inert = []
    for k in ks:
        r = eng.run(KMeans(k=k, tol=1e-4, max_iter=100, seed=3), sub, mode="sequential", chunk_size=10_000)
        inert.append(r.result["inertia"])
    viz.save_fig(viz.plot_elbow(ks, inert, f"Elbow method (true number of clusters = {K})"),
                 os.path.join(out, "k5_elbow.png"))
    # how well did the clusters recover the generating clusters? (purity)
    lab = predict(X, seq["centers"])
    purity = sum(np.bincount(true_labels[lab == j]).max() for j in range(K) if np.any(lab == j)) / len(X)
    print(f"  cluster purity vs generating clusters: {purity:.4f}   (identical centers in all modes: "
          f"{all(np.array_equal(r.result['centers'], seq['centers']) for r in results.values())})", flush=True)
    return results


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, 2 repetitions")
    ap.add_argument("--workers", default=None, help="e.g. 1,2,4,8 (default: 1,2,4,8 capped by 2x cores)")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--dims", type=int, default=8, help="number of features d of the synthetic data")
    ap.add_argument("--ks", default="3,5,8", help="values of K")
    ap.add_argument("--out", default=os.path.join("results", "kmeans"))
    ap.add_argument("--only", default="1,2,3,4,5")
    args = ap.parse_args()

    cores = os.cpu_count() or 1
    workers = [int(x) for x in args.workers.split(",")] if args.workers else \
        [w for w in (1, 2, 4, 8) if w <= max(2 * cores, 2)]
    ks = [int(x) for x in args.ks.split(",")]
    reps = args.reps or (2 if args.quick else 3)
    sizes = [5_000, 20_000, 60_000] if args.quick else [10_000, 100_000, 1_000_000]
    n_main = max(2, min(cores, max(workers)))
    only = {int(x) for x in args.only.split(",")}
    os.makedirs(args.out, exist_ok=True)

    eng = ExecutionEngine()
    t0 = time.time()
    if 1 in only:
        exp_time_quality(eng, args.out, sizes, ks, n_main, reps, args.dims)
    if 2 in only:
        exp_scalability(eng, args.out, sizes, ks[len(ks) // 2], workers, reps, args.dims)
    if 3 in only:
        exp_chunks(eng, args.out, 20_000 if args.quick else 100_000, ks[len(ks) // 2], n_main, reps, args.dims,
                   sizes=(100, 1_000, 10_000, 50_000))
    if 4 in only:
        exp_communication(eng, args.out, sizes[-1], ks[len(ks) // 2], n_main, reps, args.dims)
    if 5 in only:
        exp_visualization(eng, args.out, min(sizes[1], 100_000), ks[len(ks) // 2], args.dims, n_main)
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {args.out}/", flush=True)


if __name__ == "__main__":
    main()
