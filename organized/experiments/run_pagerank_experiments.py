"""
PageRank experiments (Mohamed Magdy) - the numbers and charts for the PageRank part of the report.

  P1  Modes vs graph size      : sequential vs multiprocessing vs Dask on graphs of growing size
                                 -> execution time, iterations, memory
  P2  Scalability              : speedup and efficiency against the number of workers
  P3  Graph density            : same number of nodes, more and more edges
  P4  Chunk size               : nodes per chunk -> time, tasks, overhead, worker utilization, payload
  P5  Communication overhead   : estimate of the data exchanged at EVERY iteration (the ranks are sent
                                 to the workers, the partial contributions come back) compared with
                                 the time spent computing
  P6  Correctness (every run)  : the three modes are compared with the sequential result, and with
                                 the plain-loop reference; NetworkX is used on the small graphs only.

Usage (from the project root):
    python -m experiments.run_pagerank_experiments --quick     # ~2-3 minutes, small graphs
    python -m experiments.run_pagerank_experiments             # full run
    python -m experiments.run_pagerank_experiments --workers 1,2,4,8 --reps 5 --only 1,2

Outputs go to ./results/pagerank : CSV files + PNG charts.
(On Windows the `if __name__ == "__main__":` guard below is REQUIRED.)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms import Graph, PageRankAlgorithm, pagerank_reference
from engine import ExecutionEngine, efficiency, speedup
from experiments.run_experiments import run_reps, summarize, write_csv

HAVE_DASK = importlib.util.find_spec("distributed") is not None
MODES = ("sequential", "multiprocessing") + (("distributed",) if HAVE_DASK else ())
COLORS = {"sequential": "#555555", "multiprocessing": "#1f77b4", "distributed": "#d62728"}


# --------------------------------------------------------------------------- #
def random_graph(n: int, m: int, seed: int = 0, skew: float = 0.0) -> Graph:
    """Directed random graph with n nodes and about m edges (duplicates are merged).

    skew = 0 : destinations are uniform.   skew > 0 : a few "popular" nodes receive many links
    (closer to a real social/web graph, and it makes PageRank values differ much more).
    """
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n, size=m)
    if skew > 0:
        p = 1.0 / np.arange(1, n + 1) ** skew
        dst = rng.choice(n, size=m, p=p / p.sum())
    else:
        dst = rng.integers(0, n, size=m)
    g = Graph(directed=True)
    for v in range(n):
        g.add_node(v)
    for u, v in zip(src.tolist(), dst.tolist()):
        g.add_edge(u, v)
    return g


def max_diff(a: dict, b: dict) -> float:
    return max(abs(a[k] - b[k]) for k in a)


def comm_estimate(algo, g, chunk_size: int, n_tasks: int, iterations: int) -> dict:
    """Data exchanged by PageRank (estimated from sizes, not timed).

    Every iteration each task RECEIVES the whole rank vector (n float64) and SENDS BACK a sparse
    partial (distinct destination ids int64 + sums float64 = 16 bytes per distinct destination).
    """
    n = g.number_of_nodes()
    ranks_mb = n * 8 * n_tasks / 1048576
    back_mb = sum(len(c["uniq"]) for c in algo.split({"graph": g}, chunk_size)) * 16 / 1048576
    return {"ranks_sent_mb_per_iter": round(ranks_mb, 3), "partials_back_mb_per_iter": round(back_mb, 3),
            "comm_total_mb": round((ranks_mb + back_mb) * iterations, 2)}


def run_all_modes(eng, algo, g, n_workers, chunk, reps, check=True):
    """Run the three modes on the same graph; returns one summarized row per mode."""
    data = {"graph": g}
    rows, ref = [], None
    for mode in MODES:
        with eng.session(mode, n_workers) as s:
            runs = run_reps(s, algo, data, reps, chunk_size=chunk, scheduling="dynamic")
        if ref is None:
            ref = runs[0].result
            ref_iters = runs[0].metrics.iterations
        elif check:
            diff = max_diff(runs[0].result, ref)
            assert diff < 1e-9 and runs[0].metrics.iterations == ref_iters, \
                f"{mode} differs from sequential (max diff {diff}, iterations {runs[0].metrics.iterations} vs {ref_iters})"
        row = summarize(runs)
        row["iterations"] = runs[0].metrics.iterations
        rows.append(row)
    return rows


def _col(rows, mode, key):
    return [r[key] for r in rows if r["mode"] == mode]


# --------------------------------------------------------------------------- #
def exp_sizes(eng, out, n_workers, reps, quick):
    print("\n=== P1  modes vs graph size ===", flush=True)
    sizes = [(2_000, 10_000), (10_000, 60_000)] if quick else \
            [(10_000, 50_000), (50_000, 250_000), (200_000, 1_000_000)]
    algo = PageRankAlgorithm(max_iter=100, tol=1e-8)
    rows = []
    for n, m in sizes:
        g = random_graph(n, m, seed=1, skew=0.6)
        chunk = max(500, n // (n_workers * 4))
        for r in run_all_modes(eng, algo, g, n_workers, chunk, reps):
            r.update(nodes=n, edges=g.number_of_edges(), graph_chunk=chunk)
            rows.append(r)
            print(f"  n={n:>7} m={g.number_of_edges():>8} {r['mode']:16s} time={r['total_time']:.3f}s "
                  f"iters={r['iterations']} mem={r['peak_mem_mb']:.0f}MB", flush=True)
    write_csv(os.path.join(out, "p1_modes_vs_size.csv"), rows)

    labels = [f"{n:,}\nnodes" for n, _ in sizes]
    x, w = np.arange(len(sizes)), 0.27
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, mode in enumerate(MODES):
        ax[0].bar(x + (i - 1) * w, _col(rows, mode, "total_time"), w, label=mode, color=COLORS[mode])
        ax[1].bar(x + (i - 1) * w, _col(rows, mode, "peak_mem_mb"), w, label=mode, color=COLORS[mode])
    for a, t in zip(ax, ("Execution time (s)", "Peak RAM (MB)")):
        a.set_xticks(x)
        a.set_xticklabels(labels)
        a.set_title(t)
        a.grid(axis="y", alpha=.3)
        a.legend()
    fig.suptitle(f"PageRank - three modes ({n_workers} workers)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "p1_modes_vs_size.png"), dpi=130)
    plt.close(fig)


def exp_scalability(eng, out, workers, reps, quick):
    print("\n=== P2  scalability (speedup / efficiency) ===", flush=True)
    n, m = (10_000, 60_000) if quick else (100_000, 600_000)
    g = random_graph(n, m, seed=2, skew=0.6)
    algo = PageRankAlgorithm(max_iter=100, tol=1e-8)
    chunk = max(500, n // (max(workers) * 4))
    rows = []
    with eng.session("sequential") as s:
        runs = run_reps(s, algo, {"graph": g}, reps, chunk_size=chunk)
    ref, ref_it = runs[0].result, runs[0].metrics.iterations
    base = summarize(runs)
    base.update(speedup=1.0, efficiency=1.0, nodes=n, edges=g.number_of_edges())
    rows.append(base)
    t_seq = base["total_time"]
    print(f"  sequential         time={t_seq:.3f}s", flush=True)
    for mode in MODES[1:]:
        for nw in workers:
            with eng.session(mode, nw) as s:
                runs = run_reps(s, algo, {"graph": g}, reps, chunk_size=chunk, scheduling="dynamic")
            assert max_diff(runs[0].result, ref) < 1e-9 and runs[0].metrics.iterations == ref_it
            row = summarize(runs)
            spd = speedup(t_seq, row["total_time"])
            row.update(speedup=round(spd, 3), efficiency=round(efficiency(spd, nw), 3),
                       nodes=n, edges=g.number_of_edges())
            rows.append(row)
            print(f"  {mode:16s} n={nw}  time={row['total_time']:.3f}s  speedup={spd:.2f}  "
                  f"eff={row['efficiency']:.2f}", flush=True)
    write_csv(os.path.join(out, "p2_scalability.csv"), rows)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for mode in MODES[1:]:
        sel = [r for r in rows if r["mode"] == mode]
        ns = [r["n_workers"] for r in sel]
        for a, key in zip(ax, ("total_time", "speedup", "efficiency")):
            a.plot(ns, [r[key] for r in sel], "o-", label=mode, color=COLORS[mode])
    ax[0].axhline(t_seq, color="gray", ls="--", label="sequential")
    ax[1].plot(workers, workers, ":", color="gray", label="ideal")
    ax[2].axhline(1.0, color="gray", ls=":", label="ideal")
    for a, t in zip(ax, ("Execution time (s)", "Speedup  S(n) = T(1)/T(n)", "Efficiency  E(n) = S(n)/n")):
        a.set_title(t)
        a.set_xlabel("workers")
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"PageRank scalability - {n:,} nodes, {g.number_of_edges():,} edges")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "p2_speedup_efficiency.png"), dpi=130)
    plt.close(fig)


def exp_density(eng, out, n_workers, reps, quick):
    print("\n=== P3  graph density ===", flush=True)
    n = 3_000 if quick else 20_000
    degrees = (2, 8, 32) if quick else (2, 8, 32, 128)         # average out-degree
    algo = PageRankAlgorithm(max_iter=100, tol=1e-8)
    rows = []
    for d in degrees:
        g = random_graph(n, n * d, seed=3, skew=0.4)
        density = g.number_of_edges() / (n * (n - 1))
        for r in run_all_modes(eng, algo, g, n_workers, max(250, n // (n_workers * 4)), reps):
            r.update(nodes=n, edges=g.number_of_edges(), avg_out_degree=d, density=round(density, 6))
            rows.append(r)
            print(f"  avg degree {d:>4} {r['mode']:16s} time={r['total_time']:.3f}s iters={r['iterations']}", flush=True)
    write_csv(os.path.join(out, "p3_density.csv"), rows)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for mode in MODES:
        sel = [r for r in rows if r["mode"] == mode]
        ax[0].plot([r["density"] for r in sel], [r["total_time"] for r in sel], "o-", label=mode, color=COLORS[mode])
        ax[1].plot([r["avg_out_degree"] for r in sel], [r["iterations"] for r in sel], "o-", label=mode, color=COLORS[mode])
    ax[0].set(xscale="log", xlabel="density  (edges / possible edges)", ylabel="seconds", title="Time vs density")
    ax[1].set(xscale="log", xlabel="average out-degree", ylabel="iterations", title="Iterations to converge")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"PageRank - effect of graph density ({n:,} nodes)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "p3_density.png"), dpi=130)
    plt.close(fig)


def exp_chunks(eng, out, n_workers, reps, quick):
    print("\n=== P4  chunk size + P5 communication overhead ===", flush=True)
    n, m = (10_000, 60_000) if quick else (100_000, 600_000)
    g = random_graph(n, m, seed=4, skew=0.6)
    chunks = [100, 1_000, 10_000, 50_000] if not quick else [100, 1_000, 5_000, 10_000]
    algo = PageRankAlgorithm(max_iter=100, tol=1e-8)
    rows = []
    for cs in chunks:
        for mode in MODES[1:]:
            with eng.session(mode, n_workers) as s:
                runs = run_reps(s, algo, {"graph": g}, reps, chunk_size=cs, scheduling="dynamic")
            row = summarize(runs)
            met = runs[0].metrics
            row.update(nodes=n, edges=g.number_of_edges(), iterations=met.iterations, payload_mb=met.payload_mb)
            row.update(comm_estimate(algo, g, cs, met.n_tasks, met.iterations))
            compute = sum(rec.get("duration", 0.0) for rec in met.task_records) if met.task_records else 0.0
            row["compute_time_s"] = round(compute, 4)
            row["comm_overhead_pct"] = row["overhead_pct"]      # worker-time not spent computing
            rows.append(row)
            print(f"  chunk={cs:>6} {mode:16s} tasks={met.n_tasks:>5} time={row['total_time']:.3f}s "
                  f"util={row['avg_worker_utilization_pct']:.0f}% overhead={row['overhead_pct']:.0f}% "
                  f"ranks-sent/iter={row['ranks_sent_mb_per_iter']}MB", flush=True)
    write_csv(os.path.join(out, "p4_chunk_size.csv"), rows)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for mode in MODES[1:]:
        sel = [r for r in rows if r["mode"] == mode]
        cs = [r["chunk_size"] for r in sel]
        ax[0].plot(cs, [r["total_time"] for r in sel], "o-", label=mode, color=COLORS[mode])
        ax[1].plot(cs, [r["avg_worker_utilization_pct"] for r in sel], "o-", label=mode, color=COLORS[mode])
        ax[2].plot(cs, [r["ranks_sent_mb_per_iter"] for r in sel], "o-", label=mode, color=COLORS[mode])
    for a, t, yl in zip(ax, ("Total time", "Worker utilization", "Rank vector sent to workers, every iteration"),
                        ("seconds", "%", "MB per iteration")):
        a.set(xscale="log", xlabel="chunk size (nodes per chunk)", ylabel=yl, title=t)
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(f"PageRank - chunk size and communication ({n:,} nodes, {n_workers} workers)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "p4_chunk_size.png"), dpi=130)
    plt.close(fig)


def exp_correctness(eng, out, quick):
    """P6: a table of checks you can paste into the report (section 8: Testing and correctness)."""
    print("\n=== P6  correctness table ===", flush=True)
    import networkx as nx
    algo = PageRankAlgorithm(max_iter=500, tol=1e-12)
    cases = [("tiny graph (30 nodes)", 30, 80, 7), ("small graph (500 nodes)", 500, 3_000, 10),
             ("medium graph (3,000 nodes)", 3_000, 20_000, 7)]
    rows = []
    for name, n, m, chunk in cases:
        g = random_graph(n, m, seed=5, skew=0.5)
        nxr = nx.pagerank(g.to_networkx(), alpha=0.85, tol=1e-12, max_iter=1000)
        loop, _ = pagerank_reference(g, tol=1e-12, max_iter=500)
        seq = eng.run(algo, {"graph": g}, mode="sequential", chunk_size=chunk)
        for mode in MODES[1:]:
            r = eng.run(algo, {"graph": g}, mode=mode, n_workers=2, chunk_size=chunk)
            d_seq, d_nx, d_loop = max_diff(r.result, seq.result), max_diff(r.result, nxr), max_diff(r.result, loop)
            ok = d_seq < 1e-9 and d_nx < 1e-6 and d_loop < 1e-9 and r.metrics.iterations == seq.metrics.iterations
            rows.append({"case": name, "chunk_size": chunk, "mode": mode, "iterations": r.metrics.iterations,
                         "max_diff_vs_sequential": f"{d_seq:.2e}", "max_diff_vs_networkx": f"{d_nx:.2e}",
                         "max_diff_vs_plain_loop": f"{d_loop:.2e}", "result": "PASS" if ok else "FAIL"})
            print(f"  {name:28s} {mode:16s} {rows[-1]['result']}  (vs NetworkX {d_nx:.1e})", flush=True)
    write_csv(os.path.join(out, "p6_correctness.csv"), rows)


# --------------------------------------------------------------------------- #
def write_machine(out):
    import psutil
    write_csv(os.path.join(out, "machine.csv"), [{
        "platform": platform.platform(), "python": platform.python_version(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "numpy": np.__version__}])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", default=None, help="e.g. 1,2,4,8 (default: 1,2,4 capped by 2x cores)")
    ap.add_argument("--reps", type=int, default=None, help="repetitions per measurement (default 3, quick 2)")
    ap.add_argument("--out", default=os.path.join("results", "pagerank"))
    ap.add_argument("--only", default="1,2,3,4,6", help="which experiments to run, e.g. 2,4")
    args = ap.parse_args()

    cores = os.cpu_count() or 1
    workers = [int(x) for x in args.workers.split(",")] if args.workers else \
        [w for w in (1, 2, 4, 8) if w <= max(2 * cores, 2)]
    reps = args.reps or (2 if args.quick else 3)
    os.makedirs(args.out, exist_ok=True)
    n_main = max(2, min(cores, max(workers)))
    only = {int(x) for x in args.only.split(",")}

    eng = ExecutionEngine()
    write_machine(args.out)
    t0 = time.time()
    if 1 in only:
        exp_sizes(eng, args.out, n_main, reps, args.quick)
    if 2 in only:
        exp_scalability(eng, args.out, workers, reps, args.quick)
    if 3 in only:
        exp_density(eng, args.out, n_main, reps, args.quick)
    if 4 in only:
        exp_chunks(eng, args.out, n_main, reps, args.quick)
    if 6 in only:
        exp_correctness(eng, args.out, args.quick)
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {args.out}/", flush=True)


if __name__ == "__main__":
    main()
