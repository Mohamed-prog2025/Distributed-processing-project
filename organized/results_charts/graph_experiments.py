
import csv
import importlib.util
import random
import statistics
import sys
from pathlib import Path

from algorithms.bfs import BFSAlgorithm
from algorithms.degree_centrality import DegreeCentralityAlgorithm
from algorithms.graph import Graph
from engine import ExecutionEngine

MODES = ["sequential", "multiprocessing"]
if importlib.util.find_spec("distributed"):
    MODES.append("distributed")
REPS = 3


def make_graph(nodes, avg_degree, seed=42):
    rng = random.Random(seed)
    graph = Graph()
    for node in range(nodes):
        graph.add_node(node)
    target = nodes * avg_degree // 2
    while graph.number_of_edges() < target:
        u, v = rng.randrange(nodes), rng.randrange(nodes)
        if u != v and v not in graph.adj[u]:
            graph.add_edge(u, v)
    return graph


def measure(engine, algo, graph, sources, mode, workers, chunk, reference):
    data = {"graph": graph}
    if algo.name == "BFS":
        data["sources"] = list(range(sources))
    with engine.session(mode, workers) as session:
        runs = [session.run(algo, data, chunk_size=chunk) for _ in range(REPS)]
    for run in runs:
        if run.status != "completed":
            raise RuntimeError(f"{algo.name} {mode}: {run.error}")
    key = (algo.name, graph.number_of_nodes(), graph.number_of_edges(), sources)
    expected = reference.setdefault(key, runs[0].result)       # أول تشغيلة sequential
    same = all(run.result == expected for run in runs)
    if not same:
        print("  WARNING: result differs from sequential!")
    row = {"algorithm": algo.name, "mode": mode,
           "n_workers": 1 if mode == "sequential" else workers,
           "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
           "chunk_size": chunk, "reps": REPS,
           "total_time": statistics.fmean(run.metrics.total_time for run in runs),
           "same_as_sequential": same}
    print(f"  {algo.name:18} {mode:16} nodes={row['nodes']:>6} edges={row['edges']:>7} "
          f"workers={row['n_workers']} chunk={chunk:>5} time={row['total_time']:.4f}s", flush=True)
    return row


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    quick = "--quick" in sys.argv
    sizes = [200, 500] if quick else [1_000, 5_000, 10_000]
    workers = [1, 2] if quick else [1, 2, 4, 8]
    main_workers = 2 if quick else 4
    sources = 20 if quick else 100
    chunk_sizes = {"BFS": [1, 5, 10] if quick else [1, 5, 10, 25],
                   "Degree Centrality": [50, 100] if quick else [100, 1_000, 5_000, 10_000]}
    densities = [4, 16] if quick else [4, 16, 64]            # متوسط عدد الجيران
    default_chunk = {"BFS": 5, "Degree Centrality": 100 if quick else 1_000}
    if "distributed" not in MODES:
        print("dask is not installed: distributed mode is skipped")

    engine, reference = ExecutionEngine(), {}
    results = {"size": [], "workers": [], "chunk": [], "density": []}
    big = make_graph(sizes[-1], 10)
    for algo in (BFSAlgorithm(), DegreeCentralityAlgorithm()):
        chunk = default_chunk[algo.name]

        def run(graph, mode, n, size=chunk):
            return measure(engine, algo, graph, sources, mode, n, size, reference)

        print(f"\n--- {algo.name}: graph size ---")
        for nodes in sizes:
            graph = make_graph(nodes, 10)
            results["size"] += [run(graph, mode, main_workers) for mode in MODES]
        print(f"--- {algo.name}: workers ---")
        results["workers"].append(run(big, "sequential", 1))
        results["workers"] += [run(big, mode, n) for mode in MODES[1:] for n in workers]
        print(f"--- {algo.name}: chunk size ---")
        results["chunk"] += [run(big, mode, main_workers, size)
                             for size in chunk_sizes[algo.name] for mode in MODES]
        print(f"--- {algo.name}: density ---")
        for degree in densities:
            graph = make_graph(sizes[1], degree)
            results["density"] += [run(graph, mode, main_workers) for mode in MODES]

    for name, rows in results.items():
        save(out / f"graph_{name}.csv", rows)
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
