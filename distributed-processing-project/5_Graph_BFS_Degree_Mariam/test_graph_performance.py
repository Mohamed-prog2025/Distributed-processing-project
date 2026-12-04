import random

from algorithms import BFSAlgorithm, DegreeCentralityAlgorithm, Graph
from engine import ExecutionEngine


def generate_graph(num_nodes, density, seed=42):
    random.seed(seed)
    graph = Graph()

    for node in range(num_nodes):
        graph.add_node(node)

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if random.random() < density:
                graph.add_edge(u, v)

    return graph


def run_performance_tests():
    engine = ExecutionEngine()

    graph_sizes = [50, 100]
    densities = [0.05, 0.20]

    modes = ["sequential", "multiprocessing", "distributed"]
    algorithms = [BFSAlgorithm(), DegreeCentralityAlgorithm()]

    for size in graph_sizes:
        for density in densities:
            graph = generate_graph(size, density)

            print("\n" + "=" * 55)
            print("Nodes:", graph.number_of_nodes())
            print("Edges:", graph.number_of_edges())
            print("Requested Density:", density)
            print("=" * 55)

            for algorithm in algorithms:
                if algorithm.name == "BFS":
                    data = {
                        "graph": graph,
                        "sources": graph.get_nodes()[:12],
                    }
                    chunk_size = 5
                else:
                    data = {"graph": graph}
                    chunk_size = 10

                results = {}
                print("\nAlgorithm:", algorithm.name)

                for mode in modes:
                    try:
                        output = engine.run(
                            algorithm,
                            data,
                            mode=mode,
                            n_workers=2,
                            chunk_size=chunk_size,
                        )
                        results[mode] = output.result
                        print(
                            f"{mode:15s} | Time: {output.metrics.total_time:.6f} seconds"
                        )
                    except Exception as exc:
                        print(f"{mode:15s} | Skipped / Error: {exc}")

                if "sequential" not in results:
                    print("Results Match: False (sequential failed)")
                else:
                    seq_res = results["sequential"]
                    for mode, res in results.items():
                        if mode != "sequential":
                            print(f"Matches sequential [{mode}]:", res == seq_res)


if __name__ == "__main__":
    run_performance_tests()