from algorithms import Graph, DegreeCentralityAlgorithm
from engine import ExecutionEngine


def main():
    graph = Graph()

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "D")
    graph.add_edge("C", "D")
    graph.add_node("E")

    data = {"graph": graph}

    engine = ExecutionEngine()
    algo = DegreeCentralityAlgorithm()

    sequential = engine.run(
        algo, data,
        mode="sequential",
        chunk_size=2
    )

    multicore = engine.run(
        algo, data,
        mode="multiprocessing",
        n_workers=2,
        chunk_size=2
    )

    distributed = engine.run(
        algo, data,
        mode="distributed",
        n_workers=2,
        chunk_size=2
    )

    print("Sequential:", sequential.result)
    print("Multi-core:", multicore.result)
    print("Distributed:", distributed.result)

    print("\nMulti-core Match:", sequential.result == multicore.result)
    print("Distributed Match:", sequential.result == distributed.result)


if __name__ == "__main__":
    main()