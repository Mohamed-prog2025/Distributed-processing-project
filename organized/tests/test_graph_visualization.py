from algorithms import Graph, DegreeCentralityAlgorithm
from algorithms.graph_visualization import (
    visualize_graph,
    visualize_degree_centrality
)


def main():
    graph = Graph()

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "D")
    graph.add_edge("C", "D")
    graph.add_node("E")

    algo = DegreeCentralityAlgorithm()

    data = {"graph": graph}

    chunks = algo.split(data, 2)

    partials = [
        algo.process_chunk(chunk)
        for chunk in chunks
    ]

    centrality = algo.combine(partials)

    visualize_graph(graph)

    visualize_degree_centrality(graph, centrality)


if __name__ == "__main__":
    main()