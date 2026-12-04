import unittest
import networkx as nx

from algorithms import Graph, BFSAlgorithm, DegreeCentralityAlgorithm
from engine import ExecutionEngine


def _dask_available():
    try:
        import dask.distributed
        return True
    except ImportError:
        return False


class TestGraphExecutionModes(unittest.TestCase):

    def setUp(self):
        self.graph = Graph()
        self.graph.add_edge("A", "B")
        self.graph.add_edge("A", "C")
        self.graph.add_edge("B", "D")
        self.graph.add_edge("C", "D")
        self.graph.add_edge("F", "G")
        self.graph.add_node("E")

        self.engine = ExecutionEngine()

        self.bfs = BFSAlgorithm()
        self.bfs_data = {
            "graph": self.graph,
            "sources": ["A", "F", "E"],
        }

        self.degree = DegreeCentralityAlgorithm()
        self.degree_data = {"graph": self.graph}

    def _assert_all_modes_match(self, algo, data, chunk_size):
        seq = self.engine.run(
            algo, data,
            mode="sequential",
            chunk_size=chunk_size
        )

        mc_one = self.engine.run(
            algo, data,
            mode="multiprocessing",
            n_workers=1,
            chunk_size=chunk_size
        )

        mc_many = self.engine.run(
            algo, data,
            mode="multiprocessing",
            n_workers=4,
            chunk_size=chunk_size
        )

        self.assertEqual(seq.result, mc_one.result)
        self.assertEqual(seq.result, mc_many.result)

        if _dask_available():
            dist = self.engine.run(
                algo, data,
                mode="distributed",
                n_workers=2,
                chunk_size=chunk_size
            )
            self.assertEqual(seq.result, dist.result)

    def test_bfs_across_modes_and_edge_cases(self):
        self._assert_all_modes_match(
            self.bfs, self.bfs_data, chunk_size=2
        )

    def test_degree_centrality_across_modes_and_edge_cases(self):
        self._assert_all_modes_match(
            self.degree, self.degree_data, chunk_size=3
        )

    def test_bfs_matches_networkx_reference(self):
        nx_graph = self.graph.to_networkx()

        expected = {
            source: dict(
                nx.single_source_shortest_path_length(nx_graph, source)
            )
            for source in self.bfs_data["sources"]
        }

        actual = self.engine.run(
            self.bfs,
            self.bfs_data,
            mode="sequential",
            chunk_size=2
        ).result

        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)