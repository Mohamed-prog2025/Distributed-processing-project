import unittest
import networkx as nx
from algorithms.graph import Graph
from algorithms.bfs import BFSAlgorithm
from algorithms.degree_centrality import DegreeCentralityAlgorithm


class TestGraphAlgorithms(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        self.graph.add_edge("A", "B")
        self.graph.add_edge("A", "C")
        self.graph.add_edge("B", "D")
        self.graph.add_edge("C", "D")
        self.graph.add_node("E")

    def test_graph_representation(self):
        self.assertEqual(self.graph.number_of_nodes(), 5)
        self.assertEqual(self.graph.number_of_edges(), 4)

    def test_bfs_uneven_chunks(self):
        algo = BFSAlgorithm()
        data = {"graph": self.graph, "sources": ["A", "B", "C", "D", "E"]}

        chunks = algo.split(data, chunk_size=2)
        self.assertEqual(len(chunks), 3)  # أحجام الـ chunks: 2, 2, 1

        partials = [algo.process_chunk(chunk) for chunk in chunks]
        result = algo.combine(partials)

        self.assertEqual(set(result.keys()), {"A", "B", "C", "D", "E"})
        self.assertEqual(result["A"], {"A": 0, "B": 1, "C": 1, "D": 2})
        self.assertEqual(result["E"], {"E": 0})

    def test_degree_centrality_uneven_chunks(self):
        algo = DegreeCentralityAlgorithm()
        data = {"graph": self.graph}

        chunks = algo.split(data, chunk_size=2)
        partials = [algo.process_chunk(chunk) for chunk in chunks]
        result = algo.combine(partials)

        for node in ["A", "B", "C", "D"]:
            self.assertAlmostEqual(result[node], 0.5)
        self.assertAlmostEqual(result["E"], 0.0)

    def test_matches_networkx_undirected(self):
        nx_g = nx.erdos_renyi_graph(n=25, p=0.25, seed=42)
        g = Graph(directed=False)
        g.add_node_list = [g.add_node(n) for n in nx_g.nodes()]
        for u, v in nx_g.edges():
            g.add_edge(u, v)

        # التحقق من BFS
        bfs = BFSAlgorithm()
        sources = list(nx_g.nodes())[:7]  # لا يقبل القسمة على chunk_size=3
        bfs_chunks = bfs.split({"graph": g, "sources": sources}, chunk_size=3)
        bfs_res = bfs.combine([bfs.process_chunk(c) for c in bfs_chunks])

        for s in sources:
            expected_lengths = nx.single_source_shortest_path_length(nx_g, s)
            self.assertEqual(bfs_res[s], expected_lengths)

        # التحقق من Degree Centrality
        dc = DegreeCentralityAlgorithm()
        dc_chunks = dc.split({"graph": g}, chunk_size=4)
        dc_res = dc.combine([dc.process_chunk(c) for c in dc_chunks])
        expected_dc = nx.degree_centrality(nx_g)

        for node, val in expected_dc.items():
            self.assertAlmostEqual(dc_res[node], val, places=6)

    def test_directed_graph_degree_centrality(self):
        g = Graph(directed=True)
        g.add_edge("A", "B")
        g.add_edge("C", "B")
        g.add_edge("B", "D")

        dc = DegreeCentralityAlgorithm()
        chunks = dc.split({"graph": g}, chunk_size=2)
        res = dc.combine([dc.process_chunk(c) for c in chunks])

        # إجمالي العقد = 4 -> المقام = 3
        # B لها 2 داخل و1 خارج = 3 -> 3/3 = 1.0
        self.assertAlmostEqual(res["B"], 1.0)
        # A لها 0 داخل و1 خارج = 1 -> 1/3
        self.assertAlmostEqual(res["A"], 1 / 3)


if __name__ == "__main__":
    unittest.main()