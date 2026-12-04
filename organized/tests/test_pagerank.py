"""
PageRank tests (Mohamed Magdy).   Run from the project root:

    python -m pytest tests/test_pagerank.py -q
    python -m unittest tests.test_pagerank -v

Checks (project spec, section 8):
  * all three modes give the same ranks (and the same number of iterations)
  * ranks match NetworkX's pagerank within 1e-6
  * a chunk size that does not divide the node count: no node lost or counted twice
  * one worker, more workers than chunks, tiny and larger graphs
"""
import random
import unittest

import networkx as nx
import numpy as np

from algorithms import Graph, PageRankAlgorithm, pagerank_reference
from engine import ExecutionEngine

TOL_NX = 1e-6


def _dask_available():
    try:
        import dask.distributed  # noqa: F401
        return True
    except ImportError:
        return False


def make_graph(n, m, seed=1, directed=True):
    rnd = random.Random(seed)
    g = Graph(directed=directed)
    for v in range(n):
        g.add_node(v)
    for _ in range(m):
        g.add_edge(rnd.randrange(n), rnd.randrange(n))
    return g


def nx_ranks(graph):
    return nx.pagerank(graph.to_networkx(), alpha=0.85, tol=1e-12, max_iter=1000)


def max_diff(a, b):
    assert a.keys() == b.keys()
    return max(abs(a[k] - b[k]) for k in a)


class PageRankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = ExecutionEngine()
        cls.algo = PageRankAlgorithm(alpha=0.85, max_iter=300, tol=1e-12)

    def run_mode(self, g, mode="sequential", workers=2, chunk=10):
        r = self.eng.run(self.algo, {"graph": g}, mode=mode, n_workers=workers, chunk_size=chunk)
        self.assertEqual(r.status, "completed", r.error)
        return r

    # ---------------- correctness vs NetworkX ----------------
    def test_matches_networkx_directed_with_dangling_nodes(self):
        g = make_graph(60, 150, seed=3)            # sparse -> several nodes without out-edges
        self.assertTrue(any(not g.adj[v] for v in g.adj))
        self.assertLess(max_diff(self.run_mode(g, chunk=7).result, nx_ranks(g)), TOL_NX)

    def test_matches_networkx_undirected(self):
        g = make_graph(50, 200, seed=4, directed=False)
        self.assertLess(max_diff(self.run_mode(g, chunk=9).result, nx_ranks(g)), TOL_NX)

    def test_matches_plain_reference(self):
        g = make_graph(80, 400, seed=5)
        ref, _ = pagerank_reference(g, tol=1e-12, max_iter=300)
        self.assertLess(max_diff(self.run_mode(g, chunk=13).result, ref), 1e-10)

    def test_ranks_sum_to_one_and_are_positive(self):
        g = make_graph(40, 100, seed=6)
        ranks = self.run_mode(g, chunk=6).result
        self.assertAlmostEqual(sum(ranks.values()), 1.0, places=9)
        self.assertTrue(all(r > 0 for r in ranks.values()))

    def test_known_small_graph(self):
        # A -> B -> C -> A  (a cycle): every node must get exactly 1/3
        g = Graph(directed=True)
        for u, v in (("A", "B"), ("B", "C"), ("C", "A")):
            g.add_edge(u, v)
        for v in self.run_mode(g, chunk=1).result.values():
            self.assertAlmostEqual(v, 1 / 3, places=9)

    # ---------------- the three modes agree ----------------
    def test_all_modes_identical(self):
        g = make_graph(120, 500, seed=7)
        seq = self.run_mode(g, "sequential", chunk=25)
        mc = self.run_mode(g, "multiprocessing", workers=3, chunk=25)
        self.assertEqual(seq.metrics.iterations, mc.metrics.iterations)
        self.assertLess(max_diff(seq.result, mc.result), 1e-12)
        if _dask_available():
            dist = self.run_mode(g, "distributed", workers=2, chunk=25)
            self.assertEqual(seq.metrics.iterations, dist.metrics.iterations)
            self.assertLess(max_diff(seq.result, dist.result), 1e-12)

    def test_result_does_not_depend_on_chunk_size(self):
        g = make_graph(37, 120, seed=8)              # 37 is prime -> no chunk size divides it
        base = self.run_mode(g, chunk=37).result
        for chunk in (1, 2, 5, 10, 36, 100):
            self.assertLess(max_diff(self.run_mode(g, chunk=chunk).result, base), 1e-12, f"chunk={chunk}")

    # ---------------- edge cases ----------------
    def test_one_worker_and_more_workers_than_chunks(self):
        g = make_graph(30, 90, seed=9)
        base = self.run_mode(g, chunk=30).result            # a single chunk
        self.assertLess(max_diff(self.run_mode(g, "multiprocessing", workers=1, chunk=10).result, base), 1e-12)
        self.assertLess(max_diff(self.run_mode(g, "multiprocessing", workers=8, chunk=15).result, base), 1e-12)

    def test_single_node_and_no_edges(self):
        g = Graph(directed=True)
        g.add_node("x")
        self.assertAlmostEqual(self.run_mode(g, chunk=1).result["x"], 1.0)
        g2 = Graph(directed=True)
        for v in range(5):
            g2.add_node(v)                                   # every node is dangling -> uniform ranks
        for r in self.run_mode(g2, chunk=2).result.values():
            self.assertAlmostEqual(r, 0.2)

    def test_self_loops_and_duplicate_edges(self):
        g = Graph(directed=True)
        for u, v in ((0, 0), (0, 1), (0, 1), (1, 2), (2, 0), (3, 3)):
            g.add_edge(u, v)
        self.assertLess(max_diff(self.run_mode(g, chunk=2).result, nx_ranks(g)), TOL_NX)

    def test_empty_graph_and_bad_arguments(self):
        r = self.eng.run(self.algo, {"graph": Graph(directed=True)}, mode="sequential", chunk_size=5)
        self.assertEqual(r.status, "failed")             # the engine reports the error instead of raising
        self.assertIn("no nodes", r.error)
        with self.assertRaises(ValueError):
            PageRankAlgorithm(alpha=1.5)
        with self.assertRaises(ValueError):
            self.algo.split({"graph": make_graph(5, 5)}, 0)

    def test_stops_at_max_iter(self):
        algo = PageRankAlgorithm(max_iter=3, tol=0.0)        # tol 0 -> can never converge
        r = self.eng.run(algo, {"graph": make_graph(30, 90, seed=2)}, mode="sequential", chunk_size=10)
        self.assertEqual(r.metrics.iterations, 3)

    def test_larger_graph_matches_networkx(self):
        g = make_graph(1500, 9000, seed=10)
        r = self.run_mode(g, "multiprocessing", workers=2, chunk=200)
        self.assertLess(max_diff(r.result, nx_ranks(g)), TOL_NX)


if __name__ == "__main__":
    unittest.main(verbosity=2)
