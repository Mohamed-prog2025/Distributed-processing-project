"""
PageRank for the execution engine (Mohamed Magdy).

PageRank is an *iterative* algorithm, so it plugs into the engine the same way K-Means does
(see algorithms/base.py):

    init_state -> [ process_chunk(chunk, ranks)  (parallel)  ->  update ] x N  -> result

One iteration (push formulation, alpha = damping factor 0.85):

    new_rank[v] = (1 - alpha) / n
                + alpha * ( sum over edges u->v of rank[u] / outdeg[u]  +  dangling_mass / n )

where `dangling_mass` is the total rank of the nodes that have no outgoing edge
(they spread their rank evenly over all nodes - same convention as NetworkX).

How the work is divided
-----------------------
* `split` cuts the NODES into chunks of `chunk_size` source nodes. For every chunk it builds, ONCE,
  the arrays that never change between iterations (its edges, the 1/outdeg weights, ...).
* `process_chunk(chunk, ranks)` receives the CURRENT rank vector (the shared state - the engine
  sends the updated ranks to the workers at every iteration), computes the contribution of its
  source nodes and returns a small SPARSE partial: (destination nodes, summed contributions,
  dangling mass of the chunk).
* `update` (main process) adds all partials, applies the damping formula and checks convergence
  (L1 distance between two consecutive rank vectors < tol).

Because the engine hands the partials to `update` in task order, the result is the same in all three
modes (sequential, multi-core, distributed).

The algorithm is written from scratch; NetworkX is used only in the tests to check it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from algorithms.base import Algorithm


class PageRankAlgorithm(Algorithm):
    name = "PageRank"
    description = ("Iterative PageRank. Workers compute the rank contributions of a chunk of nodes "
                   "from the current ranks; the main process adds them and updates the ranks.")
    iterative = True

    def __init__(self, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-8):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._nodes: List[Any] = []        # main-process only (see __getstate__)
        self.last_delta: float = float("nan")

    def __getstate__(self):
        # The node list can be big and only the main process needs it -> never ship it to workers.
        d = self.__dict__.copy()
        d["_nodes"] = []
        return d

    # ------------------------------------------------------------------ #
    # data = {"graph": Graph}   (directed or undirected - an undirected edge counts both ways)
    # ------------------------------------------------------------------ #
    def init_state(self, data: Dict[str, Any]) -> np.ndarray:
        self._nodes = list(data["graph"].get_nodes())
        n = len(self._nodes)
        if n == 0:
            raise ValueError("the graph has no nodes")
        self.last_delta = float("nan")
        return np.full(n, 1.0 / n, dtype=np.float64)

    def split(self, data: Dict[str, Any], chunk_size: int) -> List[Dict[str, Any]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        graph = data["graph"]
        nodes = graph.get_nodes()
        n = len(nodes)
        index = {node: i for i, node in enumerate(nodes)}
        adj = graph.adj

        chunks: List[Dict[str, Any]] = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            src: List[int] = []
            dst: List[int] = []
            weight: List[float] = []
            dangling: List[int] = []
            for i in range(start, end):
                out = adj.get(nodes[i], ())
                if not out:
                    dangling.append(i)
                    continue
                w = 1.0 / len(out)
                for nb in out:
                    src.append(i)
                    dst.append(index[nb])
                    weight.append(w)
            dst_arr = np.asarray(dst, dtype=np.int64)
            uniq, inv = np.unique(dst_arr, return_inverse=True)
            chunks.append({
                "src": np.asarray(src, dtype=np.int64),     # source node of every edge
                "weight": np.asarray(weight, dtype=np.float64),   # 1 / outdeg(source)
                "uniq": uniq,                               # distinct destination nodes
                "inv": inv.astype(np.int64),                # edge -> position in `uniq`
                "dangling": np.asarray(dangling, dtype=np.int64),
            })
        return chunks

    # ------------------------------------------------------------------ #
    # Runs in the workers: pure function of (chunk, ranks)
    # ------------------------------------------------------------------ #
    def process_chunk(self, chunk: Dict[str, Any], state: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, float]:
        ranks = state
        contrib = ranks[chunk["src"]] * chunk["weight"]
        sums = np.bincount(chunk["inv"], weights=contrib, minlength=len(chunk["uniq"]))
        dangling_mass = float(ranks[chunk["dangling"]].sum()) if len(chunk["dangling"]) else 0.0
        return chunk["uniq"], sums, dangling_mass

    def estimate_cost(self, chunk: Dict[str, Any]) -> float:
        # a chunk costs about as much as the number of edges it has
        return float(len(chunk["src"]) + len(chunk["dangling"]) + 1)

    # ------------------------------------------------------------------ #
    # Main process
    # ------------------------------------------------------------------ #
    def update(self, state: np.ndarray, partials: List[Tuple[np.ndarray, np.ndarray, float]]) -> Tuple[np.ndarray, bool]:
        n = len(state)
        incoming = np.zeros(n, dtype=np.float64)
        dangling_mass = 0.0
        for uniq, sums, dm in partials:             # task order -> same floating-point order in every mode
            incoming[uniq] += sums
            dangling_mass += dm
        new = (1.0 - self.alpha) / n + self.alpha * (incoming + dangling_mass / n)
        new /= new.sum()                            # remove rounding drift; ranks always sum to 1
        self.last_delta = float(np.abs(new - state).sum())
        return new, self.last_delta < self.tol

    def result(self, state: np.ndarray) -> Dict[Any, float]:
        return {node: float(r) for node, r in zip(self._nodes, state)}


# --------------------------------------------------------------------------- #
# Plain single-loop reference (no chunks, no engine). Used as the "sequential baseline"
# and as an independent check of the chunked version in the tests.
# --------------------------------------------------------------------------- #
def pagerank_reference(graph, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-8):
    """Straightforward PageRank power iteration. Returns (ranks_dict, iterations)."""
    nodes = graph.get_nodes()
    n = len(nodes)
    rank = {v: 1.0 / n for v in nodes}
    it = 0
    for it in range(1, max_iter + 1):
        dangling = sum(rank[v] for v in nodes if not graph.adj[v])
        new = {v: (1.0 - alpha) / n + alpha * dangling / n for v in nodes}
        for u in nodes:
            out = graph.adj[u]
            if out:
                share = alpha * rank[u] / len(out)
                for v in out:
                    new[v] += share
        total = sum(new.values())
        new = {v: r / total for v, r in new.items()}
        delta = sum(abs(new[v] - rank[v]) for v in nodes)
        rank = new
        if delta < tol:
            break
    return rank, it
