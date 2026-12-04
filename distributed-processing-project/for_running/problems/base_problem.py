"""
The contract between the Execution Engine and every algorithm.

Every algorithm (K-Means, Graph, Monte Carlo, ...) subclasses `Algorithm`.
The engine only ever talks to this interface, so the SAME algorithm code runs
unchanged in Sequential, Multi-Core and Distributed mode.

Rules for algorithm authors
---------------------------
1. The class must live in an importable module (not inside a function) and
   must be picklable (keep its attributes small: numbers, small arrays, ...).
   Big data goes in `data`, NOT in `self`.
2. `process_chunk` must be a pure function of (chunk, state): no globals, no
   printing, no GUI calls. It runs inside worker processes.
3. Partial results returned by `process_chunk` should be small
   (counts, sums, a few arrays), because they travel back to the main process.

Two kinds of algorithms
-----------------------
* Single-pass (Monte Carlo, BFS from many sources, degree centrality, ...):
      split -> process_chunk (parallel) -> combine
* Iterative (K-Means, PageRank, ...): set `iterative = True`:
      init_state -> [ process_chunk(chunk, state) (parallel) -> update ] x N
      -> result
  The engine repeats the parallel step until `update` says "converged" or
  `max_iter` is reached.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Tuple


class Algorithm(ABC):
    #: Human readable name (shown in the GUI)
    name: str = "algorithm"
    #: Short description (shown in the GUI, Screen 2)
    description: str = ""
    #: True for algorithms that repeat the parallel step (K-Means, PageRank)
    iterative: bool = False
    #: Upper bound of iterations for iterative algorithms
    max_iter: int = 100

    # ------------------------------------------------------------------ #
    # Required
    # ------------------------------------------------------------------ #
    @abstractmethod
    def split(self, data: Any, chunk_size: int) -> List[Any]:
        """Cut the workload into independent chunks (= tasks).

        `chunk_size` is the number of data items per chunk (points, samples,
        source nodes, ...). Return a list; element i is task i.
        """

    @abstractmethod
    def process_chunk(self, chunk: Any, state: Any = None) -> Any:
        """Process ONE chunk and return a small partial result.

        `state` is None for single-pass algorithms, and the current shared
        state (e.g. the K-Means centers) for iterative ones.
        """

    # ------------------------------------------------------------------ #
    # Single-pass algorithms implement this
    # ------------------------------------------------------------------ #
    def combine(self, partials: List[Any]) -> Any:
        """Merge the partial results (ordered by task id) into the final result."""
        raise NotImplementedError(f"{type(self).__name__}.combine() is not implemented")

    # ------------------------------------------------------------------ #
    # Iterative algorithms implement these three instead of combine()
    # ------------------------------------------------------------------ #
    def init_state(self, data: Any) -> Any:
        """Create the initial shared state (e.g. pick K initial centers)."""
        return None

    def update(self, state: Any, partials: List[Any]) -> Tuple[Any, bool]:
        """Merge partials into a NEW state. Return (new_state, converged)."""
        raise NotImplementedError(f"{type(self).__name__}.update() is not implemented")

    def result(self, state: Any) -> Any:
        """Turn the final state into the result returned to the user."""
        return state

    # ------------------------------------------------------------------ #
    # Optional hint for load balancing (static_lpt / dynamic_lpt scheduling)
    # ------------------------------------------------------------------ #
    def estimate_cost(self, chunk: Any) -> float:
        """Relative cost of a chunk. Default: all chunks cost the same."""
        return 1.0
