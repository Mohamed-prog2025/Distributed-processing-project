"""
Task scheduling strategies.

Static  : every task is assigned to a worker BEFORE execution starts. A worker
          never helps another one, even if it finishes early.
Dynamic : tasks wait in a shared queue; a worker takes the next task as soon as
          it becomes free.

Names
-----
static       contiguous blocks      (worker 0 gets tasks 0..k, worker 1 next k ...)
static_rr    round-robin            (task i -> worker i % W)
static_lpt   cost-aware static      (Longest-Processing-Time-first greedy using
                                     algo.estimate_cost) = static load balancing
dynamic      shared queue, submission order = task order
dynamic_lpt  shared queue, most expensive tasks first (load-balanced dynamic)
"""
from __future__ import annotations

import heapq
from typing import List, Optional, Sequence, Tuple

SCHEDULING_MODES = ("static", "static_rr", "static_lpt", "dynamic", "dynamic_lpt")


def static_block(n_tasks: int, n_workers: int) -> List[int]:
    return [min(n_workers - 1, (i * n_workers) // max(n_tasks, 1)) for i in range(n_tasks)]


def static_round_robin(n_tasks: int, n_workers: int) -> List[int]:
    return [i % n_workers for i in range(n_tasks)]


def static_lpt(costs: Sequence[float], n_workers: int) -> List[int]:
    """Greedy LPT: biggest task first, always to the currently least loaded worker."""
    heap = [(0.0, w) for w in range(n_workers)]
    heapq.heapify(heap)
    assignment = [0] * len(costs)
    for tid in sorted(range(len(costs)), key=lambda i: -costs[i]):
        load, w = heapq.heappop(heap)
        assignment[tid] = w
        heapq.heappush(heap, (load + costs[tid], w))
    return assignment


def make_plan(scheduling: str, n_tasks: int, n_workers: int,
              costs: Optional[Sequence[float]]) -> Tuple[Optional[List[int]], List[int]]:
    """Return (assignment, submission_order).

    assignment is None for dynamic strategies (no pre-assignment).
    """
    if scheduling not in SCHEDULING_MODES:
        raise ValueError(f"scheduling must be one of {SCHEDULING_MODES}, got {scheduling!r}")
    order = list(range(n_tasks))
    if scheduling == "static":
        return static_block(n_tasks, n_workers), order
    if scheduling == "static_rr":
        return static_round_robin(n_tasks, n_workers), order
    if scheduling == "static_lpt":
        return static_lpt(costs or [1.0] * n_tasks, n_workers), order
    if scheduling == "dynamic_lpt":
        c = costs or [1.0] * n_tasks
        return None, sorted(order, key=lambda i: -c[i])
    return None, order  # dynamic
