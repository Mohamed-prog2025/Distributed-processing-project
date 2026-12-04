"""Load balancing: assignment strategies and imbalance measurements."""
import heapq


def assign_contiguous(costs, n_workers):
    """BEFORE: the same NUMBER of tasks per worker, in order, ignoring their size."""
    base, extra = divmod(len(costs), n_workers)
    plan, start = [], 0
    for w in range(n_workers):
        count = base + (1 if w < extra else 0)
        plan.append(list(range(start, start + count)))
        start += count
    return plan


def assign_lpt(costs, n_workers):
    """AFTER: Longest Processing Time first.

    Take tasks from the largest to the smallest and give each one to the worker
    with the smallest total estimated cost so far.
    """
    plan = [[] for _ in range(n_workers)]
    heap = [(0, w) for w in range(n_workers)]
    for i in sorted(range(len(costs)), key=lambda i: -costs[i]):
        load, w = heapq.heappop(heap)
        plan[w].append(i)
        heapq.heappush(heap, (load + costs[i], w))
    return plan


STRATEGIES = {"contiguous": assign_contiguous, "lpt": assign_lpt}


def worker_stats(records, wall_time, n_workers):
    """Per-worker busy/idle time. Workers that got no task appear with zero."""
    busy, count = {}, {}
    for r in records:
        busy[r.worker] = busy.get(r.worker, 0.0) + r.duration
        count[r.worker] = count.get(r.worker, 0) + 1
    rows = [{"worker": w, "tasks": count[w], "busy_s": busy[w]} for w in sorted(busy)]
    rows += [{"worker": f"idle-{i}", "tasks": 0, "busy_s": 0.0}
             for i in range(n_workers - len(rows))]
    for row in rows:
        row["idle_s"] = max(wall_time - row["busy_s"], 0.0)
        row["utilization"] = row["busy_s"] / wall_time if wall_time else 0.0
    return rows


def balance_summary(records, wall_time, n_workers):
    busy = [row["busy_s"] for row in worker_stats(records, wall_time, n_workers)]
    # after a failure there can be more worker ids than n_workers
    mean = sum(busy) / n_workers
    longest = max(busy, default=0.0)
    return {
        "max_busy_s": longest,
        "mean_busy_s": mean,
        "imbalance": longest / mean - 1 if mean else 0.0,   # 0 = perfectly balanced
        "utilization": sum(busy) / (n_workers * wall_time) if wall_time else 0.0,
    }
