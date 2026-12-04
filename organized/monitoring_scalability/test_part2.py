import pytest

from backends import open_backend
from demo_workload import simulate, split_even, split_skewed, tasks_from_sizes
from load_balancing import assign_contiguous, assign_lpt, balance_summary
from monitoring import Monitor, TaskRecord


def boom(x):
    if x == 2:
        raise ValueError("bad task")
    return x


@pytest.mark.parametrize("assign", [assign_contiguous, assign_lpt])
@pytest.mark.parametrize("n_tasks,n_workers", [(1, 1), (10, 3), (3, 8)])
def test_every_task_assigned_once(assign, n_tasks, n_workers):
    plan = assign(list(range(1, n_tasks + 1)), n_workers)
    assert len(plan) == n_workers
    assert sorted(i for p in plan for i in p) == list(range(n_tasks))


def test_lpt_balances_better():
    costs = [100, 90, 80, 10, 10, 10]
    load = lambda plan: max(sum(costs[i] for i in p) for p in plan)
    assert load(assign_lpt(costs, 2)) < load(assign_contiguous(costs, 2))


def test_uneven_chunks_lose_nothing():
    assert sum(split_even(100_003, 1000)) == 100_003
    assert sum(split_skewed(100_003, 7)) == 100_003


@pytest.mark.parametrize("mode,n,strategy", [
    ("multicore", 1, "auto"), ("multicore", 2, "contiguous"),
    ("multicore", 2, "lpt"), ("multicore", 6, "lpt")])
def test_modes_match_sequential(mode, n, strategy):
    tasks = tasks_from_sizes(split_even(10_003, 3000))
    with open_backend("sequential") as b:
        expected, _, _ = b.run(simulate, tasks)
    with open_backend(mode, n, strategy) as b:
        results, _, monitor = b.run(simulate, tasks, strategy)
    assert results == expected
    assert monitor.status()["completed"] == len(tasks)
    assert monitor.status()["progress"] == 1.0
    assert monitor.peak_ram_mb > 0


def test_failed_task_is_counted():
    with open_backend("multicore", 2) as b:
        results, _, monitor = b.run(boom, [(i, 1, (i,)) for i in range(4)])
    assert len(results) == 3 and monitor.status()["failed"] == 1


def test_failure_detected_and_rescheduled():
    """Simulated scheduler snapshots: worker A dies while running k-0."""
    info = lambda keys: {"name": "w", "cpu": 0, "memory_mb": 1,
                         "processing": keys, "in_memory": []}
    snaps = iter([{"A": info(["k-0"]), "B": info(["k-1"])},
                  {"B": info(["k-0"])}])
    m = Monitor("dask", 2, 2, probe=lambda: next(snaps))
    m.sample(); m.sample()
    m.task_done(TaskRecord(0, "B", 0, 1))
    m.task_done(TaskRecord(1, "B", 1, 2))
    assert [(e["event"], e["worker"]) for e in m.events] == [("worker_lost", "A")]
    assert m.rescheduled_tasks("k") == [{"task_key": "k-0", "from": "A", "to": "B"}]
    assert m.status()["active_workers"] == 1


def test_balance_summary_counts_idle_workers():
    s = balance_summary([TaskRecord(0, "A", 0, 2)], 2.0, 2)
    assert s["imbalance"] == pytest.approx(1.0)
    assert s["utilization"] == pytest.approx(0.5)
