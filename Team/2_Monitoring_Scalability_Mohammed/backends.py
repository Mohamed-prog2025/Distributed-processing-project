"""Runs a list of tasks in one of the three modes while feeding the Monitor.

A task is (task_id, estimated_cost, args) and is executed as func(*args).
strategy: "auto" (the pool / Dask scheduler decides), "contiguous" or "lpt".
Use "auto" for the fault-tolerance scenario: pinned tasks cannot leave a dead worker.
"""
import multiprocessing
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager

from load_balancing import STRATEGIES
from monitoring import Monitor, dask_probe, timed_call


def _placement(tasks, n_workers, strategy):
    """List of (task, worker_index or None) in submission order."""
    if strategy == "auto":
        return [(t, None) for t in tasks]
    plan = STRATEGIES[strategy]([t[1] for t in tasks], n_workers)
    return [(tasks[i], w) for w, indexes in enumerate(plan) for i in indexes]


class Backend:
    def __init__(self, mode, n_workers, pools=None, client=None):
        self.mode, self.n_workers = mode, n_workers
        self.pools, self.client = pools, client
        self.last_run_prefix = ""

    def run(self, func, tasks, strategy="auto", interval=0.1, on_monitor=None):
        """Returns (results {task_id: value}, wall_time, monitor)."""
        probe = dask_probe(self.client) if self.client else None
        monitor = Monitor(self.mode, self.n_workers, len(tasks), interval, probe)
        if on_monitor:
            on_monitor(monitor)          # lets the GUI keep a reference for status()
        results = {}

        def collect(task_id, get):
            try:
                value, record = get()
            except Exception as exc:
                monitor.task_failed(task_id, exc)
            else:
                results[task_id] = value
                monitor.task_done(record)

        monitor.start()
        began = time.perf_counter()
        try:
            if self.mode == "sequential":
                for task_id, _, args in tasks:
                    collect(task_id, lambda: timed_call(func, task_id, args))
            elif self.mode == "multicore":
                futures = {}
                for (task_id, _, args), w in _placement(tasks, self.n_workers, strategy):
                    # "auto" uses one shared pool, otherwise one pool per worker
                    pool = self.pools[0 if w is None else w]
                    futures[pool.submit(timed_call, func, task_id, args)] = task_id
                for fut in as_completed(futures):
                    collect(futures[fut], fut.result)
            else:
                self._run_dask(func, tasks, strategy, collect)
            wall = monitor.wall_time = time.perf_counter() - began
        finally:
            monitor.stop()
        return results, wall, monitor

    def _run_dask(self, func, tasks, strategy, collect):
        from distributed import as_completed as dask_as_completed
        self.last_run_prefix = f"task-{uuid.uuid4().hex[:8]}"
        addresses = sorted(self.client.run_on_scheduler(
            lambda dask_scheduler: list(dask_scheduler.workers)))
        futures = {}
        for (task_id, _, args), w in _placement(tasks, self.n_workers, strategy):
            options = {"key": f"{self.last_run_prefix}-{task_id}", "pure": False}
            if w is not None:
                options.update(workers=[addresses[w]], allow_other_workers=False)
            futures[self.client.submit(timed_call, func, task_id, args, **options)] = task_id
        for fut in dask_as_completed(list(futures)):
            collect(futures[fut], fut.result)


def _warmup():
    import numpy  # noqa: F401  (load it before timing starts)
    time.sleep(0.2)
    return os.getpid()


def _start_all(pool, size):
    """Waits until every process of the pool has started and answered."""
    ready = set()
    for _ in range(100):
        ready.update(f.result() for f in [pool.submit(_warmup) for _ in range(size)])
        if len(ready) >= size:
            return
    raise RuntimeError(f"only {len(ready)} of {size} worker processes started")


@contextmanager
def open_backend(mode, n_workers=1, strategy="auto", dashboard_address=":0"):
    """Starts the workers BEFORE timing begins and closes them afterwards."""
    if mode == "sequential":
        yield Backend(mode, 1)
    elif mode == "multicore":
        sizes = [n_workers] if strategy == "auto" else [1] * n_workers
        context = multiprocessing.get_context("spawn")   # same behaviour as Windows
        pools = [ProcessPoolExecutor(max_workers=s, mp_context=context) for s in sizes]
        try:
            for pool, size in zip(pools, sizes):
                _start_all(pool, size)
            yield Backend(mode, n_workers, pools=pools)
        finally:
            for p in pools:
                p.shutdown()
    elif mode == "dask":
        from distributed import Client, LocalCluster
        with LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True,
                          dashboard_address=dashboard_address) as cluster:
            with Client(cluster) as client:
                client.wait_for_workers(n_workers)
                client.run(_warmup)
                yield Backend(mode, n_workers, client=client)
    else:
        raise ValueError(f"unknown mode: {mode}")
