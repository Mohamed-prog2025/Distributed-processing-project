"""
ExecutionEngine - runs ANY `Algorithm` in Sequential / Multi-Core / Distributed
mode, with static or dynamic scheduling and a configurable chunk size, and
returns the result together with detailed performance metrics.

Quick use
---------
    from engine import ExecutionEngine
    engine = ExecutionEngine()
    out = engine.run(algo, data, mode="multiprocessing", n_workers=4,
                     chunk_size=10_000, scheduling="dynamic")
    out.result      # the algorithm's final result
    out.metrics     # RunMetrics (times, CPU, RAM, workers, tasks, ...)

Many runs in a row (keeps the process pool / Dask cluster alive -> fair timing):
    with engine.session("distributed", n_workers=4) as s:
        for cs in (100, 1000, 10_000):
            s.run(algo, data, chunk_size=cs)

From a GUI (keeps the window responsive):
    fut = engine.run_async(algo, data, mode="distributed", progress_callback=cb)
    ...  engine.stop()   # Stop button
    out = fut.result()
"""
from __future__ import annotations

import os
import pickle
import shutil
import tempfile
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from engine.context import RunContext
from engine.executors import BaseExecutor, make_executor
from engine.metrics import ResourceMonitor, RunMetrics
from engine.scheduling import SCHEDULING_MODES, make_plan
from engine.tasks import FaultInjection

MODES = ("sequential", "multiprocessing", "distributed")


@dataclass
class RunResult:
    result: Any
    metrics: RunMetrics
    status: str                       # completed | stopped | failed
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = self.metrics.to_dict()
        d["result"] = self.result
        d["error"] = self.error
        return d


class Session:
    """Keeps one executor (pool / cluster) alive for several consecutive runs."""

    def __init__(self, engine: "ExecutionEngine", mode: str, n_workers: int):
        self.engine, self.mode = engine, mode
        self.n_workers = 1 if mode == "sequential" else n_workers
        self.executor: BaseExecutor = make_executor(mode, self.n_workers)
        self.startup_time = 0.0

    def __enter__(self) -> "Session":
        t = time.perf_counter()
        self.executor.start()
        self.startup_time = time.perf_counter() - t
        return self

    def __exit__(self, *exc) -> None:
        self.executor.shutdown()

    def run(self, algo, data, **kwargs) -> RunResult:
        # the pool/cluster start-up cost is reported on the first run of the session only
        extra, self.startup_time = self.startup_time, 0.0
        return self.engine._run(self.executor, self.mode, self.n_workers, algo, data,
                                extra_startup=extra, **kwargs)

    def active_workers(self) -> int:
        fn = getattr(self.executor, "active_workers", None)
        return fn() if fn else self.n_workers


class ExecutionEngine:
    def __init__(self):
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------ #
    def stop(self) -> None:
        """Ask the current run to stop (Stop button). Pending tasks are cancelled."""
        self._stop_event.set()

    def session(self, mode: str, n_workers: Optional[int] = None) -> Session:
        self._check_mode(mode)
        return Session(self, mode, n_workers or os.cpu_count() or 1)

    def run(self, algo, data, mode: str = "sequential", n_workers: Optional[int] = None,
            **kwargs) -> RunResult:
        """One-shot run: starts the workers, runs, shuts them down."""
        self._check_mode(mode)
        with self.session(mode, n_workers) as s:
            return s.run(algo, data, **kwargs)

    def run_async(self, *args, **kwargs) -> Future:
        """Run in a background thread; returns a Future[RunResult]."""
        fut: Future = Future()

        def target():
            try:
                fut.set_result(self.run(*args, **kwargs))
            except BaseException as exc:  # noqa: BLE001
                fut.set_exception(exc)

        threading.Thread(target=target, daemon=True, name="engine-run").start()
        return fut

    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_mode(mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    def _run(self, executor: BaseExecutor, mode: str, n_workers: int, algo, data, *,
             chunk_size: int = 1000, scheduling: str = "dynamic", max_retries: int = 2,
             failure_policy: str = "abort", progress_callback: Optional[Callable] = None,
             event_callback: Optional[Callable] = None,
             stop_event: Optional[threading.Event] = None,
             inject_failures=(), inject_crashes=(), dask_scatter: bool = False,
             sample_interval: float = 0.25, extra_startup: float = 0.0) -> RunResult:
        if scheduling not in SCHEDULING_MODES:
            raise ValueError(f"scheduling must be one of {SCHEDULING_MODES}")
        if failure_policy not in ("abort", "skip"):
            raise ValueError("failure_policy must be 'abort' or 'skip'")
        if stop_event is None:
            self._stop_event.clear()
            stop_event = self._stop_event

        marker_dir = tempfile.mkdtemp(prefix="engine_faults_") if (inject_failures or inject_crashes) else ""
        injection = FaultInjection(frozenset(inject_failures), frozenset(inject_crashes), marker_dir) \
            if marker_dir else None

        ctx = RunContext(mode, max_retries, injection, stop_event, progress_callback, event_callback)
        ctx.n_workers = n_workers
        m = RunMetrics(algorithm=getattr(algo, "name", type(algo).__name__), mode=mode,
                       scheduling="n/a" if mode == "sequential" else scheduling,
                       n_workers=n_workers, chunk_size=chunk_size)
        monitor = ResourceMonitor(sample_interval)
        monitor.start()
        status, error, result = "completed", None, None
        try:
            # ---- startup / warm-up (excluded from total_time) -------------
            t = time.perf_counter()
            pinned = scheduling.startswith("static") and mode != "sequential"
            executor.warmup(algo, pinned)
            m.startup_time = extra_startup + (time.perf_counter() - t)

            ctx.epoch0, ctx.t0 = time.time(), time.perf_counter()

            # ---- split -----------------------------------------------------
            t = time.perf_counter()
            state = algo.init_state(data) if algo.iterative else None
            chunks = algo.split(data, chunk_size)
            n_tasks = len(chunks)
            costs = [algo.estimate_cost(c) for c in chunks] if scheduling.endswith("lpt") else None
            assignment, order = make_plan(scheduling, n_tasks, n_workers, costs) \
                if mode != "sequential" else (None, list(range(n_tasks)))
            m.split_time = time.perf_counter() - t
            m.n_tasks = n_tasks

            # size of the data that has to travel to the workers (measured, not timed)
            if mode != "sequential":
                m.payload_mb = round(sum(len(pickle.dumps(c, protocol=pickle.HIGHEST_PROTOCOL))
                                         for c in chunks) / 1048576, 3)

            # ---- parallel phase(s) -----------------------------------------
            t = time.perf_counter()
            handle = executor.prepare(chunks, dask_scatter)
            m.prepare_time = time.perf_counter() - t
            m.parallel_time += m.prepare_time

            max_iter = algo.max_iter if algo.iterative else 1
            partials = []
            for it in range(1, max_iter + 1):
                ctx.begin_batch(n_tasks, it, max_iter)
                t = time.perf_counter()
                results = executor.run_batch(algo, handle, state, assignment, order, ctx)
                m.parallel_time += time.perf_counter() - t

                if ctx.should_stop():
                    status = "stopped"
                    break
                if ctx.batch_failed and failure_policy == "abort":
                    status = "failed"
                    bad = sorted(r.task_id for r in results.values() if not r.ok)
                    error = f"{ctx.batch_failed} task(s) failed after {max_retries} retries: {bad[:10]}"
                    break
                partials = [results[i].partial for i in sorted(results) if results[i].ok]

                t = time.perf_counter()
                if algo.iterative:
                    state, converged = algo.update(state, partials)
                    m.combine_time += time.perf_counter() - t
                    m.iterations = it
                    if converged:
                        break
                else:
                    result = algo.combine(partials)
                    m.combine_time += time.perf_counter() - t
                    break
            if status == "completed" and algo.iterative:
                t = time.perf_counter()
                result = algo.result(state)
                m.combine_time += time.perf_counter() - t
        except Exception as exc:  # noqa: BLE001
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            ctx.event("run_error", error=error)
        finally:
            m.total_time = m.split_time + m.parallel_time + m.combine_time
            resources = monitor.stop()
            if marker_dir:
                shutil.rmtree(marker_dir, ignore_errors=True)

        m.status = status
        m.completed_tasks, m.failed_tasks, m.retried_tasks = ctx.completed, ctx.failed, ctx.retried
        m.task_records, m.events = ctx.records, ctx.events
        m.finalize(resources)
        if status != "completed":
            result = None
        ctx.emit_progress(force=True)
        return RunResult(result, m, status, error)
