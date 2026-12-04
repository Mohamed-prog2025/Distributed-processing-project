"""
Worker-side code. This module is imported inside worker processes (spawned
processes / Dask workers), so keep it light and free of GUI/engine imports.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class TaskResult:
    task_id: int
    ok: bool
    partial: Any = None
    error: Optional[str] = None
    duration: float = 0.0   # seconds inside process_chunk, measured in the worker
    start: float = 0.0      # wall-clock (time.time) when the task started
    end: float = 0.0        # wall-clock when it finished
    worker: str = ""        # which worker executed it


@dataclass(frozen=True)
class FaultInjection:
    """Deterministic one-shot failures, to test/demonstrate fault tolerance.

    fail_tasks : task ids that raise an exception the first time they run.
    crash_tasks: task ids that KILL their worker process the first time they run
                 (in sequential mode this degrades to an exception).
    marker_dir : directory used to remember that a failure already happened, so
                 the retry/reschedule succeeds (works across processes).
    """
    fail_tasks: frozenset = frozenset()
    crash_tasks: frozenset = frozenset()
    marker_dir: str = ""

    def _first_time(self, kind: str, task_id: int) -> bool:
        path = os.path.join(self.marker_dir, f"{kind}_{task_id}")
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False

    def apply(self, task_id: int, allow_crash: bool) -> None:
        if task_id in self.crash_tasks and self._first_time("crash", task_id):
            if allow_crash:
                os._exit(1)  # simulate a worker dying abruptly
            raise RuntimeError(f"injected crash (task {task_id})")
        if task_id in self.fail_tasks and self._first_time("fail", task_id):
            raise RuntimeError(f"injected failure (task {task_id})")


def worker_label() -> str:
    if "distributed.worker" in sys.modules:
        try:
            from distributed import get_worker
            return f"dask-{get_worker().name}"
        except Exception:
            pass
    return f"proc-{os.getpid()}"


def execute_task(algo, task_id: int, chunk, state, injection: Optional[FaultInjection],
                 allow_crash: bool) -> TaskResult:
    """Run one task and ALWAYS return a TaskResult (exceptions are captured)."""
    label = worker_label()
    start = time.time()
    t0 = time.perf_counter()
    try:
        if injection is not None:
            injection.apply(task_id, allow_crash)
        partial = algo.process_chunk(chunk, state)
        ok, err = True, None
    except Exception as exc:  # noqa: BLE001 - we want to report any failure
        partial, ok, err = None, False, f"{type(exc).__name__}: {exc}"
    return TaskResult(task_id, ok, partial, err, time.perf_counter() - t0,
                      start, time.time(), label)


def warmup(algo) -> int:
    """Makes the worker import the algorithm's module (and numpy) before timing."""
    time.sleep(0.05)
    return os.getpid()
