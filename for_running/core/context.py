"""Per-run bookkeeping shared by the engine and the executors."""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from engine.tasks import FaultInjection, TaskResult


class RunContext:
    def __init__(self, mode: str, max_retries: int, injection: Optional[FaultInjection],
                 stop_event: threading.Event,
                 progress_callback: Optional[Callable[[Dict[str, Any]], None]],
                 event_callback: Optional[Callable[[Dict[str, Any]], None]]):
        self.mode = mode
        self.max_retries = max_retries
        self.injection = injection
        self.stop_event = stop_event
        self.progress_callback = progress_callback
        self.event_callback = event_callback

        self.epoch0 = time.time()           # wall-clock origin of the run
        self.t0 = time.perf_counter()
        self._last_emit = 0.0

        self.records: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.completed = 0
        self.failed = 0
        self.retried = 0

        self.iteration = 1
        self.max_iter = 1
        self.batch_total = 0
        self.batch_done = 0
        self.batch_failed = 0
        self.in_flight = 0
        self.n_workers = 1
        self.attempts: Dict[int, int] = defaultdict(int)
        self.infra_failures: Dict[int, int] = defaultdict(int)

    # ------------------------------------------------------------------ #
    def begin_batch(self, n_tasks: int, iteration: int, max_iter: int) -> None:
        self.batch_total, self.batch_done, self.batch_failed = n_tasks, 0, 0
        self.iteration, self.max_iter = iteration, max_iter
        self.attempts.clear()
        self.infra_failures.clear()
        self.emit_progress(force=True)

    def should_stop(self) -> bool:
        return self.stop_event.is_set()

    def event(self, kind: str, **info: Any) -> None:
        e = {"time": round(time.time() - self.epoch0, 4), "event": kind, **info}
        self.events.append(e)
        if self.event_callback:
            try:
                self.event_callback(e)
            except Exception:  # a broken GUI callback must never break the run
                pass

    def record(self, r: TaskResult) -> bool:
        """Register a finished attempt. Returns True if the task must be retried."""
        if not r.ok:
            self.attempts[r.task_id] += 1
            self.event("task_failed", task_id=r.task_id, worker=r.worker,
                       error=r.error, attempt=self.attempts[r.task_id])
            if self.attempts[r.task_id] <= self.max_retries:
                self.retried += 1
                self.event("task_retry", task_id=r.task_id, attempt=self.attempts[r.task_id] + 1)
                return True
            self.failed += 1
            self.batch_failed += 1
        else:
            self.completed += 1
            self.batch_done += 1
        self.records.append({
            "iteration": self.iteration, "task_id": r.task_id, "worker_raw": r.worker,
            "worker": r.worker, "start": round(r.start - self.epoch0, 6),
            "end": round(r.end - self.epoch0, 6), "duration": r.duration,
            "ok": r.ok, "attempts": self.attempts[r.task_id] + (1 if r.ok else 0),
            "error": r.error,
        })
        self.emit_progress()
        return False

    def progress(self) -> Dict[str, Any]:
        finished = self.batch_done + self.batch_failed
        return {
            "mode": self.mode,
            "iteration": self.iteration,
            "max_iter": self.max_iter,
            "tasks_total": self.batch_total,
            "tasks_done": self.batch_done,
            "tasks_failed": self.batch_failed,
            "completed_tasks_total": self.completed,
            "failed_tasks_total": self.failed,
            "retried_tasks_total": self.retried,
            "in_flight": self.in_flight,
            "n_workers": self.n_workers,
            "percent": round(100.0 * finished / self.batch_total, 1) if self.batch_total else 100.0,
            "elapsed": round(time.perf_counter() - self.t0, 3),
        }

    def emit_progress(self, force: bool = False) -> None:
        if not self.progress_callback:
            return
        now = time.perf_counter()
        last_task = self.batch_total and (self.batch_done + self.batch_failed) >= self.batch_total
        if force or last_task or now - self._last_emit >= 0.05:
            self._last_emit = now
            try:
                self.progress_callback(self.progress())
            except Exception:
                pass
