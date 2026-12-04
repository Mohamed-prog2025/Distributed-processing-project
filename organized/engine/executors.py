"""
The three execution back-ends.

    SequentialExecutor        one process, no parallelism
    MultiprocessingExecutor   concurrent.futures.ProcessPoolExecutor (spawn)
    DaskExecutor              dask.distributed LocalCluster + Client

All of them implement the same two calls used by the engine:

    prepare(chunks)                      -> handle (may ship data, e.g. scatter)
    run_batch(algo, handle, state, assignment, order, ctx) -> {task_id: TaskResult}

* assignment is None  -> DYNAMIC scheduling (shared queue, free worker takes next task)
* assignment is a list-> STATIC scheduling (task i is pinned to worker assignment[i])

Fault handling (all modes): a task that raises is retried up to ctx.max_retries.
Parallel back-ends additionally survive the death of a worker process:
  * multiprocessing: the broken pool is rebuilt and unfinished tasks resubmitted
  * dask: the scheduler reschedules the tasks of the lost worker
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp
from typing import Any, Dict, List, Optional, Sequence

from engine.context import RunContext
from engine.tasks import TaskResult, execute_task, warmup

MAX_INFRA_RETRIES = 3   # how many times one task may be re-run after a worker died



def _shutdown_executor(exe, wait: bool) -> None:
    """Executor.shutdown(cancel_futures=True) exists only on Python >= 3.9; Python 3.8 raises TypeError."""
    try:
        exe.shutdown(wait=wait, cancel_futures=True)
    except TypeError:
        exe.shutdown(wait=wait)

class _NotReady(Exception):
    """Result of a finished future could not be fetched yet (e.g. its worker just died)."""


class BaseExecutor:
    mode = "base"

    def __init__(self, n_workers: int):
        self.n_workers = n_workers

    # lifecycle -------------------------------------------------------------
    def start(self) -> None: ...
    def shutdown(self) -> None: ...
    def warmup(self, algo, pinned: bool) -> None: ...
    def prepare(self, chunks: List[Any], scatter: bool = False) -> List[Any]:
        return chunks

    def run_batch(self, algo, handle, state, assignment, order, ctx: RunContext) -> Dict[int, TaskResult]:
        raise NotImplementedError

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()


# =========================================================================== #
class SequentialExecutor(BaseExecutor):
    mode = "sequential"

    def __init__(self, n_workers: int = 1):
        super().__init__(1)

    def run_batch(self, algo, handle, state, assignment, order, ctx):
        results: Dict[int, TaskResult] = {}
        for tid in order:
            while True:
                if ctx.should_stop():
                    return results
                ctx.in_flight = 1
                r = execute_task(algo, tid, handle[tid], state, ctx.injection, False)
                r.worker = "main"
                if not ctx.record(r):
                    results[tid] = r
                    break
        ctx.in_flight = 0
        return results


# =========================================================================== #
class _ParallelBase(BaseExecutor):
    """Shared submit / wait / retry loop for the two parallel back-ends."""

    infra_errors: tuple = ()

    # --- hooks implemented by subclasses ------------------------------------
    def _submit(self, algo, tid, chunk, state, worker_idx, ctx): raise NotImplementedError
    def _wait_any(self, futures) -> set: raise NotImplementedError
    def _cancel(self, futures) -> None: raise NotImplementedError
    def _recover(self, fut, exc, ctx) -> None: ...
    def _check_health(self, ctx, futures, pinned, force=False) -> list: return []   # futures to resubmit
    def _result(self, fut): return fut.result()

    def run_batch(self, algo, handle, state, assignment, order, ctx):
        results: Dict[int, TaskResult] = {}
        pending: Dict[Any, int] = {}

        def submit(tid: int) -> None:
            w = assignment[tid] if assignment is not None else None
            pending[self._submit(algo, tid, handle[tid], state, w, ctx)] = tid

        for tid in order:
            submit(tid)
        ctx.in_flight = len(pending)

        while pending:
            if ctx.should_stop():
                self._cancel(list(pending))
                ctx.event("stopped", unfinished_tasks=len(pending))
                break
            # worker health: detect lost workers, reschedule tasks that cannot recover alone
            for fut in self._check_health(ctx, list(pending), assignment is not None):
                tid = pending.pop(fut)
                self._cancel([fut])
                ctx.retried += 1
                submit(tid)
            for fut in self._wait_any(list(pending)):
                tid = pending.pop(fut)
                try:
                    r = self._result(fut)
                except _NotReady:                           # keep waiting; health check may reschedule it
                    pending[fut] = tid
                    continue
                except self.infra_errors as exc:           # a worker died
                    self._recover(fut, exc, ctx)
                    ctx.infra_failures[tid] += 1
                    ctx.event("task_lost", task_id=tid, reason=type(exc).__name__,
                              count=ctx.infra_failures[tid])
                    if ctx.infra_failures[tid] <= MAX_INFRA_RETRIES:
                        ctx.retried += 1
                        submit(tid)                          # reschedule unfinished task
                    else:
                        r = TaskResult(tid, False, error=f"worker lost: {type(exc).__name__}",
                                       start=time.time(), end=time.time(), worker="lost")
                        ctx.failed += 1
                        ctx.batch_failed += 1
                        ctx.records.append({"iteration": ctx.iteration, "task_id": tid,
                                            "worker_raw": "lost", "worker": "lost", "start": 0.0,
                                            "end": 0.0, "duration": 0.0, "ok": False,
                                            "attempts": ctx.infra_failures[tid], "error": r.error})
                        results[tid] = r
                    continue
                except Exception as exc:                    # unexpected transport error
                    r = TaskResult(tid, False, error=f"{type(exc).__name__}: {exc}",
                                   start=time.time(), end=time.time(), worker="unknown")
                if ctx.record(r):
                    submit(tid)                              # retry failed task
                else:
                    results[tid] = r
            ctx.in_flight = len(pending)
        ctx.in_flight = 0
        self._check_health(ctx, [], False, force=True)   # log failures that happened in a short run
        self._meta_clear()
        return results

    def _meta_clear(self) -> None: ...


# =========================================================================== #
class _Pool:
    def __init__(self, exe: ProcessPoolExecutor):
        self.exe = exe
        self.gen = 0


class MultiprocessingExecutor(_ParallelBase):
    mode = "multiprocessing"
    infra_errors = (BrokenProcessPool,)

    def __init__(self, n_workers: int):
        super().__init__(n_workers)
        self._ctx = mp.get_context("spawn")      # same behaviour on Windows/Linux/macOS
        self._pools: Dict[str, List[_Pool]] = {}
        self._meta: Dict[Any, tuple] = {}
        self._warmed: set = set()

    # --- pools ----------------------------------------------------------------
    def _new_exe(self, n: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=n, mp_context=self._ctx)

    def _pool_set(self, pinned: bool) -> List[_Pool]:
        key = "pinned" if pinned else "shared"
        if key not in self._pools:
            if pinned:      # STATIC: one dedicated single-process pool per worker
                self._pools[key] = [_Pool(self._new_exe(1)) for _ in range(self.n_workers)]
            else:           # DYNAMIC: one shared queue served by n workers
                self._pools[key] = [_Pool(self._new_exe(self.n_workers))]
        return self._pools[key]

    @staticmethod
    def _kill(pool: _Pool) -> None:
        for p in list(getattr(pool.exe, "_processes", {}).values()):
            try:
                p.terminate()
            except Exception:
                pass
        _shutdown_executor(pool.exe, wait=False)

    def _restart(self, pool: _Pool, n: int) -> None:
        self._kill(pool)
        pool.exe = self._new_exe(n)
        pool.gen += 1

    def warmup(self, algo, pinned: bool) -> None:
        key = (pinned, type(algo).__module__, type(algo).__name__)
        pools = self._pool_set(pinned)
        if key in self._warmed:
            return
        futs = []
        for pool in pools:
            n = pool.exe._max_workers
            futs += [pool.exe.submit(warmup, algo) for _ in range(n)]
        wait(futs)
        self._warmed.add(key)

    def shutdown(self) -> None:
        for pools in self._pools.values():
            for pool in pools:
                _shutdown_executor(pool.exe, wait=True)
        self._pools.clear()
        self._warmed.clear()

    # --- hooks ------------------------------------------------------------------
    def _submit(self, algo, tid, chunk, state, worker_idx, ctx):
        pinned = worker_idx is not None
        pool = self._pool_set(pinned)[worker_idx if pinned else 0]
        n = 1 if pinned else self.n_workers
        for attempt in (0, 1):
            try:
                fut = pool.exe.submit(execute_task, algo, tid, chunk, state, ctx.injection, True)
                break
            except BrokenProcessPool:
                if attempt:
                    raise
                self._restart(pool, n)
        self._meta[fut] = (pool, pool.gen, n)
        return fut

    def _wait_any(self, futures):
        done = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED).done
        return done

    def _cancel(self, futures):
        seen = set()
        for f in futures:
            f.cancel()
            pool, _, n = self._meta.get(f, (None, 0, 1))
            if pool is not None and id(pool) not in seen:
                seen.add(id(pool))
                self._restart(pool, n)       # kills tasks that are still running

    def _meta_clear(self):
        self._meta.clear()

    def _recover(self, fut, exc, ctx):
        pool, gen, n = self._meta.pop(fut)
        if pool.gen == gen:                  # first future to notice: rebuild the pool once
            ctx.event("worker_failure", mode="multiprocessing",
                      detail="process pool broken (a worker process died); restarting it")
            self._restart(pool, n)
            ctx.event("pool_restarted", workers=n)


# =========================================================================== #
class DaskExecutor(_ParallelBase):
    mode = "distributed"

    def __init__(self, n_workers: int):
        super().__init__(n_workers)
        self.cluster = None
        self.client = None
        self.names: List[Any] = []
        self._warmed: set = set()
        self._known: Optional[Dict[str, Any]] = None     # address -> worker name
        self._resubmit_pending = False
        self._last_health = 0.0
        try:
            from distributed import KilledWorker
            self.infra_errors = (KilledWorker,)
        except Exception:  # pragma: no cover
            self.infra_errors = ()

    def start(self) -> None:
        from distributed import Client, LocalCluster
        self.cluster = LocalCluster(n_workers=self.n_workers, threads_per_worker=1, processes=True,
                                    dashboard_address=None, silence_logs=logging.CRITICAL)
        self.client = Client(self.cluster)
        self.client.wait_for_workers(self.n_workers)
        self.names = sorted(info["name"] for info in self.client.scheduler_info()["workers"].values())
        self._known = self._current_workers()

    def _current_workers(self) -> Dict[str, Any]:
        return {a: i["name"] for a, i in self.client.scheduler_info()["workers"].items()}

    def _check_health(self, ctx, futures, pinned, force=False):
        """Report lost/restarted workers. A worker that dies is restarted by its nanny
        under a NEW address, so tasks pinned (static scheduling) to the old address
        would wait forever -> once the worker is back, resubmit the unfinished ones."""
        now = time.perf_counter()
        if not force and now - self._last_health < 0.3:
            return []
        self._last_health = now
        try:
            cur = self._current_workers()
        except Exception:
            return []
        for addr, name in self._known.items():
            if addr not in cur:
                ctx.event("worker_failure", mode="distributed", worker=f"dask-{name}",
                          detail="worker process died; its unfinished tasks must be rescheduled")
        for addr, name in cur.items():
            if addr not in self._known:
                ctx.event("worker_restarted", mode="distributed", worker=f"dask-{name}")
        if set(cur) != set(self._known) and pinned:
            self._resubmit_pending = True
        self._known = cur
        if self._resubmit_pending and futures and set(cur.values()) >= set(self.names):
            self._resubmit_pending = False
            ctx.event("tasks_rescheduled", count=len(futures),
                      detail="unfinished tasks re-submitted to the restarted worker(s)")
            return futures
        return []

    def shutdown(self) -> None:
        try:
            if self.client is not None:
                self.client.close()
            if self.cluster is not None:
                self.cluster.close()
        finally:
            self.client = self.cluster = None

    def active_workers(self) -> int:
        try:
            return len(self.client.scheduler_info()["workers"])
        except Exception:
            return 0

    def warmup(self, algo, pinned: bool) -> None:
        key = (type(algo).__module__, type(algo).__name__)
        if key in self._warmed:
            return
        futs = [self.client.submit(warmup, algo, workers=[n], pure=False, allow_other_workers=False)
                for n in self.names]
        self.client.gather(futs)
        self._warmed.add(key)

    def prepare(self, chunks, scatter: bool = False):
        self._known, self._resubmit_pending = self._current_workers(), False
        if not scatter:
            return chunks
        # scatter ships the data to the workers once (fast for iterative algorithms),
        # but scattered data that lives only on a dead worker cannot be recomputed.
        return self.client.scatter(list(chunks))

    def _submit(self, algo, tid, chunk, state, worker_idx, ctx):
        kw = {}
        if worker_idx is not None:                       # STATIC: pin to one worker
            kw = {"workers": [self.names[worker_idx]], "allow_other_workers": False}
        return self.client.submit(execute_task, algo, tid, chunk, state, ctx.injection, True,
                                  pure=False, **kw)

    def _result(self, fut):
        # never block forever: the worker holding the result may die while we fetch it
        try:
            return fut.result(timeout=1.0)
        except Exception as exc:
            if "imeout" in type(exc).__name__:
                raise _NotReady() from exc
            raise

    def _wait_any(self, futures):
        from distributed import wait as dwait
        try:
            return set(dwait(futures, timeout=0.2, return_when="FIRST_COMPLETED").done)
        except Exception as exc:
            if "imeout" in type(exc).__name__:
                return set()
            raise

    def _cancel(self, futures):
        self.client.cancel(futures)

    def _recover(self, fut, exc, ctx):
        ctx.event("worker_failure", mode="distributed", detail=f"{type(exc).__name__}")


def make_executor(mode: str, n_workers: int) -> BaseExecutor:
    if mode == "sequential":
        return SequentialExecutor()
    if mode == "multiprocessing":
        return MultiprocessingExecutor(n_workers)
    if mode == "distributed":
        return DaskExecutor(n_workers)
    raise ValueError("mode must be 'sequential', 'multiprocessing' or 'distributed'")
