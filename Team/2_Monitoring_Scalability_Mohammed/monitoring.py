"""Monitoring engine: resources, task counters, worker timeline and failure events.

It works with all three modes. The GUI only needs monitor.status().
"""
import csv
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass

import psutil


@dataclass
class TaskRecord:
    task_id: int
    worker: str
    start: float   # time.time() inside the worker
    end: float

    @property
    def duration(self):
        return self.end - self.start


def current_worker_id():
    """Dask worker address when running inside Dask, otherwise the process id."""
    # Never import distributed here: the import is slow and would be counted in the
    # sequential / multi-core times. Inside a Dask worker it is already loaded.
    distributed = sys.modules.get("distributed")
    if distributed:
        try:
            return distributed.get_worker().address
        except ValueError:
            pass
    return f"pid-{os.getpid()}"


def timed_call(func, task_id, args):
    """Runs inside the worker: wraps any task function and times it."""
    worker = current_worker_id()
    start = time.time()
    value = func(*args)
    return value, TaskRecord(task_id, worker, start, time.time())


def dask_scheduler_snapshot(dask_scheduler):
    """Runs on the Dask scheduler (through client.run_on_scheduler)."""
    snapshot = {}
    for address, ws in dask_scheduler.workers.items():
        snapshot[address] = {
            "name": str(ws.name),
            "cpu": ws.metrics.get("cpu", 0.0),
            "memory_mb": ws.metrics.get("memory", 0) / 1e6,
            "processing": [str(ts.key) for ts in ws.processing],
            "in_memory": [str(ts.key) for ts in ws.has_what],
        }
    return snapshot


def dask_probe(client):
    return lambda: client.run_on_scheduler(dask_scheduler_snapshot)


class Monitor:
    """Samples the run in a background thread, so the GUI stays responsive.

    probe: optional function returning {worker_address: info} (used for Dask).
    """

    def __init__(self, mode, n_workers, total_tasks=0, interval=0.2, probe=None):
        self.mode = mode
        self.n_workers = n_workers
        self.total_tasks = total_tasks
        self.interval = interval
        self.probe = probe
        self.records, self.samples, self.worker_samples, self.events = [], [], [], []
        self.failures = []
        self.start_time = self.end_time = None
        self._known = None          # last Dask snapshot
        self._procs = {}            # pid -> psutil.Process (needed for cpu_percent)
        self._lock = threading.RLock()
        self._sample_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    # ---- life cycle -------------------------------------------------
    def start(self):
        self.start_time = time.time()
        self.sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self.end_time = time.time()
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.sample()

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.sample()

    # ---- called by the execution engine ------------------------------
    def task_done(self, record):
        with self._lock:
            self.records.append(record)

    def task_failed(self, task_id, error):
        with self._lock:
            self.failures.append((task_id, repr(error)))
            self._event("task_failed", "", f"task {task_id}: {error!r}")

    # ---- sampling ----------------------------------------------------
    def _event(self, kind, worker, details=""):
        self.events.append({"time": time.time(), "event": kind,
                            "worker": worker, "details": details})

    def _tree_usage(self):
        """CPU % (100 = one full core) and RSS of this process and its children."""
        root = psutil.Process()
        cpu = ram = 0.0
        alive = {}
        for p in [root] + root.children(recursive=True):
            proc = self._procs.get(p.pid, p)
            try:
                cpu += proc.cpu_percent(None)
                ram += proc.memory_info().rss
                alive[p.pid] = proc
            except psutil.Error:
                pass
        self._procs = alive
        return cpu, ram / 1e6

    def sample(self):
        with self._sample_lock:
            cpu, ram = self._tree_usage()
            snapshot = None
            if self.probe:
                try:
                    snapshot = self.probe()
                except Exception as exc:      # monitoring must never stop the run
                    with self._lock:
                        self._event("probe_error", "", repr(exc))
            now = time.time()
            with self._lock:
                if snapshot is not None:
                    self._update_workers(snapshot, now)
                active = len(self._known) if self._known is not None else self.n_workers
                self.samples.append({"time": now, "cpu_percent": cpu, "ram_mb": ram,
                                     "active_workers": active,
                                     "completed": len(self.records),
                                     "failed": len(self.failures)})

    def _update_workers(self, snapshot, now):
        if self._known is not None:
            for addr in self._known.keys() - snapshot.keys():
                info = self._known[addr]
                at_risk = sorted(set(info["processing"]) | set(info["in_memory"]))
                self._event("worker_lost", addr, ";".join(at_risk))
            for addr in snapshot.keys() - self._known.keys():
                self._event("worker_joined", addr)
        self._known = snapshot
        for addr, info in snapshot.items():
            self.worker_samples.append({
                "time": now, "worker": addr, "name": info["name"], "cpu": info["cpu"],
                "memory_mb": info["memory_mb"], "processing": len(info["processing"])})

    # ---- outputs -----------------------------------------------------
    def status(self):
        """Everything the Live Monitor screen needs."""
        with self._lock:
            last = self.samples[-1] if self.samples else {}
            done = len(self.records)
            end = self.end_time or time.time()
            return {
                "mode": self.mode,
                "progress": done / self.total_tasks if self.total_tasks else 0.0,
                "active_workers": last.get("active_workers", self.n_workers),
                "completed": done,
                "failed": len(self.failures),
                "cpu_percent": last.get("cpu_percent", 0.0),
                "ram_mb": last.get("ram_mb", 0.0),
                "elapsed": end - self.start_time if self.start_time else 0.0,
                "events": list(self.events),
            }

    @property
    def peak_ram_mb(self):
        with self._lock:
            return max((s["ram_mb"] for s in self.samples), default=0.0)

    def rescheduled_tasks(self, key_prefix):
        """Tasks seen on a lost worker that finished on another worker."""
        with self._lock:
            final = {f"{key_prefix}-{r.task_id}": r.worker for r in self.records}
            moved = []
            for e in self.events:
                if e["event"] != "worker_lost":
                    continue
                for key in filter(None, e["details"].split(";")):
                    if key in final and final[key] != e["worker"]:
                        moved.append({"task_key": key, "from": e["worker"], "to": final[key]})
            return moved

    def export_csv(self, folder, prefix=""):
        os.makedirs(folder, exist_ok=True)
        t0 = self.start_time or 0.0
        with self._lock:
            tables = {
                "timeline": [{**asdict(r), "start": r.start - t0, "end": r.end - t0,
                              "duration": r.duration} for r in self.records],
                "resources": [{**s, "time": s["time"] - t0} for s in self.samples],
                "workers": [{**s, "time": s["time"] - t0} for s in self.worker_samples],
                "events": [{**e, "time": e["time"] - t0} for e in self.events],
            }
        for name, rows in tables.items():
            if rows:
                write_csv(os.path.join(folder, f"{prefix}{name}.csv"), rows)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
