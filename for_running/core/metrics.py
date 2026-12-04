"""
Metrics collected for every run (execution time, CPU, memory, workers, tasks,
per-task times, overhead ...) + a background resource sampler.

`RunMetrics.to_dict()` is JSON-serialisable and is what the monitoring / GUI /
visualization teammates consume. `RunMetrics.flat()` is one row for CSV export.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import psutil


# --------------------------------------------------------------------------- #
# Resource sampler
# --------------------------------------------------------------------------- #
class ResourceMonitor:
    """Samples system CPU % and the RAM of this process + all its children."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: List[tuple] = []          # (seconds since start, cpu %, ram MB)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._proc = psutil.Process()
        self._t0 = 0.0
        self.baseline_mem_mb = 0.0

    def _tree_mem_mb(self) -> float:
        try:
            procs = [self._proc] + self._proc.children(recursive=True)
        except psutil.Error:
            procs = [self._proc]
        total = 0
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / 1048576

    def _sample(self) -> None:
        cpu = psutil.cpu_percent(interval=None)
        mem = self._tree_mem_mb()
        with self._lock:
            self.samples.append((round(time.perf_counter() - self._t0, 3), cpu, round(mem, 1)))

    def start(self) -> None:
        psutil.cpu_percent(interval=None)       # prime the counter
        self._t0 = time.perf_counter()
        self.baseline_mem_mb = self._tree_mem_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def snapshot(self) -> Dict[str, float]:
        """Latest values - handy for the live GUI monitor."""
        with self._lock:
            if self.samples:
                _, cpu, mem = self.samples[-1]
                return {"cpu_percent": cpu, "ram_mb": mem}
        return {"cpu_percent": psutil.cpu_percent(interval=None), "ram_mb": self._tree_mem_mb()}

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._sample()
        with self._lock:
            s = list(self.samples)
        cpus = [x[1] for x in s]
        mems = [x[2] for x in s]
        return {
            "avg_cpu_percent": round(statistics.fmean(cpus), 2),
            "peak_cpu_percent": max(cpus),
            "avg_mem_mb": round(statistics.fmean(mems), 1),
            "peak_mem_mb": max(mems),
            "baseline_mem_mb": round(self.baseline_mem_mb, 1),
            "timeline": s,
        }


# --------------------------------------------------------------------------- #
# Helpers used by the evaluation / visualization side
# --------------------------------------------------------------------------- #
def speedup(t_sequential: float, t_parallel: float) -> float:
    return t_sequential / t_parallel if t_parallel > 0 else float("nan")


def efficiency(spd: float, n_workers: int) -> float:
    return spd / n_workers if n_workers > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Run metrics
# --------------------------------------------------------------------------- #
@dataclass
class RunMetrics:
    algorithm: str = ""
    mode: str = ""
    scheduling: str = ""
    n_workers: int = 1
    chunk_size: int = 0
    n_tasks: int = 0
    iterations: int = 1
    status: str = "completed"            # completed | stopped | failed

    # ---- time (seconds) ----
    startup_time: float = 0.0            # pool/cluster start + warm-up (NOT in total_time)
    split_time: float = 0.0              # split() (+ init_state)
    prepare_time: float = 0.0            # e.g. Dask scatter (part of parallel_time)
    parallel_time: float = 0.0           # all parallel phases
    combine_time: float = 0.0            # combine() / update()
    total_time: float = 0.0              # split + parallel + combine

    # ---- tasks ----
    completed_tasks: int = 0
    failed_tasks: int = 0
    retried_tasks: int = 0
    task_time_mean: float = 0.0
    task_time_min: float = 0.0
    task_time_max: float = 0.0
    task_time_std: float = 0.0

    # ---- workers ----
    worker_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    avg_worker_utilization_pct: float = 0.0
    load_imbalance: float = 1.0          # max busy / mean busy (1.0 = perfect)

    # ---- overhead (estimate) ----
    overhead_time: float = 0.0           # worker-seconds NOT spent computing
    overhead_pct: float = 0.0
    payload_mb: float = 0.0              # pickled size of all task inputs (one pass)

    # ---- resources ----
    avg_cpu_percent: float = 0.0
    peak_cpu_percent: float = 0.0
    avg_mem_mb: float = 0.0
    peak_mem_mb: float = 0.0
    baseline_mem_mb: float = 0.0

    # ---- raw details ----
    task_records: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    resource_timeline: List[tuple] = field(default_factory=list)

    def finalize(self, resources: Dict[str, Any]) -> None:
        recs = self.task_records
        durs = [r["duration"] for r in recs if r["ok"]]
        if durs:
            self.task_time_mean = statistics.fmean(durs)
            self.task_time_min, self.task_time_max = min(durs), max(durs)
            self.task_time_std = statistics.pstdev(durs) if len(durs) > 1 else 0.0

        # friendly worker names W1..Wn in order of first activity
        first: Dict[str, float] = {}
        for r in recs:
            first[r["worker_raw"]] = min(first.get(r["worker_raw"], float("inf")), r["start"])
        names = {raw: f"W{i + 1}" for i, raw in enumerate(sorted(first, key=first.get))}
        busy: Dict[str, float] = {}
        count: Dict[str, int] = {}
        for r in recs:
            r["worker"] = names[r["worker_raw"]]
            busy[r["worker"]] = busy.get(r["worker"], 0.0) + r["duration"]
            count[r["worker"]] = count.get(r["worker"], 0) + 1
        pt = self.parallel_time if self.parallel_time > 0 else 1e-9
        self.worker_stats = {
            w: {"tasks": count[w], "busy_time": round(busy[w], 6),
                "utilization_pct": round(min(100.0, busy[w] / pt * 100), 2)}
            for w in sorted(busy)
        }
        n = max(self.n_workers, 1)
        total_busy = sum(busy.values())
        self.avg_worker_utilization_pct = round(min(100.0, total_busy / (n * pt) * 100), 2)
        mean_busy = total_busy / n
        self.load_imbalance = round(max(busy.values()) / mean_busy, 3) if busy and mean_busy > 0 else 1.0
        self.overhead_time = max(0.0, n * self.parallel_time - total_busy)
        self.overhead_pct = round(self.overhead_time / (n * pt) * 100, 2)

        self.avg_cpu_percent = resources["avg_cpu_percent"]
        self.peak_cpu_percent = resources["peak_cpu_percent"]
        self.avg_mem_mb = resources["avg_mem_mb"]
        self.peak_mem_mb = resources["peak_mem_mb"]
        self.baseline_mem_mb = resources["baseline_mem_mb"]
        self.resource_timeline = resources["timeline"]

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["task_records"] = [{k: v for k, v in r.items() if k != "worker_raw"} for r in self.task_records]
        return d

    def flat(self) -> Dict[str, Any]:
        """One CSV-friendly row (no nested structures)."""
        skip = {"task_records", "events", "resource_timeline", "worker_stats"}
        row = {k: v for k, v in self.__dict__.items() if k not in skip}
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 6)
        return row

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
