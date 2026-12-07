import csv
import importlib.util
from pathlib import Path
import sys
import threading
import time
import numpy as np


def _load_module_from_path(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Could not find {module_name}.py at: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_TEAM_DIR = Path(__file__).resolve().parent.parent
_MON_DIR = str(_TEAM_DIR / "2_Monitoring_Scalability_Mohammed")
if _MON_DIR not in sys.path:
    sys.path.insert(0, _MON_DIR)

_backends_mod = _load_module_from_path(
    "backends",
    _TEAM_DIR / "2_Monitoring_Scalability_Mohammed" / "backends.py",
)
open_backend = _backends_mod.open_backend

_badr_mod = _load_module_from_path(
    "monte_carlo_badr",
    _TEAM_DIR / "3_Monte_Carlo_Badr" / "monte_carlo_badr.py",
)
calculate_risk_metrics = _badr_mod.calculate_risk_metrics
generate_chunk_tasks = _badr_mod.generate_chunk_tasks
process_chunk_task = _badr_mod.process_chunk_task


def monte_carlo_ft_task(size: int, chunk_seed: int) -> np.ndarray:
    """Run one Monte Carlo chunk using Badr's real task function."""
    return process_chunk_task((size, chunk_seed))


def build_mc_tasks(total_simulations: int, chunk_size: int, seed: int = 42):
    """Build task tuples (task_id, cost, args) compatible with backend.run."""
    raw_tasks = generate_chunk_tasks(total_simulations, chunk_size, seed=seed)
    return [
        (idx, size, (size, chunk_seed))
        for idx, (size, chunk_seed) in enumerate(raw_tasks)
    ]


def run_baseline(tasks, n_workers: int = 4):
    """Run Monte Carlo tasks normally on Dask to get reference results and wall time."""
    with open_backend("dask", n_workers=n_workers, strategy="auto") as backend:
        results, wall_time, _ = backend.run(monte_carlo_ft_task, tasks, strategy="auto")
    return results, wall_time


def run_with_failure(
    tasks,
    n_workers: int = 4,
    kill_after: float = 0.08,
    out_dir: str = "results_ft",
    csv_prefix: str = "failure_",
):
    """Run Monte Carlo tasks on Dask and stop one worker mid-run to test recovery."""
    outcome = {}

    with open_backend("dask", n_workers=n_workers, strategy="auto") as backend:
        client = backend.client

        def _worker_runner():
            res, w_time, mon = backend.run(monte_carlo_ft_task, tasks, strategy="auto")
            outcome["results"] = res
            outcome["wall_time"] = w_time
            outcome["monitor"] = mon
            outcome["prefix"] = backend.last_run_prefix

        runner_thread = threading.Thread(target=_worker_runner)
        runner_thread.start()

        time.sleep(kill_after)

        workers = list(client.scheduler_info().get("workers", {}).keys())
        killed_worker = None
        if len(workers) > 1:
            killed_worker = workers[0]
            client.retire_workers([killed_worker], close_workers=True)

        runner_thread.join()

        mon = outcome["monitor"]
        mon.export_csv(out_dir, prefix=csv_prefix)
        rescheduled = mon.rescheduled_tasks(outcome["prefix"])
        status = mon.status()

    return {
        "results": outcome["results"],
        "wall_time": outcome["wall_time"],
        "killed_worker": killed_worker,
        "rescheduled": rescheduled,
        "status": status,
    }


def verify_results(tasks, actual_results: dict, baseline_results: dict) -> bool:
    """Verify exact task coverage, chunk return arrays, and aggregated risk metrics."""
    expected_ids = {task_id for task_id, _, _ in tasks}
    if set(actual_results.keys()) != expected_ids or len(actual_results) != len(tasks):
        return False

    ordered_ids = sorted(expected_ids)
    for task_id in ordered_ids:
        if not np.allclose(actual_results[task_id], baseline_results[task_id], atol=1e-12):
            return False

    actual_all = np.concatenate([actual_results[i] for i in ordered_ids])
    base_all = np.concatenate([baseline_results[i] for i in ordered_ids])
    actual_metrics = calculate_risk_metrics(actual_all)
    base_metrics = calculate_risk_metrics(base_all)

    for metric_name, base_val in base_metrics.items():
        if abs(actual_metrics[metric_name] - base_val) > 1e-12:
            return False

    return True


def compute_time_comparison(baseline_time: float, failure_time: float) -> dict:
    """Compute absolute time difference and relative percentage overhead vs. baseline."""
    diff_sec = failure_time - baseline_time
    pct_increase = (diff_sec / baseline_time * 100.0) if baseline_time > 0 else 0.0
    return {
        "baseline_time_sec": round(baseline_time, 4),
        "failure_time_sec": round(failure_time, 4),
        "time_diff_sec": round(diff_sec, 4),
        "time_increase_pct": round(pct_increase, 2),
    }


def build_summary(
    tasks,
    n_workers: int,
    kill_after: float,
    base_time: float,
    fail_out: dict,
    is_valid: bool,
) -> dict:
    """Build a consolidated summary dictionary for reporting, plotting, and CSV export."""
    status = fail_out["status"]
    rescheduled = fail_out["rescheduled"]
    events = status.get("events", [])
    worker_lost_events = [e for e in events if e.get("event") == "worker_lost"]
    timing = compute_time_comparison(base_time, fail_out["wall_time"])

    all_completed = (
        status.get("completed") == len(tasks)
        and status.get("failed", 0) == 0
        and is_valid
    )

    return {
        "n_workers_initial": n_workers,
        "active_workers_end": status.get("active_workers"),
        "total_tasks": len(tasks),
        "completed_tasks": status.get("completed"),
        "failed_tasks": status.get("failed", 0),
        "kill_after_sec": kill_after,
        "killed_worker": fail_out["killed_worker"] or "",
        "worker_lost_events_count": len(worker_lost_events),
        "rescheduled_tasks_count": len(rescheduled),
        "baseline_time_sec": timing["baseline_time_sec"],
        "failure_time_sec": timing["failure_time_sec"],
        "time_diff_sec": timing["time_diff_sec"],
        "time_increase_pct": timing["time_increase_pct"],
        "results_valid": is_valid,
        "experiment_passed": all_completed,
    }


def save_summary_csv(
    summary: dict,
    out_dir: str = "results_ft",
    filename: str = "failure_summary.csv",
) -> Path:
    """Save the consolidated experiment summary as a single-row CSV file."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / filename

    with summary_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    return summary_file


def print_recovery_details(fail_out: dict) -> None:
    """Print human-readable recovery details for worker loss and rescheduled tasks."""
    events = fail_out["status"].get("events", [])
    rescheduled = fail_out["rescheduled"]

    print("Recovery details:")
    print(f"  Worker lost events: {len([e for e in events if e.get('event') == 'worker_lost'])}")
    for ev in events:
        print(f"  - Event '{ev.get('event')}' on {ev.get('worker')} | details: {ev.get('details')}")

    print(f"  Rescheduled tasks ({len(rescheduled)}):")
    for item in rescheduled:
        print(f"  - {item.get('task_key')}: {item.get('from')} -> {item.get('to')}")


def main():
    tasks = build_mc_tasks(total_simulations=12_000_000, chunk_size=300_000, seed=42)
    n_workers = 4
    kill_after = 0.08
    out_dir = "results_ft"

    base_results, base_time = run_baseline(tasks, n_workers=n_workers)
    fail_out = run_with_failure(
        tasks,
        n_workers=n_workers,
        kill_after=kill_after,
        out_dir=out_dir,
        csv_prefix="failure_",
    )

    is_valid = verify_results(tasks, fail_out["results"], base_results)
    summary = build_summary(tasks, n_workers, kill_after, base_time, fail_out, is_valid)
    summary_path = save_summary_csv(summary, out_dir=out_dir, filename="failure_summary.csv")

    print("Baseline time (s):", summary["baseline_time_sec"])
    print("Failure time (s):", summary["failure_time_sec"])
    print("Time difference (s):", summary["time_diff_sec"])
    print("Time increase (%):", summary["time_increase_pct"])
    print("Killed worker:", summary["killed_worker"])
    print("Results valid & match baseline:", summary["results_valid"])
    print("Completed:", summary["completed_tasks"], "| Failed:", summary["failed_tasks"])
    print("Active workers at end:", summary["active_workers_end"])
    print("Experiment passed:", summary["experiment_passed"])
    print_recovery_details(fail_out)
    print("Summary CSV saved to:", summary_path)


if __name__ == "__main__":
    main()
