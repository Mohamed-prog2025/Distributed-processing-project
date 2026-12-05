
import json
from pathlib import Path

import pandas as pd

from charts import (chunk_size_chart, density_chart, execution_time_chart,
                    speedup_efficiency_chart, worker_timeline_chart)
from results_analysis import compare_modes, dashboard_summary
from results_loader import TEAM, load_results

HERE = Path(__file__).resolve().parent
MONITORING = TEAM / "2_Monitoring_Scalability_Mohammed" / "results"
FAULT = TEAM / "1_Fault_Tolerance_Basmala_Elsayed" / "results_ft"


def chart_list(data):
   
    charts = {}
    kinds = (("size", "Execution time", execution_time_chart),
             ("workers", "Speedup and efficiency", speedup_efficiency_chart),
             ("chunk", "Chunk size", chunk_size_chart))
    for (problem, source), group in data.groupby(["problem", "source"]):
        for experiment, title, function in kinds:
            if experiment in set(group["experiment"]):
            
                charts[f"{title} - {problem} ({source})"] = \
                    lambda f=function, g=group, s=source: f(g, s)

    density = HERE / "results_graph" / "graph_density.csv"
    if density.exists():
        table = pd.read_csv(density)
        for algorithm, part in table.groupby("algorithm"):
            charts[f"Graph density - {algorithm}"] = \
                lambda p=part, a=algorithm: density_chart(p, a)

    kmeans = HERE / "results_kmeans" / "k2_timeline_run.json"
    if kmeans.exists():
        def kmeans_timeline():
            tasks = pd.DataFrame(json.loads(kmeans.read_text(encoding="utf-8"))["task_records"])
            return worker_timeline_chart(tasks[tasks["iteration"] == 1], title="K-Means worker timeline")
        charts["Worker timeline - K-Means"] = kmeans_timeline

    for case in ("before", "after"):
        path = MONITORING / f"{case}_timeline.csv"
        if path.exists():
            charts[f"Worker timeline - {case} load balancing"] = \
                lambda p=path, c=case: worker_timeline_chart(
                    pd.read_csv(p), title=f"Worker timeline {c} load balancing")

    for folder, name in ((MONITORING, "monitoring"), (FAULT, "fault tolerance")):
        timeline, events = folder / "failure_timeline.csv", folder / "failure_events.csv"
        if timeline.exists() and events.exists():
            charts[f"Failure experiment - {name}"] = \
                lambda t=timeline, e=events, n=name: worker_timeline_chart(
                    pd.read_csv(t), pd.read_csv(e), f"Failure experiment ({n})")
    return charts


def failure_table():
  
    path = FAULT / "failure_summary.csv"
    if not path.exists():
        return pd.DataFrame(columns=["item", "value"])
    row = pd.read_csv(path).iloc[0]
    items = [("Worker failed", row["killed_worker"]),
             ("Kill requested after (s)", row["kill_after_sec"])]

    events_path = FAULT / "failure_events.csv"
    if events_path.exists():
        events = pd.read_csv(events_path)
        lost = events[events["event"] == "worker_lost"]
        if not lost.empty:
            items.append(("Worker lost at (s, as in chart)", round(lost["time"].iloc[0], 2)))

    items += [("Workers before / after", f"{row['n_workers_initial']} / {row['active_workers_end']}"),
              ("Completed tasks", f"{row['completed_tasks']} of {row['total_tasks']}"),
              ("Failed tasks", row["failed_tasks"]),
              ("Rescheduled tasks", row["rescheduled_tasks_count"]),
              ("Results correct", row["results_valid"]),
              ("Experiment passed (as recorded)", row["experiment_passed"])]
    return pd.DataFrame(items, columns=["item", "value"])


def load_all():
    data = load_results()
    comparison = compare_modes(data)
    return {"data": data, "comparison": comparison,
            "summary": dashboard_summary(data, comparison),
            "charts": chart_list(data), "failure": failure_table()}