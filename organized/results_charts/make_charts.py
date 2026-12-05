
import json
from pathlib import Path

import pandas as pd

from charts import (chunk_size_chart, density_chart, execution_time_chart, speedup_efficiency_chart,
                    worker_timeline_chart)
from results_loader import TEAM, load_results

out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)


def save(figure, name):
    figure.savefig(out / f"{name}.png", dpi=150)
    print("saved", name)


data = load_results()
data.to_csv(out / "all_results.csv", index=False)

sources = [("Amir", "montecarlo"), ("Mohamed Magdy", "pagerank")]
if "Janna" in set(data["source"]):
    sources.append(("Janna", "kmeans"))
for source, name in (("Mariam BFS", "bfs"), ("Mariam Degree", "degree")):
    if source in set(data["source"]):
        sources.append((source, name))
for source, name in sources:
    save(execution_time_chart(data, source), f"{name}_time")
    save(speedup_efficiency_chart(data, source), f"{name}_speedup")
    save(chunk_size_chart(data, source), f"{name}_chunk_size")


density = Path(__file__).resolve().parent / "results_graph" / "graph_density.csv"
if density.exists():
    table = pd.read_csv(density)
    for algorithm, name in (("BFS", "bfs"), ("Degree Centrality", "degree")):
        save(density_chart(table[table["algorithm"] == algorithm], algorithm), f"{name}_density")


kmeans_run = Path(__file__).resolve().parent / "results_kmeans" / "k2_timeline_run.json"
if kmeans_run.exists():
    tasks = pd.DataFrame(json.loads(kmeans_run.read_text(encoding="utf-8"))["task_records"])
    save(worker_timeline_chart(tasks[tasks["iteration"] == 1], title="K-Means worker timeline"),
         "kmeans_timeline")


monitoring = TEAM / "2_Monitoring_Scalability_Mohammed" / "results"
for case in ("before", "after"):
    tasks = pd.read_csv(monitoring / f"{case}_timeline.csv")
    save(worker_timeline_chart(tasks, title=f"Worker timeline {case} load balancing"),
         f"timeline_{case}_balancing")


fault = TEAM / "1_Fault_Tolerance_Basmala_Elsayed" / "results_ft"
for folder, name in ((monitoring, "monitoring"), (fault, "fault_tolerance")):
    tasks = pd.read_csv(folder / "failure_timeline.csv")
    events = pd.read_csv(folder / "failure_events.csv")
    save(worker_timeline_chart(tasks, events, f"Failure experiment ({name})"), f"failure_{name}")

summary = pd.read_csv(fault / "failure_summary.csv").iloc[0]
print("\n=== Failure experiment summary ===")
for column in ("n_workers_initial", "active_workers_end", "total_tasks", "completed_tasks",
               "failed_tasks", "rescheduled_tasks_count", "baseline_time_sec",
               "failure_time_sec", "results_valid", "experiment_passed"):
    print(f"{column}: {summary[column]}")
