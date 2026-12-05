"""Reads every teammate's timing CSV and returns ONE table with the same column names.

Columns: source, problem, experiment, mode, workers, size, chunk_size, time_s, reps
experiment is one of: size (data size changes), workers, chunk
"""
from pathlib import Path

import pandas as pd

TEAM = Path(__file__).resolve().parent.parent          # the Team/ folder
MODES = ["sequential", "multicore", "distributed"]
MODE_NAMES = {"multiprocessing": "multicore", "dask": "distributed"}
COLUMNS = ["source", "problem", "experiment", "mode", "workers", "size", "chunk_size", "time_s", "reps"]

# Monte Carlo files are "wide": one column of times per mode
WIDE = {
    "Badr": ("3_Monte_Carlo_Badr/results", "{}.csv",
             {"sequential": "sequential_s", "multicore": "multicore_s"}),
    "Amir": ("4_Monte_Carlo_Distributed_Amir/results_amir", "{}_all_modes.csv",
             {"sequential": "sequential_badr_s", "multicore": "multicore_badr_s",
              "distributed": "distributed_amir_s"}),
}
WIDE_EXPERIMENTS = {"scalability": "size", "workers": "workers", "chunk_size": "chunk"}
PAGERANK = {"p1_modes_vs_size": "size", "p2_scalability": "workers", "p4_chunk_size": "chunk"}
# Mohammed's file has no chunk column: the value comes from his README
MONITORING = {"results": 50_000, "results_500k": 500_000}


def _read(path):
    if not path.exists():
        print(f"warning: missing file {path}")
        return None
    return pd.read_csv(path)


def _load_wide(team):
    for source, (folder, pattern, time_columns) in WIDE.items():
        for name, experiment in WIDE_EXPERIMENTS.items():
            data = _read(team / folder / pattern.format(name))
            if data is None:
                continue
            for row in data.to_dict("records"):
                for mode, column in time_columns.items():
                    yield (source, "Monte Carlo", experiment, mode,
                           1 if mode == "sequential" else row["workers"],
                           row["simulations"], row["chunk_size"], row[column], None)


def _load_pagerank(team):
    for name, experiment in PAGERANK.items():
        data = _read(team / "6_PageRank_Mohamed_Magdy/results/pagerank" / f"{name}.csv")
        if data is None:
            continue
        for row in data.to_dict("records"):
            yield ("Mohamed Magdy", "PageRank", experiment, MODE_NAMES.get(row["mode"], row["mode"]),
                   row["n_workers"], row["nodes"], row["chunk_size"], row["total_time"], row["reps"])


def _load_monitoring(team):
    for folder, chunk in MONITORING.items():
        data = _read(team / "2_Monitoring_Scalability_Mohammed" / folder / "scalability.csv")
        if data is None:
            continue
        for row in data.to_dict("records"):
            yield (f"Mohammed ({folder})", "Demo workload", "workers",
                   MODE_NAMES.get(row["mode"], row["mode"]), row["workers"],
                   row["size"], chunk, row["time_s"], None)


def _load_kmeans():
    """Created by run_kmeans.py. k1 has several K values; only the middle one is used."""
    folder = Path(__file__).resolve().parent / "results_kmeans"
    for name, experiment in {"k1_time_quality": "size", "k2_scalability": "workers",
                             "k3_chunk_size": "chunk"}.items():
        data = _read(folder / f"{name}.csv")
        if data is None:
            continue
        if experiment == "size":
            ks = sorted(data["K"].unique())
            data = data[data["K"] == ks[len(ks) // 2]]
        for row in data.to_dict("records"):
            yield ("Janna", "K-Means", experiment, MODE_NAMES.get(row["mode"], row["mode"]),
                   row["n_workers"], row["N"], row["chunk_size"], row["total_time"], row["reps"])


def _load_graph():
    """Created by run_graph.py."""
    folder = Path(__file__).resolve().parent / "results_graph"
    sources = {"BFS": "Mariam BFS", "Degree Centrality": "Mariam Degree"}
    for experiment in ("size", "workers", "chunk"):
        data = _read(folder / f"graph_{experiment}.csv")
        if data is None:
            continue
        for row in data.to_dict("records"):
            yield (sources[row["algorithm"]], row["algorithm"], experiment,
                   MODE_NAMES.get(row["mode"], row["mode"]), row["n_workers"], row["nodes"],
                   row["chunk_size"], row["total_time"], row["reps"])


def load_results(team=TEAM):
    rows = [*_load_wide(team), *_load_pagerank(team), *_load_monitoring(team),
            *_load_kmeans(), *_load_graph()]
    return pd.DataFrame(rows, columns=COLUMNS)


def add_speedup(data):
    """speedup = T_sequential / T_n, efficiency = speedup / n.

    The sequential reference must come from the same source, experiment, size and
    chunk size, so numbers from different machines are never mixed.
    """
    keys = ["source", "problem", "experiment", "size"]
    seq = data[data["mode"] == "sequential"]
    exact = seq.groupby(keys + ["chunk_size"])["time_s"].mean().rename("t_seq")
    out = data.join(exact, on=keys + ["chunk_size"])
    out["speedup"] = out["t_seq"] / out["time_s"]
    out["efficiency"] = out["speedup"] / out["workers"]
    return out


if __name__ == "__main__":
    table = load_results()
    table.to_csv(Path(__file__).with_name("all_results.csv"), index=False)
    print(table.groupby(["source", "problem", "experiment"]).size())
