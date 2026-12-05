
from pathlib import Path

import pandas as pd

from results_loader import MODES, add_speedup, load_results

PROBLEMS = ["K-Means", "PageRank", "BFS", "Degree Centrality", "Monte Carlo"]


def compare_modes(data):
   
    data = add_speedup(data[data["experiment"] != "chunk"])
    rows = []
    keys = ["problem", "source", "experiment", "size"]
    for (problem, source, experiment, size), group in data.groupby(keys):
        
        times = group.groupby(["mode", "workers"])["time_s"].mean().groupby("mode").min()
        row = {"problem": problem, "source": source, "experiment": experiment, "size": int(size)}
        for mode in MODES:
            row[mode] = round(times[mode], 4) if mode in times else None
        row["fastest"] = times.idxmin()
        parallel = group[group["mode"] != "sequential"]
        best = parallel.loc[parallel["speedup"].idxmax()]
        row["best_speedup"] = round(best["speedup"], 2)
        row["best_mode"] = best["mode"]
        row["best_workers"] = int(best["workers"])
        rows.append(row)
    return pd.DataFrame(rows)


def dashboard_summary(data, comparison):
  
   
    real = comparison[comparison["problem"] != "Demo workload"]
    data = data[data["problem"] != "Demo workload"]
    best = real.loc[real["best_speedup"].idxmax()]
    wins = real["fastest"].value_counts()
    return {
        "fastest mode (times won)": ", ".join(f"{mode}: {n}" for mode, n in wins.items()),
        "result rows": len(data),
        "problems with results": ", ".join(sorted(data["problem"].unique())),
        "problems missing": ", ".join(p for p in PROBLEMS if p not in set(data["problem"])),
        "worker counts": ", ".join(str(int(w)) for w in sorted(data["workers"].unique())),
        "best speedup": f"{best['best_speedup']} ({best['problem']}, {best['source']}, "
                        f"{best['best_mode']}, {best['best_workers']} workers)",
    }


def main():
    data = load_results()
    comparison = compare_modes(data)
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    comparison.to_csv(out / "comparison.csv", index=False)

    print("=== Summary ===")
    for name, value in dashboard_summary(data, comparison).items():
        print(f"{name}: {value}")
    print("\n=== Comparison (seconds) ===")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
