"""
Runs the K-Means correctness tests and writes the "table of tests and their results"
required by section 8 / section 9.7 of the project:

    results/kmeans/kmeans_tests.csv
    results/kmeans/kmeans_tests.md      (paste it into the report)

Usage (from the project root):
    python -m experiments.run_kmeans_tests
    python -m experiments.run_kmeans_tests --large      # also runs the 1,000,000-point test (slow)
"""
import argparse
import csv
import os
import sys
import time
import unittest

# What each test proves (shown in the report table)
DESCRIPTIONS = {
    "test_all_modes_same_centers_and_iterations": "Sequential / Multi-core / Dask: identical final centers, inertia and iteration count (same initial centers)",
    "test_all_scheduling_strategies_same_result": "Static, round-robin, LPT, dynamic and dynamic-LPT scheduling give the same result",
    "test_matches_sklearn": "Final centers, labels and inertia match scikit-learn KMeans started from the same centers",
    "test_matches_sklearn_with_default_tolerance": "Same as above with a practical tolerance (1e-6)",
    "test_uneven_chunk_sizes_no_point_lost_or_duplicated": "Chunk size that does not divide N: no point lost or counted twice",
    "test_chunk_size_changes_task_count_not_the_answer": "Different chunk sizes change the number of tasks but not the centers",
    "test_one_worker": "Run with a single worker",
    "test_more_workers_than_chunks": "More workers than chunks (idle workers), static and dynamic",
    "test_very_small_datasets": "Very small datasets (12 points, K = N, one point, K = 1)",
    "test_largest_dataset_1M_points": "Largest dataset: 1,000,000 points, all modes identical",
    "test_empty_cluster_keeps_old_center_in_every_mode": "Empty cluster is handled the same way in every mode",
    "test_identical_points": "Degenerate data: all points identical",
    "test_initialisation_is_deterministic_and_shared": "Initial centers are deterministic and shared by all modes",
    "test_inertia_never_increases": "Inertia decreases monotonically (Lloyd property)",
    "test_invalid_k_rejected": "Invalid K / initial centers are rejected",
    "test_task_exception_retried_result_correct": "Failed tasks are retried and the final result is still correct",
    "test_worker_crash_multiprocessing_result_correct": "A worker process is killed (multi-core): tasks rescheduled, result correct",
    "test_worker_crash_dask_result_correct": "A Dask worker is killed: tasks rescheduled on the others, result correct (section 6.4)",
    "test_stop_button_stops_kmeans": "Stop button interrupts a running K-Means",
    "test_generation_is_reproducible_and_shaped": "Synthetic dataset is reproducible from the seed",
    "test_nan_rows_dropped": "Preprocessing: rows with NaN/inf are dropped",
    "test_nan_rows_imputed_with_mean": "Preprocessing: missing values imputed with the column mean",
    "test_standard_scaling_and_inverse": "Preprocessing: z-score scaling and inverse mapping of centers",
    "test_minmax_scaling_and_constant_column": "Preprocessing: min-max scaling, constant column detected",
    "test_subsample_exact_size_and_seeded": "Preprocessing: seeded subsample of exact size",
    "test_load_csv_drops_text_columns_and_bad_cells": "Loading a CSV: text columns and unparsable cells are removed",
    "test_save_load_roundtrip_npy_and_csv": "Save / load round trip (.npy and .csv)",
    "test_prepare_generate_and_load": "prepare(): generate or load, error handling",
}


class _Result(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows = []
        self._t = 0.0

    def startTest(self, test):
        self._t = time.perf_counter()
        super().startTest(test)

    def _add(self, test, status, note=""):
        name = test._testMethodName
        self.rows.append({"test": name, "result": status,
                          "seconds": round(time.perf_counter() - self._t, 2),
                          "what it checks": DESCRIPTIONS.get(name, name), "note": note})

    def addSuccess(self, test): super().addSuccess(test); self._add(test, "PASS")
    def addFailure(self, test, err): super().addFailure(test, err); self._add(test, "FAIL", str(err[1])[:150])
    def addError(self, test, err): super().addError(test, err); self._add(test, "ERROR", str(err[1])[:150])
    def addSkip(self, test, reason): super().addSkip(test, reason); self._add(test, "SKIPPED", reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true", help="include the 1,000,000-point test")
    ap.add_argument("--out", default=os.path.join("results", "kmeans"))
    args = ap.parse_args()
    if args.large:
        os.environ["KMEANS_LARGE"] = "1"
    os.makedirs(args.out, exist_ok=True)

    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_kmeans")
    res = unittest.TextTestRunner(resultclass=_Result, verbosity=1).run(suite)
    rows = sorted(res.rows, key=lambda r: r["test"])

    with open(os.path.join(args.out, "kmeans_tests.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "kmeans_tests.md"), "w", encoding="utf-8") as f:
        f.write("| # | Test | What it checks | Result |\n|---|------|----------------|--------|\n")
        for i, r in enumerate(rows, 1):
            f.write(f"| {i} | `{r['test']}` | {r['what it checks']} | {r['result']} |\n")
    n_pass = sum(r["result"] == "PASS" for r in rows)
    print(f"\n{n_pass}/{len(rows)} passed. Table written to {args.out}/kmeans_tests.(csv|md)")
    sys.exit(0 if res.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
