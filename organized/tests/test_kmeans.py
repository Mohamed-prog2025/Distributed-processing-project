"""
Correctness tests for Problem 1 (K-Means) - project section 8.

Run from the project root:
    python -m unittest tests.test_kmeans -v
    python -m experiments.run_kmeans_tests                 # same tests + a PASS/FAIL table for the report (CSV + Markdown)

Dask tests are skipped automatically when `dask`/`distributed` is not installed.
The 1,000,000-point test is slow; enable it with   KMEANS_LARGE=1 python -m unittest tests.test_kmeans -v
"""
import os
import tempfile
import unittest

import numpy as np
from sklearn.cluster import KMeans as SkKMeans

from algorithms.kmeans import KMeans, init_centers, inertia_of, predict
from algorithms.kmeans_data import (generate_blobs, inverse_scale, load_dataset, prepare,
                                    preprocess, save_dataset)
from engine import ExecutionEngine

try:
    import distributed  # noqa: F401
    HAVE_DASK = True
except Exception:
    HAVE_DASK = False

PARALLEL = ["multiprocessing"] + (["distributed"] if HAVE_DASK else [])


class KMeansCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = ExecutionEngine()
        cls.X = generate_blobs(30_000, d=3, k_true=4, seed=11)
        cls.K = 4
        cls.c0 = init_centers(cls.X, cls.K, seed=5)
        cls.algo = KMeans(k=cls.K, tol=0.0, max_iter=200, initial_centers=cls.c0)
        cls.CS = 4_321                                  # does NOT divide 30,000 evenly
        cls.ref = cls.eng.run(cls.algo, cls.X, mode="sequential", chunk_size=cls.CS)

    # ---- 1. same centers + same number of iterations in all modes ---------- #
    def test_all_modes_same_centers_and_iterations(self):
        self.assertEqual(self.ref.status, "completed")
        self.assertGreater(self.ref.metrics.iterations, 2)
        for mode in PARALLEL:
            out = self.eng.run(self.algo, self.X, mode=mode, n_workers=2, chunk_size=self.CS)
            self.assertEqual(out.status, "completed", (mode, out.error))
            self.assertEqual(out.metrics.iterations, self.ref.metrics.iterations, mode)
            np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"], err_msg=mode)
            self.assertEqual(out.result["inertia"], self.ref.result["inertia"], mode)

    def test_all_scheduling_strategies_same_result(self):
        for mode in PARALLEL:
            with self.eng.session(mode, 2) as s:
                for sched in ("static", "static_rr", "static_lpt", "dynamic", "dynamic_lpt"):
                    out = s.run(self.algo, self.X, chunk_size=self.CS, scheduling=sched)
                    self.assertEqual(out.status, "completed", (mode, sched, out.error))
                    np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"], (mode, sched))

    # ---- 2. match scikit-learn started from the same centers ---------------- #
    def test_matches_sklearn(self):
        sk = SkKMeans(n_clusters=self.K, init=self.c0, n_init=1, algorithm="lloyd",
                      tol=0.0, max_iter=200).fit(self.X)
        np.testing.assert_allclose(self.ref.result["centers"], sk.cluster_centers_, rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(inertia_of(self.X, self.ref.result["centers"]) / sk.inertia_, 1.0, places=9)
        self.assertLessEqual(abs(self.ref.metrics.iterations - sk.n_iter_), 1)
        self.assertTrue(np.array_equal(predict(self.X, self.ref.result["centers"]), sk.labels_))

    def test_matches_sklearn_with_default_tolerance(self):
        algo = KMeans(k=self.K, tol=1e-6, max_iter=300, initial_centers=self.c0)
        mine = self.eng.run(algo, self.X, mode="sequential", chunk_size=self.CS)
        sk = SkKMeans(n_clusters=self.K, init=self.c0, n_init=1, algorithm="lloyd", tol=0.0, max_iter=300).fit(self.X)
        np.testing.assert_allclose(mine.result["centers"], sk.cluster_centers_, atol=1e-5)

    # ---- 3. chunk sizes: nothing lost, nothing counted twice ---------------- #
    def test_uneven_chunk_sizes_no_point_lost_or_duplicated(self):
        n = len(self.X)
        for cs in (1_000, 7, 29_999, 30_000, 30_001, 1_000_000):
            chunks = self.algo.split(self.X, cs)
            self.assertEqual(sum(len(c) for c in chunks), n, cs)
            np.testing.assert_array_equal(np.concatenate(chunks), self.X)
        small = self.X[:2_000]
        algo = KMeans(k=3, tol=0.0, max_iter=50, initial_centers=init_centers(small, 3, 1))
        for cs in (1, 7, 999, 2_000, 5_000):
            out = self.eng.run(algo, small, mode="sequential", chunk_size=cs) if cs > 1 else None
            if out is None:
                continue                                   # chunk=1 means 2,000 tasks: covered by the split check above
            self.assertEqual(out.result["n_points"], len(small), cs)
        # every mode counts exactly n points at the end
        for mode in PARALLEL:
            out = self.eng.run(self.algo, self.X, mode=mode, n_workers=2, chunk_size=self.CS)
            self.assertEqual(out.result["n_points"], len(self.X))

    def test_chunk_size_changes_task_count_not_the_answer(self):
        base = self.ref.result["centers"]
        for cs in (500, 10_000, 50_000):
            out = self.eng.run(self.algo, self.X, mode="sequential", chunk_size=cs)
            np.testing.assert_allclose(out.result["centers"], base, rtol=1e-9, atol=1e-9)
            self.assertEqual(out.metrics.n_tasks, -(-len(self.X) // cs))

    # ---- 4. one worker, more workers than chunks ---------------------------- #
    def test_one_worker(self):
        for mode in PARALLEL:
            out = self.eng.run(self.algo, self.X, mode=mode, n_workers=1, chunk_size=self.CS)
            np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"], mode)

    def test_more_workers_than_chunks(self):
        n_workers = 6
        for mode in PARALLEL:
            for sched in ("dynamic", "static"):
                out = self.eng.run(self.algo, self.X, mode=mode, n_workers=n_workers,
                                   chunk_size=20_000, scheduling=sched)        # only 2 chunks
                self.assertEqual(out.metrics.n_tasks, 2)
                self.assertEqual(out.status, "completed", (mode, sched, out.error))
                np.testing.assert_allclose(out.result["centers"],
                                           self.eng.run(self.algo, self.X, mode="sequential",
                                                        chunk_size=20_000).result["centers"],
                                           rtol=1e-9, atol=1e-9)

    # ---- 5. very small and very large datasets ------------------------------ #
    def test_very_small_datasets(self):
        X = generate_blobs(12, d=2, k_true=3, seed=2)
        algo = KMeans(k=3, tol=0.0, max_iter=50, seed=1)
        ref = self.eng.run(algo, X, mode="sequential", chunk_size=5)
        self.assertEqual(ref.status, "completed")
        self.assertEqual(ref.result["n_points"], 12)
        for mode in PARALLEL:
            out = self.eng.run(algo, X, mode=mode, n_workers=2, chunk_size=5)
            np.testing.assert_array_equal(out.result["centers"], ref.result["centers"], mode)
        # K == N : every point is its own center, inertia 0
        P = generate_blobs(6, d=2, k_true=6, seed=3)
        out = self.eng.run(KMeans(k=6, tol=0.0, initial_centers=P.copy()), P, mode="sequential", chunk_size=4)
        self.assertAlmostEqual(out.result["inertia"], 0.0, places=9)
        # one single point, K = 1
        one = np.array([[1.0, 2.0]])
        out = self.eng.run(KMeans(k=1, tol=0.0), one, mode="sequential", chunk_size=10)
        np.testing.assert_allclose(out.result["centers"], one)

    def test_invalid_k_rejected(self):
        with self.assertRaises(ValueError):
            init_centers(self.X[:5], 6)
        with self.assertRaises(ValueError):
            init_centers(self.X[:5], 0)
        with self.assertRaises(ValueError):
            KMeans(k=3, initial_centers=np.zeros((2, 2)))

    @unittest.skipUnless(os.environ.get("KMEANS_LARGE"), "set KMEANS_LARGE=1 to run the 1,000,000-point test")
    def test_largest_dataset_1M_points(self):
        X = generate_blobs(1_000_000, d=2, k_true=5, seed=4)
        algo = KMeans(k=5, tol=1e-6, max_iter=100, seed=3)
        ref = self.eng.run(algo, X, mode="sequential", chunk_size=50_000)
        self.assertEqual(ref.result["n_points"], 1_000_000)
        for mode in PARALLEL:
            out = self.eng.run(algo, X, mode=mode, n_workers=2, chunk_size=50_000)
            self.assertEqual(out.metrics.iterations, ref.metrics.iterations)
            np.testing.assert_array_equal(out.result["centers"], ref.result["centers"], mode)

    # ---- 6. empty clusters / degenerate data -------------------------------- #
    def test_empty_cluster_keeps_old_center_in_every_mode(self):
        X = generate_blobs(2_000, d=2, k_true=2, seed=8)
        far = np.vstack([init_centers(X, 2, seed=1), [[1e6, 1e6]]])      # a 3rd center nobody is close to
        algo = KMeans(k=3, tol=0.0, max_iter=50, initial_centers=far)
        ref = self.eng.run(algo, X, mode="sequential", chunk_size=300)
        np.testing.assert_array_equal(ref.result["centers"][2], [1e6, 1e6])
        self.assertEqual(ref.result["empty_clusters"], 1)
        for mode in PARALLEL:
            out = self.eng.run(algo, X, mode=mode, n_workers=2, chunk_size=300)
            np.testing.assert_array_equal(out.result["centers"], ref.result["centers"], mode)

    def test_identical_points(self):
        X = np.ones((100, 3))
        out = self.eng.run(KMeans(k=2, tol=0.0, seed=0), X, mode="sequential", chunk_size=30)
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.result["n_points"], 100)
        self.assertAlmostEqual(out.result["inertia"], 0.0, places=9)

    def test_initialisation_is_deterministic_and_shared(self):
        a = init_centers(self.X, 4, seed=9)
        b = init_centers(self.X, 4, seed=9)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, init_centers(self.X, 4, seed=10)))
        # without initial_centers every mode derives the SAME start from the seed
        algo = KMeans(k=4, tol=0.0, seed=9)
        ref = self.eng.run(algo, self.X, mode="sequential", chunk_size=self.CS)
        out = self.eng.run(algo, self.X, mode="multiprocessing", n_workers=2, chunk_size=self.CS)
        np.testing.assert_array_equal(out.result["history"]["centers"][0], ref.result["history"]["centers"][0])
        np.testing.assert_array_equal(out.result["centers"], ref.result["centers"])

    def test_inertia_never_increases(self):
        h = np.array(self.ref.result["history"]["inertia"])
        self.assertTrue(np.all(np.diff(h) <= 1e-6 * h[:-1]))

    # ---- 7. fault tolerance: result still correct --------------------------- #
    def test_task_exception_retried_result_correct(self):
        for mode in ["sequential"] + PARALLEL:
            out = self.eng.run(self.algo, self.X, mode=mode, n_workers=2, chunk_size=self.CS,
                               inject_failures={1, 4})
            self.assertEqual(out.status, "completed", (mode, out.error))
            self.assertGreaterEqual(out.metrics.retried_tasks, 2)
            np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"], mode)

    def test_worker_crash_multiprocessing_result_correct(self):
        out = self.eng.run(self.algo, self.X, mode="multiprocessing", n_workers=2,
                           chunk_size=self.CS, inject_crashes={3})
        self.assertEqual(out.status, "completed", out.error)
        self.assertIn("worker_failure", {e["event"] for e in out.metrics.events})
        np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"])
        self.assertEqual(out.result["n_points"], len(self.X))

    @unittest.skipUnless(HAVE_DASK, "dask/distributed not installed")
    def test_worker_crash_dask_result_correct(self):
        for sched in ("dynamic", "static"):
            out = self.eng.run(self.algo, self.X, mode="distributed", n_workers=2, chunk_size=self.CS,
                               scheduling=sched, inject_crashes={3})
            self.assertEqual(out.status, "completed", (sched, out.error))
            self.assertIn("worker_failure", {e["event"] for e in out.metrics.events})
            np.testing.assert_array_equal(out.result["centers"], self.ref.result["centers"], sched)
            self.assertEqual(out.result["n_points"], len(self.X))

    def test_stop_button_stops_kmeans(self):
        import time
        X = generate_blobs(400_000, d=8, k_true=6, seed=2)
        algo = KMeans(k=6, tol=-1.0, max_iter=500, seed=1)       # tol < 0: never converges, so it runs until stopped
        fut = self.eng.run_async(algo, X, mode="multiprocessing", n_workers=2, chunk_size=20_000)
        time.sleep(1.0)
        self.eng.stop()
        out = fut.result(timeout=120)
        self.assertEqual(out.status, "stopped")


class DatasetPreparationTests(unittest.TestCase):
    def test_generation_is_reproducible_and_shaped(self):
        a = generate_blobs(1_000, d=4, k_true=3, seed=1)
        b = generate_blobs(1_000, d=4, k_true=3, seed=1)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1_000, 4))
        self.assertEqual(a.dtype, np.float64)
        self.assertFalse(np.array_equal(a, generate_blobs(1_000, d=4, k_true=3, seed=2)))

    def test_nan_rows_dropped(self):
        X = np.array([[1, 2], [np.nan, 3], [4, np.inf], [5, 6.0]])
        Y, rep = preprocess(X, scaling="none")
        np.testing.assert_array_equal(Y, [[1, 2], [5, 6]])
        self.assertEqual(rep.rows_dropped_nan, 2)

    def test_nan_rows_imputed_with_mean(self):
        X = np.array([[1, 2], [np.nan, 4], [3, 6.0]])
        Y, rep = preprocess(X, missing="mean", scaling="none")
        self.assertEqual(len(Y), 3)
        self.assertAlmostEqual(Y[1, 0], 2.0)
        self.assertEqual(rep.rows_imputed, 1)

    def test_standard_scaling_and_inverse(self):
        X = generate_blobs(5_000, d=3, k_true=3, seed=1) * np.array([1.0, 100.0, 0.01])
        Y, rep = preprocess(X, scaling="standard")
        np.testing.assert_allclose(Y.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(Y.std(axis=0), 1, atol=1e-9)
        np.testing.assert_allclose(inverse_scale(Y[:5], rep), X[:5], rtol=1e-9, atol=1e-9)

    def test_minmax_scaling_and_constant_column(self):
        X = np.column_stack([np.arange(10.0), np.full(10, 7.0)])
        Y, rep = preprocess(X, columns=["a", "b"], scaling="minmax")
        self.assertEqual((Y[:, 0].min(), Y[:, 0].max()), (0.0, 1.0))
        self.assertEqual(rep.constant_columns, ["b"])
        self.assertTrue(np.all(np.isfinite(Y)))

    def test_subsample_exact_size_and_seeded(self):
        X = generate_blobs(10_000, seed=1)
        a, _ = preprocess(X, scaling="none", subsample=1_234, seed=3)
        b, _ = preprocess(X, scaling="none", subsample=1_234, seed=3)
        self.assertEqual(len(a), 1_234)
        np.testing.assert_array_equal(a, b)

    def test_load_csv_drops_text_columns_and_bad_cells(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "customers.csv")
            with open(p, "w") as f:
                f.write("name,age,income\nann,30,1000\nbob,40,abc\ncat,50,3000\n")
            raw, names = load_dataset(p)
            self.assertEqual(names, ["age", "income"])
            X, rep = preprocess(raw, names, scaling="none")
            np.testing.assert_array_equal(X, [[30, 1000], [50, 3000]])
            self.assertEqual(rep.rows_dropped_nan, 1)

    def test_save_load_roundtrip_npy_and_csv(self):
        X = generate_blobs(500, d=3, seed=1)
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.npy", "a.csv"):
                p = os.path.join(d, name)
                save_dataset(p, X)
                raw, _ = load_dataset(p)
                np.testing.assert_allclose(raw, X, rtol=1e-6, atol=1e-6)

    def test_prepare_generate_and_load(self):
        X, rep, labels = prepare("generate", n=2_000, d=2, k_true=3, seed=1, scaling="standard")
        self.assertEqual(X.shape, (2_000, 2))
        self.assertEqual(len(labels), 2_000)
        with self.assertRaises(ValueError):
            prepare("load")
        with self.assertRaises(ValueError):
            preprocess(np.array([[np.nan, 1.0]]))


if __name__ == "__main__":
    unittest.main()
