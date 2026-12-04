"""
Run from the project root:   python -m unittest tests.test_engine -v
(The Dask tests start a local cluster, so the whole file takes ~1 minute.)
"""
import threading
import time
import unittest

import numpy as np

from algorithms.demo_algorithms import (DemoKMeans, DistanceAssign, MonteCarloPi,
                                        UnevenWorkload, make_blobs)
from engine import ExecutionEngine


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = ExecutionEngine()
        cls.algo = MonteCarloPi(seed=7)
        cls.N, cls.CS = 400_000, 50_000
        cls.ref = cls.eng.run(cls.algo, cls.N, mode="sequential", chunk_size=cls.CS)

    # ---------------- correctness: same answer in every mode/scheduling ------
    def test_modes_and_scheduling_give_identical_results(self):
        for mode in ("multiprocessing", "distributed"):
            with self.eng.session(mode, 2) as s:
                for sched in ("static", "static_rr", "static_lpt", "dynamic", "dynamic_lpt"):
                    out = s.run(self.algo, self.N, chunk_size=self.CS, scheduling=sched)
                    self.assertEqual(out.status, "completed", (mode, sched, out.error))
                    self.assertEqual(out.result, self.ref.result, (mode, sched))
                    self.assertEqual(out.metrics.completed_tasks, 8)
                    self.assertEqual(out.metrics.failed_tasks, 0)

    def test_static_pins_tasks_dynamic_shares_queue(self):
        with self.eng.session("multiprocessing", 2) as s:
            out = s.run(self.algo, self.N, chunk_size=self.CS, scheduling="static")
            per_worker = {w: v["tasks"] for w, v in out.metrics.worker_stats.items()}
            self.assertEqual(sorted(per_worker.values()), [4, 4])

    def test_uneven_workload_same_checksum(self):
        algo = UnevenWorkload(n_items=400, skew=4, unit=2000)
        ref = self.eng.run(algo, None, mode="sequential", chunk_size=25)
        with self.eng.session("multiprocessing", 2) as s:
            for sched in ("static", "dynamic_lpt"):
                out = s.run(algo, None, chunk_size=25, scheduling=sched)
                self.assertEqual(out.result, ref.result)

    # ---------------- iterative algorithms ----------------------------------
    def test_iterative_kmeans_same_in_all_modes(self):
        data = make_blobs(20_000, d=2, k=4, seed=3)
        algo = DemoKMeans(k=4, max_iter=15, seed=1)
        ref = self.eng.run(algo, data, mode="sequential", chunk_size=5000)
        self.assertGreater(ref.metrics.iterations, 1)
        for mode in ("multiprocessing", "distributed"):
            out = self.eng.run(algo, data, mode=mode, n_workers=2, chunk_size=5000)
            self.assertEqual(out.metrics.iterations, ref.metrics.iterations)
            np.testing.assert_allclose(out.result["centers"], ref.result["centers"])

    # ---------------- fault tolerance ---------------------------------------
    def test_task_exception_is_retried(self):
        for mode in ("sequential", "multiprocessing", "distributed"):
            out = self.eng.run(self.algo, self.N, mode=mode, n_workers=2, chunk_size=self.CS,
                               inject_failures={1, 5})
            self.assertEqual(out.status, "completed", (mode, out.error))
            self.assertEqual(out.result, self.ref.result)
            self.assertEqual(out.metrics.retried_tasks, 2)
            self.assertTrue(any(e["event"] == "task_failed" for e in out.metrics.events))

    def test_retries_exhausted_aborts_or_skips(self):
        out = self.eng.run(self.algo, self.N, mode="sequential", chunk_size=self.CS,
                           inject_failures={2}, max_retries=0)
        self.assertEqual(out.status, "failed")
        self.assertEqual(out.metrics.failed_tasks, 1)
        out = self.eng.run(self.algo, self.N, mode="sequential", chunk_size=self.CS,
                           inject_failures={2}, max_retries=0, failure_policy="skip")
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.result["samples"], self.N - self.CS)

    def test_worker_process_crash_multiprocessing(self):
        for sched in ("dynamic", "static"):
            out = self.eng.run(self.algo, self.N, mode="multiprocessing", n_workers=2,
                               chunk_size=self.CS, scheduling=sched, inject_crashes={3})
            self.assertEqual(out.status, "completed", (sched, out.error))
            self.assertEqual(out.result, self.ref.result)
            kinds = {e["event"] for e in out.metrics.events}
            self.assertIn("worker_failure", kinds)

    def test_worker_crash_distributed(self):
        for sched in ("dynamic", "static"):
            out = self.eng.run(self.algo, self.N, mode="distributed", n_workers=2,
                               chunk_size=self.CS, scheduling=sched, inject_crashes={3})
            self.assertEqual(out.status, "completed", (sched, out.error))
            self.assertEqual(out.result, self.ref.result)
            self.assertIn("worker_failure", {e["event"] for e in out.metrics.events})

    # ---------------- stop / progress / async --------------------------------
    def test_stop_and_progress_and_async(self):
        algo = UnevenWorkload(n_items=2000, skew=4, unit=200_000)   # long enough to be stopped
        seen = []
        fut = self.eng.run_async(algo, None, mode="multiprocessing", n_workers=2, chunk_size=20,
                                 progress_callback=seen.append)
        time.sleep(1.0)
        self.eng.stop()
        out = fut.result(timeout=60)
        self.assertEqual(out.status, "stopped")
        self.assertIsNone(out.result)
        self.assertTrue(seen and "percent" in seen[-1])


if __name__ == "__main__":
    unittest.main()
