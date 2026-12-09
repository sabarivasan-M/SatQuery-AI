import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes.benchmarks import api_list_benchmarks, api_run_system_benchmark
from app.db.migrations import migrate_database
from scripts.evaluate_benchmarks import eval_cdvqa, eval_isro_sac


class Phase9CompletionTests(unittest.TestCase):
    def test_benchmark_api_ingests_local_reports_and_runs_system_benchmark(self):
        engine = create_engine("sqlite://")
        migrate_database(engine)
        with Session(engine) as db:
            runs = api_list_benchmarks(db)
            self.assertTrue(runs)
            benchmarks = {r.benchmark for r in runs}
            self.assertIn("system", benchmarks)
            self.assertIn("isro_sac", benchmarks)

            sys_run = api_run_system_benchmark(db)
            self.assertEqual(sys_run.benchmark, "system")
            self.assertEqual(sys_run.metrics["routing_accuracy"], 1.0)
            self.assertEqual(sys_run.metrics["trace_fidelity"], 1.0)
            self.assertIn("calibration_brier", sys_run.metrics)
            self.assertIn("routing_latency_median_ms", sys_run.metrics)
        engine.dispose()

    def test_evaluate_benchmarks_cdvqa_and_isro_sac(self):
        cdvqa_res = eval_cdvqa("Test", max_samples=50)
        self.assertEqual(cdvqa_res["benchmark"], "cdvqa")
        if cdvqa_res["sample_count"] > 0:
            self.assertIn("exact_match", cdvqa_res["metrics"])

        isro_res = eval_isro_sac()
        self.assertEqual(isro_res["benchmark"], "isro_sac")
        self.assertIn(isro_res["status"], {"completed", "pending_evaluator_data"})
