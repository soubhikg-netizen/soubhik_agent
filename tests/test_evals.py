"""Automated test verifying the Golden Dataset Evaluation Suite passes 100% of gates."""

from __future__ import annotations

from pathlib import Path
import unittest

from evals.run_eval import run_evaluation_suite


class TestGoldenDatasetEvalSuite(unittest.TestCase):
    def test_golden_dataset_passes_all_cases(self) -> None:
        dataset_path = Path(__file__).resolve().parent.parent / "evals" / "golden_dataset.json"
        report = run_evaluation_suite(dataset_path=dataset_path, provider="demo")
        self.assertGreaterEqual(report["total_cases"], 5)
        self.assertTrue(
            report["all_passed"],
            f"Golden evaluation failures: {[r for r in report['results'] if not r['passed']]}",
        )
        self.assertEqual(report["pass_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
