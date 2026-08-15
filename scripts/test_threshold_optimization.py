"""Regression tests for threshold selection and risk metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from optimize_threshold import risk_metrics, select_threshold


class ThresholdOptimizationTests(unittest.TestCase):
    def test_metrics_treat_water_quality_zero_as_risk(self) -> None:
        labels = np.array([0, 0, 1, 1])
        risk_scores = np.array([0.9, 0.1, 0.8, 0.2])

        metrics = risk_metrics(labels, risk_scores, threshold=0.5)

        self.assertEqual(metrics["falseNegatives"], 1)
        self.assertEqual(metrics["falsePositives"], 1)
        self.assertAlmostEqual(metrics["recallRisk"], 0.5)
        self.assertAlmostEqual(metrics["specificity"], 0.5)

    def test_selection_prioritizes_missed_risk_cases(self) -> None:
        results = [
            {
                "threshold": 0.2,
                "falseNegatives": 1,
                "recallRisk": 0.9,
                "f1Risk": 0.7,
                "balancedAccuracy": 0.8,
                "precisionRisk": 0.5,
                "specificity": 0.7,
            },
            {
                "threshold": 0.4,
                "falseNegatives": 2,
                "recallRisk": 0.8,
                "f1Risk": 0.8,
                "balancedAccuracy": 0.85,
                "precisionRisk": 0.8,
                "specificity": 0.95,
            },
        ]

        self.assertEqual(select_threshold(results)["threshold"], 0.2)

    def test_selection_rejects_thresholds_below_specificity_floor(self) -> None:
        results = [
            {
                "threshold": 0.2,
                "falseNegatives": 0,
                "recallRisk": 1.0,
                "f1Risk": 0.5,
                "balancedAccuracy": 0.5,
                "precisionRisk": 0.4,
                "specificity": 0.69,
            },
            {
                "threshold": 0.3,
                "falseNegatives": 2,
                "recallRisk": 0.8,
                "f1Risk": 0.7,
                "balancedAccuracy": 0.8,
                "precisionRisk": 0.7,
                "specificity": 0.8,
            },
        ]

        self.assertEqual(select_threshold(results)["threshold"], 0.3)


if __name__ == "__main__":
    unittest.main()