"""Regression checks for the exported model artifact contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]
ARTIFACT = ROOT / "scripts" / "random_forest_artifact.json"
DATASET = ROOT / "data" / "ghana_water_quality_data.csv"


class ModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifact = json.loads(ARTIFACT.read_text())

    def test_artifact_contains_reproducibility_metadata(self) -> None:
        artifact = self.artifact
        self.assertEqual(artifact["schemaVersion"], 1)
        self.assertEqual(artifact["artifactType"], "randomForestClassifier")
        self.assertEqual(artifact["modelVersion"], "random-forest-v1")
        self.assertEqual(artifact["source"]["trainingSeed"], 42)
        self.assertEqual(artifact["source"]["rows"], 500)
        self.assertEqual(artifact["decision"]["riskThreshold"], 0.2)
        self.assertEqual(
            artifact["source"]["datasetSha256"],
            hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        )

    def test_preprocessing_and_feature_order_are_exported(self) -> None:
        artifact = self.artifact
        names = artifact["features"]["names"]
        scaler = artifact["preprocessing"]["standardScaler"]

        self.assertEqual(artifact["model"]["features"], len(names))
        self.assertEqual(len(scaler["mean"]), len(names))
        self.assertEqual(len(scaler["scale"]), len(names))
        self.assertTrue(all(scale > 0 for scale in scaler["scale"]))
        self.assertGreater(len(artifact["features"]["categoryMaps"]), 0)

    def test_every_tree_has_traversal_arrays_with_matching_lengths(self) -> None:
        artifact = self.artifact
        self.assertEqual(len(artifact["model"]["trees"]), 300)

        for tree in artifact["model"]["trees"]:
            lengths = {
                len(tree["childrenLeft"]),
                len(tree["childrenRight"]),
                len(tree["feature"]),
                len(tree["threshold"]),
                len(tree["value"]),
            }
            self.assertEqual(len(lengths), 1)
            self.assertGreater(next(iter(lengths)), 0)

    def test_threshold_metrics_are_from_validation_report(self) -> None:
        metrics = self.self_artifact_metrics()
        self.assertEqual(metrics["threshold"], 0.2)
        self.assertEqual(metrics["falseNegatives"], 19)
        self.assertEqual(metrics["falsePositives"], 104)

    def test_training_domain_bounds_are_exported_for_ood_checks(self) -> None:
        domain = self.artifact["preprocessing"]["trainingDomain"]
        names = self.artifact["features"]["names"]
        self.assertEqual(len(domain["standardizedMin"]), len(names))
        self.assertEqual(len(domain["standardizedMax"]), len(names))
        for lower, upper in zip(
            domain["standardizedMin"], domain["standardizedMax"]
        ):
            self.assertLessEqual(lower, upper)

    def self_artifact_metrics(self) -> dict[str, object]:
        return self.artifact["metrics"]["thresholdValidation"]


if __name__ == "__main__":
    unittest.main()