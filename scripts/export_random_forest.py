"""Export the validated random-forest model as a self-contained JSON artifact.

The artifact is intentionally explicit: browser inference must not depend on
hand-copied preprocessing constants or an implicit training environment.
Threshold selection is read from the validation-only optimization output; no
final test data is used here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from preprocessing import encode_model_features, fit_category_maps

ROOT = Path(__file__).parents[1]
DATASET = ROOT / "data" / "ghana_water_quality_data.csv"
BENCHMARK = ROOT / "scripts" / "model_benchmark.json"
THRESHOLD_REPORT = ROOT / "scripts" / "threshold_optimization.json"
OUTPUT = ROOT / "scripts" / "random_forest_artifact.json"
SEED = 42
N_ESTIMATORS = 300
MODEL_VERSION = "random-forest-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_tree(tree: Any) -> dict[str, Any]:
    """Serialize only the arrays required by a deterministic tree traversal."""
    return {
        "childrenLeft": tree.children_left.tolist(),
        "childrenRight": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "value": tree.value[:, 0, :].tolist(),
    }


def build_artifact() -> dict[str, Any]:
    frame = pd.read_csv(DATASET, keep_default_na=False)
    category_maps = fit_category_maps(frame)
    features, feature_names = encode_model_features(frame, category_maps)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    labels = frame["Water Quality"].to_numpy()

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(scaled_features, labels)

    benchmark = json.loads(BENCHMARK.read_text())
    threshold_report = json.loads(THRESHOLD_REPORT.read_text())
    selected_threshold = threshold_report["selectedThreshold"]
    selected_metrics = next(
        row
        for row in threshold_report["results"]
        if row["threshold"] == selected_threshold
    )

    return {
        "schemaVersion": 1,
        "artifactType": "randomForestClassifier",
        "modelVersion": MODEL_VERSION,
        "model": {
            "nEstimators": N_ESTIMATORS,
            "randomState": SEED,
            "classes": model.classes_.tolist(),
            "features": len(feature_names),
            "trees": [serialize_tree(estimator.tree_) for estimator in model.estimators_],
        },
        "features": {
            "names": feature_names,
            "categoricalColumns": list(category_maps["values"].keys()),
            "categoryMaps": category_maps["values"],
        },
        "preprocessing": {
            "standardScaler": {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            },
            "featureDefaults": features.mean(axis=0).tolist(),
            "trainingDomain": {
                "standardizedMin": scaled_features.min(axis=0).tolist(),
                "standardizedMax": scaled_features.max(axis=0).tolist(),
            },
        },
        "decision": {
            "riskClass": 0,
            "goodQualityClass": 1,
            "riskScore": "1 - P(Water Quality == 1)",
            "riskThreshold": selected_threshold,
            "selectionObjective": threshold_report["selectionObjective"],
            "minimumSpecificity": threshold_report["minimumSpecificity"],
        },
        "source": {
            "dataset": str(DATASET.relative_to(ROOT)),
            "datasetSha256": sha256_file(DATASET),
            "rows": len(frame),
            "trainingSeed": SEED,
            "validationProtocol": benchmark["validationProtocol"],
            "groupColumn": benchmark["groupColumn"],
            "targetColumn": benchmark["targetColumn"],
            "thresholdReport": str(THRESHOLD_REPORT.relative_to(ROOT)),
        },
        "metrics": {
            "benchmark": benchmark["models"]["randomForest"],
            "thresholdValidation": selected_metrics,
        },
    }


if __name__ == "__main__":
    artifact = build_artifact()
    OUTPUT.write_text(json.dumps(artifact, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "modelVersion": artifact["modelVersion"],
                "datasetSha256": artifact["source"]["datasetSha256"],
                "trees": len(artifact["model"]["trees"]),
                "features": artifact["model"]["features"],
                "riskThreshold": artifact["decision"]["riskThreshold"],
            },
            indent=2,
        )
    )