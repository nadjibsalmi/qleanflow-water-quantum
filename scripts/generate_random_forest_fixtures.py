"""Generate cross-language fixtures from the exported Random Forest artifact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from export_random_forest import (
    DATASET,
    OUTPUT,
    build_artifact,
)
from preprocessing import encode_model_features, fit_category_maps

ROOT = Path(__file__).parents[1]
FIXTURE_OUTPUT = ROOT / "scripts" / "random_forest_fixtures.json"


def predict_from_artifact(artifact: dict, raw_features: np.ndarray) -> tuple[float, float, int]:
    scaler = artifact["preprocessing"]["standardScaler"]
    features = (raw_features - np.array(scaler["mean"])) / np.array(scaler["scale"])
    class_one_scores = []

    for tree in artifact["model"]["trees"]:
        node = 0
        while tree["childrenLeft"][node] != -1:
            feature = tree["feature"][node]
            if features[feature] <= tree["threshold"][node]:
                node = tree["childrenLeft"][node]
            else:
                node = tree["childrenRight"][node]
        counts = tree["value"][node]
        class_one_scores.append(counts[1] / sum(counts))

    good_score = float(np.mean(class_one_scores))
    risk_score = 1.0 - good_score
    predicted_label = 0 if risk_score >= artifact["decision"]["riskThreshold"] else 1
    return good_score, risk_score, predicted_label


def main() -> None:
    frame = pd.read_csv(DATASET, keep_default_na=False)
    category_maps = fit_category_maps(frame)
    encoded, feature_names = encode_model_features(frame, category_maps)
    artifact = build_artifact()
    scaler = np.array(artifact["preprocessing"]["standardScaler"]["scale"])
    means = np.array(artifact["preprocessing"]["featureDefaults"])

    actual_rows = [0, len(frame) // 2, len(frame) - 1]
    candidates: list[tuple[str, np.ndarray]] = [
        (f"normal-row-{index}", encoded[index]) for index in actual_rows
    ]
    candidates.extend(
        [
            ("minimum-feature-bounds", encoded.min(axis=0)),
            ("maximum-feature-bounds", encoded.max(axis=0)),
            ("extreme-low", means - 8 * scaler),
            ("extreme-high", means + 8 * scaler),
        ]
    )

    scored_rows = [
        (index, encoded[index], predict_from_artifact(artifact, encoded[index])[1])
        for index in range(len(encoded))
    ]
    nearest = min(
        scored_rows,
        key=lambda row: abs(row[2] - artifact["decision"]["riskThreshold"]),
    )
    candidates.append((f"near-threshold-row-{nearest[0]}", nearest[1]))

    fixtures = []
    for name, raw_features in candidates:
        good_score, risk_score, predicted_label = predict_from_artifact(
            artifact, raw_features
        )
        standardized = (
            raw_features - np.array(artifact["preprocessing"]["standardScaler"]["mean"])
        ) / np.array(artifact["preprocessing"]["standardScaler"]["scale"])
        fixtures.append(
            {
                "name": name,
                "featureNames": feature_names,
                "rawFeatures": raw_features.tolist(),
                "standardizedFeatures": standardized.tolist(),
                "goodQualityScore": good_score,
                "riskScore": risk_score,
                "predictedLabel": predicted_label,
                "oodStatus": (
                    "out-of-distribution"
                    if any(
                        value < lower - 0.05 or value > upper + 0.05
                        for value, lower, upper in zip(
                            standardized,
                            artifact["preprocessing"]["trainingDomain"][
                                "standardizedMin"
                            ],
                            artifact["preprocessing"]["trainingDomain"][
                                "standardizedMax"
                            ],
                        )
                    )
                    else (
                        "boundary"
                        if any(
                            value < lower or value > upper
                            for value, lower, upper in zip(
                                standardized,
                                artifact["preprocessing"]["trainingDomain"][
                                    "standardizedMin"
                                ],
                                artifact["preprocessing"]["trainingDomain"][
                                    "standardizedMax"
                                ],
                            )
                        )
                        else "in-distribution"
                    )
                ),
            }
        )

    FIXTURE_OUTPUT.write_text(json.dumps(fixtures, indent=2) + "\n")
    print(f"Wrote {FIXTURE_OUTPUT} ({len(fixtures)} fixtures)")


if __name__ == "__main__":
    main()