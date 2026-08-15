"""Choose a risk-classification threshold without touching a final test set.

The model benchmark produces grouped out-of-fold probabilities for the
selected random-forest model. This module reuses those same folds and evaluates
the threshold on validation predictions only.

Water Quality == 0 is the risk class. The exported ``riskScore`` is therefore
``1 - P(Water Quality == 1)``. The project is a triage tool, so the selection
rule is safety-first: minimize risk false negatives among candidate thresholds
that retain at least 70% specificity. F1 and balanced accuracy are reported
for context, but are not used to hide a missed risk case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from benchmark_models import fold_features

ROOT = Path(__file__).parents[1]
DATASET = ROOT / "data" / "ghana_water_quality_data.csv"
OUTPUT = ROOT / "scripts" / "threshold_optimization.json"
SEED = 42
N_SPLITS = 5
MINIMUM_SPECIFICITY = 0.70
CANDIDATE_THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def risk_metrics(
    labels: np.ndarray, risk_scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Calculate thresholded metrics with class 0 treated as the risk class."""
    risk_labels = (labels == 0).astype(int)
    predictions = (risk_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        risk_labels, predictions, labels=[0, 1]
    ).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0

    return {
        "threshold": threshold,
        "recallRisk": float(recall_score(risk_labels, predictions, zero_division=0)),
        "precisionRisk": float(
            precision_score(risk_labels, predictions, zero_division=0)
        ),
        "f1Risk": float(f1_score(risk_labels, predictions, zero_division=0)),
        "balancedAccuracy": float(
            balanced_accuracy_score(risk_labels, predictions)
        ),
        "falseNegatives": int(fn),
        "falsePositives": int(fp),
        "specificity": specificity,
        "prAuc": float(average_precision_score(risk_labels, risk_scores)),
        "confusionMatrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def select_threshold(
    results: list[dict[str, Any]],
    minimum_specificity: float = MINIMUM_SPECIFICITY,
) -> dict[str, Any]:
    """Select the safest candidate while preserving a specificity floor."""
    eligible = [
        result
        for result in results
        if result["specificity"] >= minimum_specificity
    ]
    if not eligible:
        raise ValueError(
            "No candidate threshold satisfies the minimum specificity floor."
        )

    # Safety-first ordering: missed risk cases are more costly than false alarms.
    return min(
        eligible,
        key=lambda result: (
            result["falseNegatives"],
            -result["recallRisk"],
            -result["f1Risk"],
            -result["balancedAccuracy"],
            -result["precisionRisk"],
            result["threshold"],
        ),
    )


def out_of_fold_risk_scores(frame: pd.DataFrame) -> np.ndarray:
    """Generate grouped out-of-fold risk scores for random forest validation."""
    labels = frame["Water Quality"].to_numpy()
    groups = frame["Community"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    )
    scores = np.zeros(len(frame), dtype=float)

    for train_index, test_index in splitter.split(frame, labels, groups):
        train, test = fold_features(frame, train_index, test_index)
        model = RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=-1
        )
        model.fit(train, labels[train_index])
        # Class 1 means good water; risk is the complement.
        scores[test_index] = 1.0 - model.predict_proba(test)[:, 1]

    return scores


def optimize_threshold() -> dict[str, Any]:
    frame = pd.read_csv(DATASET, keep_default_na=False)
    labels = frame["Water Quality"].to_numpy()
    risk_scores = out_of_fold_risk_scores(frame)
    results = [
        risk_metrics(labels, risk_scores, threshold)
        for threshold in CANDIDATE_THRESHOLDS
    ]
    selected = select_threshold(results)

    return {
        "dataset": str(DATASET.relative_to(ROOT)),
        "model": "randomForest",
        "validationProtocol": (
            "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)"
        ),
        "groupColumn": "Community",
        "targetColumn": "Water Quality",
        "riskClass": 0,
        "riskScore": "1 - P(Water Quality == 1)",
        "seed": SEED,
        "candidateThresholds": list(CANDIDATE_THRESHOLDS),
        "selectionObjective": (
            "Minimize risk false negatives, subject to specificity >= 0.70; "
            "break ties with recall, F1, balanced accuracy, then precision."
        ),
        "minimumSpecificity": MINIMUM_SPECIFICITY,
        "selectedThreshold": selected["threshold"],
        "results": results,
    }


if __name__ == "__main__":
    optimization = optimize_threshold()
    OUTPUT.write_text(json.dumps(optimization, indent=2) + "\n")
    print(json.dumps(optimization, indent=2))
    print(f"\nWrote {OUTPUT}")