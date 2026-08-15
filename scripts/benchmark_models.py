"""Compare candidate classifiers with leakage-safe grouped out-of-fold scores.

All candidates use the same StratifiedGroupKFold partitions. Numeric scaling
and category encoding are fitted inside each training fold. The QSVC is
included as the current browser baseline; it is not favored by assumption.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

from preprocessing import encode_model_features, fit_category_maps

ROOT = Path(__file__).parents[1]
DATASET = ROOT / "data" / "ghana_water_quality_data.csv"
OUTPUT = ROOT / "scripts" / "model_benchmark.json"
SEED = 42
N_SPLITS = 5


def fold_features(
    frame: pd.DataFrame, train_index: np.ndarray, test_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    train_frame = frame.iloc[train_index]
    test_frame = frame.iloc[test_index]
    category_maps = fit_category_maps(train_frame)
    train, train_names = encode_model_features(train_frame, category_maps)
    test, test_names = encode_model_features(test_frame, category_maps)
    if train_names != test_names:
        raise AssertionError("Feature order differs between train and test.")
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(test)


def score_predictions(
    labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray
) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balancedAccuracy": float(balanced_accuracy_score(labels, predictions)),
        "precisionRisk": float(precision_score(labels, predictions, zero_division=0)),
        "recallRisk": float(recall_score(labels, predictions, zero_division=0)),
        "f1Risk": float(f1_score(labels, predictions, zero_division=0)),
        "rocAuc": float(roc_auc_score(labels, scores)),
        "prAuc": float(average_precision_score(labels, scores)),
        "falseNegatives": int(matrix[1, 0]),
        "falsePositives": int(matrix[0, 1]),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "confusionMatrix": matrix.tolist(),
    }


def quantum_kernel_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Fidelity kernel for the separable four-qubit RY feature map."""
    return np.asarray(
        [[float(np.prod(np.cos((left - right) / 2) ** 2)) for right in second] for left in first]
    )


def run_benchmark() -> dict[str, Any]:
    frame = pd.read_csv(DATASET, keep_default_na=False)
    labels = frame["Water Quality"].to_numpy()
    groups = frame["Community"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    )
    folds = list(splitter.split(frame, labels, groups))

    candidates = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "linearSvm": LinearSVC(random_state=SEED),
        "randomForest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=-1
        ),
        "gradientBoosting": GradientBoostingClassifier(random_state=SEED),
        "rbfSvm": SVC(kernel="rbf", random_state=SEED),
    }
    results: dict[str, Any] = {}

    for name, model in candidates.items():
        predictions = np.zeros(len(frame), dtype=int)
        scores = np.zeros(len(frame), dtype=float)
        for train_index, test_index in folds:
            train, test = fold_features(frame, train_index, test_index)
            model.fit(train, labels[train_index])
            predictions[test_index] = model.predict(test)
            if hasattr(model, "predict_proba"):
                scores[test_index] = model.predict_proba(test)[:, 1]
            else:
                scores[test_index] = model.decision_function(test)
        results[name] = score_predictions(labels, predictions, scores)

    # QSVC uses the same folds and fit-only preprocessing, followed by PCA and
    # angle scaling fitted inside each fold.
    predictions = np.zeros(len(frame), dtype=int)
    scores = np.zeros(len(frame), dtype=float)
    for train_index, test_index in folds:
        train, test = fold_features(frame, train_index, test_index)
        pca = PCA(n_components=4)
        train = pca.fit_transform(train)
        test = pca.transform(test)
        angle_scaler = MinMaxScaler(feature_range=(0, np.pi))
        train = angle_scaler.fit_transform(train)
        test = angle_scaler.transform(test)
        classifier = SVC(kernel="precomputed", random_state=SEED)
        classifier.fit(quantum_kernel_matrix(train, train), labels[train_index])
        test_kernel = quantum_kernel_matrix(test, train)
        predictions[test_index] = classifier.predict(test_kernel)
        scores[test_index] = classifier.decision_function(test_kernel)
    results["qsvc"] = score_predictions(labels, predictions, scores)

    return {
        "dataset": str(DATASET.relative_to(ROOT)),
        "validationProtocol": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "groupColumn": "Community",
        "targetColumn": "Water Quality",
        "seed": SEED,
        "selectedModel": "randomForest",
        "selectionRationale": (
            "Random forest leads on accuracy, balanced accuracy, recall, F1, "
            "ROC-AUC, MCC, and false-negative count. Gradient boosting leads "
            "only on PR-AUC."
        ),
        "models": results,
    }


if __name__ == "__main__":
    benchmark = run_benchmark()
    OUTPUT.write_text(json.dumps(benchmark, indent=2) + "\n")
    print(json.dumps(benchmark, indent=2))
    print(f"\nWrote {OUTPUT}")