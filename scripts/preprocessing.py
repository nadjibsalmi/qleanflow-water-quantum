"""Leakage-safe dataset preparation shared by training and regression tests."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CATEGORICAL_COLUMNS = [
    "Region",
    "Contamination Type",
    "Water Source",
    "Accessibility",
    "Urban/Rural",
]
DROP_COLUMNS = ["Community", "Latitude", "Longitude", "Year Data Collected"]
TARGET_COLUMN = "Water Quality"


class CategoryMaps(TypedDict):
    values: dict[str, dict[str, int]]


def grouped_holdout_indices(
    frame: pd.DataFrame, n_splits: int = 5, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return one deterministic, stratified hold-out with disjoint groups."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    y = frame[TARGET_COLUMN].to_numpy()
    groups = frame["Community"].to_numpy()
    train_index, test_index = next(splitter.split(frame, y, groups))
    if set(groups[train_index]).intersection(groups[test_index]):
        raise AssertionError("Grouped hold-out contains overlapping communities.")
    return train_index, test_index


def fit_category_maps(train_frame: pd.DataFrame) -> CategoryMaps:
    """Fit deterministic category encoders using training rows only."""
    return {
        "values": {
            column: {
                value: index
                for index, value in enumerate(
                    sorted(train_frame[column].astype(str).unique())
                )
            }
            for column in CATEGORICAL_COLUMNS
        }
    }


def encode_model_features(
    frame: pd.DataFrame, category_maps: CategoryMaps
) -> tuple[np.ndarray, list[str]]:
    """Transform a frame using already-fitted training encoders only."""
    encoded = frame.drop(columns=DROP_COLUMNS + [TARGET_COLUMN]).copy()
    for column in CATEGORICAL_COLUMNS:
        mapping = category_maps["values"][column]
        values = encoded[column].astype(str)
        unknown = sorted(set(values) - set(mapping))
        if unknown:
            raise ValueError(
                f"{column} contains categories not observed in training: {unknown}"
            )
        encoded[column] = values.map(mapping)
    return encoded.to_numpy(dtype=float), list(encoded.columns)


def prepare_grouped_holdout(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Split first, fit encoders on train, and transform train/test separately."""
    train_index, test_index = grouped_holdout_indices(frame)
    train_frame = frame.iloc[train_index]
    test_frame = frame.iloc[test_index]
    category_maps = fit_category_maps(train_frame)
    X_train, feature_names = encode_model_features(train_frame, category_maps)
    X_test, test_feature_names = encode_model_features(test_frame, category_maps)
    if feature_names != test_feature_names:
        raise AssertionError("Train/test feature order diverged.")
    y_train = train_frame[TARGET_COLUMN].to_numpy()
    y_test = test_frame[TARGET_COLUMN].to_numpy()
    return X_train, X_test, y_train, y_test, feature_names