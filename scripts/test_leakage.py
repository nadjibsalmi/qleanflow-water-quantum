"""Regression tests for leakage-safe train/test preprocessing."""

from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import (  # noqa: E402
    encode_model_features,
    fit_category_maps,
    grouped_holdout_indices,
    prepare_grouped_holdout,
)


DATASET = Path(__file__).parents[1] / "data" / "ghana_water_quality_data.csv"


class LeakagePreventionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.read_csv(DATASET, keep_default_na=False)

    def test_holdout_has_no_community_overlap(self) -> None:
        train_index, test_index = grouped_holdout_indices(self.frame)
        train_groups = set(self.frame.iloc[train_index]["Community"])
        test_groups = set(self.frame.iloc[test_index]["Community"])
        self.assertFalse(train_groups.intersection(test_groups))

    def test_feature_scaling_inputs_are_split_before_fit(self) -> None:
        train, test, y_train, y_test, names = prepare_grouped_holdout(self.frame)
        self.assertEqual(len(train), len(y_train))
        self.assertEqual(len(test), len(y_test))
        self.assertEqual(train.shape[1], len(names))
        self.assertEqual(test.shape[1], len(names))

    def test_category_encoder_rejects_test_only_categories(self) -> None:
        train = self.frame.iloc[:2].copy()
        test = self.frame.iloc[2:3].copy()
        train["Region"] = "training-only-region"
        test["Region"] = "test-only-region"
        maps = fit_category_maps(train)
        with self.assertRaisesRegex(ValueError, "not observed in training"):
            encode_model_features(test, maps)


if __name__ == "__main__":
    unittest.main()