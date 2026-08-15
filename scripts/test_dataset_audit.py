"""Regression checks for the dataset audit invariants."""

from pathlib import Path
import sys
import unittest

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from audit_dataset import audit_dataset  # noqa: E402


DATASET = Path(__file__).parents[1] / "data" / "ghana_water_quality_data.csv"


class DatasetAuditTests(unittest.TestCase):
    def test_checked_in_dataset_passes_hard_audit_rules(self) -> None:
        self.assertEqual(audit_dataset(DATASET), [])

    def test_none_contamination_type_is_a_valid_category(self) -> None:
        frame = pd.read_csv(DATASET, keep_default_na=False)
        self.assertIn("None", set(frame["Contamination Type"]))
        self.assertFalse(frame["Contamination Type"].isna().any())

    def test_grouped_folds_never_split_a_community(self) -> None:
        frame = pd.read_csv(DATASET, keep_default_na=False)
        labels = frame["Water Quality"].to_numpy()
        groups = frame["Community"].to_numpy()
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42
        )

        for train_index, test_index in splitter.split(frame, labels, groups):
            self.assertFalse(
                set(groups[train_index]).intersection(groups[test_index])
            )


if __name__ == "__main__":
    unittest.main()