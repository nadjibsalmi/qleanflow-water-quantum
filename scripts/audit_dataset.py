"""Audit the checked-in water-quality dataset before model training.

The CSV contains the literal category ``None`` for rows without a recorded
contamination type. ``keep_default_na=False`` is intentional: pandas must not
silently convert that valid category into a missing value.

The audit reports data-quality warnings (for example repeated community names)
but exits non-zero for schema, parsing, range, or validation-protocol errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

EXPECTED_COLUMNS = [
    "Community",
    "Region",
    "Latitude",
    "Longitude",
    "Water Quality",
    "Distance to Nearest River (km)",
    "Is Mining Zone",
    "Contamination Level",
    "Contamination Type",
    "Water Source",
    "Water Access Score",
    "Number of Children",
    "Population",
    "Average Daily Water Needs (liters)",
    "Prevalence of Water Borne Diseases",
    "Accessibility",
    "Urban/Rural",
    "Sanitation Facilities Available",
    "Average Household Income (GHS)",
    "Education Level (Avg Years)",
    "Government Intervention Present",
    "NGO Presence",
    "Year Data Collected",
]

CATEGORICAL_VALUES = {
    "Contamination Type": {
        "Agricultural runoff",
        "Bacteria",
        "Chemicals",
        "Heavy metals",
        "Industrial waste",
        "Mining waste",
        "None",
        "Parasites",
        "Sediment",
        "Viruses",
    },
    "Urban/Rural": {"Rural", "Urban"},
}

NUMERIC_BOUNDS = {
    "Latitude": (5.0, 12.0),
    "Longitude": (-4.0, 1.5),
    "Water Quality": (0.0, 1.0),
    "Distance to Nearest River (km)": (0.0, None),
    "Is Mining Zone": (0.0, 1.0),
    "Contamination Level": (0.0, None),
    "Water Access Score": (0.0, 10.0),
    "Number of Children": (0.0, None),
    "Population": (0.0, None),
    "Average Daily Water Needs (liters)": (0.0, None),
    "Prevalence of Water Borne Diseases": (0.0, 1.0),
    "Sanitation Facilities Available": (0.0, 1.0),
    "Average Household Income (GHS)": (0.0, None),
    "Education Level (Avg Years)": (0.0, None),
    "Government Intervention Present": (0.0, 1.0),
    "NGO Presence": (0.0, 1.0),
    "Year Data Collected": (1900.0, 2100.0),
}

CONTINUOUS_COLUMNS = [
    "Latitude",
    "Longitude",
    "Distance to Nearest River (km)",
    "Contamination Level",
    "Water Access Score",
    "Number of Children",
    "Population",
    "Average Daily Water Needs (liters)",
    "Prevalence of Water Borne Diseases",
    "Average Household Income (GHS)",
    "Education Level (Avg Years)",
]

NA_TOKENS = {"", "na", "n/a", "nan", "null"}


def audit_dataset(path: Path) -> list[str]:
    """Print an audit report and return hard errors."""
    errors: list[str] = []
    warnings: list[str] = []

    df = pd.read_csv(path, keep_default_na=False)
    print(f"Dataset: {path}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append("CSV columns do not match the expected schema/order.")

    if len(df) == 0:
        errors.append("CSV contains no rows.")
        return errors

    for column in EXPECTED_COLUMNS:
        if column not in df:
            errors.append(f"Missing required column: {column}")
            continue
        values = df[column].astype(str).str.strip()
        missing_rows = values[values.str.lower().isin(NA_TOKENS)].index + 2
        if len(missing_rows):
            errors.append(
                f"{column} has {len(missing_rows)} blank/NA-like values "
                f"(first CSV rows: {missing_rows[:5].tolist()})."
            )

    for column, allowed in CATEGORICAL_VALUES.items():
        if column not in df:
            continue
        invalid = sorted(set(df[column].astype(str)) - allowed)
        if invalid:
            errors.append(f"{column} contains invalid categories: {invalid}")

    for column, (lower, upper) in NUMERIC_BOUNDS.items():
        if column not in df:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        invalid_parse = values.isna()
        if invalid_parse.any():
            errors.append(
                f"{column} contains {int(invalid_parse.sum())} non-numeric values."
            )
            continue
        out_of_range = values.lt(lower)
        if upper is not None:
            out_of_range |= values.gt(upper)
        if out_of_range.any():
            errors.append(
                f"{column} contains {int(out_of_range.sum())} out-of-range values."
            )

    full_duplicates = int(df.duplicated().sum())
    model_duplicates = int(
        df.drop(
            columns=["Community", "Latitude", "Longitude", "Year Data Collected"]
        )
        .duplicated()
        .sum()
    )
    print(f"Exact duplicate rows: {full_duplicates}")
    print(f"Duplicate model rows (identity/time excluded): {model_duplicates}")
    if full_duplicates or model_duplicates:
        warnings.append("Duplicate observations are present.")

    groups = df["Community"].astype(str).to_numpy()
    labels = pd.to_numeric(df["Water Quality"], errors="coerce").to_numpy()
    group_sizes = df.groupby("Community", dropna=False).size()
    group_label_counts = df.groupby("Community", dropna=False)["Water Quality"].nunique()
    repeated = group_sizes[group_sizes > 1]
    mixed_labels = group_label_counts[group_label_counts > 1]

    print(f"Unique communities: {len(group_sizes)}")
    print(f"Repeated communities: {len(repeated)}")
    print(f"Rows in repeated communities: {int(repeated.sum())}")
    print(f"Communities with mixed labels: {len(mixed_labels)}")
    target_counts = df["Water Quality"].value_counts().sort_index()
    target_distribution = target_counts.to_dict()
    print(f"Target distribution: {target_distribution}")
    majority_rate = float(target_counts.max() / len(df))
    print(f"Majority-class rate: {majority_rate:.3f}")
    if majority_rate >= 0.7:
        warnings.append(
            f"Target is imbalanced ({majority_rate:.1%} majority class); "
            "report balanced metrics alongside accuracy."
        )

    outlier_counts: dict[str, int] = {}
    for column in CONTINUOUS_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        first_quartile, third_quartile = values.quantile([0.25, 0.75])
        interquartile_range = third_quartile - first_quartile
        lower = first_quartile - 1.5 * interquartile_range
        upper = third_quartile + 1.5 * interquartile_range
        count = int(values.lt(lower).sum() + values.gt(upper).sum())
        if count:
            outlier_counts[column] = count
    print(f"IQR outlier counts: {outlier_counts or 'none'}")

    if len(repeated):
        warnings.append(
            f"{len(repeated)} communities repeat across observations; "
            "rows from one community must stay in one fold."
        )
    if len(mixed_labels):
        warnings.append(
            f"{len(mixed_labels)} communities contain both target labels; "
            "community grouping prevents optimistic memorization."
        )

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_sizes: list[int] = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(df, labels, groups), start=1
    ):
        overlap = set(groups[train_index]).intersection(groups[test_index])
        if overlap:
            errors.append(
                f"StratifiedGroupKFold fold {fold} has {len(overlap)} overlapping groups."
            )
        fold_sizes.append(len(test_index))
    print(f"Validation protocol: StratifiedGroupKFold(n_splits=5, seed=42)")
    print(f"Validation fold sizes: {fold_sizes}")

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path(__file__).parents[1] / "data" / "ghana_water_quality_data.csv",
    )
    args = parser.parse_args()
    errors = audit_dataset(args.dataset)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())