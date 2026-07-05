from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import load_paths_config, resolve_path


DEFAULT_SUBMISSION = "outputs/submissions/submission_image_baseline.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a FREUID Kaggle submission CSV.")
    parser.add_argument("--submission-path", default=DEFAULT_SUBMISSION)
    parser.add_argument("--sample-submission-path", default=None)
    args = parser.parse_args()

    paths = load_paths_config()
    submission_path = resolve_path(args.submission_path)
    sample_path = (
        resolve_path(args.sample_submission_path)
        if args.sample_submission_path
        else paths["extracted_data_dir"] / "sample_submission.csv"
    )
    audit_submission(submission_path, sample_path)


def audit_submission(submission_path: Path, sample_path: Path) -> None:
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission not found: {submission_path}")
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample submission not found: {sample_path}")

    submission = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_path)
    print("Submission audit")
    print("================")
    print(f"Submission path: {submission_path}")
    print(f"Sample path: {sample_path}")
    print(f"Rows: {len(submission):,}")
    print(f"Columns: {list(submission.columns)}")
    print(f"Missing values: {submission.isna().sum().to_dict()}")
    print(f"Duplicate ids: {submission['id'].duplicated().sum() if 'id' in submission.columns else 'no id column'}")
    print()

    if "label" in submission.columns:
        labels = submission["label"]
        print("Label diagnostics")
        print("-----------------")
        print(f"dtype: {labels.dtype}")
        print(f"min: {labels.min()}")
        print(f"max: {labels.max()}")
        print(f"unique count: {labels.nunique(dropna=False):,}")
        print("distribution / histogram:")
        print(label_distribution(labels))
        warnings = label_warnings(labels)
        if warnings:
            print("warnings:")
            for warning in warnings:
                print(f"  - {warning}")
        print()

    print("First 10 rows")
    print("-------------")
    print(submission.head(10).to_string(index=False))
    print()

    print("Sample submission match")
    print("-----------------------")
    print(f"column match: {list(submission.columns) == list(sample.columns)}")
    if "id" in submission.columns and "id" in sample.columns:
        print(f"row count match: {len(submission) == len(sample)}")
        print(f"id set match: {set(submission['id']) == set(sample['id'])}")
        print(f"id order match: {submission['id'].equals(sample['id'])}")
    print()


def label_distribution(labels: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(labels) and labels.nunique(dropna=False) > 20:
        return labels.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_string()
    return labels.value_counts(dropna=False).sort_index().to_string()


def label_warnings(labels: pd.Series) -> list[str]:
    warnings: list[str] = []
    unique_count = labels.nunique(dropna=False)
    if unique_count <= 2:
        warnings.append("label has only 2 unique values; this looks like hard labels, not continuous scores")
    if pd.api.types.is_integer_dtype(labels):
        warnings.append("label dtype is integer; probability submissions should usually be float")
    if pd.api.types.is_numeric_dtype(labels):
        numeric = pd.to_numeric(labels, errors="coerce")
        if numeric.isna().any():
            warnings.append("label contains non-numeric or missing values after numeric conversion")
        else:
            if numeric.min() < 0 or numeric.max() > 1:
                warnings.append("scores are outside [0, 1]")
            if numeric.nunique(dropna=False) <= 1:
                warnings.append("scores are constant")
            if float(numeric.std(ddof=0)) < 1e-6:
                warnings.append("scores are near-constant")
            most_common_fraction = float(numeric.value_counts(normalize=True, dropna=False).iloc[0])
            unique_ratio = float(numeric.nunique(dropna=False) / max(1, len(numeric)))
            if most_common_fraction > 0.01:
                warnings.append(
                    f"one exact score value covers {most_common_fraction:.1%} of rows; "
                    "many fallback rows are expected in this FREUID public-test structure, but a 0.0 fallback is risky"
                )
            if unique_ratio < 0.01:
                warnings.append(f"score diversity is low ({unique_ratio:.3%} unique ratio)")
    return warnings


if __name__ == "__main__":
    main()
