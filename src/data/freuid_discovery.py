from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.image_dataset import resolve_image_path
from src.utils.paths import load_paths_config, resolve_path


@dataclass
class FREUIDPaths:
    data_dir: Path
    train_labels: Path
    train_sample_labels: Path | None
    sample_submission: Path


def locate_freuid_files(data_dir: Path) -> FREUIDPaths:
    csv_files = sorted(data_dir.rglob("*.csv"))
    train_candidates = []
    train_sample_candidates = []
    submission_candidates = []

    for path in csv_files:
        name = path.name.lower()
        columns = set(pd.read_csv(path, nrows=0).columns)
        if {"id", "image_path", "label"}.issubset(columns):
            if "sample" in name:
                train_sample_candidates.append(path)
            else:
                train_candidates.append(path)
        if {"id", "label"}.issubset(columns) and "submission" in name:
            submission_candidates.append(path)

    if not train_candidates:
        raise FileNotFoundError("Could not locate train labels CSV with id,image_path,label columns.")
    if not submission_candidates:
        raise FileNotFoundError("Could not locate sample submission CSV with id,label columns.")

    return FREUIDPaths(
        data_dir=data_dir,
        train_labels=sorted(train_candidates)[0],
        train_sample_labels=sorted(train_sample_candidates)[0] if train_sample_candidates else None,
        sample_submission=sorted(submission_candidates)[0],
    )


def validate_training_images(data_dir: Path, labels: pd.DataFrame, max_rows: int | None = 5000) -> tuple[int, int]:
    rows = labels if max_rows is None else labels.head(max_rows)
    missing = 0
    for value in rows["image_path"]:
        if not resolve_image_path(data_dir, value).exists():
            missing += 1
    return missing, len(rows)


def count_available_test_images(data_dir: Path, submission: pd.DataFrame) -> int:
    test_dir = data_dir / "public_test" / "public_test"
    if test_dir.exists():
        available_ids = {path.stem for path in test_dir.glob("*.jpeg")}
        return int(submission["id"].astype(str).isin(available_ids).sum())

    available = 0
    for image_id in submission["id"].head(5000):
        if resolve_image_path(data_dir, image_id, prefer_test=True).exists():
            available += 1
    return available


def print_freuid_summary(data_dir: Path, full_validate: bool = False) -> None:
    paths = locate_freuid_files(data_dir)
    labels = pd.read_csv(paths.train_labels)
    submission = pd.read_csv(paths.sample_submission)
    missing_train, checked_train = validate_training_images(data_dir, labels, max_rows=None if full_validate else 5000)
    available_test = count_available_test_images(data_dir, submission)

    print("FREUID dataset summary")
    print("======================")
    print(f"Data directory: {paths.data_dir}")
    print(f"Train labels: {paths.train_labels.relative_to(data_dir)} rows={len(labels):,}")
    print(f"Train sample labels: {paths.train_sample_labels.relative_to(data_dir) if paths.train_sample_labels else 'not found'}")
    print(f"Sample submission: {paths.sample_submission.relative_to(data_dir)} rows={len(submission):,}")
    print(f"Available public-test images for submission IDs: {available_test:,} / {len(submission):,}")
    suffix = "full scan" if full_validate else f"first {checked_train:,} rows"
    print(f"Missing training images: {missing_train:,} / {checked_train:,} checked ({suffix})")
    print()

    print("Label distribution")
    print("------------------")
    print(labels["label"].value_counts(dropna=False).to_string())
    print()

    if "is_digital" in labels.columns:
        print("is_digital distribution")
        print("-----------------------")
        print(labels["is_digital"].value_counts(dropna=False).to_string())
        print()

    if "type" in labels.columns:
        print("Top type distribution")
        print("---------------------")
        print(labels["type"].value_counts(dropna=False).head(30).to_string())
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and validate the extracted FREUID image dataset.")
    parser.add_argument("--data-dir", default=None, help="Defaults to extracted_data_dir in configs/paths.yaml.")
    parser.add_argument("--full-validate", action="store_true", help="Check every training image path instead of a quick sample.")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    print_freuid_summary(data_dir, full_validate=args.full_validate)


if __name__ == "__main__":
    main()
