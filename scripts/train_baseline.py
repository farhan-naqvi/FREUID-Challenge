from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.discovery import find_imagefolder_train, find_labeled_csv, resolve_image_path
from src.training.baseline import train_baseline
from src.utils.paths import ensure_parent_dir, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight baseline model.")
    parser.add_argument("--config", default=Path("configs/baseline.json"), type=Path)
    args = parser.parse_args()

    config = json.loads(resolve_path(args.config).read_text())
    data_dir = resolve_path(config["data_dir"])
    model_path = ensure_parent_dir(config["model_path"])
    image_size = int(config["image_size"])

    imagefolder = find_imagefolder_train(data_dir)
    if imagefolder is not None:
        image_paths, labels = imagefolder
        print(f"Using image-folder training data with {len(image_paths):,} images.")
    else:
        labeled_csv = find_labeled_csv(data_dir, config["csv_image_columns"], config["csv_label_columns"])
        if labeled_csv is None:
            raise SystemExit(
                "Could not find labeled training data. Run scripts/inspect_data.py and update configs/baseline.json."
            )
        csv_path, frame, image_column, label_column = labeled_csv
        image_paths = [resolve_image_path(data_dir, csv_path, value) for value in frame[image_column]]
        labels = frame[label_column].astype(str).tolist()
        print(f"Using labels from {csv_path} with {len(image_paths):,} rows.")

    existing_pairs = [(path, label) for path, label in zip(image_paths, labels) if path.exists()]
    if len(existing_pairs) != len(image_paths):
        print(f"Skipping {len(image_paths) - len(existing_pairs):,} rows with missing image files.")
    if not existing_pairs:
        raise SystemExit("No existing image files were found for training.")

    train_paths, train_labels = zip(*existing_pairs)
    train_baseline(list(train_paths), list(train_labels), image_size, model_path)


if __name__ == "__main__":
    main()
