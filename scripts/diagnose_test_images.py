from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import load_paths_config, resolve_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose FREUID public test images vs sample submission IDs.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-examples", type=int, default=10)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    diagnose(data_dir, max_examples=args.max_examples)


def diagnose(data_dir: Path, max_examples: int) -> None:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    print("Top-level data/extracted entries")
    print("===============================")
    for path in sorted(data_dir.iterdir(), key=lambda item: item.name.lower()):
        kind = "folder" if path.is_dir() else "file"
        size = path.stat().st_size if path.is_file() else ""
        print(f"{kind:6} {path.name} {size}")
    print()

    jpeg_paths = [path for path in data_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    top_level_counts = Counter(path.relative_to(data_dir).parts[0] for path in jpeg_paths)
    print(f"Total JPEG/image count: {len(jpeg_paths):,}")
    print("Image count by top-level folder")
    print("-------------------------------")
    for folder, count in sorted(top_level_counts.items()):
        print(f"{folder}: {count:,}")
    print()

    sample_path = data_dir / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    local_stems = {path.stem for path in jpeg_paths}
    sample_ids = sample["id"].astype(str)
    matched_mask = sample_ids.isin(local_stems)
    matched_ids = sample_ids[matched_mask].tolist()
    missing_ids = sample_ids[~matched_mask].tolist()

    print(f"sample_submission rows: {len(sample):,}")
    print(f"sample_submission IDs matching local JPEG stems: {len(matched_ids):,}")
    print(f"missing sample_submission IDs: {len(missing_ids):,}")
    print()

    print("Matched ID examples")
    print("-------------------")
    for value in matched_ids[:max_examples]:
        print(value)
    print()

    print("Missing ID examples")
    print("-------------------")
    for value in missing_ids[:max_examples]:
        print(value)


if __name__ == "__main__":
    main()
