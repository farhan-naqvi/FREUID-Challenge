from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract the Kaggle competition zip locally.")
    parser.add_argument("--zip", required=True, type=Path, help="Path to the downloaded competition zip.")
    parser.add_argument("--out", default=Path("data/extracted"), type=Path, help="Extraction directory.")
    parser.add_argument("--force", action="store_true", help="Extract even if output directory is not empty.")
    args = parser.parse_args()

    if not args.zip.exists():
        raise FileNotFoundError(f"Zip file not found: {args.zip}")

    args.out.mkdir(parents=True, exist_ok=True)
    visible_files = [path for path in args.out.iterdir() if path.name != ".gitkeep"]
    if visible_files and not args.force:
        raise SystemExit(
            f"{args.out} is not empty. Use --force if you intentionally want to extract over existing files."
        )

    with zipfile.ZipFile(args.zip) as archive:
        archive.extractall(args.out)

    print(f"Extracted {args.zip} into {args.out}")


if __name__ == "__main__":
    main()
