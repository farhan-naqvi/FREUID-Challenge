from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import ensure_dir, get_data_dirs, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely extract the local Kaggle competition zip.")
    parser.add_argument("--zip-path", type=Path, help="Path to the downloaded Kaggle zip.")
    parser.add_argument("--force", action="store_true", help="Extract even if data/extracted is not empty.")
    parser.add_argument("--list-only", action="store_true", help="Only list files inside the zip; do not extract.")
    parser.add_argument("--max-list", type=int, default=50, help="Maximum zip entries to print with --list-only.")
    args = parser.parse_args()

    try:
        data_dirs = get_data_dirs()
        raw_data_dir = ensure_dir(data_dirs["raw_data_dir"])
        extracted_data_dir = ensure_dir(data_dirs["extracted_data_dir"])
        zip_path = choose_zip(raw_data_dir, args.zip_path)

        print_extraction_plan(zip_path, extracted_data_dir)

        with zipfile.ZipFile(zip_path) as archive:
            if args.list_only:
                list_zip_entries(archive, args.max_list)
                return

            ensure_safe_target(extracted_data_dir, args.force)
            archive.extractall(extracted_data_dir)

        print(f"Extracted dataset into: {extracted_data_dir}")
    except SystemExit:
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, ValueError) as exc:
        raise SystemExit(f"Extraction failed: {exc}") from exc


def choose_zip(raw_data_dir: Path, zip_path: Path | None) -> Path:
    if zip_path is not None:
        resolved_zip = resolve_path(zip_path)
        if not resolved_zip.exists():
            raise FileNotFoundError(f"Zip file not found: {resolved_zip}")
        if resolved_zip.suffix.lower() != ".zip":
            raise ValueError(f"--zip-path must point to a .zip file: {resolved_zip}")
        return resolved_zip

    zip_files = sorted(raw_data_dir.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"No .zip files found in {raw_data_dir}")
    if len(zip_files) == 1:
        return zip_files[0]

    print(f"Multiple .zip files found in {raw_data_dir}:")
    for index, candidate in enumerate(zip_files, start=1):
        print(f"  {index}. {candidate}")
    raise SystemExit("Pass the intended file explicitly with --zip-path.")


def print_extraction_plan(zip_path: Path, extracted_data_dir: Path) -> None:
    size_gb = zip_path.stat().st_size / (1024**3)
    print(f"Zip file: {zip_path}")
    print(f"Zip size: {size_gb:.2f} GB")
    print(f"Extraction target: {extracted_data_dir}")


def list_zip_entries(archive: zipfile.ZipFile, max_list: int) -> None:
    entries = archive.infolist()
    print(f"Zip entries: {len(entries):,}")
    for info in entries[: max(0, max_list)]:
        size_mb = info.file_size / (1024**2)
        print(f"  {info.filename} ({size_mb:.2f} MB)")
    if len(entries) > max_list:
        print(f"  ... {len(entries) - max_list:,} more entries not shown")


def ensure_safe_target(extracted_data_dir: Path, force: bool) -> None:
    existing = [path for path in extracted_data_dir.iterdir() if path.name != ".gitkeep"]
    if existing and not force:
        print(f"{extracted_data_dir} is not empty:")
        for path in existing[:20]:
            print(f"  {path}")
        if len(existing) > 20:
            print(f"  ... {len(existing) - 20:,} more entries")
        raise SystemExit("Refusing to overwrite silently. Re-run with --force if this is intentional.")


if __name__ == "__main__":
    main()
