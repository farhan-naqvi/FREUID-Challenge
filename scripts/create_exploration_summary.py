from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import ensure_parent_dir, load_paths_config, resolve_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
TABULAR_EXTENSIONS = {".csv", ".parquet"}
DEFAULT_NOTES_PATH = "outputs/data_exploration_notes.md"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a lightweight data exploration summary.")
    parser.add_argument("--data-dir", default=None, help="Directory containing extracted competition data.")
    parser.add_argument("--output", default=DEFAULT_NOTES_PATH, help="Markdown output path.")
    parser.add_argument("--max-files", type=int, default=20, help="Maximum files to list in each sample section.")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    output_path = ensure_parent_dir(args.output)

    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")
    if not data_dir.is_dir():
        raise SystemExit(f"Data path is not a directory: {data_dir}")

    folders, files = scan_files(data_dir)
    extension_counts = Counter(path.suffix.lower() or "<none>" for path in files)
    image_files = [path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS]
    tabular_files = [path for path in files if path.suffix.lower() in TABULAR_EXTENSIONS]
    largest_files = sorted(files, key=lambda path: path.stat().st_size, reverse=True)[: args.max_files]

    lines = [
        "# Data Exploration Notes",
        "",
        "Beginner-friendly local summary for the FREUID Challenge 2026 dataset.",
        "",
        "Do not load the full 17 GB dataset directly into memory. Use small samples and batched loaders.",
        "",
        "## Paths",
        "",
        f"- Data directory: `{data_dir}`",
        f"- Output file: `{output_path}`",
        "",
        "## Structure",
        "",
        f"- Folders: {len(folders):,}",
        f"- Files: {len(files):,}",
        f"- Total file size: {format_size(sum(path.stat().st_size for path in files))}",
        "",
        "## File Counts by Extension",
        "",
    ]

    for extension, count in sorted(extension_counts.items()):
        lines.append(f"- `{extension}`: {count:,}")

    lines.extend(["", "## Largest Files", ""])
    for path in largest_files:
        rel_path = path.relative_to(data_dir).as_posix()
        lines.append(f"- `{rel_path}`: {format_size(path.stat().st_size)}")

    lines.extend(["", "## Tabular Files", ""])
    if tabular_files:
        for path in tabular_files[: args.max_files]:
            rel_path = path.relative_to(data_dir).as_posix()
            lines.append(f"- `{rel_path}`: {format_size(path.stat().st_size)}")
            lines.extend(f"  - {item}" for item in summarize_table(path))
    else:
        lines.append("- No CSV or Parquet files found.")

    lines.extend(["", "## Image Files", ""])
    lines.append(f"- Total sampled image files found: {len(image_files):,}")
    for extension, count in sorted(Counter(path.suffix.lower() for path in image_files).items()):
        lines.append(f"- `{extension}`: {count:,}")

    lines.extend(["", "Sample image paths:", ""])
    if image_files:
        for path in image_files[: args.max_files]:
            lines.append(f"- `{path.relative_to(data_dir).as_posix()}`")
    else:
        lines.append("- No image files found.")

    if image_files:
        lines.extend(["", "Sample image dimensions:", ""])
        for path in image_files[:10]:
            width, height = read_image_dimensions(path)
            lines.append(f"- `{path.relative_to(data_dir).as_posix()}`: {width} x {height}")

    lines.extend(
        [
            "",
            "## Follow-up Questions",
            "",
            "- What column contains the fraud label?",
            "- Are train and public test images stored in separate folders?",
            "- Are there document-type groups that need stratified validation?",
            "- Are labels imbalanced?",
            "- What image sizes and aspect ratios are common?",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved exploration notes to {output_path}")


def scan_files(data_dir: Path) -> tuple[list[Path], list[Path]]:
    folders: list[Path] = []
    files: list[Path] = []
    for path in data_dir.rglob("*"):
        if path.is_dir():
            folders.append(path)
        elif path.is_file():
            files.append(path)
    files.sort(key=lambda path: path.relative_to(data_dir).as_posix().lower())
    return folders, files


def summarize_table(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        return summarize_csv(path)
    if path.suffix.lower() == ".parquet":
        return summarize_parquet(path)
    return []


def summarize_csv(path: Path) -> list[str]:
    try:
        import pandas as pd
    except ImportError:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                columns = next(reader, [])
                rows = [row for _, row in zip(range(5), reader)]
            return [
                f"columns: {', '.join(columns)}",
                f"preview rows loaded: {len(rows)}",
                f"row estimate: {estimate_csv_rows(path)}",
            ]
        except Exception as exc:
            return [f"preview unavailable: {exc}"]

    try:
        frame = pd.read_csv(path, nrows=5)
        return [
            f"columns: {', '.join(str(column) for column in frame.columns)}",
            f"preview rows loaded: {len(frame)}",
            f"row estimate: {estimate_csv_rows(path)}",
        ]
    except Exception as exc:
        return [f"preview unavailable: {exc}"]


def summarize_parquet(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return ["pyarrow not installed; parquet preview skipped"]

    try:
        parquet_file = pq.ParquetFile(path)
        return [
            f"columns: {', '.join(parquet_file.schema.names)}",
            f"rows: {parquet_file.metadata.num_rows:,}",
            f"row groups: {parquet_file.metadata.num_row_groups:,}",
        ]
    except Exception as exc:
        return [f"preview unavailable: {exc}"]


def estimate_csv_rows(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    size = path.stat().st_size
    if size == 0:
        return "0"
    try:
        with path.open("rb") as handle:
            sample = handle.read(min(sample_bytes, size))
        if not sample:
            return "0"
        newline_count = sample.count(b"\n")
        if newline_count == 0:
            return "unknown"
        estimated = int((size / len(sample)) * newline_count) - 1
        return f"about {max(0, estimated):,}"
    except OSError as exc:
        return f"unavailable ({exc})"


def read_image_dimensions(path: Path) -> tuple[str, str]:
    try:
        from PIL import Image
    except ImportError:
        return "Pillow missing", "Pillow missing"

    try:
        with Image.open(path) as image:
            width, height = image.size
        return str(width), str(height)
    except Exception as exc:
        return "error", str(exc)


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


if __name__ == "__main__":
    main()
