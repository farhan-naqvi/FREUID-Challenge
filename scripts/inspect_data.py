from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import ensure_parent_dir, resolve_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
CSV_EXTENSIONS = {".csv"}
PARQUET_EXTENSIONS = {".parquet"}
JSON_EXTENSIONS = {".json"}
JSONL_EXTENSIONS = {".jsonl"}
NUMPY_EXTENSIONS = {".npy", ".npz"}
KNOWN_EXTENSIONS = IMAGE_EXTENSIONS | CSV_EXTENSIONS | PARQUET_EXTENSIONS | JSON_EXTENSIONS | JSONL_EXTENSIONS | NUMPY_EXTENSIONS
DEFAULT_REPORT_PATH = "outputs/data_inspection_report.md"


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely inspect extracted competition data.")
    parser.add_argument("--data-dir", default="data/extracted", help="Directory containing extracted competition data.")
    parser.add_argument("--max-sample-files", type=int, default=10, help="Maximum sample files to show per section.")
    parser.add_argument("--image-dims", action="store_true", help="Read dimensions for up to 20 sampled images.")
    parser.add_argument("--full", action="store_true", help="Allow full CSV row counts. Use carefully on large files.")
    args = parser.parse_args()

    data_dir = resolve_path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")
    if not data_dir.is_dir():
        raise SystemExit(f"Data path is not a directory: {data_dir}")

    report_lines = build_report(
        data_dir=data_dir,
        max_sample_files=args.max_sample_files,
        image_dims=args.image_dims,
        full=args.full,
    )
    report_text = "\n".join(report_lines) + "\n"

    print(report_text)
    report_path = ensure_parent_dir(DEFAULT_REPORT_PATH)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Saved inspection report to {report_path}")


def build_report(data_dir: Path, max_sample_files: int, image_dims: bool, full: bool) -> list[str]:
    directories, files = scan_tree(data_dir)
    files = sorted(files, key=lambda item: item.relative_to(data_dir).as_posix().lower())
    extension_counts = Counter(path.suffix.lower() or "<none>" for path in files)
    image_files = [path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS]

    lines: list[str] = []
    lines.append("# Data Inspection Report")
    lines.append("")
    lines.append(f"- Data directory: `{data_dir}`")
    lines.append(f"- Folders: {len(directories):,}")
    lines.append(f"- Files: {len(files):,}")
    lines.append(f"- Total file size: {format_size(sum(path.stat().st_size for path in files))}")
    lines.append("")

    append_type_summary(lines, extension_counts, directories)
    append_file_table(lines, data_dir, files, max_sample_files)
    append_csv_summaries(lines, data_dir, files, max_sample_files, full)
    append_parquet_summaries(lines, data_dir, files, max_sample_files)
    append_json_summaries(lines, data_dir, files, max_sample_files)
    append_numpy_summaries(lines, data_dir, files, max_sample_files)
    append_image_summary(lines, data_dir, image_files, max_sample_files, image_dims)
    return lines


def scan_tree(data_dir: Path) -> tuple[list[Path], list[Path]]:
    directories: list[Path] = []
    files: list[Path] = []
    for path in data_dir.rglob("*"):
        if path.is_dir():
            directories.append(path)
        elif path.is_file():
            files.append(path)
    return directories, files


def append_type_summary(lines: list[str], extension_counts: Counter[str], directories: list[Path]) -> None:
    lines.append("## File Type Summary")
    lines.append("")
    lines.append("| Type | Count |")
    lines.append("| --- | ---: |")
    lines.append(f"| folders | {len(directories):,} |")
    for extension, count in sorted(extension_counts.items()):
        label = extension_label(extension)
        lines.append(f"| {label} | {count:,} |")
    lines.append("")


def append_file_table(lines: list[str], data_dir: Path, files: list[Path], max_sample_files: int) -> None:
    lines.append("## Files")
    lines.append("")
    lines.append(f"Sorted sample of up to {max_sample_files:,} files. Increase `--max-sample-files` to show more.")
    lines.append("")
    lines.append("| Relative path | Extension | Size |")
    lines.append("| --- | --- | ---: |")
    shown_files = files[:max_sample_files]
    for path in shown_files:
        rel_path = path.relative_to(data_dir).as_posix()
        extension = path.suffix.lower() or "<none>"
        lines.append(f"| `{rel_path}` | `{extension}` | {format_size(path.stat().st_size)} |")
    if len(files) > len(shown_files):
        lines.append(f"| ... {len(files) - len(shown_files):,} more files |  |  |")
    lines.append("")


def append_csv_summaries(lines: list[str], data_dir: Path, files: list[Path], max_sample_files: int, full: bool) -> None:
    csv_files = [path for path in files if path.suffix.lower() in CSV_EXTENSIONS]
    if not csv_files:
        return

    lines.append("## CSV Files")
    lines.append("")
    for path in csv_files[:max_sample_files]:
        rel_path = path.relative_to(data_dir).as_posix()
        lines.append(f"### `{rel_path}`")
        lines.append("")
        lines.extend(indent_bullets(summarize_csv(path, full=full)))
        lines.append("")
    if len(csv_files) > max_sample_files:
        lines.append(f"_Skipped {len(csv_files) - max_sample_files:,} additional CSV files._")
        lines.append("")


def summarize_csv(path: Path, full: bool) -> list[str]:
    try:
        import pandas as pd
    except ImportError:
        return summarize_csv_with_stdlib(path, full=full)

    try:
        sample = pd.read_csv(path, nrows=5)
        columns = list(sample.columns)
        lines = [
            f"size: {format_size(path.stat().st_size)}",
            f"columns: {format_list(columns)}",
            f"sample rows loaded: {len(sample):,}",
        ]
        if full:
            lines.append(f"shape: {pd.read_csv(path).shape}")
        else:
            row_estimate = estimate_csv_rows(path)
            lines.append(f"row estimate: {row_estimate}")
        return lines
    except Exception as exc:
        return [f"error: {exc}"]


def summarize_csv_with_stdlib(path: Path, full: bool) -> list[str]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            sample_rows = [row for _, row in zip(range(5), reader)]
        lines = [
            f"size: {format_size(path.stat().st_size)}",
            f"columns: {format_list(header)}",
            f"sample rows loaded: {len(sample_rows):,}",
        ]
        if full:
            lines.append(f"row count: {count_text_rows(path):,}")
        else:
            lines.append(f"row estimate: {estimate_csv_rows(path)}")
        return lines
    except Exception as exc:
        return [f"error: {exc}"]


def estimate_csv_rows(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    size = path.stat().st_size
    if size == 0:
        return "0"
    try:
        with path.open("rb") as handle:
            sample = handle.read(min(sample_bytes, size))
        newline_count = sample.count(b"\n")
        if newline_count == 0:
            return "unknown"
        estimated = int((size / len(sample)) * newline_count) - 1
        return f"about {max(0, estimated):,} rows"
    except OSError as exc:
        return f"unavailable ({exc})"


def count_text_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(1024 * 1024), b""))


def append_parquet_summaries(lines: list[str], data_dir: Path, files: list[Path], max_sample_files: int) -> None:
    parquet_files = [path for path in files if path.suffix.lower() in PARQUET_EXTENSIONS]
    if not parquet_files:
        return

    lines.append("## Parquet Files")
    lines.append("")
    for path in parquet_files[:max_sample_files]:
        rel_path = path.relative_to(data_dir).as_posix()
        lines.append(f"### `{rel_path}`")
        lines.append("")
        lines.extend(indent_bullets(summarize_parquet(path)))
        lines.append("")
    if len(parquet_files) > max_sample_files:
        lines.append(f"_Skipped {len(parquet_files) - max_sample_files:,} additional Parquet files._")
        lines.append("")


def summarize_parquet(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return ["pyarrow is not installed; parquet schema/sample inspection skipped."]

    try:
        parquet_file = pq.ParquetFile(path)
        column_names = parquet_file.schema.names
        sample = parquet_file.read_row_group(0, columns=column_names[:10]).slice(0, 5) if parquet_file.metadata.num_row_groups else None
        return [
            f"size: {format_size(path.stat().st_size)}",
            f"rows: {parquet_file.metadata.num_rows:,}",
            f"row groups: {parquet_file.metadata.num_row_groups:,}",
            f"columns: {format_list(column_names)}",
            f"sample rows loaded: {sample.num_rows if sample is not None else 0:,}",
        ]
    except Exception as exc:
        return [f"parquet summary unavailable: {exc}"]


def append_json_summaries(lines: list[str], data_dir: Path, files: list[Path], max_sample_files: int) -> None:
    json_files = [path for path in files if path.suffix.lower() in JSON_EXTENSIONS | JSONL_EXTENSIONS]
    if not json_files:
        return

    lines.append("## JSON / JSONL Files")
    lines.append("")
    for path in json_files[:max_sample_files]:
        rel_path = path.relative_to(data_dir).as_posix()
        lines.append(f"### `{rel_path}`")
        lines.append("")
        lines.extend(indent_bullets(summarize_json(path)))
        lines.append("")
    if len(json_files) > max_sample_files:
        lines.append(f"_Skipped {len(json_files) - max_sample_files:,} additional JSON/JSONL files._")
        lines.append("")


def summarize_json(path: Path) -> list[str]:
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                samples = [json.loads(line) for _, line in zip(range(5), handle) if line.strip()]
            keys = sorted({key for item in samples if isinstance(item, dict) for key in item.keys()})
            return [
                f"size: {format_size(path.stat().st_size)}",
                f"sample rows loaded: {len(samples):,}",
                f"sample keys: {format_list(keys)}",
                f"row estimate: {estimate_text_rows(path)}",
            ]

        if path.stat().st_size > 5 * 1024 * 1024:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                preview = handle.read(4096)
            return [
                f"size: {format_size(path.stat().st_size)}",
                "top-level type: not loaded because file is larger than 5 MB",
                f"preview characters: {len(preview):,}",
            ]

        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return [
            f"size: {format_size(path.stat().st_size)}",
            f"top-level type: {type(value).__name__}",
            f"top-level keys: {format_list(sorted(value.keys()) if isinstance(value, dict) else [])}",
        ]
    except Exception as exc:
        return [f"json summary unavailable: {exc}"]


def estimate_text_rows(path: Path) -> str:
    try:
        return f"about {max(0, count_text_rows(path)):,} lines"
    except OSError as exc:
        return f"unavailable ({exc})"


def append_numpy_summaries(lines: list[str], data_dir: Path, files: list[Path], max_sample_files: int) -> None:
    numpy_files = [path for path in files if path.suffix.lower() in NUMPY_EXTENSIONS]
    if not numpy_files:
        return

    lines.append("## NumPy Files")
    lines.append("")
    for path in numpy_files[:max_sample_files]:
        rel_path = path.relative_to(data_dir).as_posix()
        lines.append(f"### `{rel_path}`")
        lines.append("")
        lines.extend(indent_bullets(summarize_numpy(path)))
        lines.append("")
    if len(numpy_files) > max_sample_files:
        lines.append(f"_Skipped {len(numpy_files) - max_sample_files:,} additional NumPy files._")
        lines.append("")


def summarize_numpy(path: Path) -> list[str]:
    try:
        import numpy as np
    except ImportError:
        return ["numpy is not installed."]

    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r")
            return [
                f"size: {format_size(path.stat().st_size)}",
                f"shape: {array.shape}",
                f"dtype: {array.dtype}",
            ]

        with np.load(path) as archive:
            members = list(archive.files)
            member_shapes = []
            for member in members[:10]:
                array = archive[member]
                member_shapes.append(f"{member}: shape={array.shape}, dtype={array.dtype}")
        return [
            f"size: {format_size(path.stat().st_size)}",
            f"members: {format_list(members)}",
            f"sample member metadata: {format_list(member_shapes)}",
        ]
    except Exception as exc:
        return [f"numpy summary unavailable: {exc}"]


def append_image_summary(
    lines: list[str],
    data_dir: Path,
    image_files: list[Path],
    max_sample_files: int,
    image_dims: bool,
) -> None:
    if not image_files:
        return

    image_counts = Counter(path.suffix.lower() for path in image_files)
    lines.append("## Images")
    lines.append("")
    lines.append("| Extension | Count |")
    lines.append("| --- | ---: |")
    for extension, count in sorted(image_counts.items()):
        lines.append(f"| `{extension}` | {count:,} |")
    lines.append("")

    lines.append("Sample image paths:")
    lines.append("")
    for path in image_files[:max_sample_files]:
        lines.append(f"- `{path.relative_to(data_dir).as_posix()}`")
    lines.append("")

    if image_dims:
        lines.append("Sample image dimensions:")
        lines.append("")
        lines.append("| Relative path | Width | Height |")
        lines.append("| --- | ---: | ---: |")
        for path in image_files[:20]:
            width, height = read_image_dimensions(path)
            lines.append(f"| `{path.relative_to(data_dir).as_posix()}` | {width} | {height} |")
        lines.append("")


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


def extension_label(extension: str) -> str:
    if extension in IMAGE_EXTENSIONS:
        return f"image `{extension}`"
    if extension in CSV_EXTENSIONS:
        return "csv `.csv`"
    if extension in PARQUET_EXTENSIONS:
        return "parquet `.parquet`"
    if extension in JSON_EXTENSIONS:
        return "json `.json`"
    if extension in JSONL_EXTENSIONS:
        return "jsonl `.jsonl`"
    if extension in NUMPY_EXTENSIONS:
        return f"numpy `{extension}`"
    if extension in KNOWN_EXTENSIONS:
        return extension
    return f"other `{extension}`"


def indent_bullets(items: list[str]) -> list[str]:
    return [f"- {item}" for item in items]


def format_list(values: list[Any], max_items: int = 20) -> str:
    if not values:
        return "none"
    shown = [str(value) for value in values[:max_items]]
    suffix = "" if len(values) <= max_items else f", ... {len(values) - max_items:,} more"
    return ", ".join(shown) + suffix


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


if __name__ == "__main__":
    main()
