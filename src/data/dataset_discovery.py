from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.paths import load_paths_config, resolve_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
TABULAR_EXTENSIONS = {".csv", ".parquet"}
IMAGE_PATH_COLUMNS = ["image_path", "image", "path", "filepath", "filename", "file"]
LABEL_COLUMNS = ["label", "target", "class", "is_fraud", "fraud"]
ID_COLUMNS = ["id", "image_id", "filename", "file"]


@dataclass
class TableInfo:
    path: str
    kind: str
    columns: list[str]
    rows_sampled: int
    has_label: bool = False
    has_image_path: bool = False
    likely_role: str = "metadata"


@dataclass
class ImageFolderInfo:
    path: str
    image_count: int
    extension_counts: dict[str, int]
    likely_role: str = "images"


@dataclass
class DatasetInfo:
    data_dir: str
    file_count: int
    folder_count: int
    total_size_bytes: int
    tables: list[TableInfo] = field(default_factory=list)
    image_folders: list[ImageFolderInfo] = field(default_factory=list)
    train_labels: str | None = None
    sample_submission: str | None = None
    train_image_dir: str | None = None
    test_image_dir: str | None = None


def discover_dataset(data_dir: Path) -> DatasetInfo:
    if not data_dir.exists():
        raise FileNotFoundError(f"Extracted data directory not found: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data path is not a directory: {data_dir}")

    files = sorted([path for path in data_dir.rglob("*") if path.is_file()])
    folders = sorted([path for path in data_dir.rglob("*") if path.is_dir()])
    tables = [inspect_table(path, data_dir) for path in files if path.suffix.lower() in TABULAR_EXTENSIONS]
    image_folders = discover_image_folders(data_dir)

    info = DatasetInfo(
        data_dir=str(data_dir),
        file_count=len(files),
        folder_count=len(folders),
        total_size_bytes=sum(path.stat().st_size for path in files),
        tables=tables,
        image_folders=image_folders,
    )
    info.train_labels = choose_train_labels(tables)
    info.sample_submission = choose_sample_submission(tables)
    info.train_image_dir = choose_image_dir(image_folders, ["train", "training"])
    info.test_image_dir = choose_image_dir(image_folders, ["test", "public_test", "private_test", "testing"])
    return info


def inspect_table(path: Path, data_dir: Path) -> TableInfo:
    columns: list[str] = []
    rows_sampled = 0
    try:
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, nrows=5)
        else:
            frame = read_parquet_sample(path, nrows=5)
        columns = [str(column) for column in frame.columns]
        rows_sampled = len(frame)
    except Exception as exc:
        columns = [f"<unreadable: {exc}>"]

    lower_columns = {column.lower() for column in columns}
    has_label = any(column in lower_columns for column in LABEL_COLUMNS)
    has_image_path = any(column in lower_columns for column in IMAGE_PATH_COLUMNS)
    likely_role = infer_table_role(path, lower_columns, has_label, has_image_path)

    return TableInfo(
        path=path.relative_to(data_dir).as_posix(),
        kind=path.suffix.lower().lstrip("."),
        columns=columns,
        rows_sampled=rows_sampled,
        has_label=has_label,
        has_image_path=has_image_path,
        likely_role=likely_role,
    )


def read_parquet_sample(path: Path, nrows: int) -> pd.DataFrame:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return pd.read_parquet(path).head(nrows)

    parquet_file = pq.ParquetFile(path)
    columns = parquet_file.schema.names
    if parquet_file.metadata.num_row_groups == 0:
        return pd.DataFrame(columns=columns)
    return parquet_file.read_row_group(0, columns=columns).slice(0, nrows).to_pandas()


def infer_table_role(path: Path, lower_columns: set[str], has_label: bool, has_image_path: bool) -> str:
    name = path.name.lower()
    if "sample" in name and "submission" in name:
        return "sample_submission"
    if has_label and (has_image_path or "id" in lower_columns):
        return "train_labels"
    if "submission" in name:
        return "submission_like"
    return "metadata"


def discover_image_folders(data_dir: Path) -> list[ImageFolderInfo]:
    images_by_parent: dict[Path, Counter[str]] = {}
    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            parent = path.parent
            images_by_parent.setdefault(parent, Counter())[path.suffix.lower()] += 1

    folders: list[ImageFolderInfo] = []
    for folder, extension_counts in sorted(images_by_parent.items()):
        folders.append(
            ImageFolderInfo(
                path=folder.relative_to(data_dir).as_posix(),
                image_count=sum(extension_counts.values()),
                extension_counts=dict(sorted(extension_counts.items())),
                likely_role=infer_image_folder_role(folder, data_dir),
            )
        )
    return folders


def infer_image_folder_role(folder: Path, data_dir: Path) -> str:
    relative_parts = [part.lower() for part in folder.relative_to(data_dir).parts]
    joined = "/".join(relative_parts)
    if any(part in {"train", "training"} for part in relative_parts):
        return "train_images"
    if any(part in {"test", "testing", "public_test", "private_test"} for part in relative_parts):
        return "test_images"
    if "sample" in joined:
        return "sample_images"
    return "images"


def choose_train_labels(tables: list[TableInfo]) -> str | None:
    candidates = [table for table in tables if table.likely_role == "train_labels"]
    if not candidates:
        return None
    candidates.sort(key=lambda table: ("sample" in Path(table.path).name.lower(), table.path))
    return candidates[0].path


def choose_sample_submission(tables: list[TableInfo]) -> str | None:
    candidates = [table for table in tables if table.likely_role == "sample_submission"]
    if not candidates:
        return None
    candidates.sort(key=lambda table: table.path)
    return candidates[0].path


def choose_image_dir(image_folders: list[ImageFolderInfo], role_terms: list[str]) -> str | None:
    role_set = set(role_terms)
    candidates = [
        folder for folder in image_folders if any(term in folder.path.lower().split("/") for term in role_set)
    ]
    if not candidates:
        role_names = {"train", "training"} if "train" in role_set else {"test", "testing", "public_test", "private_test"}
        candidates = [folder for folder in image_folders if folder.likely_role in {f"{role}_images" for role in role_names}]
    if not candidates:
        return None
    candidates.sort(key=lambda folder: (-folder.image_count, folder.path))
    return candidates[0].path


def print_discovery_summary(info: DatasetInfo) -> None:
    print("Dataset discovery summary")
    print("=========================")
    print(f"Data dir: {info.data_dir}")
    print(f"Folders: {info.folder_count:,}")
    print(f"Files: {info.file_count:,}")
    print(f"Total size: {format_size(info.total_size_bytes)}")
    print()
    print("Inferred roles")
    print("--------------")
    print(f"Train labels: {info.train_labels or 'not found'}")
    print(f"Sample submission: {info.sample_submission or 'not found'}")
    print(f"Train image dir: {info.train_image_dir or 'not found'}")
    print(f"Test image dir: {info.test_image_dir or 'not found'}")
    print()
    print("Tables")
    print("------")
    if not info.tables:
        print("No CSV or Parquet files found.")
    for table in info.tables:
        print(f"- {table.path} [{table.likely_role}]")
        print(f"  columns: {', '.join(table.columns)}")
        print(f"  rows sampled: {table.rows_sampled}")
    print()
    print("Image folders")
    print("-------------")
    if not info.image_folders:
        print("No image folders found.")
    for folder in info.image_folders[:20]:
        counts = ", ".join(f"{ext}: {count:,}" for ext, count in folder.extension_counts.items())
        print(f"- {folder.path} [{folder.likely_role}] images={folder.image_count:,} ({counts})")
    if len(info.image_folders) > 20:
        print(f"... {len(info.image_folders) - 20:,} more image folders")


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def dataset_info_to_dict(info: DatasetInfo) -> dict[str, Any]:
    return asdict(info)


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover FREUID extracted dataset structure.")
    parser.add_argument("--data-dir", default=None, help="Extracted data directory. Defaults to configs/paths.yaml.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of text summary.")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    info = discover_dataset(data_dir)
    if args.json:
        print(json.dumps(dataset_info_to_dict(info), indent=2))
    else:
        print_discovery_summary(info)


if __name__ == "__main__":
    main()
