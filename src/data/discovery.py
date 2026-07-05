from __future__ import annotations

from pathlib import Path

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def iter_images(root: Path):
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def find_csv_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.csv") if path.is_file())


def find_first_column(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def find_labeled_csv(
    data_dir: Path,
    image_columns: list[str],
    label_columns: list[str],
) -> tuple[Path, pd.DataFrame, str, str] | None:
    for csv_path in find_csv_files(data_dir):
        frame = pd.read_csv(csv_path)
        image_column = find_first_column(list(frame.columns), image_columns)
        label_column = find_first_column(list(frame.columns), label_columns)
        if image_column and label_column:
            return csv_path, frame, image_column, label_column
    return None


def find_imagefolder_train(data_dir: Path) -> tuple[list[Path], list[str]] | None:
    candidates = [data_dir / "train", data_dir / "training"]
    for train_dir in candidates:
        if not train_dir.exists():
            continue
        class_dirs = sorted(path for path in train_dir.iterdir() if path.is_dir())
        if len(class_dirs) < 2:
            continue
        image_paths: list[Path] = []
        labels: list[str] = []
        for class_dir in class_dirs:
            for image_path in iter_images(class_dir):
                image_paths.append(image_path)
                labels.append(class_dir.name)
        if image_paths:
            return image_paths, labels
    return None


def resolve_image_path(base_dir: Path, csv_path: Path, value: str) -> Path:
    raw = Path(str(value))
    if raw.is_absolute():
        return raw

    candidates = [
        data_dir_candidate(base_dir, raw),
        csv_path.parent / raw,
        base_dir / raw.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def data_dir_candidate(base_dir: Path, relative_path: Path) -> Path:
    return base_dir / relative_path
