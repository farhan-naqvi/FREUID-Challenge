from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.dataset_discovery import IMAGE_EXTENSIONS
from src.features.image_features import extract_image_features


def load_table(path: Path, nrows: int | None = 5) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=nrows)
    if suffix == ".parquet":
        return load_parquet(path, nrows=nrows)
    raise ValueError(f"Unsupported table format: {path}")


def load_parquet(path: Path, nrows: int | None = 5) -> pd.DataFrame:
    if nrows is None:
        return pd.read_parquet(path)

    try:
        import pyarrow.parquet as pq
    except ImportError:
        return pd.read_parquet(path).head(nrows)

    parquet_file = pq.ParquetFile(path)
    columns = parquet_file.schema.names
    if parquet_file.metadata.num_row_groups == 0:
        return pd.DataFrame(columns=columns)
    return parquet_file.read_row_group(0, columns=columns).slice(0, nrows).to_pandas()


def load_label_table(path: Path) -> pd.DataFrame:
    return load_table(path, nrows=None)


def load_label_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, usecols=lambda column: str(column) in columns)
    frame = load_parquet(path, nrows=None)
    return frame[[column for column in columns if column in frame.columns]]


def iter_image_paths(root: Path):
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def list_image_paths(root: Path, max_items: int | None = None) -> list[Path]:
    paths: list[Path] = []
    for path in iter_image_paths(root):
        paths.append(path)
        if max_items is not None and len(paths) >= max_items:
            break
    return sorted(paths)


def first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    lowered = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def resolve_image_path(data_dir: Path, value: object) -> Path:
    raw_value = str(value)
    raw_path = Path(raw_value)
    if raw_path.is_absolute():
        return raw_path

    candidates = [
        data_dir / raw_path,
        data_dir / raw_path.name,
        data_dir / "train" / raw_path.name,
        data_dir / "train" / "train" / raw_path.name,
        data_dir / "train_sample" / raw_path.name,
        data_dir / "train_sample" / "train_sample" / raw_path.name,
        data_dir / "public_test" / raw_path.name,
        data_dir / "public_test" / "public_test" / raw_path.name,
        data_dir / "test" / raw_path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    stem = raw_path.stem or raw_value
    for extension in sorted(IMAGE_EXTENSIONS):
        for candidate in [
            data_dir / "train" / f"{stem}{extension}",
            data_dir / "train" / "train" / f"{stem}{extension}",
            data_dir / "train_sample" / f"{stem}{extension}",
            data_dir / "train_sample" / "train_sample" / f"{stem}{extension}",
            data_dir / "public_test" / f"{stem}{extension}",
            data_dir / "public_test" / "public_test" / f"{stem}{extension}",
            data_dir / "test" / f"{stem}{extension}",
        ]:
            if candidate.exists():
                return candidate

    matches = list(data_dir.rglob(f"{stem}.*"))
    image_matches = [path for path in matches if path.suffix.lower() in IMAGE_EXTENSIONS]
    if image_matches:
        return image_matches[0]
    return candidates[0]


def build_image_index(image_root: Path) -> dict[str, Path]:
    return {path.stem: path for path in iter_image_paths(image_root)}


def sample_frame(frame: pd.DataFrame, max_rows: int | None, label_column: str | None = None, random_state: int = 42) -> pd.DataFrame:
    if max_rows is None or len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    if label_column and label_column in frame.columns:
        sampled_groups = []
        for _, group in frame.groupby(label_column):
            group_rows = max(1, round(max_rows * len(group) / len(frame)))
            sampled_groups.append(group.sample(n=min(len(group), group_rows), random_state=random_state))
        sampled = pd.concat(sampled_groups, axis=0)
        if len(sampled) > max_rows:
            sampled = sampled.sample(n=max_rows, random_state=random_state)
        return sampled.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return frame.sample(n=max_rows, random_state=random_state).reset_index(drop=True)


def extract_feature_matrix(image_paths: list[Path], image_size: int) -> np.ndarray:
    if not image_paths:
        raise ValueError("No image paths provided for feature extraction.")
    features = [
        extract_image_features(path, image_size)
        for path in tqdm(image_paths, desc="Extracting image features")
    ]
    return np.vstack(features)
