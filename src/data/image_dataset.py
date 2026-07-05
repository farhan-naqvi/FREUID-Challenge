from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import Dataset


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = [".jpeg", ".jpg", ".png", ".webp", ".tif", ".tiff"]


class FREUIDImageDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        data_dir: Path,
        mode: str,
        transform: Callable | None = None,
        label_to_index: dict[str, int] | None = None,
        image_size: int = 224,
    ) -> None:
        if mode not in {"train", "test"}:
            raise ValueError("mode must be 'train' or 'test'")
        self.rows = rows.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.transform = transform
        self.label_to_index = label_to_index or {}
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image_id = str(row.get("id", index))
        image_path = self.resolve_row_image_path(row)
        image = self.load_image_or_placeholder(image_path)

        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = self.default_transform(image)

        if self.mode == "train":
            label = str(row["label"])
            label_index = self.label_to_index[label]
            return image_tensor, torch.tensor(label_index, dtype=torch.long), image_id

        return image_tensor, image_id

    def resolve_row_image_path(self, row: pd.Series) -> Path:
        if "image_path" in row and pd.notna(row["image_path"]):
            return resolve_image_path(self.data_dir, row["image_path"])
        if "id" in row and pd.notna(row["id"]):
            return resolve_image_path(self.data_dir, row["id"], prefer_test=True)
        raise ValueError("Row must contain image_path or id.")

    def load_image_or_placeholder(self, image_path: Path) -> Image.Image:
        try:
            with Image.open(image_path) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            return Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))

    def default_transform(self, image: Image.Image) -> torch.Tensor:
        image = image.resize((self.image_size, self.image_size))
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)


def resolve_image_path(data_dir: Path, value: object, prefer_test: bool = False) -> Path:
    raw_value = str(value)
    raw_path = Path(raw_value)
    if raw_path.is_absolute():
        return raw_path

    stem = raw_path.stem or raw_value
    candidates: list[Path] = []

    if prefer_test:
        candidates.extend(test_candidates(data_dir, stem, raw_path))
    candidates.extend(train_candidates(data_dir, stem, raw_path))
    candidates.extend(test_candidates(data_dir, stem, raw_path))
    candidates.extend(
        [
            data_dir / raw_path,
            data_dir / raw_path.name,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else data_dir / raw_path


def train_candidates(data_dir: Path, stem: str, raw_path: Path) -> list[Path]:
    candidates = [
        data_dir / raw_path,
        data_dir / "train" / raw_path.name,
        data_dir / "train" / "train" / raw_path.name,
        data_dir / "train_sample" / raw_path.name,
        data_dir / "train_sample" / "train_sample" / raw_path.name,
    ]
    for extension in IMAGE_EXTENSIONS:
        candidates.extend(
            [
                data_dir / "train" / f"{stem}{extension}",
                data_dir / "train" / "train" / f"{stem}{extension}",
                data_dir / "train_sample" / f"{stem}{extension}",
                data_dir / "train_sample" / "train_sample" / f"{stem}{extension}",
            ]
        )
    return candidates


def test_candidates(data_dir: Path, stem: str, raw_path: Path) -> list[Path]:
    candidates = [
        data_dir / "public_test" / raw_path.name,
        data_dir / "public_test" / "public_test" / raw_path.name,
        data_dir / "test" / raw_path.name,
    ]
    for extension in IMAGE_EXTENSIONS:
        candidates.extend(
            [
                data_dir / "public_test" / f"{stem}{extension}",
                data_dir / "public_test" / "public_test" / f"{stem}{extension}",
                data_dir / "test" / f"{stem}{extension}",
            ]
        )
    return candidates
