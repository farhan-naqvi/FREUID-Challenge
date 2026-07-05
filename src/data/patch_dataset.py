from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import Dataset

from src.data.image_dataset import resolve_image_path

ImageFile.LOAD_TRUNCATED_IMAGES = True


class FREUIDPatchDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        data_dir: Path,
        patch_size: int = 224,
        patches_per_image: int = 6,
        transform: Callable | None = None,
        train: bool = True,
        seed: int = 42,
    ) -> None:
        self.rows = rows.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.patch_size = int(patch_size)
        self.patches_per_image = int(patches_per_image)
        self.transform = transform
        self.train = train
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row_index = index
        row = self.rows.iloc[row_index]
        image_id = str(row.get("id", row_index))
        image_path = self.resolve_row_image_path(row)
        image = self.load_image_or_placeholder(image_path)

        if self.train:
            rng = random.Random(self.seed + row_index * 1009)
            patches = [sample_nonblank_patch(image, self.patch_size, rng) for _ in range(self.patches_per_image)]
        else:
            patches = deterministic_grid_patches(image, self.patch_size, self.patches_per_image)

        tensors = [self.transform(patch) if self.transform is not None else pil_to_tensor(patch, self.patch_size) for patch in patches]
        tensor = torch.stack(tensors)
        label = torch.tensor(int(row["label"]), dtype=torch.float32) if "label" in row else torch.tensor(-1.0)
        return tensor, label, image_id

    def resolve_row_image_path(self, row: pd.Series) -> Path:
        if "image_path" in row and pd.notna(row["image_path"]):
            return resolve_image_path(self.data_dir, row["image_path"])
        return resolve_image_path(self.data_dir, row["id"], prefer_test=True)

    def load_image_or_placeholder(self, image_path: Path) -> Image.Image:
        try:
            with Image.open(image_path) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            return Image.new("RGB", (self.patch_size, self.patch_size), color=(0, 0, 0))


def sample_nonblank_patch(image: Image.Image, patch_size: int, rng: random.Random, attempts: int = 20) -> Image.Image:
    image = ensure_min_size(image, patch_size)
    width, height = image.size
    best_patch = None
    best_score = -1.0
    for _ in range(attempts):
        left = rng.randint(0, max(0, width - patch_size))
        top = rng.randint(0, max(0, height - patch_size))
        patch = image.crop((left, top, left + patch_size, top + patch_size))
        score = patch_content_score(patch)
        if score > best_score:
            best_patch = patch
            best_score = score
        if score > 0.035:
            return patch
    return best_patch if best_patch is not None else center_patch(image, patch_size)


def deterministic_grid_patches(image: Image.Image, patch_size: int, count: int) -> list[Image.Image]:
    image = ensure_min_size(image, patch_size)
    width, height = image.size
    points = [
        (0.5, 0.5),
        (0.25, 0.25),
        (0.75, 0.25),
        (0.25, 0.75),
        (0.75, 0.75),
        (0.5, 0.25),
        (0.5, 0.75),
        (0.25, 0.5),
        (0.75, 0.5),
    ]
    patches = []
    for x_frac, y_frac in points[:count]:
        left = int((width - patch_size) * x_frac)
        top = int((height - patch_size) * y_frac)
        patches.append(image.crop((left, top, left + patch_size, top + patch_size)))
    return patches


def center_patch(image: Image.Image, patch_size: int) -> Image.Image:
    image = ensure_min_size(image, patch_size)
    width, height = image.size
    left = max(0, (width - patch_size) // 2)
    top = max(0, (height - patch_size) // 2)
    return image.crop((left, top, left + patch_size, top + patch_size))


def ensure_min_size(image: Image.Image, patch_size: int) -> Image.Image:
    width, height = image.size
    scale = max(patch_size / max(1, width), patch_size / max(1, height), 1.0)
    if scale > 1.0:
        image = image.resize((int(width * scale), int(height * scale)))
    return image


def patch_content_score(patch: Image.Image) -> float:
    gray = np.asarray(patch.convert("L"), dtype=np.float32) / 255.0
    return float(gray.std())


def pil_to_tensor(image: Image.Image, patch_size: int) -> torch.Tensor:
    image = image.resize((patch_size, patch_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)
