from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def extract_image_features(path: Path, image_size: int = 64) -> np.ndarray:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((image_size, image_size))
        array = np.asarray(image, dtype=np.float32) / 255.0

    flat_pixels = array.reshape(-1)
    channel_mean = array.mean(axis=(0, 1))
    channel_std = array.std(axis=(0, 1))
    return np.concatenate([flat_pixels, channel_mean, channel_std])
