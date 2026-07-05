from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

FEATURE_COLUMNS = [
    "width",
    "height",
    "aspect_ratio",
    "file_size",
    "bytes_per_pixel",
    "blur_laplacian_var",
    "brightness_mean",
    "brightness_std",
    "contrast",
    "saturation_mean",
    "saturation_std",
    "grayscale_entropy",
    "edge_density",
    "red_mean",
    "green_mean",
    "blue_mean",
    "red_std",
    "green_std",
    "blue_std",
    "noise_estimate",
    "high_frequency_energy",
    "exif_present",
    "exif_count",
]


def extract_forensic_features(image_path: Path) -> dict[str, float]:
    path = Path(image_path)
    try:
        file_size = float(path.stat().st_size)
    except Exception:
        file_size = 0.0
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            exif_count = len(exif) if exif is not None else 0
            image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        return blank_features(file_size)

    width, height = image.size
    analysis_image = resize_for_analysis(image, max_side=384)
    rgb = np.asarray(analysis_image, dtype=np.float32) / 255.0
    gray = np.asarray(analysis_image.convert("L"), dtype=np.float32) / 255.0
    hsv = np.asarray(analysis_image.convert("HSV"), dtype=np.float32) / 255.0
    pixels = max(1, width * height)
    laplacian = laplacian_2d(gray)
    edges = np.abs(laplacian)
    high_freq = high_frequency_energy(gray)
    residual = gray - mean_filter_3x3(gray)

    features = {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / max(1, height)),
        "file_size": file_size,
        "bytes_per_pixel": float(file_size / pixels),
        "blur_laplacian_var": float(np.var(laplacian)),
        "brightness_mean": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "contrast": float(np.percentile(gray, 95) - np.percentile(gray, 5)),
        "saturation_mean": float(hsv[:, :, 1].mean()),
        "saturation_std": float(hsv[:, :, 1].std()),
        "grayscale_entropy": entropy(gray),
        "edge_density": float((edges > 0.18).mean()),
        "red_mean": float(rgb[:, :, 0].mean()),
        "green_mean": float(rgb[:, :, 1].mean()),
        "blue_mean": float(rgb[:, :, 2].mean()),
        "red_std": float(rgb[:, :, 0].std()),
        "green_std": float(rgb[:, :, 1].std()),
        "blue_std": float(rgb[:, :, 2].std()),
        "noise_estimate": float(residual.std()),
        "high_frequency_energy": high_freq,
        "exif_present": float(exif_count > 0),
        "exif_count": float(exif_count),
    }
    return {key: safe_number(features.get(key, 0.0)) for key in FEATURE_COLUMNS}


def blank_features(file_size: float = 0.0) -> dict[str, float]:
    values = {key: 0.0 for key in FEATURE_COLUMNS}
    values["file_size"] = float(file_size)
    return values


def resize_for_analysis(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    scale = min(1.0, max_side / max(1, max(width, height)))
    if scale >= 1.0:
        return image
    return image.resize((max(1, int(width * scale)), max(1, int(height * scale))))


def laplacian_2d(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    return (
        -4 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )


def mean_filter_3x3(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    total = np.zeros_like(gray)
    for y in range(3):
        for x in range(3):
            total += padded[y : y + gray.shape[0], x : x + gray.shape[1]]
    return total / 9.0


def high_frequency_energy(gray: np.ndarray) -> float:
    small = gray
    max_side = max(small.shape)
    if max_side > 512:
        step = math.ceil(max_side / 512)
        small = small[::step, ::step]
    spectrum = np.fft.fftshift(np.fft.fft2(small))
    magnitude = np.log1p(np.abs(spectrum))
    height, width = magnitude.shape
    yy, xx = np.ogrid[:height, :width]
    center_y, center_x = height / 2.0, width / 2.0
    radius = np.sqrt((yy - center_y) ** 2 + (xx - center_x) ** 2)
    mask = radius > 0.35 * min(height, width)
    return float(magnitude[mask].mean()) if mask.any() else 0.0


def entropy(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=64, range=(0.0, 1.0), density=False)
    probs = hist.astype(np.float64)
    probs = probs / max(1.0, probs.sum())
    probs = probs[probs > 0]
    return float(-(probs * np.log2(probs)).sum())


def safe_number(value: Any) -> float:
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except Exception:
        pass
    return 0.0
