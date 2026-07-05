from __future__ import annotations

import json
import io
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import FREUIDImageDataset, resolve_image_path
from src.models.strong_image_model import create_strong_image_model
from src.training.train_strong_image_model import build_albumentations_transform

DEFAULT_MODEL_PATH = "outputs/models/best_model.pt"
DEFAULT_OUTPUT_PATH = "outputs/submissions/submission_strong.csv"
DEFAULT_VALIDATION_PREDICTIONS_PATH = "outputs/validation_predictions.csv"


def predict_strong_image_model(
    data_dir: Path,
    model_path: Path,
    output_path: Path,
    batch_size: int = 4,
    num_workers: int = 0,
    missing_strategy: str = "train_prior",
    fallback_score: float | None = None,
    invert_scores: bool = False,
    temperature: float = 1.0,
    tta: bool = False,
    tta_n: int = 5,
    tta_mode: str = "safe",
    overwrite: bool = False,
) -> dict[str, Any]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Pass --overwrite or choose a new --output-path.")
    if missing_strategy not in {"train_prior", "validation_mean", "constant", "error"}:
        raise ValueError("missing_strategy must be train_prior, validation_mean, constant, or error")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if tta_n < 1:
        raise ValueError("tta_n must be >= 1")

    paths = locate_freuid_files(data_dir)
    sample_submission = pd.read_csv(paths.sample_submission)
    expected_columns = list(sample_submission.columns)
    fallback = resolve_fallback_score(data_dir, missing_strategy, fallback_score)

    available_mask = sample_submission["id"].map(lambda image_id: resolve_image_path(data_dir, image_id, prefer_test=True).exists())
    missing_count = int((~available_mask).sum())
    if missing_strategy == "error" and missing_count:
        raise FileNotFoundError(f"Missing local images for {missing_count:,} sample rows; --missing-strategy error requested.")

    checkpoint = torch.load(model_path, map_location="cpu")
    image_size = int(checkpoint.get("image_size", 320))
    model, actual_model_name = create_strong_image_model(
        model_name=str(checkpoint.get("requested_model_name", checkpoint.get("model_name", "convnext_tiny"))),
        pretrained=False,
        freeze_backbone=bool(checkpoint.get("freeze_backbone", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    available_rows = sample_submission[available_mask].copy()
    predictions_by_index: dict[int, float] = {}
    if not available_rows.empty and not tta:
        dataset = FREUIDImageDataset(
            rows=available_rows,
            data_dir=data_dir,
            mode="test",
            transform=build_albumentations_transform(image_size, train=False),
            image_size=image_size,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
        row_indices = list(available_rows.index)
        offset = 0
        with torch.no_grad():
            for images, _ids in loader:
                images = images.to(device, non_blocking=True)
                probabilities = torch.sigmoid(model(images) / temperature).cpu().tolist()
                for value in probabilities:
                    score = 1.0 - float(value) if invert_scores else float(value)
                    predictions_by_index[row_indices[offset]] = min(1.0, max(0.0, score))
                    offset += 1
    elif not available_rows.empty:
        dataset = StrongTTADataset(
            rows=available_rows,
            data_dir=data_dir,
            image_size=image_size,
            tta_n=tta_n,
            tta_mode=tta_mode,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
        row_indices = list(available_rows.index)
        offset = 0
        with torch.no_grad():
            for images, _ids in loader:
                batch_size_actual, views, channels, height, width = images.shape
                flat_images = images.view(batch_size_actual * views, channels, height, width).to(device, non_blocking=True)
                probabilities = torch.sigmoid(model(flat_images) / temperature).view(batch_size_actual, views).mean(dim=1).cpu().tolist()
                for value in probabilities:
                    score = 1.0 - float(value) if invert_scores else float(value)
                    predictions_by_index[row_indices[offset]] = min(1.0, max(0.0, score))
                    offset += 1

    if invert_scores:
        fallback = 1.0 - fallback
    fallback = validate_probability(fallback)

    output = sample_submission.copy()
    output["label"] = [float(predictions_by_index.get(index, fallback)) for index in output.index]
    output = output[expected_columns]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    score_series = pd.to_numeric(output["label"], errors="coerce")
    report = {
        "output_path": str(output_path),
        "model_path": str(model_path),
        "model_name": actual_model_name,
        "total_rows": int(len(output)),
        "predicted_rows": int(len(predictions_by_index)),
        "fallback_rows": int(missing_count),
        "fallback_strategy": missing_strategy,
        "fallback_score": float(fallback),
        "invert_scores": bool(invert_scores),
        "temperature": float(temperature),
        "tta": bool(tta),
        "tta_n": int(tta_n),
        "tta_mode": tta_mode,
        "score_min": float(score_series.min()),
        "score_max": float(score_series.max()),
        "score_mean": float(score_series.mean()),
        "score_std": float(score_series.std(ddof=0)),
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Model loaded: {actual_model_name}")
    print(f"Rows predicted from images: {report['predicted_rows']:,}")
    print(f"Rows filled by fallback: {report['fallback_rows']:,}")
    print(f"Fallback strategy: {missing_strategy}")
    print(f"Fallback score: {fallback}")
    print(f"Wrote submission: {output_path}")
    print(f"Wrote sidecar report: {report_path}")
    return report


def resolve_fallback_score(data_dir: Path, strategy: str, fallback_score: float | None) -> float:
    if strategy == "constant":
        if fallback_score is None:
            raise ValueError("--missing-strategy constant requires --fallback-score.")
        return validate_probability(fallback_score)

    if strategy == "train_prior":
        labels = pd.read_csv(data_dir / "train_labels.csv", usecols=["label"])
        return validate_probability(float(labels["label"].mean()))

    if strategy == "validation_mean":
        validation_path = Path(DEFAULT_VALIDATION_PREDICTIONS_PATH)
        if not validation_path.exists():
            raise FileNotFoundError(f"validation_mean requested, but {validation_path} does not exist.")
        predictions = pd.read_csv(validation_path, usecols=["score"])
        return validate_probability(float(predictions["score"].mean()))

    if strategy == "error":
        return 0.5

    raise ValueError(f"Unknown missing strategy: {strategy}")


def validate_probability(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Probability/fallback score must be in [0, 1], got {value}.")
    return value


def make_tta_variants(image: Image.Image, tta_n: int, tta_mode: str = "safe") -> list[Image.Image]:
    variants = [
        image,
        ImageEnhance.Brightness(image).enhance(1.06),
        ImageEnhance.Brightness(image).enhance(0.94),
        ImageEnhance.Contrast(image).enhance(1.08),
        jpeg_roundtrip(image, quality=88),
        resize_roundtrip(image, scale=0.92),
    ]
    return variants[:tta_n]


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def resize_roundtrip(image: Image.Image, scale: float) -> Image.Image:
    width, height = image.size
    resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    return resized.resize((width, height))


class StrongTTADataset(Dataset):
    def __init__(self, rows: pd.DataFrame, data_dir: Path, image_size: int, tta_n: int, tta_mode: str) -> None:
        self.rows = rows.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.transform = build_albumentations_transform(image_size, train=False)
        self.tta_n = int(tta_n)
        self.tta_mode = tta_mode

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image_id = str(row["id"])
        image_path = resolve_image_path(self.data_dir, image_id, prefer_test=True)
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            image = Image.new("RGB", (320, 320), color=(0, 0, 0))
        variants = make_tta_variants(image, self.tta_n, self.tta_mode)
        return torch.stack([self.transform(variant) for variant in variants]), image_id
