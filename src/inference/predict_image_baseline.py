from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import FREUIDImageDataset, resolve_image_path
from src.models.image_baseline import create_image_baseline
from src.training.train_image_baseline import build_transform


DEFAULT_MODEL_PATH = "outputs/models/image_baseline.pt"
DEFAULT_LABEL_MAPPING_PATH = "outputs/models/label_mapping.json"
DEFAULT_OUTPUT_PATH = "outputs/submissions/submission_probability.csv"


def predict_image_baseline(
    data_dir: Path,
    model_path: Path,
    output_path: Path,
    label_mapping_path: Path = Path(DEFAULT_LABEL_MAPPING_PATH),
    batch_size: int = 8,
    num_workers: int = 0,
    score_mode: str = "probability",
    invert_scores: bool = False,
    fallback_score: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Pass --overwrite or choose a new --output-path.")
    if score_mode not in {"probability", "hard_label"}:
        raise ValueError("score_mode must be 'probability' or 'hard_label'")

    paths = locate_freuid_files(data_dir)
    sample_submission = pd.read_csv(paths.sample_submission)
    expected_columns = list(sample_submission.columns)
    label_mapping = json.loads(label_mapping_path.read_text(encoding="utf-8"))
    index_to_label = label_mapping["index_to_label"]
    fallback_label = label_mapping.get("majority_label", "0")
    resolved_fallback_score = float(fallback_label) if fallback_score is None else float(fallback_score)

    checkpoint = torch.load(model_path, map_location="cpu")
    model, actual_model_name = create_image_baseline(
        num_classes=int(checkpoint["num_classes"]),
        model_name=str(checkpoint.get("requested_model_name", checkpoint.get("model_name", "resnet18"))),
        pretrained=False,
        freeze_backbone=bool(checkpoint.get("freeze_backbone", True)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    available_mask = sample_submission["id"].map(lambda image_id: resolve_image_path(data_dir, image_id, prefer_test=True).exists())
    available_rows = sample_submission[available_mask].copy()
    missing_count = int((~available_mask).sum())
    predictions_by_index: dict[int, float | str] = {}

    if not available_rows.empty:
        dataset = FREUIDImageDataset(
            rows=available_rows,
            data_dir=data_dir,
            mode="test",
            transform=build_transform(int(checkpoint["image_size"]), train=False),
            image_size=int(checkpoint["image_size"]),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        row_indices = list(available_rows.index)
        offset = 0
        with torch.no_grad():
            for images, _ids in loader:
                images = images.to(device)
                logits = model(images)
                if score_mode == "probability":
                    probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
                    batch_values = [1.0 - value if invert_scores else value for value in probabilities]
                else:
                    predicted_indices = torch.argmax(logits, dim=1).cpu().tolist()
                    batch_values = [index_to_label[str(predicted_index)] for predicted_index in predicted_indices]

                for value in batch_values:
                    predictions_by_index[row_indices[offset]] = value
                    offset += 1

    output = sample_submission.copy()
    if invert_scores:
        resolved_fallback_score = 1.0 - resolved_fallback_score
    fallback_value = resolved_fallback_score if score_mode == "probability" else fallback_label
    if score_mode == "probability":
        output["label"] = [float(predictions_by_index.get(index, fallback_value)) for index in output.index]
    else:
        output["label"] = [format_label(predictions_by_index.get(index, fallback_value)) for index in output.index]
    output = output[expected_columns]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    score_series = pd.to_numeric(output["label"], errors="coerce")
    report = {
        "output_path": str(output_path),
        "total_rows": int(len(output)),
        "predicted_rows": int(len(predictions_by_index)),
        "fallback_rows": int(missing_count),
        "fallback_score": float(fallback_value) if score_mode == "probability" else fallback_value,
        "score_min": float(score_series.min()),
        "score_max": float(score_series.max()),
        "score_mean": float(score_series.mean()),
        "score_std": float(score_series.std(ddof=0)),
    }
    print(f"Model loaded: {actual_model_name}")
    print(f"Predicted available images: {len(predictions_by_index):,}")
    print(f"Score mode: {score_mode}")
    print(f"Invert scores: {invert_scores}")
    print(f"Filled missing local images with fallback value {fallback_value!r}: {missing_count:,}")
    print(f"Wrote submission: {output_path}")
    return report


def format_label(value: Any):
    text = str(value)
    if text.isdigit():
        return int(text)
    try:
        as_float = float(text)
        if as_float.is_integer():
            return int(as_float)
    except ValueError:
        pass
    return value
