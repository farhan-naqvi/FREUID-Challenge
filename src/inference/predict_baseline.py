from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.dataset_discovery import ID_COLUMNS, IMAGE_PATH_COLUMNS, discover_dataset
from src.data.loaders import build_image_index, extract_feature_matrix, first_existing_column, iter_image_paths, load_table, resolve_image_path


def predict_baseline(
    data_dir: Path,
    model_path: Path,
    submission_path: Path,
    batch_size: int = 512,
) -> Path:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    artifact = joblib.load(model_path)
    model = artifact["model"]
    image_size = int(artifact["image_size"])
    fallback_prediction = artifact.get("majority_class", 0)
    info = discover_dataset(data_dir)

    output, image_paths, missing_count = build_prediction_frame(data_dir, info)
    output = attach_predictions(
        output=output,
        predictions_by_row=predict_available_images(model, image_paths, image_size=image_size, batch_size=batch_size),
        fallback_prediction=fallback_prediction,
    )

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(submission_path, index=False)
    if missing_count:
        print(f"Warning: filled {missing_count:,} rows with fallback prediction {fallback_prediction!r} because images were not present locally.")
    return submission_path


def build_prediction_frame(data_dir: Path, info) -> tuple[pd.DataFrame, dict[int, Path], int]:
    if info.sample_submission is not None:
        sample_path = data_dir / info.sample_submission
        output = load_table(sample_path, nrows=None)
        image_column = first_existing_column(output, IMAGE_PATH_COLUMNS)
        id_column = first_existing_column(output, ID_COLUMNS) or str(output.columns[0])
        if image_column:
            resolved = {idx: resolve_image_path(data_dir, value) for idx, value in output[image_column].items()}
            available = {idx: path for idx, path in resolved.items() if path.exists()}
            return output, available, len(output) - len(available)

        image_index = build_test_image_index(data_dir, info)
        available = {
            idx: image_index[str(value)]
            for idx, value in output[id_column].items()
            if str(value) in image_index
        }
        return output, available, len(output) - len(available)

    if info.test_image_dir is None:
        raise FileNotFoundError("Could not find sample submission or test image directory.")

    test_dir = data_dir / info.test_image_dir
    image_paths = sorted(iter_image_paths(test_dir))
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {test_dir}.")
    output = pd.DataFrame({"id": [path.stem for path in image_paths]})
    return output, dict(enumerate(image_paths)), 0


def build_test_image_index(data_dir: Path, info) -> dict[str, Path]:
    if info.test_image_dir is not None:
        return build_image_index(data_dir / info.test_image_dir)
    return build_image_index(data_dir)


def predict_available_images(model, image_paths_by_row: dict[int, Path], image_size: int, batch_size: int) -> dict[int, object]:
    if not image_paths_by_row:
        return {}

    rows = list(image_paths_by_row.keys())
    paths = [image_paths_by_row[row] for row in rows]
    predictions_by_row: dict[int, object] = {}
    for start in range(0, len(paths), batch_size):
        batch_rows = rows[start : start + batch_size]
        batch_paths = paths[start : start + batch_size]
        features = extract_feature_matrix(batch_paths, image_size=image_size)
        predictions = model.predict(features)
        predictions_by_row.update(zip(batch_rows, predictions))
    return predictions_by_row


def attach_predictions(output: pd.DataFrame, predictions_by_row: dict[int, object], fallback_prediction: object) -> pd.DataFrame:
    prediction_column = "label" if "label" in output.columns else "prediction"
    formatted = [
        format_prediction(predictions_by_row.get(idx, fallback_prediction))
        for idx in output.index
    ]
    output[prediction_column] = formatted
    return output


def format_prediction(value):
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
