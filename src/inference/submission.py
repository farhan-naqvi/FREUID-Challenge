from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.discovery import find_first_column, iter_images, resolve_image_path
from src.features.image_features import extract_image_features


def generate_submission(
    data_dir: Path,
    model_path: Path,
    submission_path: Path,
    image_columns: list[str],
    id_columns: list[str],
    prediction_column: str,
) -> None:
    artifact = joblib.load(model_path)
    model = artifact["model"]
    image_size = artifact["image_size"]

    sample_submission = find_sample_submission(data_dir)
    if sample_submission is not None:
        frame = pd.read_csv(sample_submission)
        image_column = find_first_column(list(frame.columns), image_columns)
        id_column = find_first_column(list(frame.columns), id_columns) or frame.columns[0]
        if image_column:
            image_paths = [resolve_image_path(data_dir, sample_submission, value) for value in frame[image_column]]
        else:
            image_paths = [find_image_by_id(data_dir, str(value)) for value in frame[id_column]]
        output = frame.copy()
    else:
        test_dir = first_existing_dir(data_dir, ["test", "testing", "public_test", "public_test/public_test"])
        if test_dir is None:
            raise FileNotFoundError("Could not find sample_submission.csv or a test/ directory.")
        image_paths = sorted(iter_images(test_dir))
        output = pd.DataFrame({"id": [path.stem for path in image_paths]})

    features = np.vstack(
        [extract_image_features(path, image_size) for path in tqdm(image_paths, desc="Predicting")]
    )
    output[prediction_column] = model.predict(features)

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(submission_path, index=False)
    print(f"Wrote submission to {submission_path}")


def find_sample_submission(data_dir: Path) -> Path | None:
    matches = sorted(data_dir.rglob("*sample*submission*.csv"))
    return matches[0] if matches else None


def first_existing_dir(data_dir: Path, names: list[str]) -> Path | None:
    for name in names:
        candidate = data_dir / name
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def find_image_by_id(data_dir: Path, image_id: str) -> Path:
    search_dirs = [
        data_dir / "public_test" / "public_test",
        data_dir / "public_test",
        data_dir / "test",
        data_dir / "testing",
    ]
    suffixes = [".jpeg", ".jpg", ".png", ".webp", ".tif", ".tiff"]
    for directory in search_dirs:
        for suffix in suffixes:
            candidate = directory / f"{image_id}{suffix}"
            if candidate.exists():
                return candidate
    matches = list(data_dir.rglob(f"{image_id}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find image for sample id: {image_id}")
