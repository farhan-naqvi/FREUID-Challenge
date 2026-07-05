from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset_discovery import (
    ID_COLUMNS,
    IMAGE_PATH_COLUMNS,
    LABEL_COLUMNS,
    DatasetInfo,
    discover_dataset,
)
from src.data.loaders import (
    extract_feature_matrix,
    first_existing_column,
    load_label_columns,
    resolve_image_path,
    sample_frame,
)


def train_baseline(
    data_dir: Path,
    model_path: Path,
    metrics_path: Path,
    image_size: int = 32,
    max_train_samples: int | None = 5000,
    random_state: int = 42,
) -> dict:
    info = discover_dataset(data_dir)
    if info.train_labels is None:
        raise FileNotFoundError(
            "Could not find a labeled training table. Extract the dataset first and run dataset discovery."
    )

    labels_path = data_dir / info.train_labels
    labels_preview = load_label_columns(labels_path, IMAGE_PATH_COLUMNS + LABEL_COLUMNS + ID_COLUMNS)
    image_column = first_existing_column(labels_preview, IMAGE_PATH_COLUMNS)
    label_column = first_existing_column(labels_preview, LABEL_COLUMNS)
    id_column = first_existing_column(labels_preview, ID_COLUMNS)
    needed_columns = [column for column in [image_column, label_column, id_column] if column is not None]
    labels = labels_preview[needed_columns].copy()

    if label_column is None:
        raise ValueError(f"No label column found in {labels_path}. Columns: {list(labels.columns)}")
    if image_column is None and id_column is None:
        raise ValueError(f"No image path or id column found in {labels_path}. Columns: {list(labels.columns)}")

    labels = sample_frame(labels, max_train_samples, label_column=label_column, random_state=random_state)
    image_source_column = image_column or id_column
    image_paths = [resolve_image_path(data_dir, value) for value in labels[image_source_column]]
    existing = [(path, str(label)) for path, label in zip(image_paths, labels[label_column]) if path.exists()]

    if len(existing) < 2:
        raise FileNotFoundError("Could not resolve enough training images from the label table.")

    missing_count = len(image_paths) - len(existing)
    train_paths, targets = zip(*existing)
    targets_array = np.asarray(targets)
    if len(set(targets_array)) < 2:
        raise ValueError("Need at least two classes to train a classification baseline.")
    majority_class = str(labels[label_column].astype(str).mode().iloc[0])

    features = extract_feature_matrix(list(train_paths), image_size=image_size)
    stratify = targets_array if can_stratify(targets_array) else None
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        targets_array,
        test_size=0.2,
        random_state=random_state,
        stratify=stratify,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_valid)

    metrics = {
        "task_type": "image_classification",
        "data_dir": str(data_dir),
        "train_labels": info.train_labels,
        "sample_submission": info.sample_submission,
        "train_image_dir": info.train_image_dir,
        "test_image_dir": info.test_image_dir,
        "image_size": image_size,
        "max_train_samples": max_train_samples,
        "rows_loaded_from_label_table": int(len(labels)),
        "training_images_used": int(len(train_paths)),
        "missing_training_images": int(missing_count),
        "validation_size": int(len(y_valid)),
        "classes": sorted(str(value) for value in set(targets_array)),
        "majority_class": majority_class,
        "accuracy": float(accuracy_score(y_valid, predictions)),
        "macro_f1": float(f1_score(y_valid, predictions, average="macro", zero_division=0)),
        "classification_report": classification_report(y_valid, predictions, zero_division=0, output_dict=True),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "task_type": "image_classification",
        "image_size": image_size,
        "label_column": label_column,
        "image_column": image_column,
        "id_column": id_column,
        "majority_class": majority_class,
        "discovery": info,
    }
    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def can_stratify(targets: np.ndarray) -> bool:
    _, counts = np.unique(targets, return_counts=True)
    return len(counts) > 1 and counts.min() >= 2
