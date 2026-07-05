from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.features.image_features import extract_image_features


def train_baseline(
    image_paths: list[Path],
    labels: list[str],
    image_size: int,
    model_path: Path,
) -> None:
    if len(image_paths) < 2:
        raise ValueError("Need at least two labeled images to train a baseline.")
    if len(set(labels)) < 2:
        raise ValueError("Need at least two classes to train a classification baseline.")

    features = np.vstack(
        [extract_image_features(path, image_size) for path in tqdm(image_paths, desc="Extracting features")]
    )
    targets = np.asarray(labels)

    stratify = targets if len(set(targets)) > 1 and min(np.bincount(np.unique(targets, return_inverse=True)[1])) > 1 else None
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_valid)
    print(classification_report(y_valid, predictions, zero_division=0))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "image_size": image_size}, model_path)
    print(f"Saved baseline model to {model_path}")
