from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.image_dataset import resolve_image_path
from src.evaluation.freuid_metrics import compute_freuid_metrics
from src.features.forensic_features import FEATURE_COLUMNS, extract_forensic_features
from src.utils.paths import load_paths_config, resolve_path

FEATURE_CACHE = Path("outputs/features/forensic_train_features.csv")
MODEL_PATH = Path("outputs/models/forensic_features_model.joblib")
METRICS_PATH = Path("outputs/forensic_feature_metrics.json")
VAL_PREDS_PATH = Path("outputs/forensic_feature_validation_predictions.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cheap forensic metadata/quality feature models for FREUID.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    metrics = train_forensic_features(data_dir, sample_size=args.sample_size, seed=args.seed, force_features=args.force_features)
    print(json.dumps(metrics, indent=2), flush=True)


def train_forensic_features(data_dir: Path, sample_size: int | None, seed: int, force_features: bool) -> dict[str, Any]:
    labels = pd.read_csv(data_dir / "train_labels.csv")
    labels["label"] = labels["label"].astype(int)
    if sample_size:
        labels = stratified_sample(labels, sample_size, seed)
    features = load_or_extract_features(data_dir, labels, FEATURE_CACHE, force=force_features)
    frame = labels[["id", "label", "type", "is_digital"]].merge(features, on="id", how="inner")
    train_rows, valid_rows = train_test_split(frame, test_size=0.2, random_state=seed, stratify=frame["label"])
    x_train = train_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_rows["label"].to_numpy(dtype=int)
    x_valid = valid_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_valid = valid_rows["label"].to_numpy(dtype=int)

    models = build_models(seed)
    results = {}
    best_name = None
    best_score = -float("inf")
    best_model = None
    best_scores = None
    for name, model in models.items():
        print(f"Training forensic model: {name}", flush=True)
        model.fit(x_train, y_train)
        scores = predict_scores(model, x_valid)
        metrics = compute_freuid_metrics(y_valid, scores)
        metrics["by_type"] = metrics_by_type(valid_rows, scores)
        results[name] = metrics
        score = metrics.get("roc_auc") or -float("inf")
        print(f"{name}: roc_auc={metrics.get('roc_auc')} ap={metrics.get('average_precision')} apcer={metrics.get('apcer_at_1pct_bpcer_approx')}", flush=True)
        if score > best_score:
            best_name = name
            best_score = float(score)
            best_model = model
            best_scores = scores

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "model_name": best_name, "feature_columns": FEATURE_COLUMNS}, MODEL_PATH)
    valid_output = valid_rows[["id", "label", "type", "is_digital"]].copy()
    valid_output["score"] = best_scores
    valid_output.to_csv(VAL_PREDS_PATH, index=False)
    output = {
        "best_model": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "train_rows": int(len(train_rows)),
        "valid_rows": int(len(valid_rows)),
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def load_or_extract_features(data_dir: Path, labels: pd.DataFrame, cache_path: Path, force: bool) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        cached = pd.read_csv(cache_path)
        needed_ids = set(labels["id"].astype(str))
        if needed_ids.issubset(set(cached["id"].astype(str))):
            return cached[cached["id"].astype(str).isin(needed_ids)].reset_index(drop=True)

    rows = []
    for idx, row in labels.iterrows():
        if idx % 1000 == 0:
            print(f"Extracting forensic features {idx}/{len(labels)}", flush=True)
        image_path = resolve_image_path(data_dir, row["image_path"])
        features = extract_forensic_features(image_path)
        features["id"] = str(row["id"])
        rows.append(features)
    frame = pd.DataFrame(rows)
    frame.to_csv(cache_path, index=False)
    return frame


def build_models(seed: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            l2_regularization=0.01,
            random_state=seed,
        ),
    }
    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    except Exception:
        print("LightGBM not installed; skipping.", flush=True)
    return models


def predict_scores(model, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.predict(features)


def metrics_by_type(valid_rows: pd.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    output = {}
    temp = valid_rows[["type", "label"]].copy()
    temp["score"] = scores
    for doc_type, group in temp.groupby("type"):
        if group["label"].nunique() < 2:
            output[str(doc_type)] = {"rows": int(len(group)), "roc_auc": None}
        else:
            m = compute_freuid_metrics(group["label"], group["score"])
            output[str(doc_type)] = {
                "rows": int(len(group)),
                "roc_auc": m.get("roc_auc"),
                "average_precision": m.get("average_precision"),
                "apcer_at_1pct_bpcer_approx": m.get("apcer_at_1pct_bpcer_approx"),
            }
    return output


def stratified_sample(frame: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame.reset_index(drop=True)
    random.seed(seed)
    parts = []
    for _, group in frame.groupby("label"):
        n = max(1, round(sample_size * len(group) / len(frame)))
        parts.append(group.sample(n=min(n, len(group)), random_state=seed))
    sampled = pd.concat(parts)
    if len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=seed)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    main()
