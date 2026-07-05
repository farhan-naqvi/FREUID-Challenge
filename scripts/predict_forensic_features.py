from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from scripts.train_forensic_features import predict_scores
from src.data.image_dataset import resolve_image_path
from src.features.forensic_features import extract_forensic_features
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict FREUID with forensic metadata/quality model.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default="outputs/models/forensic_features_model.joblib")
    parser.add_argument("--output-path", default="outputs/submissions/submission_forensic_features.csv")
    parser.add_argument("--missing-strategy", choices=["train_prior", "constant"], default="train_prior")
    parser.add_argument("--fallback-score", type=float, default=None)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    output_path = resolve_path(args.output_path)
    report = predict_forensic_features(data_dir, resolve_path(args.model_path), output_path, args.missing_strategy, args.fallback_score)
    print(json.dumps(report, indent=2), flush=True)
    audit_submission(output_path, data_dir / "sample_submission.csv")


def predict_forensic_features(data_dir: Path, model_path: Path, output_path: Path, missing_strategy: str, fallback_score: float | None) -> dict:
    artifact = joblib.load(model_path)
    model = artifact["model"]
    columns = artifact["feature_columns"]
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    fallback = resolve_fallback(data_dir, missing_strategy, fallback_score)
    scores_by_index = {}
    for idx, row in sample.iterrows():
        image_path = resolve_image_path(data_dir, row["id"], prefer_test=True)
        if not image_path.exists():
            continue
        features = extract_forensic_features(image_path)
        frame = pd.DataFrame([{col: features.get(col, 0.0) for col in columns}])
        scores_by_index[idx] = float(predict_scores(model, frame.to_numpy(dtype="float32"))[0])
        if idx % 1000 == 0:
            print(f"Forensic predicted row {idx}/{len(sample)}", flush=True)
    output = sample.copy()
    output["label"] = [scores_by_index.get(idx, fallback) for idx in output.index]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    report = {
        "model_path": str(model_path),
        "output_path": str(output_path),
        "total_rows": int(len(output)),
        "predicted_rows": int(len(scores_by_index)),
        "fallback_rows": int(len(output) - len(scores_by_index)),
        "fallback_score": float(fallback),
        "score_min": float(output["label"].min()),
        "score_max": float(output["label"].max()),
        "score_mean": float(output["label"].mean()),
        "score_std": float(output["label"].std(ddof=0)),
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def resolve_fallback(data_dir: Path, strategy: str, fallback_score: float | None) -> float:
    if strategy == "constant":
        if fallback_score is None:
            raise ValueError("--fallback-score is required for constant strategy")
        return float(fallback_score)
    labels = pd.read_csv(data_dir / "train_labels.csv", usecols=["label"])
    return float(labels["label"].mean())


if __name__ == "__main__":
    main()
