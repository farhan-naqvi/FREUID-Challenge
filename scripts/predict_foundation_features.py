from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from scripts.train_foundation_features import create_feature_model
from src.data.image_dataset import resolve_image_path
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict FREUID with frozen foundation features.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default="outputs/models/foundation_features_model.joblib")
    parser.add_argument("--output-path", default="outputs/submissions/submission_foundation_features.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    data_dir = resolve_path(args.data_dir) if args.data_dir else load_paths_config()["extracted_data_dir"]
    output_path = resolve_path(args.output_path)
    report = predict_foundation(data_dir, resolve_path(args.model_path), output_path, args.batch_size)
    print(json.dumps(report, indent=2), flush=True)
    audit_submission(output_path, data_dir / "sample_submission.csv")


def predict_foundation(data_dir: Path, model_path: Path, output_path: Path, batch_size: int) -> dict:
    artifact = joblib.load(model_path)
    feature_model, _, _ = create_feature_model(artifact["feature_model_name"])
    scaler = artifact["scaler"]
    classifier = artifact["model"]
    image_size = int(artifact["image_size"])
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    fallback = float(pd.read_csv(data_dir / "train_labels.csv", usecols=["label"])["label"].mean())
    scores_by_idx = {}
    indices, tensors = [], []
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    device = next(feature_model.parameters()).device
    with torch.no_grad():
        for idx, row in sample.iterrows():
            image_path = resolve_image_path(data_dir, row["id"], prefer_test=True)
            if not image_path.exists():
                continue
            with Image.open(image_path) as image:
                tensors.append(transform(ImageOps.exif_transpose(image).convert("RGB")))
                indices.append(idx)
            if len(tensors) == batch_size:
                write_scores(feature_model, classifier, scaler, tensors, indices, scores_by_idx, device)
                tensors, indices = [], []
        if tensors:
            write_scores(feature_model, classifier, scaler, tensors, indices, scores_by_idx, device)
    output = sample.copy()
    output["label"] = [scores_by_idx.get(idx, fallback) for idx in output.index]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    report = {
        "output_path": str(output_path),
        "predicted_rows": len(scores_by_idx),
        "fallback_rows": int(len(output) - len(scores_by_idx)),
        "score_min": float(output["label"].min()),
        "score_max": float(output["label"].max()),
        "score_mean": float(output["label"].mean()),
        "score_std": float(output["label"].std(ddof=0)),
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_scores(feature_model, classifier, scaler, tensors, indices, scores_by_idx, device) -> None:
    features = feature_model(torch.stack(tensors).to(device)).cpu().numpy()
    scores = classifier.predict_proba(scaler.transform(features))[:, 1]
    for idx, score in zip(indices, scores, strict=True):
        scores_by_idx[idx] = float(score)


if __name__ == "__main__":
    main()
