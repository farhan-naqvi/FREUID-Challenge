from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from scripts.train_patch_model import create_patch_model
from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import resolve_image_path
from src.data.patch_dataset import deterministic_grid_patches
from src.training.train_strong_image_model import build_albumentations_transform
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict FREUID fraud scores with a patch model.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default="outputs/models/patch/best_model.pt")
    parser.add_argument("--output-path", default="outputs/submissions/submission_patch.csv")
    parser.add_argument("--missing-strategy", choices=["train_prior", "constant", "error"], default="train_prior")
    parser.add_argument("--fallback-score", type=float, default=None)
    parser.add_argument("--patches-per-image", type=int, default=8)
    parser.add_argument("--aggregation", choices=["mean", "max", "topk_mean", "trimmed_mean"], default="topk_mean")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-n", type=int, default=5)
    parser.add_argument("--tta-mode", choices=["safe"], default="safe")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true", default=True)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    output_path = resolve_path(args.output_path)
    predict_patch_model(args, data_dir, output_path)
    audit_submission(output_path, data_dir / "sample_submission.csv")


def predict_patch_model(args, data_dir: Path, output_path: Path) -> dict:
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}")
    paths = locate_freuid_files(data_dir)
    sample = pd.read_csv(paths.sample_submission)
    fallback = resolve_fallback(data_dir, args.missing_strategy, args.fallback_score)
    checkpoint = torch.load(resolve_path(args.model_path), map_location="cpu")
    patch_size = int(checkpoint.get("patch_size", 224))
    model_name = str(checkpoint.get("requested_model_name", checkpoint.get("model_name", "efficientnet_b0")))
    model, actual_name = create_patch_model(model_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    transform = build_albumentations_transform(patch_size, train=False, augment_mode="safe")

    scores_by_index: dict[int, float] = {}
    missing = 0
    with torch.no_grad():
        for index, row in sample.iterrows():
            image_path = resolve_image_path(data_dir, row["id"], prefer_test=True)
            if not image_path.exists():
                missing += 1
                continue
            try:
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    images = make_tta_variants(image, args.tta_n) if args.tta else [image]
                    patches = []
                    for variant in images:
                        patches.extend(deterministic_grid_patches(variant, patch_size, args.patches_per_image))
            except Exception:
                missing += 1
                continue
            tensors = torch.stack([transform(patch) for patch in patches]).to(device)
            probs = []
            for start in range(0, len(tensors), args.batch_size):
                probs.extend(torch.sigmoid(model(tensors[start : start + args.batch_size])).cpu().tolist())
            scores_by_index[index] = aggregate_scores(np.asarray(probs, dtype=float), args.aggregation)

    if args.missing_strategy == "error" and missing:
        raise FileNotFoundError(f"Missing/corrupt images for {missing:,} rows.")
    output = sample.copy()
    output["label"] = [float(scores_by_index.get(index, fallback)) for index in output.index]
    output["label"] = output["label"].clip(0.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    series = output["label"]
    report = {
        "model_path": str(args.model_path),
        "model_name": actual_name,
        "output_path": str(output_path),
        "total_rows": int(len(output)),
        "predicted_rows": int(len(scores_by_index)),
        "fallback_rows": int(missing),
        "fallback_score": float(fallback),
        "aggregation": args.aggregation,
        "tta": bool(args.tta),
        "tta_n": int(args.tta_n),
        "patches_per_image": int(args.patches_per_image),
        "score_min": float(series.min()),
        "score_max": float(series.max()),
        "score_mean": float(series.mean()),
        "score_std": float(series.std(ddof=0)),
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def aggregate_scores(scores: np.ndarray, method: str) -> float:
    if method == "mean":
        return float(scores.mean())
    if method == "max":
        return float(scores.max())
    if method == "topk_mean":
        k = min(3, len(scores))
        return float(np.sort(scores)[-k:].mean())
    if method == "trimmed_mean":
        if len(scores) <= 2:
            return float(scores.mean())
        sorted_scores = np.sort(scores)
        return float(sorted_scores[1:-1].mean())
    raise ValueError(method)


def resolve_fallback(data_dir: Path, strategy: str, fallback_score: float | None) -> float:
    if strategy == "constant":
        if fallback_score is None:
            raise ValueError("--missing-strategy constant requires --fallback-score")
        return float(fallback_score)
    if strategy == "train_prior":
        labels = pd.read_csv(data_dir / "train_labels.csv", usecols=["label"])
        return float(labels["label"].mean())
    if strategy == "error":
        return 0.5
    raise ValueError(strategy)


def make_tta_variants(image: Image.Image, tta_n: int) -> list[Image.Image]:
    variants = [
        image,
        ImageEnhance.Brightness(image).enhance(1.06),
        ImageEnhance.Brightness(image).enhance(0.94),
        ImageEnhance.Contrast(image).enhance(1.08),
        jpeg_roundtrip(image, 88),
        resize_roundtrip(image, 0.92),
    ]
    return variants[: max(1, tta_n)]


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def resize_roundtrip(image: Image.Image, scale: float) -> Image.Image:
    width, height = image.size
    resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    return resized.resize((width, height))


if __name__ == "__main__":
    main()
