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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.image_dataset import resolve_image_path
from src.evaluation.freuid_metrics import compute_freuid_metrics
from src.utils.paths import load_paths_config, resolve_path

MODEL_CANDIDATES = [
    "vit_small_patch14_dinov2.lvd142m",
    "vit_base_patch14_dinov2.lvd142m",
    "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "convnext_tiny",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen foundation-image features for FREUID.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()

    data_dir = resolve_path(args.data_dir) if args.data_dir else load_paths_config()["extracted_data_dir"]
    metrics = train_foundation_features(args, data_dir)
    print(json.dumps(metrics, indent=2), flush=True)


def train_foundation_features(args, data_dir: Path) -> dict:
    labels = pd.read_csv(data_dir / "train_labels.csv")
    labels["label"] = labels["label"].astype(int)
    if args.sample_size:
        labels = stratified_sample(labels, args.sample_size, args.seed)
    feature_path = Path("outputs/features/dinov2_train_features.npy")
    ids_path = Path("outputs/features/dinov2_train_ids.csv")
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    if feature_path.exists() and ids_path.exists() and not args.force_features:
        features = np.load(feature_path)
        ids = pd.read_csv(ids_path)
    else:
        model, model_name, model_image_size = create_feature_model(args.model_name)
        args.image_size = model_image_size if model_image_size else args.image_size
        features = extract_features(data_dir, labels, model, args.image_size, args.batch_size)
        ids = labels[["id", "label", "type", "is_digital"]].reset_index(drop=True)
        np.save(feature_path, features)
        ids.to_csv(ids_path, index=False)
        args.model_name = model_name

    train_idx, valid_idx = train_test_split(np.arange(len(ids)), test_size=0.2, random_state=args.seed, stratify=ids["label"])
    x_train, x_valid = features[train_idx], features[valid_idx]
    y_train, y_valid = ids.iloc[train_idx]["label"].to_numpy(), ids.iloc[valid_idx]["label"].to_numpy()
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_valid_s = scaler.transform(x_valid)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1),
        "mlp": MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=80, random_state=args.seed),
    }
    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(n_estimators=400, learning_rate=0.03, class_weight="balanced", random_state=args.seed)
    except Exception:
        print("LightGBM not installed; skipping foundation LightGBM.", flush=True)

    best_name, best_model, best_scores, best_metrics = None, None, None, None
    all_metrics = {}
    for name, clf in models.items():
        clf.fit(x_train_s, y_train)
        scores = clf.predict_proba(x_valid_s)[:, 1]
        metrics = compute_freuid_metrics(y_valid, scores)
        all_metrics[name] = metrics
        if best_metrics is None or (metrics.get("roc_auc") or 0) > (best_metrics.get("roc_auc") or 0):
            best_name, best_model, best_scores, best_metrics = name, clf, scores, metrics

    artifact = {"model": best_model, "model_name": best_name, "scaler": scaler, "feature_model_name": args.model_name, "image_size": args.image_size}
    Path("outputs/models").mkdir(exist_ok=True, parents=True)
    joblib.dump(artifact, "outputs/models/foundation_features_model.joblib")
    output = {"best_model": best_name, "feature_model_name": args.model_name, "sample_size": int(len(ids)), "models": all_metrics}
    Path("outputs/foundation_feature_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def create_feature_model(requested: str | None):
    import timm

    candidates = [requested] if requested else MODEL_CANDIDATES
    last_exc = None
    for name in candidates:
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0)
            model.eval()
            model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            input_size = model.default_cfg.get("input_size", (3, 224, 224)) if hasattr(model, "default_cfg") else (3, 224, 224)
            return model, name, int(input_size[-1])
        except Exception as exc:
            print(f"Could not load {name}: {exc}", flush=True)
            last_exc = exc
    raise RuntimeError(f"No foundation model could be loaded: {last_exc}")


@torch.no_grad()
def extract_features(data_dir: Path, labels: pd.DataFrame, model, image_size: int, batch_size: int) -> np.ndarray:
    from torchvision import transforms

    device = next(model.parameters()).device
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    features = []
    batch = []
    for idx, row in labels.iterrows():
        if idx % 1000 == 0:
            print(f"Foundation features {idx}/{len(labels)}", flush=True)
        image_path = resolve_image_path(data_dir, row["image_path"])
        with Image.open(image_path) as image:
            batch.append(transform(ImageOps.exif_transpose(image).convert("RGB")))
        if len(batch) == batch_size:
            features.append(model(torch.stack(batch).to(device)).cpu().numpy())
            batch = []
    if batch:
        features.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(features, axis=0)


def stratified_sample(frame: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame.reset_index(drop=True)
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
