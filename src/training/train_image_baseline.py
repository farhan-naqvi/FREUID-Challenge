from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import FREUIDImageDataset, resolve_image_path
from src.evaluation.freuid_metrics import compute_freuid_metrics
from src.models.image_baseline import create_image_baseline


DEFAULT_CONFIG_PATH = "configs/model_image_baseline.yaml"
DEFAULT_MODEL_PATH = "outputs/models/image_baseline.pt"
DEFAULT_LABEL_MAPPING_PATH = "outputs/models/label_mapping.json"
DEFAULT_METRICS_PATH = "outputs/image_baseline_metrics.json"


def train_image_baseline(
    data_dir: Path,
    config: dict[str, Any],
    debug: bool = False,
    sample_size: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_seed(seed)

    image_size = int(config.get("image_size", 224))
    batch_size = int(batch_size or config.get("batch_size", 8))
    epochs = int(epochs or config.get("epochs", 3))
    num_workers = int(config.get("num_workers", 0))
    learning_rate = float(config.get("learning_rate", 0.0003))
    debug_sample_size = int(sample_size or config.get("debug_sample_size", 1000))
    freeze_backbone = bool(config.get("freeze_backbone", True))
    mixed_precision = bool(config.get("mixed_precision", True))
    model_name = str(config.get("model_name", "resnet18"))

    paths = locate_freuid_files(data_dir)
    labels = pd.read_csv(paths.train_labels, usecols=["id", "image_path", "label"])
    labels["resolved_path"] = labels["image_path"].map(lambda value: resolve_image_path(data_dir, value))
    labels["exists"] = labels["resolved_path"].map(lambda path: path.exists())
    missing_images = int((~labels["exists"]).sum())
    labels = labels[labels["exists"]].drop(columns=["exists", "resolved_path"]).reset_index(drop=True)

    if debug:
        labels = stratified_sample(labels, debug_sample_size, seed)
    if len(labels) < 2:
        raise ValueError("Not enough labeled rows with existing images to train.")

    label_values = sorted(str(value) for value in labels["label"].unique())
    label_to_index = {label: index for index, label in enumerate(label_values)}
    index_to_label = {str(index): label for label, index in label_to_index.items()}

    stratify = labels["label"] if can_stratify(labels["label"]) else None
    train_rows, valid_rows = train_test_split(
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=stratify,
    )

    train_dataset = FREUIDImageDataset(
        rows=train_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_transform(image_size, train=True),
        label_to_index=label_to_index,
        image_size=image_size,
    )
    valid_dataset = FREUIDImageDataset(
        rows=valid_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_transform(image_size, train=False),
        label_to_index=label_to_index,
        image_size=image_size,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, actual_model_name = create_image_baseline(
        num_classes=len(label_to_index),
        model_name=model_name,
        pretrained=True,
        freeze_backbone=freeze_backbone,
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    use_amp = mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_macro_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    model_path = Path(config.get("model_path", DEFAULT_MODEL_PATH))
    label_mapping_path = Path(config.get("label_mapping_path", DEFAULT_LABEL_MAPPING_PATH))
    metrics_path = Path(config.get("metrics_path", DEFAULT_METRICS_PATH))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    label_mapping_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Model: {actual_model_name}")
    print(f"Mixed precision: {use_amp}")
    print(f"Train rows: {len(train_dataset):,} | Valid rows: {len(valid_dataset):,}")
    print(f"Missing training images skipped: {missing_images:,}")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp=use_amp)
        valid_metrics = evaluate(model, valid_loader, criterion, device, index_to_label)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"valid_loss={valid_metrics['valid_loss']:.4f} | "
            f"accuracy={valid_metrics['accuracy']:.4f} | "
            f"macro_f1={valid_metrics['macro_f1']:.4f}"
        )

        if valid_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = valid_metrics["macro_f1"]
            best_metrics = valid_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": actual_model_name,
                    "requested_model_name": model_name,
                    "num_classes": len(label_to_index),
                    "image_size": image_size,
                    "freeze_backbone": freeze_backbone,
                },
                model_path,
            )

    label_mapping = {
        "label_to_index": label_to_index,
        "index_to_label": index_to_label,
        "majority_label": str(labels["label"].mode().iloc[0]),
    }
    label_mapping_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    output_metrics = {
        "model_name": actual_model_name,
        "data_dir": str(data_dir),
        "train_rows": int(len(train_dataset)),
        "valid_rows": int(len(valid_dataset)),
        "missing_training_images": missing_images,
        "debug": debug,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "device": str(device),
        "mixed_precision": use_amp,
        **best_metrics,
    }
    metrics_path.write_text(json.dumps(output_metrics, indent=2), encoding="utf-8")
    print(f"Saved best model to {model_path}")
    print(f"Saved label mapping to {label_mapping_path}")
    print(f"Saved metrics to {metrics_path}")
    return output_metrics


def build_transform(image_size: int, train: bool):
    try:
        from torchvision import transforms

        operations = [transforms.Resize((image_size, image_size))]
        if train:
            operations.append(transforms.RandomHorizontalFlip(p=0.2))
        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transforms.Compose(operations)
    except Exception:
        return None


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp: bool | None = None) -> float:
    if use_amp is None:
        use_amp = device.type == "cuda"
    model.train()
    running_loss = 0.0
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += float(loss.item()) * images.size(0)
    return running_loss / max(1, len(loader.dataset))


@torch.no_grad()
def evaluate(model, loader, criterion, device, index_to_label: dict[str, str]) -> dict[str, Any]:
    model.eval()
    running_loss = 0.0
    y_true: list[str] = []
    y_pred: list[str] = []
    y_scores: list[float] = []
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = torch.argmax(logits, dim=1)
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        running_loss += float(loss.item()) * images.size(0)
        y_true.extend(index_to_label[str(int(value))] for value in labels.cpu())
        y_pred.extend(index_to_label[str(int(value))] for value in predictions.cpu())
        y_scores.extend(float(value) for value in probabilities.cpu())
    score_metrics = compute_freuid_metrics([int(value) for value in y_true], y_scores)
    score_metrics["valid_loss"] = running_loss / max(1, len(loader.dataset))
    return {
        "valid_loss": running_loss / max(1, len(loader.dataset)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        **score_metrics,
    }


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


def can_stratify(labels: pd.Series) -> bool:
    counts = labels.value_counts()
    return len(counts) > 1 and counts.min() >= 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
