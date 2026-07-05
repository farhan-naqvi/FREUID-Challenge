from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.image_dataset import FREUIDImageDataset, resolve_image_path
from src.evaluation.freuid_metrics import compute_freuid_metrics
from src.models.image_baseline import create_image_baseline
from src.training.train_image_baseline import build_transform, set_seed, stratified_sample, train_one_epoch
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate whether fraud score direction is p or 1-p.")
    parser.add_argument("--config", default="configs/model_image_baseline.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    with resolve_path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    validate_direction(
        data_dir=data_dir,
        config=config,
        sample_size=args.sample_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


def validate_direction(data_dir: Path, config: dict, sample_size: int, epochs: int, batch_size: int) -> None:
    seed = int(config.get("seed", 42))
    set_seed(seed)
    image_size = int(config.get("image_size", 224))
    labels = pd.read_csv(data_dir / "train_labels.csv", usecols=["id", "image_path", "label"])
    labels["exists"] = labels["image_path"].map(lambda value: resolve_image_path(data_dir, value).exists())
    labels = labels[labels["exists"]].drop(columns=["exists"]).reset_index(drop=True)
    labels = stratified_sample(labels, sample_size, seed)

    train_rows, valid_rows = train_test_split(
        labels,
        test_size=0.25,
        random_state=seed,
        stratify=labels["label"] if labels["label"].value_counts().min() >= 2 else None,
    )
    label_to_index = {"0": 0, "1": 1}
    index_to_label = {"0": "0", "1": "1"}
    train_dataset = FREUIDImageDataset(
        train_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_transform(image_size, train=True),
        label_to_index=label_to_index,
        image_size=image_size,
    )
    valid_dataset = FREUIDImageDataset(
        valid_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_transform(image_size, train=False),
        label_to_index=label_to_index,
        image_size=image_size,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, actual_model_name = create_image_baseline(
        num_classes=2,
        model_name=str(config.get("model_name", "resnet18")),
        pretrained=True,
        freeze_backbone=bool(config.get("freeze_backbone", True)),
    )
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config.get("learning_rate", 0.0003)))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print(f"Model: {actual_model_name}")
    print(f"Device: {device}")
    print(f"Train rows: {len(train_dataset):,} | Valid rows: {len(valid_dataset):,}")
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        print(f"Epoch {epoch}/{epochs} train_loss={loss:.4f}")

    y_true, positive_scores = collect_scores(model, valid_loader, device)
    negative_scores = 1.0 - positive_scores
    print()
    print("Direction check")
    print("===============")
    print_metrics("p(label=1)", y_true, positive_scores)
    print_metrics("1 - p(label=1)", y_true, negative_scores)


@torch.no_grad()
def collect_scores(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    scores: list[float] = []
    for images, labels, _ids in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        scores.extend(probabilities.tolist())
        y_true.extend(labels.cpu().numpy().astype(int).tolist())
    return np.asarray(y_true), np.asarray(scores)


def print_metrics(name: str, y_true: np.ndarray, scores: np.ndarray) -> None:
    metrics = compute_freuid_metrics(y_true, scores)
    print(f"{name}:")
    print(f"  roc_auc: {format_metric(metrics['roc_auc'])}")
    print(f"  average_precision: {format_metric(metrics['average_precision'])}")
    print(f"  apcer_at_1pct_bpcer_approx: {format_metric(metrics['apcer_at_1pct_bpcer_approx'])}")
    print(f"  threshold_at_1pct_bpcer: {format_metric(metrics['threshold_at_1pct_bpcer'])}")
    if metrics["warnings"]:
        print(f"  warnings: {', '.join(metrics['warnings'])}")


def format_metric(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


if __name__ == "__main__":
    main()
