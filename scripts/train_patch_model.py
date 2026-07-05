from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import resolve_image_path
from src.data.patch_dataset import FREUIDPatchDataset
from src.evaluation.freuid_metrics import compute_freuid_metrics
from src.training.train_strong_image_model import build_albumentations_transform
from src.utils.paths import load_paths_config, resolve_path
from src.utils.training_status import TeeLogger, print_epoch_block, write_live_status


MODEL_DIR = Path("outputs/models/patch")
HISTORY_PATH = Path("outputs/patch_training_history.csv")
METRICS_PATH = Path("outputs/patch_model_metrics.json")
VAL_PREDS_PATH = Path("outputs/patch_validation_predictions.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a patch-based FREUID fraud detector.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-name", choices=["resnet18", "efficientnet_b0", "efficientnet_b2"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--patches-per-image", type=int, default=6)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--augment-mode", choices=["safe", "recapture", "strong_recapture"], default="recapture")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--log-path", default="outputs/logs/patch_train.log")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    train_patch_model(args, data_dir)


def train_patch_model(args, data_dir: Path) -> dict[str, Any]:
    set_seed(args.seed)
    logger = TeeLogger(args.log_path)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)

    files = locate_freuid_files(data_dir)
    labels = pd.read_csv(files.train_labels, usecols=["id", "image_path", "label", "is_digital", "type"])
    labels["label"] = labels["label"].astype(int)
    labels["resolved_path"] = labels["image_path"].map(lambda value: resolve_image_path(data_dir, value))
    labels = labels[labels["resolved_path"].map(lambda path: path.exists())].drop(columns=["resolved_path"]).reset_index(drop=True)
    if args.sample_size:
        labels = stratified_sample(labels, args.sample_size, args.seed)

    train_rows, valid_rows = train_test_split(
        labels,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=labels["label"],
    )
    train_dataset = FREUIDPatchDataset(
        train_rows,
        data_dir=data_dir,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        transform=build_albumentations_transform(args.patch_size, train=True, augment_mode=args.augment_mode),
        train=True,
        seed=args.seed,
    )
    valid_dataset = FREUIDPatchDataset(
        valid_rows,
        data_dir=data_dir,
        patch_size=args.patch_size,
        patches_per_image=1,
        transform=build_albumentations_transform(args.patch_size, train=False, augment_mode="safe"),
        train=False,
        seed=args.seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, actual_name = create_patch_model(args.model_name)
    model.to(device)
    pos_weight = make_pos_weight(train_rows).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    logger.print(f"Patch model: {actual_name}")
    logger.print(f"Device: {device}")
    logger.print(f"Train image rows: {len(train_rows):,} | patches/image: {args.patches_per_image}")
    logger.print(f"Validation rows: {len(valid_rows):,}")

    history: list[dict[str, Any]] = []
    best_auc = -float("inf")
    best_apcer = float("inf")
    best_checkpoint = None
    start_all = time.time()
    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, args.grad_accum_steps)
            metrics, predictions = evaluate(model, valid_loader, criterion, device, valid_rows)
            row = {"epoch": epoch, "train_loss": train_loss, **metrics}
            history.append(row)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": actual_name,
                "requested_model_name": args.model_name,
                "patch_size": args.patch_size,
                "patches_per_image": args.patches_per_image,
                "metrics": metrics,
                "epoch": epoch,
            }
            last_path = MODEL_DIR / "last_model.pt"
            epoch_path = MODEL_DIR / f"epoch_{epoch}.pt"
            torch.save(checkpoint, last_path)
            torch.save(checkpoint, epoch_path)
            if metric_value(metrics, "roc_auc", -float("inf")) > best_auc:
                best_auc = float(metrics["roc_auc"])
                best_checkpoint = MODEL_DIR / "best_model.pt"
                torch.save(checkpoint, best_checkpoint)
            best_apcer = min(best_apcer, metric_value(metrics, "apcer_at_1pct_bpcer_approx", float("inf")))

            pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
            predictions.to_csv(VAL_PREDS_PATH, index=False)
            METRICS_PATH.write_text(json.dumps({"model_name": actual_name, "epoch": epoch, **metrics}, indent=2), encoding="utf-8")
            write_live_status("patch_model", epoch, args.epochs, train_loss, metrics, str(best_checkpoint), str(last_path), "running")
            print_epoch_block(
                logger=logger,
                model_name="patch_model",
                epoch=epoch,
                total_epochs=args.epochs,
                train_loss=train_loss,
                metrics=metrics,
                best_auc_so_far=best_auc,
                best_apcer_so_far=best_apcer,
                checkpoint_saved=str(last_path),
                epoch_start_time=epoch_start,
                remaining_epochs=args.epochs - epoch,
            )
    except KeyboardInterrupt:
        interrupted_path = MODEL_DIR / "interrupted_model.pt"
        torch.save({"model_state_dict": model.state_dict(), "model_name": actual_name}, interrupted_path)
        logger.print(f"Interrupted; saved {interrupted_path}")
        raise

    final_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    final_metrics["elapsed_seconds"] = time.time() - start_all
    METRICS_PATH.write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    write_live_status("patch_model", args.epochs, args.epochs, None, final_metrics, str(best_checkpoint), str(MODEL_DIR / "last_model.pt"), "completed")
    logger.print(f"Saved best patch model: {MODEL_DIR / 'best_model.pt'}")
    return final_metrics


def create_patch_model(model_name: str):
    try:
        import timm

        timm_name = {"efficientnet_b0": "efficientnet_b0", "efficientnet_b2": "efficientnet_b2"}.get(model_name)
        if timm_name:
            return BinaryWrapper(timm.create_model(timm_name, pretrained=True, num_classes=1)), timm_name
    except Exception as exc:
        print(f"Warning: timm patch model unavailable, falling back if possible: {exc}", flush=True)

    import torchvision.models as models

    weights = models.ResNet18_Weights.DEFAULT if model_name == "resnet18" else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return BinaryWrapper(model), "resnet18"


class BinaryWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images):
        logits = self.model(images)
        return logits[:, 0] if logits.ndim == 2 else logits


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, grad_accum_steps: int) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for step, (images, labels, _) in enumerate(loader, start=1):
        batch_size, patch_count, channels, height, width = images.shape
        images = images.view(batch_size * patch_count, channels, height, width).to(device, non_blocking=True)
        labels = labels.repeat_interleave(patch_count).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            raw_loss = criterion(logits, labels)
            loss = raw_loss / grad_accum_steps
        scaler.scale(loss).backward()
        if step % grad_accum_steps == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += float(raw_loss.item()) * images.size(0)
        if step % 200 == 0:
            print(f"patch train batch {step}/{len(loader)} loss={float(raw_loss.item()):.4f}", flush=True)
    return total / max(1, len(loader.dataset) * loader.dataset.patches_per_image)


@torch.no_grad()
def evaluate(model, loader, criterion, device, valid_rows: pd.DataFrame):
    model.eval()
    total = 0.0
    ids, y_true, scores = [], [], []
    for images, labels, batch_ids in loader:
        batch_size, patch_count, channels, height, width = images.shape
        images = images.view(batch_size * patch_count, channels, height, width).to(device, non_blocking=True)
        labels_expanded = labels.repeat_interleave(patch_count).to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels_expanded)
        probs = torch.sigmoid(logits).view(batch_size, patch_count).mean(dim=1)
        total += float(loss.item()) * batch_size
        ids.extend(str(x) for x in batch_ids)
        y_true.extend(int(x) for x in labels.cpu().tolist())
        scores.extend(float(x) for x in probs.cpu().tolist())
    metrics = compute_freuid_metrics(y_true, scores)
    metrics["valid_loss"] = total / max(1, len(loader.dataset))
    preds = pd.DataFrame({"id": ids, "label": y_true, "score": scores}).merge(valid_rows[["id", "type", "is_digital"]], on="id", how="left")
    return metrics, preds


def make_pos_weight(rows: pd.DataFrame) -> torch.Tensor:
    positives = int((rows["label"] == 1).sum())
    negatives = int((rows["label"] == 0).sum())
    return torch.tensor(negatives / max(1, positives), dtype=torch.float32)


def metric_value(metrics: dict[str, Any], key: str, default: float) -> float:
    value = metrics.get(key)
    return default if value is None or pd.isna(value) else float(value)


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
