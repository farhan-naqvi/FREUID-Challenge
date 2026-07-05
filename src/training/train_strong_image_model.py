from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.freuid_discovery import locate_freuid_files
from src.data.image_dataset import FREUIDImageDataset, resolve_image_path
from src.evaluation.freuid_metrics import apcer_at_bpcer, compute_freuid_metrics
from src.models.strong_image_model import create_strong_image_model
from src.utils.training_status import TeeLogger, print_epoch_block, write_live_status

DEFAULT_CONFIG_PATH = "configs/model_strong.yaml"
DEFAULT_MODEL_DIR = "outputs/models"
DEFAULT_BEST_MODEL_PATH = "outputs/models/best_model.pt"
DEFAULT_LAST_MODEL_PATH = "outputs/models/last_model.pt"
DEFAULT_LABEL_MAPPING_PATH = "outputs/models/label_mapping.json"
DEFAULT_METRICS_PATH = "outputs/strong_model_metrics.json"
DEFAULT_VALIDATION_PREDICTIONS_PATH = "outputs/validation_predictions.csv"
DEFAULT_TRAINING_HISTORY_PATH = "outputs/strong_training_history.csv"
DEFAULT_SPLIT_DIR = "outputs/splits"


def train_strong_image_model(
    data_dir: Path,
    config: dict[str, Any],
    sample_size: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    image_size: int | None = None,
    model_name: str | None = None,
    sample_mode: str | None = None,
    grad_accum_steps: int | None = None,
    learning_rate: float | None = None,
    head_learning_rate: float | None = None,
    freeze_backbone_epochs: int | None = None,
    scheduler_name: str | None = None,
    warmup_epochs: float | None = None,
    augment_mode: str | None = None,
    val_mode: str | None = None,
    holdout_type: str | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_seed(seed)

    image_size = int(image_size or config.get("image_size", 320))
    batch_size = int(batch_size or config.get("batch_size", 4))
    epochs = int(epochs or config.get("epochs", 10))
    num_workers = int(config.get("num_workers", 0))
    grad_accum_steps = int(grad_accum_steps or config.get("grad_accum_steps", 4))
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")
    learning_rate = float(learning_rate or config.get("learning_rate", 0.00003))
    head_learning_rate = float(head_learning_rate or config.get("head_learning_rate", 0.0001))
    weight_decay = float(config.get("weight_decay", 0.01))
    freeze_backbone_epochs = int(
        freeze_backbone_epochs if freeze_backbone_epochs is not None else config.get("freeze_backbone_epochs", 1)
    )
    use_amp_config = bool(config.get("use_amp", True))
    patience = int(config.get("patience", 3))
    val_size = float(config.get("val_size", 0.15))
    scheduler_name = str(scheduler_name or config.get("scheduler", "cosine"))
    warmup_epochs = float(warmup_epochs if warmup_epochs is not None else config.get("warmup_epochs", 1))
    model_name = str(model_name or config.get("model_name", "convnext_tiny"))
    sample_mode = str(sample_mode or config.get("sample_mode", "stratified"))
    augment_mode = str(augment_mode or config.get("augment_mode", "safe"))
    val_mode = str(val_mode or config.get("val_mode", "random"))
    use_pos_weight = bool(config.get("use_pos_weight", True))
    use_weighted_sampler = bool(config.get("use_weighted_sampler", False))
    log_path = Path("outputs/logs") / f"{sanitize_name(model_name)}_train.log"
    logger = TeeLogger(log_path)

    paths = locate_freuid_files(data_dir)
    labels = pd.read_csv(paths.train_labels, usecols=["id", "image_path", "label", "is_digital", "type"])
    labels["label"] = labels["label"].astype(int)
    labels["resolved_path"] = labels["image_path"].map(lambda value: resolve_image_path(data_dir, value))
    labels["exists"] = labels["resolved_path"].map(lambda path: path.exists())
    missing_images = int((~labels["exists"]).sum())
    labels = labels[labels["exists"]].drop(columns=["exists", "resolved_path"]).reset_index(drop=True)

    print_distribution("Full eligible dataset distribution before sampling", labels)
    if sample_size is not None:
        labels = sample_training_rows(labels, int(sample_size), seed, sample_mode)
    if len(labels) < 4:
        raise ValueError("Not enough labeled rows with existing images to train.")
    print_distribution(f"Sampled dataset distribution ({sample_mode}, n={len(labels):,})", labels)

    train_rows, valid_rows, split_report = make_validation_split(
        labels=labels,
        val_mode=val_mode,
        val_size=val_size,
        seed=seed,
        holdout_type=holdout_type,
    )
    print_distribution("Train split distribution", train_rows)
    print_distribution("Validation split distribution", valid_rows)

    train_dataset = FREUIDImageDataset(
        rows=train_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_albumentations_transform(image_size, train=True, augment_mode=augment_mode),
        label_to_index={"0": 0, "1": 1},
        image_size=image_size,
    )
    valid_dataset = FREUIDImageDataset(
        rows=valid_rows,
        data_dir=data_dir,
        mode="train",
        transform=build_albumentations_transform(image_size, train=False, augment_mode="safe"),
        label_to_index={"0": 0, "1": 1},
        image_size=image_size,
    )

    sampler = build_weighted_sampler(train_rows, seed) if use_weighted_sampler else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, actual_model_name = create_strong_image_model(model_name=model_name, pretrained=True, freeze_backbone=False)
    model.to(device)

    model_dir = Path(config.get("model_dir", DEFAULT_MODEL_DIR))
    model_specific_dir = model_dir / sanitize_name(model_name)
    best_model_path = Path(config.get("best_model_path", DEFAULT_BEST_MODEL_PATH))
    last_model_path = Path(config.get("last_model_path", DEFAULT_LAST_MODEL_PATH))
    best_auc_path = model_dir / "best_auc_model.pt"
    best_apcer_path = model_dir / "best_apcer_model.pt"
    best_ap_path = model_dir / "best_ap_model.pt"
    interrupted_path = model_dir / "interrupted_model.pt"
    label_mapping_path = Path(config.get("label_mapping_path", DEFAULT_LABEL_MAPPING_PATH))
    metrics_path = Path(config.get("metrics_path", DEFAULT_METRICS_PATH))
    validation_predictions_path = Path(config.get("validation_predictions_path", DEFAULT_VALIDATION_PREDICTIONS_PATH))
    training_history_path = Path(config.get("training_history_path", DEFAULT_TRAINING_HISTORY_PATH))
    split_dir = Path(config.get("split_dir", DEFAULT_SPLIT_DIR))
    for path in [
        best_model_path,
        last_model_path,
        best_auc_path,
        best_apcer_path,
        best_ap_path,
        interrupted_path,
        label_mapping_path,
        metrics_path,
        validation_predictions_path,
        training_history_path,
        split_dir / "placeholder",
        model_specific_dir / "placeholder",
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)

    save_split_ids(labels, train_rows, valid_rows, split_dir)
    save_split_report(split_report, train_rows, valid_rows, split_dir)

    label_mapping = {
        "label_to_index": {"0": 0, "1": 1},
        "index_to_label": {"0": "0", "1": "1"},
        "positive_label": 1,
        "positive_label_name": "fraudulent/attack",
        "score_meaning": "p(label=1 fraudulent/attack)",
        "majority_label": str(labels["label"].mode().iloc[0]),
        "train_prior": float(labels["label"].mean()),
    }
    label_mapping_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    (model_specific_dir / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    pos_weight = make_pos_weight(train_rows) if use_pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)
    use_amp = use_amp_config and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    history: list[dict[str, Any]] = []
    best_auc = -float("inf")
    best_ap = -float("inf")
    best_apcer = float("inf")
    best_main_score = -float("inf")
    best_metrics: dict[str, Any] = {}
    best_predictions = pd.DataFrame()
    epochs_without_improvement = 0
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"Resumed model weights from {resume_from}; starting at epoch {start_epoch}.")

    logger.print(f"Device: {device}")
    logger.print(f"Model: {actual_model_name}")
    logger.print(f"Augment mode: {augment_mode}")
    logger.print(f"Validation mode: {val_mode}")
    logger.print(f"Image size: {image_size}")
    logger.print(f"Batch size: {batch_size}")
    logger.print(f"Gradient accumulation steps: {grad_accum_steps}")
    logger.print(f"Effective batch size: {batch_size * grad_accum_steps}")
    logger.print(f"AMP: {use_amp}")
    logger.print(f"Learning rate: {learning_rate}")
    logger.print(f"Head learning rate: {head_learning_rate}")
    logger.print(f"Warmup epochs: {warmup_epochs}")
    logger.print(f"Scheduler: {scheduler_name}")
    logger.print(f"Freeze backbone epochs: {freeze_backbone_epochs}")
    logger.print(f"pos_weight: {float(pos_weight.item()) if pos_weight is not None else 'disabled'}")
    logger.print(f"Weighted sampler: {use_weighted_sampler}")
    logger.print(f"Train rows: {len(train_dataset):,} | Valid rows: {len(valid_dataset):,}")
    logger.print(f"Missing training images skipped: {missing_images:,}")
    logger.print(f"Model-specific checkpoint folder: {model_specific_dir}")

    optimizer = None
    scheduler = None
    last_checkpoint: dict[str, Any] | None = None
    try:
        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.time()
            stage = "head" if epoch <= freeze_backbone_epochs else "finetune"
            stage_lr = head_learning_rate if stage == "head" else learning_rate
            if epoch == start_epoch or (epoch == freeze_backbone_epochs + 1 and freeze_backbone_epochs > 0):
                set_backbone_trainable(model, trainable=stage != "head")
                optimizer = build_optimizer(model, learning_rate=stage_lr, weight_decay=weight_decay)
                scheduler = build_scheduler(
                    optimizer=optimizer,
                    scheduler_name=scheduler_name,
                    train_loader_len=len(train_loader),
                    epochs=max(1, epochs - epoch + 1),
                    grad_accum_steps=grad_accum_steps,
                    warmup_epochs=warmup_epochs if stage != "head" else 0,
                )
                print(f"Stage {stage}: trainable parameters {count_trainable_parameters(model):,} | lr={stage_lr}")

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                grad_accum_steps=grad_accum_steps,
                scheduler=scheduler,
            )
            valid_metrics, valid_predictions = evaluate(model, valid_loader, criterion, device, valid_rows)
            current_lr = float(optimizer.param_groups[0]["lr"]) if optimizer is not None else stage_lr
            history_row = {
                "epoch": epoch,
                "stage": stage,
                "learning_rate": current_lr,
                "train_loss": train_loss,
                **valid_metrics,
            }
            history.append(history_row)

            checkpoint = build_checkpoint(
                model=model,
                actual_model_name=actual_model_name,
                requested_model_name=model_name,
                config=config,
                image_size=image_size,
                freeze_backbone=stage == "head",
                epoch=epoch,
                metrics=valid_metrics,
                augment_mode=augment_mode,
                val_mode=val_mode,
            )
            last_checkpoint = checkpoint
            save_epoch_artifacts(
                checkpoint=checkpoint,
                epoch=epoch,
                valid_predictions=valid_predictions,
                history=history,
                best_metrics=best_metrics or valid_metrics,
                output_metrics=build_output_metrics(
                    actual_model_name,
                    model_name,
                    data_dir,
                    train_dataset,
                    valid_dataset,
                    missing_images,
                    sample_size,
                    sample_mode,
                    val_mode,
                    augment_mode,
                    image_size,
                    batch_size,
                    grad_accum_steps,
                    epochs,
                    device,
                    use_amp,
                    learning_rate,
                    head_learning_rate,
                    warmup_epochs,
                    scheduler_name,
                    freeze_backbone_epochs,
                    pos_weight,
                    use_weighted_sampler,
                    valid_metrics,
                ),
                paths={
                    "last": last_model_path,
                    "epoch": model_dir / f"epoch_{epoch}.pt",
                    "history": training_history_path,
                    "metrics": metrics_path,
                    "predictions": validation_predictions_path,
                },
            )

            copy_checkpoint(last_model_path, model_specific_dir / "last_model.pt")
            copy_checkpoint(model_dir / f"epoch_{epoch}.pt", model_specific_dir / f"epoch_{epoch}.pt")

            roc_auc = metric_value(valid_metrics, "roc_auc", default=-float("inf"))
            average_precision = metric_value(valid_metrics, "average_precision", default=-float("inf"))
            apcer = metric_value(valid_metrics, "apcer_at_1pct_bpcer_approx", default=float("inf"))
            current_main_score = model_selection_score(valid_metrics)

            if roc_auc > best_auc:
                best_auc = roc_auc
                torch.save(checkpoint, best_auc_path)
                copy_checkpoint(best_auc_path, model_specific_dir / "best_auc_model.pt")
            if average_precision > best_ap:
                best_ap = average_precision
                torch.save(checkpoint, best_ap_path)
                copy_checkpoint(best_ap_path, model_specific_dir / "best_ap_model.pt")
            if apcer < best_apcer:
                best_apcer = apcer
                torch.save(checkpoint, best_apcer_path)
                copy_checkpoint(best_apcer_path, model_specific_dir / "best_apcer_model.pt")

            should_stop = False
            if current_main_score > best_main_score:
                best_main_score = current_main_score
                best_metrics = valid_metrics
                best_predictions = valid_predictions
                torch.save(checkpoint, best_model_path)
                copy_checkpoint(best_model_path, model_specific_dir / "best_model.pt")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    should_stop = True
            write_live_status(
                current_model=actual_model_name,
                current_epoch=epoch,
                total_epochs=epochs,
                train_loss=train_loss,
                metrics=valid_metrics,
                best_checkpoint=str(best_model_path),
                last_checkpoint=str(last_model_path),
                status="running",
            )
            print_epoch_block(
                logger=logger,
                model_name=actual_model_name,
                epoch=epoch,
                total_epochs=epochs,
                train_loss=train_loss,
                metrics=valid_metrics,
                best_auc_so_far=best_auc,
                best_apcer_so_far=best_apcer,
                checkpoint_saved=str(last_model_path),
                epoch_start_time=epoch_start,
                remaining_epochs=epochs - epoch,
            )
            if should_stop:
                logger.print(f"Early stopping after {patience} epoch(s) without validation ROC-AUC improvement.")
                break
    except KeyboardInterrupt:
        if last_checkpoint is not None:
            torch.save(last_checkpoint, interrupted_path)
            copy_checkpoint(interrupted_path, model_specific_dir / "interrupted_model.pt")
            print(f"KeyboardInterrupt: saved interrupted checkpoint to {interrupted_path}")
        raise

    if not best_predictions.empty:
        best_predictions.to_csv(validation_predictions_path, index=False)
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(training_history_path, index=False)
    print_best_epoch_summary(history_frame)

    output_metrics = build_output_metrics(
        actual_model_name,
        model_name,
        data_dir,
        train_dataset,
        valid_dataset,
        missing_images,
        sample_size,
        sample_mode,
        val_mode,
        augment_mode,
        image_size,
        batch_size,
        grad_accum_steps,
        epochs,
        device,
        use_amp,
        learning_rate,
        head_learning_rate,
        warmup_epochs,
        scheduler_name,
        freeze_backbone_epochs,
        pos_weight,
        use_weighted_sampler,
        best_metrics,
    )
    metrics_path.write_text(json.dumps(output_metrics, indent=2), encoding="utf-8")
    (model_specific_dir / "strong_model_metrics.json").write_text(json.dumps(output_metrics, indent=2), encoding="utf-8")
    copy_checkpoint(training_history_path, model_specific_dir / "strong_training_history.csv")
    copy_checkpoint(validation_predictions_path, model_specific_dir / "validation_predictions.csv")
    write_live_status(actual_model_name, epochs, epochs, None, output_metrics, str(best_model_path), str(last_model_path), "completed")

    print(f"Saved best ROC-AUC checkpoint to {best_auc_path}")
    print(f"Saved best APCER checkpoint to {best_apcer_path}")
    print(f"Saved best AP checkpoint to {best_ap_path}")
    print(f"Saved backward-compatible best model to {best_model_path}")
    print(f"Saved model-specific checkpoints to {model_specific_dir}")
    return output_metrics


def build_albumentations_transform(image_size: int, train: bool, augment_mode: str = "safe"):
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        operations = [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0, fill=(0, 0, 0)),
            A.CenterCrop(height=image_size, width=image_size),
        ]
        if train:
            operations.extend(build_augmentation_ops(A, augment_mode))
        operations.extend(
            [
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
        return AlbumentationsPILAdapter(A.Compose(operations))
    except Exception as exc:
        print(f"Warning: albumentations/cv2 unavailable, using torchvision/PIL transforms: {exc}")
        return build_torchvision_transform(image_size)


def build_augmentation_ops(A, augment_mode: str):
    if augment_mode not in {"safe", "recapture", "strong_recapture"}:
        raise ValueError("augment_mode must be safe, recapture, or strong_recapture")
    if augment_mode == "safe":
        return [
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.45),
            A.ImageCompression(quality_range=(80, 100), p=0.25),
        ]
    if augment_mode == "recapture":
        return [
            A.RandomBrightnessContrast(brightness_limit=0.16, contrast_limit=0.16, p=0.55),
            A.ImageCompression(quality_range=(65, 100), p=0.35),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 3)), A.MotionBlur(blur_limit=3)], p=0.20),
            A.GaussNoise(std_range=(0.015, 0.06), p=0.20),
            A.Downscale(scale_range=(0.75, 0.95), p=0.18),
            A.Perspective(scale=(0.015, 0.035), keep_size=True, p=0.15),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), shadow_dimension=4, p=0.10),
        ]
    return [
        A.RandomBrightnessContrast(brightness_limit=0.22, contrast_limit=0.22, p=0.65),
        A.ImageCompression(quality_range=(50, 100), p=0.45),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.30),
        A.GaussNoise(std_range=(0.02, 0.09), p=0.30),
        A.Downscale(scale_range=(0.60, 0.92), p=0.25),
        A.Perspective(scale=(0.02, 0.05), keep_size=True, p=0.22),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), shadow_dimension=5, p=0.14),
    ]


class AlbumentationsPILAdapter:
    def __init__(self, transform) -> None:
        self.transform = transform

    def __call__(self, image):
        return self.transform(image=np.asarray(image))["image"]


def build_torchvision_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def make_validation_split(
    labels: pd.DataFrame,
    val_mode: str,
    val_size: float,
    seed: int,
    holdout_type: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if val_mode == "random":
        stratify = labels["label"] if can_stratify(labels["label"]) else None
        train_rows, valid_rows = train_test_split(labels, test_size=val_size, random_state=seed, stratify=stratify)
    elif val_mode in {"leave_one_type_out", "type_holdout"}:
        selected_type = holdout_type or choose_holdout_type(labels)
        valid_rows = labels[labels["type"] == selected_type].copy()
        train_rows = labels[labels["type"] != selected_type].copy()
        if valid_rows.empty or train_rows.empty:
            raise ValueError(f"Cannot hold out type {selected_type!r}; split would be empty.")
    else:
        raise ValueError("val_mode must be random, leave_one_type_out, or type_holdout")
    report = {
        "val_mode": val_mode,
        "holdout_type": holdout_type,
        "train_rows": int(len(train_rows)),
        "validation_rows": int(len(valid_rows)),
        "validation_types": valid_rows["type"].value_counts(dropna=False).to_dict(),
        "train_types": train_rows["type"].value_counts(dropna=False).to_dict(),
    }
    return train_rows.reset_index(drop=True), valid_rows.reset_index(drop=True), report


def choose_holdout_type(labels: pd.DataFrame) -> str:
    counts = labels["type"].value_counts()
    viable = counts[counts >= max(10, int(0.05 * len(labels)))]
    return str((viable if not viable.empty else counts).index[-1])


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp: bool,
    grad_accum_steps: int,
    scheduler,
) -> float:
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, (images, labels, _ids) in enumerate(progress_bar(loader, desc="train"), start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            raw_loss = criterion(logits, labels)
            loss = raw_loss / grad_accum_steps
        scaler.scale(loss).backward()
        if step % grad_accum_steps == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
        running_loss += float(raw_loss.item()) * images.size(0)
    return running_loss / max(1, len(loader.dataset))


@torch.no_grad()
def evaluate(model, loader, criterion, device, valid_rows: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    running_loss = 0.0
    ids: list[str] = []
    y_true: list[int] = []
    scores: list[float] = []
    for images, labels, batch_ids in progress_bar(loader, desc="valid"):
        images = images.to(device, non_blocking=True)
        labels_float = labels.float().to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels_float)
        probabilities = torch.sigmoid(logits)
        running_loss += float(loss.item()) * images.size(0)
        ids.extend(str(value) for value in batch_ids)
        y_true.extend(int(value) for value in labels.cpu().tolist())
        scores.extend(float(value) for value in probabilities.cpu().tolist())

    predictions = pd.DataFrame({"id": ids, "label": y_true, "score": scores})
    predictions = predictions.merge(valid_rows[["id", "type", "is_digital"]], on="id", how="left")
    metrics = compute_freuid_metrics(y_true, scores)
    metrics["valid_loss"] = running_loss / max(1, len(loader.dataset))
    metrics["by_type"] = metrics_by_type(predictions)
    return metrics, predictions


def metrics_by_type(predictions: pd.DataFrame) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for doc_type, group in predictions.groupby("type", dropna=False):
        y_true = group["label"].astype(int).to_numpy()
        scores = group["score"].astype(float).to_numpy()
        if len(np.unique(y_true)) < 2:
            results[str(doc_type)] = {"rows": int(len(group)), "roc_auc": None, "average_precision": None, **apcer_at_bpcer(y_true, scores)}
            continue
        typed = compute_freuid_metrics(y_true, scores)
        results[str(doc_type)] = {
            "rows": int(len(group)),
            "roc_auc": typed.get("roc_auc"),
            "average_precision": typed.get("average_precision"),
            "apcer_at_1pct_bpcer_approx": typed.get("apcer_at_1pct_bpcer_approx"),
            "threshold_at_1pct_bpcer": typed.get("threshold_at_1pct_bpcer"),
        }
    return results


def build_weighted_sampler(rows: pd.DataFrame, seed: int) -> WeightedRandomSampler:
    counts = rows["label"].value_counts().to_dict()
    weights = rows["label"].map(lambda label: 1.0 / counts[int(label)]).astype(float).to_numpy()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(weights), replacement=True, generator=generator)


def make_pos_weight(rows: pd.DataFrame) -> torch.Tensor:
    positives = int((rows["label"] == 1).sum())
    negatives = int((rows["label"] == 0).sum())
    if positives == 0:
        return torch.tensor(1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def can_stratify(values: pd.Series) -> bool:
    counts = values.value_counts()
    return len(counts) > 1 and counts.min() >= 2


def sample_training_rows(frame: pd.DataFrame, sample_size: int, seed: int, sample_mode: str) -> pd.DataFrame:
    if sample_mode not in {"random", "stratified", "head"}:
        raise ValueError("sample_mode must be one of: random, stratified, head")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if len(frame) <= sample_size:
        return frame.reset_index(drop=True)
    if sample_mode == "head":
        return frame.head(sample_size).reset_index(drop=True)
    if sample_mode == "random":
        return frame.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    return stratified_diverse_sample(frame, sample_size, seed)


def stratified_diverse_sample(frame: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    label_counts = allocate_proportional_counts(frame["label"], sample_size)
    parts = []
    for label, target_count in label_counts.items():
        label_group = frame[frame["label"] == label]
        if target_count > 0:
            parts.append(diversity_round_robin_sample(label_group, make_sampling_key(label_group), int(target_count), seed + int(label)))
    sampled = pd.concat(parts)
    if len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=seed)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_sampling_key(frame: pd.DataFrame) -> pd.Series:
    return frame["label"].astype(str) + "|digital=" + frame["is_digital"].astype(str) + "|type=" + frame["type"].astype(str)


def allocate_proportional_counts(values: pd.Series, sample_size: int) -> pd.Series:
    group_sizes = values.value_counts(dropna=False).sort_index()
    desired = group_sizes.astype(float) * (sample_size / len(values))
    counts = np.floor(desired).astype(int)
    remaining = sample_size - int(counts.sum())
    for group_key in (desired - counts).sort_values(ascending=False).index:
        if remaining <= 0:
            break
        if counts.loc[group_key] < group_sizes.loc[group_key]:
            counts.loc[group_key] += 1
            remaining -= 1
    return counts


def diversity_round_robin_sample(frame: pd.DataFrame, key: pd.Series, sample_size: int, seed: int) -> pd.DataFrame:
    keyed = frame.assign(_sample_key=key.to_numpy())
    shuffled_indices = []
    for offset, (_, group) in enumerate(keyed.groupby("_sample_key", dropna=False)):
        shuffled_indices.append(list(group.sample(frac=1, random_state=seed + offset).index))
    selected: list[int] = []
    cursor = 0
    while len(selected) < sample_size and shuffled_indices:
        made_progress = False
        for indices in shuffled_indices:
            if cursor < len(indices):
                selected.append(indices[cursor])
                made_progress = True
                if len(selected) >= sample_size:
                    break
        if not made_progress:
            break
        cursor += 1
    return frame.loc[selected].reset_index(drop=True)


def print_distribution(title: str, frame: pd.DataFrame) -> None:
    print()
    print(title)
    print("=" * len(title))
    print(f"rows: {len(frame):,}")
    print("label distribution:")
    print(frame["label"].value_counts(dropna=False).sort_index().to_string())
    print("is_digital distribution:")
    print(frame["is_digital"].value_counts(dropna=False).to_string())
    print("top 20 type counts:")
    print(frame["type"].value_counts(dropna=False).head(20).to_string())


def save_split_ids(sampled_rows: pd.DataFrame, train_rows: pd.DataFrame, valid_rows: pd.DataFrame, split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    sampled_rows[["id", "label", "is_digital", "type"]].to_csv(split_dir / "sampled_ids.csv", index=False)
    train_rows[["id", "label", "is_digital", "type"]].to_csv(split_dir / "train_ids.csv", index=False)
    valid_rows[["id", "label", "is_digital", "type"]].to_csv(split_dir / "validation_ids.csv", index=False)
    print(f"Saved split IDs to {split_dir}")


def save_split_report(report: dict[str, Any], train_rows: pd.DataFrame, valid_rows: pd.DataFrame, split_dir: Path) -> None:
    enriched = {
        **report,
        "train_label_distribution": train_rows["label"].value_counts(dropna=False).sort_index().to_dict(),
        "validation_label_distribution": valid_rows["label"].value_counts(dropna=False).sort_index().to_dict(),
    }
    (split_dir / "validation_split_report.json").write_text(json.dumps(enriched, indent=2), encoding="utf-8")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable
    root = getattr(model, "model", model)
    for module_name in ("head", "classifier", "fc"):
        module = getattr(root, module_name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_optimizer(model: nn.Module, learning_rate: float, weight_decay: float):
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not params:
        raise ValueError("No trainable parameters are available for the optimizer.")
    return torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)


def build_scheduler(optimizer, scheduler_name: str, train_loader_len: int, epochs: int, grad_accum_steps: int, warmup_epochs: float):
    if scheduler_name == "none":
        return None
    if scheduler_name != "cosine":
        raise ValueError("scheduler must be 'cosine' or 'none'")
    steps_per_epoch = max(1, math.ceil(train_loader_len / grad_accum_steps))
    total_steps = max(1, steps_per_epoch * max(1, epochs))
    warmup_steps = min(total_steps - 1, max(0, int(round(warmup_epochs * steps_per_epoch))))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def model_selection_score(metrics: dict[str, Any]) -> float:
    if metrics.get("roc_auc") is not None:
        return float(metrics["roc_auc"])
    if metrics.get("average_precision") is not None:
        return float(metrics["average_precision"])
    apcer = metrics.get("apcer_at_1pct_bpcer_approx")
    return -float(apcer) if apcer is not None else -float("inf")


def metric_value(metrics: dict[str, Any], key: str, default: float) -> float:
    value = metrics.get(key)
    return default if value is None or pd.isna(value) else float(value)


def save_epoch_artifacts(
    checkpoint: dict[str, Any],
    epoch: int,
    valid_predictions: pd.DataFrame,
    history: list[dict[str, Any]],
    best_metrics: dict[str, Any],
    output_metrics: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    torch.save(checkpoint, paths["last"])
    torch.save(checkpoint, paths["epoch"])
    valid_predictions.to_csv(paths["predictions"], index=False)
    pd.DataFrame(history).to_csv(paths["history"], index=False)
    metrics = {**output_metrics, "latest_epoch": epoch, "best_so_far": best_metrics}
    paths["metrics"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def build_output_metrics(
    actual_model_name,
    model_name,
    data_dir,
    train_dataset,
    valid_dataset,
    missing_images,
    sample_size,
    sample_mode,
    val_mode,
    augment_mode,
    image_size,
    batch_size,
    grad_accum_steps,
    epochs,
    device,
    use_amp,
    learning_rate,
    head_learning_rate,
    warmup_epochs,
    scheduler_name,
    freeze_backbone_epochs,
    pos_weight,
    use_weighted_sampler,
    metrics,
) -> dict[str, Any]:
    return {
        "model_name": actual_model_name,
        "requested_model_name": model_name,
        "data_dir": str(data_dir),
        "train_rows": int(len(train_dataset)),
        "valid_rows": int(len(valid_dataset)),
        "missing_training_images": int(missing_images),
        "sample_size": sample_size,
        "sample_mode": sample_mode,
        "val_mode": val_mode,
        "augment_mode": augment_mode,
        "image_size": image_size,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "epochs_requested": epochs,
        "device": str(device),
        "use_amp": use_amp,
        "learning_rate": learning_rate,
        "head_learning_rate": head_learning_rate,
        "warmup_epochs": warmup_epochs,
        "scheduler": scheduler_name,
        "freeze_backbone_epochs": freeze_backbone_epochs,
        "pos_weight": float(pos_weight.item()) if pos_weight is not None else None,
        "use_weighted_sampler": use_weighted_sampler,
        **metrics,
    }


def print_best_epoch_summary(history: pd.DataFrame) -> None:
    if history.empty:
        return
    print()
    print("Best epoch summary")
    print("==================")
    print_best_epoch(history, "roc_auc", higher_is_better=True)
    print_best_epoch(history, "average_precision", higher_is_better=True)
    print_best_epoch(history, "apcer_at_1pct_bpcer_approx", higher_is_better=False)


def print_best_epoch(history: pd.DataFrame, metric: str, higher_is_better: bool) -> None:
    if metric not in history.columns or history[metric].dropna().empty:
        print(f"{metric}: n/a")
        return
    idx = history[metric].idxmax() if higher_is_better else history[metric].idxmin()
    row = history.loc[idx]
    print(f"{metric}: epoch {int(row['epoch'])} ({float(row[metric]):.4f})")


def build_checkpoint(
    model,
    actual_model_name: str,
    requested_model_name: str,
    config: dict[str, Any],
    image_size: int,
    freeze_backbone: bool,
    epoch: int,
    metrics: dict[str, Any],
    augment_mode: str,
    val_mode: str,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "model_name": actual_model_name,
        "requested_model_name": requested_model_name,
        "image_size": image_size,
        "freeze_backbone": freeze_backbone,
        "binary_output": True,
        "positive_label": 1,
        "epoch": epoch,
        "augment_mode": augment_mode,
        "val_mode": val_mode,
        "config": config,
        "metrics": metrics,
    }


def copy_checkpoint(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def sanitize_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def format_metric(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def progress_bar(iterable, desc: str):
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=desc, leave=False)
    except Exception:
        return iterable


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
