from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


LIVE_STATUS_PATH = Path("outputs/live_training_status.json")


class TeeLogger:
    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def print(self, message: str = "") -> None:
        print(message, flush=True)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")


def write_live_status(
    current_model: str,
    current_epoch: int,
    total_epochs: int,
    train_loss: float | None,
    metrics: dict[str, Any],
    best_checkpoint: str | None,
    last_checkpoint: str | None,
    status: str,
) -> None:
    LIVE_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "current_model": current_model,
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "train_loss": train_loss,
        "valid_loss": metrics.get("valid_loss"),
        "roc_auc": metrics.get("roc_auc"),
        "average_precision": metrics.get("average_precision"),
        "apcer_at_1pct_bpcer": metrics.get("apcer_at_1pct_bpcer_approx"),
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": last_checkpoint,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": status,
    }
    LIVE_STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def print_epoch_block(
    logger: TeeLogger,
    model_name: str,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    metrics: dict[str, Any],
    best_auc_so_far: float | None,
    best_apcer_so_far: float | None,
    checkpoint_saved: str,
    epoch_start_time: float,
    remaining_epochs: int,
) -> None:
    elapsed = time.time() - epoch_start_time
    eta = elapsed * max(0, remaining_epochs)
    logger.print("=" * 60)
    logger.print(f"MODEL: {model_name}")
    logger.print(f"EPOCH: {epoch}/{total_epochs}")
    logger.print(f"train_loss: {train_loss}")
    logger.print(f"valid_loss: {metrics.get('valid_loss')}")
    logger.print(f"roc_auc: {metrics.get('roc_auc')}")
    logger.print(f"average_precision: {metrics.get('average_precision')}")
    logger.print(f"apcer_at_1pct_bpcer: {metrics.get('apcer_at_1pct_bpcer_approx')}")
    logger.print(f"threshold_at_1pct_bpcer: {metrics.get('threshold_at_1pct_bpcer')}")
    logger.print(f"valid_score_min: {metrics.get('prediction_score_min')}")
    logger.print(f"valid_score_mean: {metrics.get('prediction_score_mean')}")
    logger.print(f"valid_score_max: {metrics.get('prediction_score_max')}")
    logger.print(f"best_auc_so_far: {best_auc_so_far}")
    logger.print(f"best_apcer_so_far: {best_apcer_so_far}")
    logger.print(f"checkpoint_saved: {checkpoint_saved}")
    logger.print(f"elapsed_time_epoch: {elapsed:.1f}s")
    logger.print(f"estimated_time_remaining: {eta:.1f}s")
    logger.print("=" * 60)
