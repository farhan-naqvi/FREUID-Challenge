from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_freuid_metrics(y_true, scores, threshold: float = 0.5) -> dict[str, Any]:
    y_true_array = np.asarray(y_true).astype(int)
    score_array = np.asarray(scores, dtype=float)
    hard_predictions = (score_array >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "accuracy": safe_float(accuracy_score(y_true_array, hard_predictions)),
        "macro_f1": safe_float(f1_score(y_true_array, hard_predictions, average="macro", zero_division=0)),
        "roc_auc": safe_metric(roc_auc_score, y_true_array, score_array),
        "average_precision": safe_metric(average_precision_score, y_true_array, score_array),
        "confusion_matrix": confusion_matrix(y_true_array, hard_predictions, labels=[0, 1]).astype(int).tolist(),
        "prediction_score_min": safe_float(np.min(score_array)) if len(score_array) else None,
        "prediction_score_max": safe_float(np.max(score_array)) if len(score_array) else None,
        "prediction_score_mean": safe_float(np.mean(score_array)) if len(score_array) else None,
        "prediction_score_std": safe_float(np.std(score_array)) if len(score_array) else None,
        "unique_validation_scores": int(len(np.unique(score_array))) if len(score_array) else 0,
    }

    apcer_info = apcer_at_bpcer(y_true_array, score_array, target_bpcer=0.01)
    metrics.update(apcer_info)
    metrics["warnings"] = metric_warnings(y_true_array, score_array, metrics)
    return metrics


def apcer_at_bpcer(y_true, scores, target_bpcer: float = 0.01) -> dict[str, float | None]:
    y_true_array = np.asarray(y_true).astype(int)
    score_array = np.asarray(scores, dtype=float)
    bona_fide_scores = score_array[y_true_array == 0]
    attack_scores = score_array[y_true_array == 1]
    if len(bona_fide_scores) == 0 or len(attack_scores) == 0:
        return {
            "apcer_at_1pct_bpcer_approx": None,
            "threshold_at_1pct_bpcer": None,
        }

    threshold = float(np.quantile(bona_fide_scores, 1.0 - target_bpcer))
    apcer = float(np.mean(attack_scores < threshold))
    return {
        "apcer_at_1pct_bpcer_approx": apcer,
        "threshold_at_1pct_bpcer": threshold,
    }


def metric_warnings(y_true, scores, metrics: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    score_array = np.asarray(scores, dtype=float)
    if len(score_array) == 0:
        warnings.append("no validation scores were provided")
        return warnings

    unique_count = len(np.unique(score_array))
    if unique_count <= 1:
        warnings.append("constant predictions detected")
    elif unique_count <= 2:
        warnings.append("only two unique prediction scores detected; this looks like hard labels")

    std = float(np.std(score_array))
    if std < 1e-6:
        warnings.append("near-constant predictions detected")

    roc_auc = metrics.get("roc_auc")
    if roc_auc is not None and roc_auc < 0.45:
        warnings.append("predictions look inverted; try 1 - score or --invert-scores")

    if np.nanmin(score_array) < 0 or np.nanmax(score_array) > 1:
        warnings.append("scores are outside [0, 1]")
    return warnings


def safe_metric(metric_fn, y_true, scores) -> float | None:
    try:
        return safe_float(metric_fn(y_true, scores))
    except Exception:
        return None


def safe_float(value) -> float:
    return float(value)
