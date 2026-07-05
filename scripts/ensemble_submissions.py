from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from src.utils.paths import load_paths_config, resolve_path

DEFAULT_OUTPUT = "outputs/submissions/submission_ensemble.csv"
EPS = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(description="Create local FREUID ensemble submissions without Kaggle submit.")
    parser.add_argument("submissions", nargs="+")
    parser.add_argument(
        "--method",
        choices=["probability_mean", "logit_mean", "weighted_probability_mean", "weighted_logit_mean", "rank"],
        default="probability_mean",
    )
    parser.add_argument("--weights", default=None, help="Comma-separated weights for weighted methods.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    submission_paths = [resolve_path(path) for path in args.submissions]
    weights = parse_weights(args.weights, len(submission_paths)) if args.method.startswith("weighted") else None
    output_path = resolve_path(args.output_path)
    ensemble_submissions(submission_paths, output_path, method=args.method, weights=weights)
    audit_submission(output_path, load_paths_config()["extracted_data_dir"] / "sample_submission.csv")


def ensemble_submissions(submission_paths: list[Path], output_path: Path, method: str, weights: list[float] | None = None) -> Path:
    if len(submission_paths) < 2:
        raise ValueError("Provide at least two submission CSVs.")
    frames = [pd.read_csv(path) for path in submission_paths]
    reference_ids = frames[0]["id"]
    for path, frame in zip(submission_paths, frames, strict=True):
        if list(frame.columns) != ["id", "label"]:
            raise ValueError(f"{path} must have exactly id,label columns.")
        if not frame["id"].equals(reference_ids):
            raise ValueError(f"{path} id order does not match.")
    scores = np.column_stack([pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=float) for frame in frames])
    scores = np.clip(scores, EPS, 1.0 - EPS)

    if method == "probability_mean":
        ensembled = scores.mean(axis=1)
    elif method == "weighted_probability_mean":
        ensembled = scores @ normalized_weights(weights, scores.shape[1])
    elif method == "logit_mean":
        ensembled = sigmoid(logit(scores).mean(axis=1))
    elif method == "weighted_logit_mean":
        ensembled = sigmoid(logit(scores) @ normalized_weights(weights, scores.shape[1]))
    elif method == "rank":
        ranks = np.column_stack([pd.Series(scores[:, idx]).rank(method="average", pct=True).to_numpy() for idx in range(scores.shape[1])])
        ensembled = ranks.mean(axis=1)
    else:
        raise ValueError(method)

    output = pd.DataFrame({"id": reference_ids, "label": np.clip(ensembled, EPS, 1.0 - EPS)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote ensemble submission: {output_path}", flush=True)
    return output_path


def parse_weights(raw: str | None, expected_count: int) -> list[float]:
    if raw is None:
        raise ValueError("--weights is required for weighted methods.")
    weights = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if len(weights) != expected_count:
        raise ValueError(f"Expected {expected_count} weights, got {len(weights)}.")
    return weights


def normalized_weights(weights: list[float] | None, expected_count: int) -> np.ndarray:
    if weights is None:
        raise ValueError("weights are required")
    array = np.asarray(weights, dtype=float)
    if len(array) != expected_count:
        raise ValueError(f"Expected {expected_count} weights, got {len(array)}")
    if array.sum() <= 0:
        raise ValueError("Weights must sum to a positive value.")
    return array / array.sum()


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, EPS, 1.0 - EPS)
    return np.log(values / (1.0 - values))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


if __name__ == "__main__":
    main()
