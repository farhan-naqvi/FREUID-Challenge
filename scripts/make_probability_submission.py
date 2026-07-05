from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from src.inference.predict_image_baseline import (
    DEFAULT_LABEL_MAPPING_PATH,
    DEFAULT_MODEL_PATH,
    predict_image_baseline,
)
from src.training.train_image_baseline import DEFAULT_CONFIG_PATH, load_config
from src.utils.paths import load_paths_config, resolve_path


DEFAULT_OUTPUT_PATH = "outputs/submissions/submission_probability.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and audit a probability-based FREUID submission.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--label-mapping-path", default=DEFAULT_LABEL_MAPPING_PATH)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--invert-scores", action="store_true")
    parser.add_argument(
        "--missing-strategy",
        choices=["train_prior", "validation_mean", "constant", "error"],
        default="train_prior",
    )
    parser.add_argument("--fallback-score", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true", default=True)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    output_path = resolve_path(args.output_path)
    config = load_config(resolve_path(args.config))
    fallback_score = resolve_fallback_score(
        data_dir=data_dir,
        strategy=args.missing_strategy,
        fallback_score=args.fallback_score,
    )

    if args.missing_strategy == "error":
        sample = pd.read_csv(data_dir / "sample_submission.csv")
        local_stems = {path.stem for path in (data_dir / "public_test").rglob("*.jpeg")}
        missing_count = int((~sample["id"].astype(str).isin(local_stems)).sum())
        if missing_count:
            raise SystemExit(f"Missing local images for {missing_count:,} sample rows; --missing-strategy error requested.")

    report = predict_image_baseline(
        data_dir=data_dir,
        model_path=resolve_path(args.model_path),
        output_path=output_path,
        label_mapping_path=resolve_path(args.label_mapping_path),
        batch_size=int(config.get("batch_size", 8)),
        num_workers=int(config.get("num_workers", 0)),
        score_mode="probability",
        invert_scores=args.invert_scores,
        fallback_score=fallback_score,
        overwrite=args.overwrite,
    )
    report["fallback_strategy"] = args.missing_strategy
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Sidecar report: {report_path}")
    print(f"Rows predicted from images: {report['predicted_rows']:,}")
    print(f"Rows filled by fallback: {report['fallback_rows']:,}")
    print(f"Fallback strategy: {args.missing_strategy}")
    print(f"Fallback score: {report['fallback_score']}")
    audit_submission(output_path, data_dir / "sample_submission.csv")


def resolve_fallback_score(data_dir: Path, strategy: str, fallback_score: float | None) -> float:
    if strategy == "constant":
        if fallback_score is None:
            raise SystemExit("--missing-strategy constant requires --fallback-score.")
        return validate_score(fallback_score)

    if strategy == "train_prior":
        labels = pd.read_csv(data_dir / "train_labels.csv", usecols=["label"])
        return validate_score(float(labels["label"].mean()))

    if strategy == "validation_mean":
        metrics_path = Path("outputs/image_baseline_metrics.json")
        if not metrics_path.exists():
            raise SystemExit("validation_mean requested, but outputs/image_baseline_metrics.json does not exist.")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        value = metrics.get("prediction_score_mean")
        if value is None:
            raise SystemExit("validation_mean requested, but prediction_score_mean is missing from metrics.")
        return validate_score(float(value))

    if strategy == "error":
        return 0.0

    raise ValueError(f"Unknown missing strategy: {strategy}")


def validate_score(value: float) -> float:
    if not 0 <= value <= 1:
        raise SystemExit(f"Fallback score must be in [0, 1], got {value}.")
    return float(value)


if __name__ == "__main__":
    main()
