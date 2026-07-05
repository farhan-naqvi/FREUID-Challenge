from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_discovery import discover_dataset, print_discovery_summary
from src.inference.predict_baseline import predict_baseline
from src.training.train_baseline import train_baseline
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FREUID baseline training and prediction.")
    parser.add_argument("--data-dir", default=None, help="Extracted data directory. Defaults to configs/paths.yaml.")
    parser.add_argument("--model-path", default="outputs/models/baseline_image_logreg.joblib")
    parser.add_argument("--metrics-path", default="outputs/baseline_metrics.json")
    parser.add_argument("--submission-path", default="outputs/submissions/submission_baseline.csv")
    parser.add_argument("--image-size", type=int, default=32, help="Resize images to image-size x image-size.")
    parser.add_argument("--max-train-samples", type=int, default=5000, help="Cap training rows for a fast baseline.")
    parser.add_argument("--batch-size", type=int, default=512, help="Prediction batch size.")
    parser.add_argument("--discover-only", action="store_true", help="Only print dataset discovery summary.")
    parser.add_argument("--skip-predict", action="store_true", help="Train but do not generate a submission.")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    model_path = resolve_path(args.model_path)
    metrics_path = resolve_path(args.metrics_path)
    submission_path = resolve_path(args.submission_path)

    info = discover_dataset(data_dir)
    print_discovery_summary(info)
    if args.discover_only:
        return

    try:
        metrics = train_baseline(
            data_dir=data_dir,
            model_path=model_path,
            metrics_path=metrics_path,
            image_size=args.image_size,
            max_train_samples=args.max_train_samples,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Baseline training failed: {exc}") from exc
    print()
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation macro F1: {metrics['macro_f1']:.4f}")

    if args.skip_predict:
        return

    try:
        written_path = predict_baseline(
            data_dir=data_dir,
            model_path=model_path,
            submission_path=submission_path,
            batch_size=args.batch_size,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Baseline prediction failed: {exc}") from exc
    print(f"Saved submission: {written_path}")


if __name__ == "__main__":
    main()
