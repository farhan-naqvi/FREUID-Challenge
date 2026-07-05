from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_submission import audit_submission
from src.inference.predict_strong_image_model import DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_PATH, predict_strong_image_model
from src.training.train_strong_image_model import DEFAULT_CONFIG_PATH, load_config
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a probability submission from the strong FREUID image model.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None, help="Accepted for CLI symmetry; checkpoint image_size is used.")
    parser.add_argument("--model-name", default=None, help="Accepted for CLI symmetry; checkpoint model_name is used.")
    parser.add_argument(
        "--missing-strategy",
        choices=["train_prior", "validation_mean", "constant", "error"],
        default=None,
    )
    parser.add_argument("--fallback-score", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-n", type=int, default=5)
    parser.add_argument("--tta-mode", choices=["safe"], default="safe")
    parser.add_argument("--invert-scores", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else project_paths["extracted_data_dir"]
    config = load_config(resolve_path(args.config))
    output_path = resolve_path(args.output_path)
    try:
        predict_strong_image_model(
            data_dir=data_dir,
            model_path=resolve_path(args.model_path),
            output_path=output_path,
            batch_size=int(args.batch_size or config.get("batch_size", 4)),
            num_workers=int(config.get("num_workers", 0)),
            missing_strategy=str(args.missing_strategy or config.get("missing_strategy", "train_prior")),
            fallback_score=args.fallback_score,
            invert_scores=args.invert_scores,
            temperature=args.temperature,
            tta=args.tta,
            tta_n=args.tta_n,
            tta_mode=args.tta_mode,
            overwrite=args.overwrite,
        )
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
    audit_submission(output_path, data_dir / "sample_submission.csv")


if __name__ == "__main__":
    main()
