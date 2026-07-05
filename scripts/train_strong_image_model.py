from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train_strong_image_model import DEFAULT_CONFIG_PATH, load_config, train_strong_image_model
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a stronger GPU-capable FREUID image probability model.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--sample-mode", choices=["random", "stratified", "head"], default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--head-learning-rate", type=float, default=None)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None)
    parser.add_argument("--scheduler", choices=["cosine", "none"], default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--augment-mode", choices=["safe", "recapture", "strong_recapture"], default=None)
    parser.add_argument("--val-mode", choices=["random", "leave_one_type_out", "type_holdout"], default=None)
    parser.add_argument("--holdout-type", default=None)
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    project_paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else project_paths["extracted_data_dir"]
    config = load_config(resolve_path(args.config))
    train_strong_image_model(
        data_dir=data_dir,
        config=config,
        sample_size=args.sample_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        model_name=args.model_name,
        sample_mode=args.sample_mode,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        head_learning_rate=args.head_learning_rate,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        scheduler_name=args.scheduler,
        warmup_epochs=args.warmup_epochs,
        augment_mode=args.augment_mode,
        val_mode=args.val_mode,
        holdout_type=args.holdout_type,
        resume_from=resolve_path(args.resume_from) if args.resume_from else None,
    )


if __name__ == "__main__":
    main()
