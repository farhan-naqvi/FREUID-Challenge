from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.predict_image_baseline import (
    DEFAULT_LABEL_MAPPING_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_PATH,
    predict_image_baseline,
)
from src.training.train_image_baseline import DEFAULT_CONFIG_PATH, load_config
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FREUID image baseline predictions.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--label-mapping-path", default=DEFAULT_LABEL_MAPPING_PATH)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--score-mode", choices=["probability", "hard_label"], default="probability")
    parser.add_argument("--invert-scores", action="store_true")
    parser.add_argument("--fallback-score", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else project_paths["extracted_data_dir"]
    config = load_config(resolve_path(args.config))
    try:
        predict_image_baseline(
            data_dir=data_dir,
            model_path=resolve_path(args.model_path),
            output_path=resolve_path(args.output_path or DEFAULT_OUTPUT_PATH),
            label_mapping_path=resolve_path(args.label_mapping_path),
            batch_size=int(config.get("batch_size", 8)),
            num_workers=int(config.get("num_workers", 0)),
            score_mode=args.score_mode,
            invert_scores=args.invert_scores,
            fallback_score=args.fallback_score,
            overwrite=args.overwrite or args.output_path is not None,
        )
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
