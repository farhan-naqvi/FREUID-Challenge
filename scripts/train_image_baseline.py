from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train_image_baseline import DEFAULT_CONFIG_PATH, load_config, train_image_baseline
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the FREUID PyTorch image baseline.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    project_paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else project_paths["extracted_data_dir"]
    config = load_config(resolve_path(args.config))
    train_image_baseline(
        data_dir=data_dir,
        config=config,
        debug=args.debug,
        sample_size=args.sample_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
