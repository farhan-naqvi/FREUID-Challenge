from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.submission import generate_submission
from src.utils.paths import ensure_parent_dir, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a baseline submission.csv.")
    parser.add_argument("--config", default=Path("configs/baseline.json"), type=Path)
    args = parser.parse_args()

    config = json.loads(resolve_path(args.config).read_text())
    generate_submission(
        data_dir=resolve_path(config["data_dir"]),
        model_path=resolve_path(config["model_path"]),
        submission_path=ensure_parent_dir(config["submission_path"]),
        image_columns=config["csv_image_columns"],
        id_columns=config["id_columns"],
        prediction_column=config["prediction_column"],
    )


if __name__ == "__main__":
    main()
