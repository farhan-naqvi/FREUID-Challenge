from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.freuid_discovery import print_freuid_summary
from src.utils.paths import load_paths_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and validate the extracted FREUID dataset.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--full-validate", action="store_true")
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    print_freuid_summary(data_dir, full_validate=args.full_validate)


if __name__ == "__main__":
    main()
