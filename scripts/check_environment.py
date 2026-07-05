from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import get_data_dirs, get_project_root, load_paths_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local project environment.")
    parser.add_argument("--config", default="configs/paths.yaml", help="Path config file.")
    args = parser.parse_args()

    project_root = get_project_root()
    paths = load_paths_config(args.config)
    data_dirs = get_data_dirs(args.config)

    print(f"Python version: {sys.version.split()[0]}")
    print(f"Current working directory: {Path.cwd()}")
    print(f"Project root: {project_root}")
    print(f"Paths config: {project_root / args.config}")
    print()

    print("Configured paths:")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    print()

    print(f"data/raw exists: {data_dirs['raw_data_dir'].exists()}")
    print(f"data/extracted exists: {data_dirs['extracted_data_dir'].exists()}")
    print()

    print_disk_usage(project_root)
    print()

    print("Installed package versions:")
    for package, import_name in [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("torch", "torch"),
    ]:
        print(f"  {import_name}: {package_version(package)}")


def print_disk_usage(path: Path) -> None:
    try:
        usage = shutil.disk_usage(path)
    except OSError as exc:
        print(f"Disk usage: unavailable ({exc})")
        return

    print("Disk usage:")
    print(f"  total: {format_bytes(usage.total)}")
    print(f"  used:  {format_bytes(usage.used)}")
    print(f"  free:  {format_bytes(usage.free)}")


def package_version(distribution_name: str) -> str:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def format_bytes(value: int) -> str:
    size = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


if __name__ == "__main__":
    main()
