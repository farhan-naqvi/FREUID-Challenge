from __future__ import annotations

from pathlib import Path

import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = get_project_root()


def load_paths_config(config_path: str | Path = "configs/paths.yaml") -> dict[str, Path]:
    resolved_config_path = resolve_path(config_path)
    if not resolved_config_path.exists():
        raise FileNotFoundError(f"Paths config not found: {resolved_config_path}")

    with resolved_config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    if not isinstance(raw_config, dict):
        raise ValueError(f"Paths config must be a mapping: {resolved_config_path}")

    return {key: resolve_path(value) for key, value in raw_config.items()}


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    base = Path(root) if root is not None else get_project_root()
    if not base.is_absolute():
        base = get_project_root() / base
    return (base / candidate).resolve()


def ensure_dir(path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def ensure_parent_dir(path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def get_data_dirs(config_path: str | Path = "configs/paths.yaml") -> dict[str, Path]:
    paths = load_paths_config(config_path)
    required_keys = ["raw_data_dir", "extracted_data_dir"]
    missing = [key for key in required_keys if key not in paths]
    if missing:
        raise KeyError(f"Missing data path config keys: {', '.join(missing)}")
    return {key: paths[key] for key in required_keys}
