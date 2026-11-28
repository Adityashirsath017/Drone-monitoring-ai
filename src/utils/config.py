"""Configuration loading for Drone Monitoring AI.

Reads configs/config.yaml, overridden by configs/config.local.yaml when
present. All paths in the file are resolved relative to the project
root, so the project works from any working directory (NFR-06).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict:
    """Load configuration as a plain dict.

    Args:
        config_path: explicit YAML file. When None, prefers
            configs/config.local.yaml, then configs/config.yaml.
    Raises:
        FileNotFoundError: no configuration file exists.
        ValueError: the YAML is not a mapping.
    """
    if config_path is not None:
        path = Path(config_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        local = PROJECT_ROOT / "configs" / "config.local.yaml"
        path = local if local.exists() else PROJECT_ROOT / "configs" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"configuration file not found: {path}. "
            "Copy configs/config.yaml to configs/config.local.yaml and edit it."
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration file {path} must contain a mapping")
    data["_config_path"] = str(path)
    return data


def resolve_path(config: dict, *keys: str, default: str | None = None) -> Path:
    """Resolve a (possibly relative) configured path against the project root."""
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            if default is None:
                raise KeyError(f"missing configuration key: {'.'.join(keys)}")
            return (PROJECT_ROOT / default).resolve()
        value = value[key]
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def get(config: dict, *keys: str, default: Any = None) -> Any:
    """Nested dict lookup with a default."""
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value
