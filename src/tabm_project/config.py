"""
Configuration loading and path helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed configuration dictionary.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    return config


def dataset_config(config: dict[str, Any], dataset: str) -> dict[str, Any]:
    """
    Return one dataset configuration.

    Args:
        config: Full project configuration.
        dataset: Dataset name.

    Returns:
        The dataset-specific configuration dictionary.

    Raises:
        KeyError: Raised when the operation cannot proceed.
    """
    datasets = config.get("datasets", {})
    if dataset not in datasets:
        raise KeyError(
            f"Unknown dataset {dataset!r}; available: {sorted(datasets)}"
        )
    return dict(datasets[dataset])


def resolve_path(config: dict[str, Any], key: str, default: str) -> Path:
    """
    Resolve a path from the ``paths`` section relative to the cwd.

    Args:
        config: Configuration dictionary.
        key: Input parameter.
        default: Input parameter.

    Returns:
        Filesystem path.
    """
    paths = config.get("paths", {})
    return Path(paths.get(key, default))
