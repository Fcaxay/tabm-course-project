"""
Implement the module.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tabm_project.config import dataset_config, load_config, resolve_path


def test_load_config_and_dataset_config(tmp_path: Path) -> None:
    """
    Test load config and dataset config.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    path = tmp_path / "config.yaml"
    path.write_text(
        "paths:\n  results: custom-results\n"
        "datasets:\n  adult:\n    task_type: binclass\n"
        "    openml_id: 1590\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config["datasets"]["adult"]["openml_id"] == 1590
    assert dataset_config(config, "adult")["task_type"] == "binclass"
    assert resolve_path(config, "results", "results") == Path("custom-results")


def test_unknown_dataset_raises() -> None:
    """
    Test unknown dataset raises.
    """
    with pytest.raises(KeyError):
        dataset_config({"datasets": {}}, "missing")
