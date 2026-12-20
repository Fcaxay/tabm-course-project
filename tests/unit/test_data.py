"""
Implement the module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tabm_project.data import prepare_from_frame


def _frame(seed: int = 0) -> pd.DataFrame:
    """
    Implement the internal helper for frame.

    Args:
        seed: Random seed.

    Returns:
        Result of the operation.
    """
    rng = np.random.default_rng(seed)
    n = 120
    return pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.integers(0, 5, size=n),
            "colour": rng.choice(["red", "green", "blue"], size=n),
            "flag": rng.choice([True, False], size=n),
            "target": (np.arange(n) % 2).astype(str),
        }
    )


def _config() -> dict:
    """
    Implement the internal helper for config.

    Returns:
        Dictionary of results.
    """
    return {"task_type": "binclass", "target_column": "target", "n_classes": 2}


def test_split_has_no_overlap_and_expected_sizes(tmp_path: Path) -> None:
    """
    Test split has no overlap and expected sizes.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    data = prepare_from_frame(
        _frame(),
        "synthetic",
        _config(),
        42,
        processed_dir=tmp_path / "processed",
        splits_dir=tmp_path / "splits",
        use_cache=False,
    )
    total = len(data.x_num_train) + len(data.x_num_val) + len(data.x_num_test)
    assert total == 120
    assert len(data.x_num_train) == 76
    assert len(data.x_num_val) == 20
    assert len(data.x_num_test) == 24
    split = np.load(tmp_path / "splits" / "synthetic_seed42.npz")
    train = set(split["train"].tolist())
    val = set(split["val"].tolist())
    test = set(split["test"].tolist())
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert np.isfinite(data.x_num_train).all()
    assert data.x_cat_train is not None
    assert data.cat_cardinalities == [4, 3]


def test_preprocessing_does_not_use_validation_or_test_features(
    tmp_path: Path,
) -> None:
    """
    Test preprocessing does not use validation or test features.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    first = prepare_from_frame(
        _frame(),
        "synthetic",
        _config(),
        42,
        processed_dir=tmp_path / "processed-a",
        splits_dir=tmp_path / "splits",
        use_cache=False,
    )
    split = np.load(tmp_path / "splits" / "synthetic_seed42.npz")
    train_indices = set(split["train"].tolist())

    changed = _frame()
    mask = np.array(
        [index not in train_indices for index in range(len(changed))]
    )
    changed.loc[mask, "x1"] = changed.loc[mask, "x1"] + 1000.0
    changed.loc[mask, "x2"] = changed.loc[mask, "x2"] + 100
    second = prepare_from_frame(
        changed,
        "synthetic",
        _config(),
        42,
        processed_dir=tmp_path / "processed-b",
        splits_dir=tmp_path / "splits",
        use_cache=False,
    )
    assert np.allclose(first.x_num_train, second.x_num_train)


def test_adult_like_labels_are_normalised(tmp_path: Path) -> None:
    """
    Test adult like labels are normalised.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    frame = _frame()
    frame["target"] = np.where(
        np.arange(len(frame)) % 2 == 0, "<=50K.", ">50K."
    )
    data = prepare_from_frame(
        frame,
        "adult_like",
        _config(),
        42,
        processed_dir=tmp_path / "processed",
        splits_dir=tmp_path / "splits",
        use_cache=False,
    )
    assert set(np.unique(data.y_train).tolist()) <= {0, 1}
