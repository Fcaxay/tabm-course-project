"""
Implement the module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tabm_project.data import prepare_from_frame
from tabm_project.train import train_torch_model


def _smoke_data(tmp_path: Path):
    """
    Implement the internal helper for smoke data.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    rng = np.random.default_rng(0)
    n = 200
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "colour": rng.choice(["a", "b"], size=n),
            "target": (rng.random(size=n) > 0.5).astype(int),
        }
    )
    return prepare_from_frame(
        frame,
        "smoke",
        {"task_type": "binclass", "target_column": "target", "n_classes": 2},
        42,
        processed_dir=tmp_path / "processed",
        splits_dir=tmp_path / "splits",
        use_cache=False,
    )


def test_smoke_training_runs(tmp_path: Path) -> None:
    """
    Test smoke training runs.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    data = _smoke_data(tmp_path)
    dataset_cfg = {"max_epochs": 2, "batch_size": 32, "patience": 1}
    training_cfg = {
        "lr": 0.01,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "n_blocks": 1,
        "d_block": 16,
        "grad_clip": 1.0,
        "share_training_batches": True,
    }
    for model_name, k in [("mlp", 1), ("tabm", 2)]:
        result = train_torch_model(
            data,
            dataset_cfg,
            training_cfg,
            model_name=model_name,
            k=k,
            seed=0,
            device=torch.device("cpu"),
            eval_batch_size=64,
            save_checkpoint=False,
        )
        assert result.epochs_run is not None
        assert 1 <= result.epochs_run <= 2
        metrics = result.test_output["metrics"]
        assert metrics is not None
        assert np.isfinite(metrics["accuracy"])
        assert len(result.test_output["y_pred"]) == len(data.y_test)
