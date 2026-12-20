"""
High-level experiment runner with persistent, traceable artifacts.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from tabm_project.data import PreparedData, prepare_dataset
from tabm_project.train import (
    train_dummy_model,
    train_torch_model,
    train_tree_model,
)
from tabm_project.utils import resolve_device, write_json


def version_info() -> dict[str, str | None]:
    """
    Collect installed package versions used in an experiment.

    Returns:
        Dictionary of results.
    """
    packages = [
        "torch",
        "tabm",
        "rtdl_num_embeddings",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def git_commit() -> str | None:
    """
    Return the current git commit if the project is a git repository.

    Returns:
        Result of the operation.
    """
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except Exception:
        return None


def run_id(model_name: str, k: int, seed: int) -> str:
    """
    Deterministic name for one run.

    Args:
        model_name: Input parameter.
        k: Number of TabM ensemble members.
        seed: Random seed.

    Returns:
        String result.
    """
    if model_name == "tabm":
        return f"tabm_k{k}_s{seed}"
    return f"{model_name}_s{seed}"


def _save_predictions(
    path: Path,
    data: PreparedData,
    test_output: dict[str, Any],
    *,
    model_name: str,
    k: int,
    save_member_predictions_k: int,
) -> None:
    """
    Implement the internal helper for save predictions.

    Args:
        path: Filesystem path.
        data: Prepared dataset.
        test_output: Input parameter.
        model_name: Input parameter.
        k: Number of TabM ensemble members.
        save_member_predictions_k: Input parameter.
    """
    payload: dict[str, np.ndarray] = {
        "y_test": np.asarray(data.y_test),
        "y_pred": np.asarray(test_output["y_pred"]),
    }
    if test_output["probabilities"] is not None:
        payload["probabilities"] = np.asarray(test_output["probabilities"])
    np.savez_compressed(path, **payload)  # type: ignore[arg-type]

    members = test_output["member_output"]
    if (
        model_name == "tabm"
        and k >= save_member_predictions_k
        and members is not None
    ):
        member_path = path.with_name("member_preds.npz")
        key = (
            "member_predictions"
            if data.task_type == "regression"
            else "member_probabilities"
        )
        np.savez_compressed(
            member_path,
            y_test=np.asarray(data.y_test),
            **{key: np.asarray(members)},  # type: ignore[arg-type]
        )


def run_experiment(
    config: dict[str, Any],
    dataset_name: str,
    model_name: str,
    *,
    k: int = 1,
    seed: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """
    Run one configuration and persist all evidence.

    Args:
        config: Configuration dictionary.
        dataset_name: Input parameter.
        model_name: Input parameter.
        k: Number of TabM ensemble members.
        seed: Random seed.
        force: Input parameter.

    Returns:
        Dictionary of results.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    paths = config.get("paths", {})
    results_root = Path(paths.get("results", "results"))
    artifacts_root = Path(paths.get("artifacts", "artifacts"))
    run_name = run_id(model_name, k, seed)
    run_dir = results_root / "raw" / dataset_name / run_name
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and not force:
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    data = prepare_dataset(dataset_name, config)
    dataset_cfg = dict(config["datasets"][dataset_name])
    training_cfg = dict(config.get("training", {}))
    device = resolve_device(str(config.get("device", "auto")))
    if device.type == "cpu":
        torch.set_num_threads(int(config.get("num_threads", 4)))

    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = artifacts_root / dataset_name / run_name
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint = bool(config.get("run", {}).get("save_checkpoint", True))
    checkpoint_path = artifacts_dir / "best_model.pt"
    eval_batch_size = int(config.get("run", {}).get("eval_batch_size", 8192))

    if model_name in {"mlp", "tabm"}:
        result = train_torch_model(
            data,
            dataset_cfg,
            training_cfg,
            model_name=model_name,
            k=k,
            seed=seed,
            device=device,
            eval_batch_size=eval_batch_size,
            checkpoint_path=checkpoint_path,
            save_checkpoint=save_checkpoint,
        )
    elif model_name == "hgb":
        result = train_tree_model(
            data,
            dict(config.get("models", {}).get("hgb", {})),
            seed=seed,
        )
        if save_checkpoint:
            joblib.dump(result.model, artifacts_dir / "best_model.joblib")
    elif model_name == "dummy":
        result = train_dummy_model(data, seed=seed)
        if save_checkpoint:
            joblib.dump(result.model, artifacts_dir / "best_model.joblib")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    inference_time_s = result.test_output.get("inference_time_s")
    inference_time_per_sample_ms = (
        float(inference_time_s) / len(data.y_test) * 1000.0
        if inference_time_s is not None
        else None
    )
    n_test = len(data.y_test)
    metrics_payload: dict[str, Any] = {
        "dataset": dataset_name,
        "model": model_name,
        "k": k,
        "seed": seed,
        "run_id": run_name,
        "task_type": data.task_type,
        "n_classes": data.n_classes,
        "n_num_features": data.n_num_features,
        "cat_cardinalities": data.cat_cardinalities,
        "label_mean": data.label_mean,
        "label_std": data.label_std,
        "split_seed": data.split_seed,
        "n_train": int(len(data.y_train)),
        "n_val": int(len(data.y_val)),
        "n_test": n_test,
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "n_iter": result.n_iter,
        "n_params": result.n_params,
        "train_time_s": result.train_time_s,
        "inference_time_s": inference_time_s,
        "inference_time_per_sample_ms": inference_time_per_sample_ms,
        "peak_memory_mb": result.peak_memory_mb,
        "val_metrics": result.val_metrics,
        "test_metrics": result.test_output["metrics"],
        "member_analysis": result.member_analysis,
        "history": result.history,
        "device": str(device),
        "source": data.source,
    }
    write_json(metrics_path, metrics_payload)
    write_json(
        run_dir / "config.json",
        {
            "config": config,
            "run": {
                "dataset": dataset_name,
                "model": model_name,
                "k": k,
                "seed": seed,
                "run_id": run_name,
            },
        },
    )
    write_json(
        run_dir / "run_info.json",
        {
            "timestamp": datetime.now().astimezone().isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "versions": version_info(),
            "git_commit": git_commit(),
        },
    )
    _save_predictions(
        run_dir / "predictions.npz",
        data,
        result.test_output,
        model_name=model_name,
        k=k,
        save_member_predictions_k=int(
            config.get("run", {}).get("save_member_predictions_k", 16)
        ),
    )
    return metrics_payload
