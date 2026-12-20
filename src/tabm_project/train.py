"""
Training loops for neural, tree and dummy baselines.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from tabm_project.data import PreparedData
from tabm_project.evaluate import predict_torch, validation_score
from tabm_project.metrics import (
    calculate_metrics,
    member_analysis_classification,
    member_analysis_regression,
)
from tabm_project.model import count_parameters, make_model
from tabm_project.utils import PeakMemoryTracker, seed_everything


@dataclass
class TrainResult:
    """
    Everything produced by one training run.
    """

    model: Any
    test_output: dict[str, Any]
    val_metrics: dict[str, float] | None
    best_epoch: int | None
    epochs_run: int | None
    n_params: int | None
    train_time_s: float
    history: list[dict[str, float]] = field(default_factory=list)
    peak_memory_mb: float | None = None
    member_analysis: dict[str, Any] | None = None
    n_iter: int | None = None


def _neural_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    *,
    task_type: str,
    k: int,
) -> torch.Tensor:
    """
    Average the loss over ensemble members exactly as in TabM's example.

    Args:
        output: Input parameter.
        target: Input parameter.
        task_type: Input parameter.
        k: Number of TabM ensemble members.

    Returns:
        Result of the operation.
    """
    if k > 1 or output.ndim == 3:
        batch, members, d_out = output.shape
        output = output.reshape(batch * members, d_out)
        target = target.repeat_interleave(members)
    if task_type == "regression":
        output = output.squeeze(-1)
        return functional.mse_loss(output, target)
    return functional.cross_entropy(output, target)


def train_torch_model(
    data: PreparedData,
    dataset_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    *,
    model_name: str,
    k: int,
    seed: int,
    device: torch.device,
    eval_batch_size: int,
    checkpoint_path: Path | None = None,
    save_checkpoint: bool = True,
) -> TrainResult:
    """
    Train MLP or TabM with validation-based early stopping.

    Args:
        data: Prepared dataset.
        dataset_cfg: Input parameter.
        training_cfg: Input parameter.
        model_name: Input parameter.
        k: Number of TabM ensemble members.
        seed: Random seed.
        device: Input parameter.
        eval_batch_size: Input parameter.
        checkpoint_path: Input parameter.
        save_checkpoint: Input parameter.

    Returns:
        Result of the operation.

    Raises:
        NotImplementedError: If the model type is unsupported.
        ValueError: If classification data lacks ``n_classes``.
    """
    seed_everything(seed)
    if data.task_type == "regression":
        d_out = 1
    else:
        if data.n_classes is None:
            raise ValueError("n_classes is required for classification")
        d_out = int(data.n_classes)
    model = make_model(
        model_name,
        n_num_features=data.n_num_features,
        cat_cardinalities=data.cat_cardinalities,
        d_out=d_out,
        n_blocks=int(training_cfg["n_blocks"]),
        d_block=int(training_cfg["d_block"]),
        dropout=float(training_cfg["dropout"]),
        k=k,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    x_num_train = torch.as_tensor(
        data.x_num_train, dtype=torch.float32, device=device
    )
    x_cat_train = (
        torch.as_tensor(data.x_cat_train, dtype=torch.int64, device=device)
        if data.x_cat_train is not None
        else None
    )
    y_train = torch.as_tensor(data.y_train, device=device)
    if data.task_type == "regression":
        y_train = (y_train.float() - data.label_mean) / data.label_std
    else:
        y_train = y_train.long()

    max_epochs = int(dataset_cfg["max_epochs"])
    batch_size = int(dataset_cfg["batch_size"])
    patience = int(dataset_cfg["patience"])
    grad_clip = training_cfg.get("grad_clip")
    share_batches = bool(training_cfg.get("share_training_batches", True))
    if not share_batches:
        raise NotImplementedError(
            "share_training_batches=False is not implemented in this project"
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    tracker = PeakMemoryTracker()
    tracker.reset_cuda(device)
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch: int | None = None
    remaining_patience = patience
    history: list[dict[str, float]] = []
    start = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        permutation = torch.randperm(len(y_train), generator=generator)
        if device.type == "cuda":
            permutation = permutation.to(device)
        loss_sum = 0.0
        seen = 0
        for batch_indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            x_num_batch = (
                x_num_train[batch_indices]
                if x_num_train.shape[1] > 0
                else None
            )
            x_cat_batch = (
                x_cat_train[batch_indices] if x_cat_train is not None else None
            )
            output = model(x_num_batch, x_cat_batch)
            loss = _neural_loss(
                output,
                y_train[batch_indices],
                task_type=data.task_type,
                k=k,
            )
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(grad_clip)
                )
            optimizer.step()
            batch_len = len(batch_indices)
            loss_sum += float(loss.detach().cpu()) * batch_len
            seen += batch_len
        train_loss = loss_sum / max(seen, 1)

        val_output = predict_torch(
            model,
            data,
            "val",
            device=device,
            batch_size=eval_batch_size,
            model_name=model_name,
            compute_metrics=False,
            collect_members=False,
        )
        score = validation_score(
            data.task_type,
            np.asarray(data.y_val),
            val_output["y_pred"],
            val_output["probabilities"],
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_score": score,
            }
        )
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            remaining_patience = patience
        else:
            remaining_patience -= 1
        if remaining_patience < 0:
            break
    train_time_s = time.perf_counter() - start

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
    if save_checkpoint and checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    val_output = predict_torch(
        model,
        data,
        "val",
        device=device,
        batch_size=eval_batch_size,
        model_name=model_name,
        compute_metrics=True,
        collect_members=False,
    )
    collect_members = model_name == "tabm" and k > 1
    predict_torch(
        model,
        data,
        "test",
        device=device,
        batch_size=eval_batch_size,
        model_name=model_name,
        compute_metrics=False,
        collect_members=False,
    )
    test_output = predict_torch(
        model,
        data,
        "test",
        device=device,
        batch_size=eval_batch_size,
        model_name=model_name,
        compute_metrics=True,
        measure_time=True,
        collect_members=collect_members,
    )
    member_analysis = None
    if collect_members and test_output["member_output"] is not None:
        if data.task_type == "regression":
            member_analysis = member_analysis_regression(
                np.asarray(data.y_test), test_output["member_output"]
            )
        else:
            member_analysis = member_analysis_classification(
                np.asarray(data.y_test), test_output["member_output"]
            )
    return TrainResult(
        model=model,
        test_output=test_output,
        val_metrics=val_output["metrics"],
        best_epoch=best_epoch,
        epochs_run=len(history),
        n_params=count_parameters(model),
        train_time_s=train_time_s,
        history=history,
        peak_memory_mb=tracker.peak_mb(device),
        member_analysis=member_analysis,
    )


def _tree_features(data: PreparedData, part: str) -> np.ndarray:
    """
    Build the feature matrix for tree models (numeric + one-hot
    categories).

    Args:
        data: Prepared dataset.
        part: Input parameter.

    Returns:
        Result of the operation.
    """
    parts = [np.asarray(getattr(data, f"x_num_{part}"), dtype=np.float32)]
    x_cat = getattr(data, f"x_cat_{part}")
    if x_cat is not None:
        for index, cardinality in enumerate(data.cat_cardinalities):
            parts.append(
                np.eye(cardinality, dtype=np.float32)[x_cat[:, index]]
            )
    return np.concatenate(parts, axis=1)


def _align_probs(
    probs: np.ndarray, classes: np.ndarray, n_classes: int
) -> np.ndarray:
    """
    Expand predicted probability columns to the full class range.

    Args:
        probs: Input parameter.
        classes: Input parameter.
        n_classes: Number of classes.

    Returns:
        Result of the operation.
    """
    if probs.shape[1] == n_classes:
        return probs
    aligned = np.zeros((len(probs), n_classes), dtype=np.float64)
    for column, class_value in enumerate(classes):
        class_index = int(class_value)
        if 0 <= class_index < n_classes:
            aligned[:, class_index] = probs[:, column]
    return aligned


def _predict_tree(
    model: Any,
    data: PreparedData,
    part: str,
    *,
    measure_time: bool = False,
) -> dict[str, Any]:
    """
    Predict with a fitted tree/dummy model.

    Args:
        model: Model name or model object.
        data: Prepared dataset.
        part: Input parameter.
        measure_time: Input parameter.

    Returns:
        Dictionary of results.

    Raises:
        ValueError: If a classification dataset lacks ``n_classes``.
    """
    features = _tree_features(data, part)
    y_true = np.asarray(getattr(data, f"y_{part}"))
    if measure_time:
        start = time.perf_counter()
    if data.task_type == "regression":
        y_pred = np.asarray(model.predict(features), dtype=np.float64)
        probabilities = None
    else:
        if data.n_classes is None:
            raise ValueError("n_classes is required for classification")
        raw_probs = np.asarray(model.predict_proba(features), dtype=np.float64)
        probabilities = _align_probs(
            raw_probs, model.classes_, int(data.n_classes)
        )
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        y_pred = probabilities.argmax(axis=1)
    elapsed = time.perf_counter() - start if measure_time else None
    metrics = calculate_metrics(
        data.task_type,
        y_true,
        y_pred,
        probabilities,
        data.n_classes,
    )
    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "probabilities": probabilities,
        "member_output": None,
        "inference_time_s": elapsed,
    }


def train_tree_model(
    data: PreparedData,
    model_cfg: dict[str, Any],
    *,
    seed: int,
) -> TrainResult:
    """
    Train a HistGradientBoosting baseline.

    Args:
        data: Prepared dataset.
        model_cfg: Input parameter.
        seed: Random seed.

    Returns:
        Result of the operation.
    """
    seed_everything(seed)
    x_train = _tree_features(data, "train")
    y_train = np.asarray(data.y_train)
    if data.task_type != "regression":
        y_train = y_train.astype(np.int64)
    else:
        y_train = y_train.astype(np.float64)

    params = {
        "max_iter": int(model_cfg.get("max_iter", 300)),
        "learning_rate": float(model_cfg.get("learning_rate", 0.1)),
        "max_leaf_nodes": int(model_cfg.get("max_leaf_nodes", 31)),
        "early_stopping": bool(model_cfg.get("early_stopping", True)),
        "random_state": seed,
    }
    if params["early_stopping"]:
        params["validation_fraction"] = float(
            model_cfg.get("validation_fraction", 0.1)
        )
        params["n_iter_no_change"] = int(model_cfg.get("n_iter_no_change", 16))
    if data.task_type == "regression":
        model: Any = HistGradientBoostingRegressor(**params)
    else:
        model = HistGradientBoostingClassifier(**params)

    tracker = PeakMemoryTracker()
    from sklearn.ensemble._hist_gradient_boosting import (
        gradient_boosting as hgb_module,
    )

    original_threads = hgb_module._openmp_effective_n_threads
    hgb_module._openmp_effective_n_threads = lambda *args, **kwargs: 1
    try:
        start = time.perf_counter()
        model.fit(x_train, y_train)
        train_time_s = time.perf_counter() - start
        val_output = _predict_tree(model, data, "val")
        _predict_tree(model, data, "test")
        test_output = _predict_tree(model, data, "test", measure_time=True)
    finally:
        hgb_module._openmp_effective_n_threads = original_threads
    return TrainResult(
        model=model,
        test_output=test_output,
        val_metrics=val_output["metrics"],
        best_epoch=None,
        epochs_run=None,
        n_params=None,
        train_time_s=train_time_s,
        peak_memory_mb=tracker.peak_mb(torch.device("cpu")),
        n_iter=int(getattr(model, "n_iter_", 0)),
    )


def train_dummy_model(data: PreparedData, *, seed: int) -> TrainResult:
    """
    Train a constant-prediction baseline.

    Args:
        data: Prepared dataset.
        seed: Random seed.

    Returns:
        Result of the operation.
    """
    seed_everything(seed)
    x_train = _tree_features(data, "train")
    y_train = np.asarray(data.y_train)
    if data.task_type == "regression":
        model: Any = DummyRegressor(strategy="mean")
        y_train = y_train.astype(np.float64)
    else:
        model = DummyClassifier(strategy="prior", random_state=seed)
        y_train = y_train.astype(np.int64)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    train_time_s = time.perf_counter() - start
    val_output = _predict_tree(model, data, "val")
    _predict_tree(model, data, "test")
    test_output = _predict_tree(model, data, "test", measure_time=True)
    return TrainResult(
        model=model,
        test_output=test_output,
        val_metrics=val_output["metrics"],
        best_epoch=None,
        epochs_run=None,
        n_params=None,
        train_time_s=train_time_s,
    )
