"""
Prediction and evaluation helpers.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

from tabm_project.data import PreparedData
from tabm_project.metrics import calculate_metrics
from tabm_project.utils import sync_if_cuda


@torch.inference_mode()
def predict_torch(
    model: torch.nn.Module,
    data: PreparedData,
    part: str,
    *,
    device: torch.device,
    batch_size: int,
    model_name: str,
    compute_metrics: bool = True,
    measure_time: bool = False,
    collect_members: bool = True,
) -> dict[str, Any]:
    """
    Run batched inference for one split.

    Args:
        model: Trained torch model.
        data: Prepared dataset.
        part: ``train``, ``val`` or ``test``.
        device: Target device.
        batch_size: Evaluation batch size.
        model_name: Model family (``tabm`` or ``mlp``).
        compute_metrics: Whether to compute the full metric dictionary.
        measure_time: Whether to time the forward passes.
        collect_members: Whether to keep per-member outputs.

    Returns:
        Predictions, optional member predictions, metrics and timing.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    model.eval()
    x_num_array = getattr(data, f"x_num_{part}")
    x_cat_array = getattr(data, f"x_cat_{part}")
    y_true = np.asarray(getattr(data, f"y_{part}"))
    x_num_tensor = torch.as_tensor(
        x_num_array, dtype=torch.float32, device=device
    )
    x_cat_tensor = (
        torch.as_tensor(x_cat_array, dtype=torch.int64, device=device)
        if x_cat_array is not None
        else None
    )
    num = len(y_true)
    probabilities_list: list[np.ndarray] = []
    predictions_list: list[np.ndarray] = []
    member_list: list[np.ndarray] = []

    if measure_time:
        sync_if_cuda(device)
        start = time.perf_counter()
    for index in range(0, num, batch_size):
        end = min(index + batch_size, num)
        x_num_batch = (
            x_num_tensor[index:end] if x_num_tensor.shape[1] > 0 else None
        )
        x_cat_batch = (
            x_cat_tensor[index:end] if x_cat_tensor is not None else None
        )
        output = model(x_num_batch, x_cat_batch)
        if data.task_type == "regression":
            if model_name == "tabm":
                member = output.squeeze(-1)
                if collect_members:
                    member_original = member * data.label_std + data.label_mean
                    predictions_list.append(
                        member_original.mean(dim=1).cpu().numpy()
                    )
                    member_list.append(member_original.cpu().numpy())
                else:
                    prediction = (
                        member.mean(dim=1) * data.label_std + data.label_mean
                    )
                    predictions_list.append(prediction.cpu().numpy())
            else:
                prediction = (
                    output.squeeze(-1) * data.label_std + data.label_mean
                )
                predictions_list.append(prediction.cpu().numpy())
        else:
            if model_name == "tabm":
                member_probs = torch.softmax(output.float(), dim=-1)
                probabilities_list.append(
                    member_probs.mean(dim=1).cpu().numpy()
                )
                if collect_members:
                    member_list.append(member_probs.cpu().numpy())
            else:
                probs = torch.softmax(output.float(), dim=-1)
                probabilities_list.append(probs.cpu().numpy())
    elapsed = None
    if measure_time:
        sync_if_cuda(device)
        elapsed = time.perf_counter() - start

    if data.task_type == "regression":
        y_pred = np.concatenate(predictions_list)
        member_output = np.concatenate(member_list) if member_list else None
        probabilities = None
    else:
        probabilities = (
            np.concatenate(probabilities_list) if probabilities_list else None
        )
        if probabilities is None:
            raise ValueError("No classification probabilities were produced")
        probabilities = probabilities.astype(np.float64)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        y_pred = probabilities.argmax(axis=1)
        member_output = np.concatenate(member_list) if member_list else None
        if member_output is not None:
            member_output = member_output.astype(np.float64)
            member_output /= member_output.sum(axis=-1, keepdims=True)

    metrics = None
    if compute_metrics:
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
        "member_output": member_output,
        "inference_time_s": elapsed,
    }


def validation_score(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None,
) -> float:
    """
    Compute the validation score used for early stopping (higher is
    better).

    Args:
        task_type: Input parameter.
        y_true: Ground-truth labels or targets.
        y_pred: Input parameter.
        probabilities: Per-sample class probabilities.

    Returns:
        Computed numeric value.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    if task_type == "regression":
        return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if probabilities is None:
        raise ValueError("Classification validation requires probabilities")
    if task_type == "binclass":
        if len(np.unique(y_true)) < 2:
            return float(accuracy_score(y_true, y_pred))
        score = float(roc_auc_score(y_true, probabilities[:, 1]))
        if np.isfinite(score):
            return score
        return float(accuracy_score(y_true, y_pred))
    return float(accuracy_score(y_true, y_pred))


def is_neural_model(model_name: str) -> bool:
    """
    Whether the model is implemented in PyTorch.

    Args:
        model_name: Input parameter.

    Returns:
        Whether the condition is true.
    """
    return model_name in {"mlp", "tabm"}
