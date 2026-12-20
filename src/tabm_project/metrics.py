"""
Metric definitions and member-analysis helpers.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_ece(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, float]]]:
    """
    Compute expected calibration error and reliability bins.

    Args:
        y_true: Integer labels.
        probabilities: Per-sample class probabilities, shape
        ``(n, n_classes)``.
        n_bins: Number of equal-width confidence bins.

    Returns:
        A tuple of ECE and reliability bins.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "low": float(low),
                    "high": float(high),
                    "count": 0.0,
                    "accuracy": float("nan"),
                    "confidence": float("nan"),
                }
            )
            continue
        accuracy = float(correct[mask].mean())
        confidence = float(confidences[mask].mean())
        ece += (count / len(y_true)) * abs(accuracy - confidence)
        bins.append(
            {
                "low": float(low),
                "high": float(high),
                "count": float(count),
                "accuracy": accuracy,
                "confidence": confidence,
            }
        )
    return float(ece), bins


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, n_classes: int
) -> dict[str, float]:
    """
    Compute classification metrics.

    Args:
        y_true: Integer labels.
        probabilities: Class probabilities, shape ``(n, n_classes)``.
        n_classes: Number of classes.

    Returns:
        Metric values.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    if len(np.unique(y_true)) < n_classes:
        roc_auc = float("nan")
    else:
        if n_classes == 2:
            roc_auc = float(roc_auc_score(y_true, probabilities[:, 1]))
        else:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    probabilities,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(n_classes)),
                )
            )
    ece, _ = compute_ece(y_true, probabilities)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "roc_auc": roc_auc,
        "log_loss": float(
            log_loss(y_true, probabilities, labels=list(range(n_classes)))
        ),
        "ece_15": ece,
    }


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """
    Compute regression metrics.

    Args:
        y_true: True targets.
        y_pred: Predicted targets.

    Returns:
        RMSE, MAE and R2.
    """
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def calculate_metrics(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None,
    n_classes: int | None,
) -> dict[str, float]:
    """
    Dispatch to classification or regression metrics.

    Args:
        task_type: Input parameter.
        y_true: Ground-truth labels or targets.
        y_pred: Input parameter.
        probabilities: Per-sample class probabilities.
        n_classes: Number of classes.

    Returns:
        Dictionary of results.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    if task_type == "regression":
        return regression_metrics(y_true, y_pred)
    if probabilities is None or n_classes is None:
        raise ValueError(
            "Classification metrics require probabilities and n_classes"
        )
    return classification_metrics(y_true, probabilities, n_classes)


def selection_score(task_type: str, metrics: dict[str, float]) -> float:
    """
    Score used for validation-based early stopping (higher is better).

    Args:
        task_type: Input parameter.
        metrics: Metrics dictionary.

    Returns:
        Computed numeric value.
    """
    if task_type == "regression":
        return -metrics["rmse"]
    if task_type == "binclass":
        return metrics["roc_auc"]
    return metrics["accuracy"]


def member_analysis_classification(
    y_true: np.ndarray, member_probabilities: np.ndarray
) -> dict[str, Any]:
    """
    Summarize member behaviours for a TabM ensemble.

    Args:
        y_true: Integer labels.
        member_probabilities: Shape ``(n, k, n_classes)``.

    Returns:
        Per-member metrics, disagreement and error correlation.
    """
    from sklearn.metrics import accuracy_score, f1_score

    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(member_probabilities, dtype=np.float64)
    n, k, _ = probs.shape
    member_accuracy = []
    member_macro_f1 = []
    for member in range(k):
        predictions = probs[:, member, :].argmax(axis=1)
        member_accuracy.append(float(accuracy_score(y_true, predictions)))
        member_macro_f1.append(
            float(f1_score(y_true, predictions, average="macro"))
        )
    ensemble_probs = probs.mean(axis=1)
    ensemble_pred = ensemble_probs.argmax(axis=1)
    correct = np.stack(
        [probs[:, member, :].argmax(axis=1) == y_true for member in range(k)],
        axis=1,
    )
    if k > 1:
        corr = np.corrcoef(correct.astype(float), rowvar=False)
        off_diagonal = corr[~np.eye(k, dtype=bool)]
        mean_corr = float(np.nanmean(off_diagonal))
        pairwise = []
        for first in range(k):
            for second in range(first + 1, k):
                first_pred = probs[:, first, :].argmax(axis=1)
                second_pred = probs[:, second, :].argmax(axis=1)
                pairwise.append(float((first_pred != second_pred).mean()))
        mean_disagreement = float(np.mean(pairwise))
    else:
        mean_corr = float("nan")
        mean_disagreement = 0.0
    variance = float(np.mean(np.var(probs, axis=1)))
    return {
        "member_accuracy_mean": float(np.mean(member_accuracy)),
        "member_accuracy_std": (
            float(np.std(member_accuracy, ddof=1)) if k > 1 else 0.0
        ),
        "member_macro_f1_mean": float(np.mean(member_macro_f1)),
        "member_macro_f1_std": (
            float(np.std(member_macro_f1, ddof=1)) if k > 1 else 0.0
        ),
        "ensemble_accuracy": float(accuracy_score(y_true, ensemble_pred)),
        "ensemble_macro_f1": float(
            f1_score(y_true, ensemble_pred, average="macro")
        ),
        "mean_pairwise_error_correlation": mean_corr,
        "mean_pairwise_disagreement": mean_disagreement,
        "mean_probability_variance": variance,
    }


def member_analysis_regression(
    y_true: np.ndarray, member_predictions: np.ndarray
) -> dict[str, Any]:
    """
    Summarize member behaviours for regression.

    Args:
        y_true: True targets.
        member_predictions: Shape ``(n, k)``.

    Returns:
        Per-member RMSE, residual correlation and prediction std.
    """
    from sklearn.metrics import mean_squared_error

    y_true = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(member_predictions, dtype=np.float64)
    n, k = preds.shape
    member_rmse = []
    residuals = []
    for member in range(k):
        member_pred = preds[:, member]
        member_rmse.append(
            float(np.sqrt(mean_squared_error(y_true, member_pred)))
        )
        residuals.append(member_pred - y_true)
    residuals_array = np.stack(residuals, axis=1)
    if k > 1:
        corr = np.corrcoef(residuals_array, rowvar=False)
        mean_corr = float(np.nanmean(corr[~np.eye(k, dtype=bool)]))
        mean_std = float(preds.std(axis=1).mean())
    else:
        mean_corr = float("nan")
        mean_std = 0.0
    ensemble_pred = preds.mean(axis=1)
    ensemble_rmse = float(np.sqrt(mean_squared_error(y_true, ensemble_pred)))
    return {
        "member_rmse_mean": float(np.mean(member_rmse)),
        "member_rmse_std": (
            float(np.std(member_rmse, ddof=1)) if k > 1 else 0.0
        ),
        "ensemble_rmse": ensemble_rmse,
        "mean_pairwise_residual_correlation": mean_corr,
        "mean_member_prediction_std": mean_std,
    }
