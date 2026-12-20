"""
Implement the module.
"""

from __future__ import annotations

import numpy as np

from tabm_project.metrics import (
    calculate_metrics,
    classification_metrics,
    regression_metrics,
)


def test_perfect_classification_metrics() -> None:
    """
    Test perfect classification metrics.
    """
    y_true = np.array([0, 1, 1, 0])
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    metrics = classification_metrics(y_true, probabilities, 2)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["log_loss"] > 0.0
    assert metrics["ece_15"] == 0.0


def test_perfect_regression_metrics() -> None:
    """
    Test perfect regression metrics.
    """
    y_true = np.array([1.0, 2.0, 3.0])
    metrics = regression_metrics(y_true, y_true)
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_dispatch() -> None:
    """
    Test dispatch.
    """
    y_true = np.array([0, 1, 0, 1])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    metrics = calculate_metrics(
        "binclass", y_true, probabilities.argmax(1), probabilities, 2
    )
    assert metrics["accuracy"] == 1.0
