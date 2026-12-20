"""
Per-class and regression error analysis from saved test predictions.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabm_project.config import load_config

matplotlib.use("Agg")
LOGGER = logging.getLogger(__name__)

MODEL_RUNS = [
    ("mlp_s", "MLP"),
    ("hgb_s", "HGB"),
    ("tabm_k16_s", "TabM k=16"),
]
SEEDS = [0, 1, 2, 3, 4]


def _safe_divide(numerator: float, denominator: float) -> float:
    """
    Implement the internal helper for safe divide.

    Args:
        numerator: Input parameter.
        denominator: Input parameter.

    Returns:
        Computed numeric value.
    """
    return float(numerator / denominator) if denominator else 0.0


def _load_predictions(
    results_root: Path, dataset: str, run_prefix: str, seed: int
) -> dict[str, np.ndarray] | None:
    """
    Implement the internal helper for load predictions.

    Args:
        results_root: Root directory containing raw results.
        dataset: Dataset name.
        run_prefix: Input parameter.
        seed: Random seed.

    Returns:
        Dictionary of results.
    """
    path = (
        results_root
        / "raw"
        / dataset
        / f"{run_prefix}{seed}"
        / "predictions.npz"
    )
    if not path.exists():
        return None
    arrays = np.load(path)
    return {key: arrays[key] for key in arrays.files}


def classification_error_analysis(
    results_root: Path, dataset: str, n_classes: int
) -> list[dict]:
    """
    Compute per-class recall, precision and F1 from saved test
    predictions.

    Args:
        results_root: Root directory containing raw results.
        dataset: Dataset name.
        n_classes: Number of classes.

    Returns:
        List of results.
    """
    from sklearn.metrics import confusion_matrix

    rows: list[dict] = []
    for run_prefix, label in MODEL_RUNS:
        matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
        for seed in SEEDS:
            arrays = _load_predictions(results_root, dataset, run_prefix, seed)
            if arrays is None:
                continue
            y_true = np.asarray(arrays["y_test"], dtype=np.int64)
            y_pred = np.asarray(arrays["y_pred"], dtype=np.int64)
            matrix += confusion_matrix(y_true, y_pred, labels=range(n_classes))
        total = int(matrix.sum())
        if total == 0:
            continue
        for label_index in range(n_classes):
            true_positive = int(matrix[label_index, label_index])
            false_negative = int(matrix[label_index, :].sum() - true_positive)
            false_positive = int(matrix[:, label_index].sum() - true_positive)
            support = int(matrix[label_index, :].sum())
            recall = _safe_divide(
                true_positive, true_positive + false_negative
            )
            precision = _safe_divide(
                true_positive, true_positive + false_positive
            )
            f1 = _safe_divide(2 * precision * recall, precision + recall)
            rows.append(
                {
                    "dataset": dataset,
                    "model": label,
                    "class": label_index,
                    "support": support,
                    "recall": recall,
                    "precision": precision,
                    "f1": f1,
                    "confusion_total": total,
                }
            )
    return rows


def regression_error_analysis(results_root: Path, dataset: str) -> list[dict]:
    """
    Compute RMSE and MAE by test-target quartile from saved predictions.

    Args:
        results_root: Root directory containing raw results.
        dataset: Dataset name.

    Returns:
        List of results.
    """
    rows: list[dict] = []
    for run_prefix, label in MODEL_RUNS:
        predictions: list[tuple[np.ndarray, np.ndarray]] = []
        for seed in SEEDS:
            arrays = _load_predictions(results_root, dataset, run_prefix, seed)
            if arrays is None:
                continue
            predictions.append(
                (
                    np.asarray(arrays["y_test"], dtype=np.float64),
                    np.asarray(arrays["y_pred"], dtype=np.float64),
                )
            )
        if not predictions:
            continue
        y_test = predictions[0][0]
        edges = np.quantile(y_test, [0.0, 0.25, 0.5, 0.75, 1.0])
        bin_indices = np.clip(
            np.searchsorted(edges[1:-1], y_test, side="right"), 0, 3
        )
        for bin_index in range(4):
            mask = bin_indices == bin_index
            rmse_values = []
            mae_values = []
            for true_values, predicted_values in predictions:
                error = predicted_values[mask] - true_values[mask]
                rmse_values.append(float(np.sqrt(np.mean(error**2))))
                mae_values.append(float(np.mean(np.abs(error))))
            rows.append(
                {
                    "dataset": dataset,
                    "model": label,
                    "target_bin": f"Q{bin_index + 1}",
                    "bin_low": float(edges[bin_index]),
                    "bin_high": float(edges[bin_index + 1]),
                    "count": int(mask.sum()),
                    "rmse": float(np.mean(rmse_values)),
                    "mae": float(np.mean(mae_values)),
                }
            )
    return rows


def plot_error_analysis(
    classification: pd.DataFrame,
    regression: pd.DataFrame,
    figure_dir: Path,
) -> None:
    """
    Plot per-class recall and target-quartile regression error.

    Args:
        classification: Input parameter.
        regression: Input parameter.
        figure_dir: Directory for generated figures.
    """
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, dataset in zip(axes[:2], ["adult", "covertype"], strict=True):
        subset = classification[
            (classification["dataset"] == dataset)
            & (classification["model"].isin(["HGB", "TabM k=16"]))
        ]
        classes = sorted(subset["class"].unique())
        x = np.arange(len(classes))
        width = 0.35
        for offset, model in [(-width / 2, "HGB"), (width / 2, "TabM k=16")]:
            values = [
                float(
                    subset[
                        (subset["model"] == model)
                        & (subset["class"] == class_index)
                    ]["recall"].iloc[0]
                )
                for class_index in classes
            ]
            axis.bar(
                x + offset,
                values,
                width=width,
                label=model,
            )
        axis.set_xticks(x)
        axis.set_xticklabels([str(value) for value in classes])
        axis.set_ylim(0, 1)
        axis.set_title(f"{dataset}: per-class recall")
        axis.set_xlabel("class")
        axis.set_ylabel("Recall")
        axis.legend(fontsize=8)
    subset = regression[
        (regression["dataset"] == "california")
        & (regression["model"].isin(["HGB", "TabM k=16"]))
    ]
    x = np.arange(4)
    width = 0.35
    for offset, model in [(-width / 2, "HGB"), (width / 2, "TabM k=16")]:
        values = [
            float(
                subset[subset["model"] == model]
                .sort_values("target_bin")["rmse"]
                .iloc[index]
            )
            for index in range(4)
        ]
        axes[2].bar(x + offset, values, width=width, label=model)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    axes[2].set_title("california: RMSE by target quartile")
    axes[2].set_xlabel("target quartile")
    axes[2].set_ylabel("RMSE")
    axes[2].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(
        figure_dir / "error_analysis.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def main() -> None:
    """
    Parse CLI arguments and run the error-analysis pipeline.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    results_root = Path(config.get("paths", {}).get("results", "results"))
    summary_root = results_root / "summary"
    figure_dir = results_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    classification_rows: list[dict] = []
    for dataset, n_classes in [("adult", 2), ("covertype", 7)]:
        classification_rows.extend(
            classification_error_analysis(results_root, dataset, n_classes)
        )
    classification = pd.DataFrame(classification_rows)
    classification.to_csv(
        summary_root / "error_analysis_classification.csv", index=False
    )

    regression_rows = regression_error_analysis(results_root, "california")
    regression = pd.DataFrame(regression_rows)
    regression.to_csv(
        summary_root / "error_analysis_regression.csv", index=False
    )
    plot_error_analysis(classification, regression, figure_dir)
    LOGGER.info(
        "Wrote %s classification rows and %s regression rows",
        len(classification),
        len(regression),
    )


if __name__ == "__main__":
    main()
