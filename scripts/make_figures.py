"""
Generate the key figures from aggregated results.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabm_project.config import load_config

matplotlib.use("Agg")
LOGGER = logging.getLogger(__name__)

PRIMARY_METRIC = {
    "adult": "test_roc_auc",
    "covertype": "test_macro_f1",
    "california": "test_rmse",
}
PRIMARY_LABEL = {
    "adult": "Test ROC-AUC (higher is better)",
    "covertype": "Test Macro-F1 (higher is better)",
    "california": "Test RMSE (lower is better)",
}


def _mean_std(
    summary: pd.DataFrame, dataset: str, model: str, k: int, metric: str
):
    """
    Implement the internal helper for mean std.

    Args:
        summary: Summary table.
        dataset: Dataset name.
        model: Model name or model object.
        k: Number of TabM ensemble members.
        metric: Input parameter.
    """
    row = summary[
        (summary["dataset"] == dataset)
        & (summary["model"] == model)
        & (summary["k"] == k)
    ]
    if row.empty:
        return float("nan"), float("nan")
    return float(row.iloc[0][metric]), float(
        row.iloc[0].get(f"{metric}_std", np.nan)
    )


def _baseline(
    summary: pd.DataFrame, dataset: str, model: str, metric: str
) -> float:
    """
    Implement the internal helper for baseline.

    Args:
        summary: Summary table.
        dataset: Dataset name.
        model: Model name or model object.
        metric: Input parameter.

    Returns:
        Computed numeric value.
    """
    row = summary[
        (summary["dataset"] == dataset)
        & (summary["model"] == model)
        & (summary["k"] == 1)
    ]
    if row.empty:
        return float("nan")
    return float(row.iloc[0][metric])


def plot_performance_vs_k(summary: pd.DataFrame, figure_dir: Path) -> None:
    """
    Plot the primary metric against ensemble size k for all datasets.

    Args:
        summary: Summary table.
        figure_dir: Directory for generated figures.
    """
    datasets = ["adult", "covertype", "california"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, dataset in zip(axes, datasets, strict=True):
        metric = PRIMARY_METRIC[dataset]
        tabm = summary[
            (summary["dataset"] == dataset) & (summary["model"] == "tabm")
        ]
        tabm = tabm.sort_values("k")
        axis.errorbar(
            tabm["k"],
            tabm[metric],
            yerr=tabm[f"{metric}_std"],
            marker="o",
            capsize=3,
            label="TabM",
        )
        for baseline_model, style in [("mlp", "--"), ("hgb", ":")]:
            value = _baseline(summary, dataset, baseline_model, metric)
            if np.isfinite(value):
                axis.axhline(
                    value, linestyle=style, label=baseline_model.upper()
                )
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted(tabm["k"].unique()))
        axis.set_xticklabels(
            [str(value) for value in sorted(tabm["k"].unique())]
        )
        axis.set_title(dataset)
        axis.set_xlabel("Number of ensemble members k")
        axis.set_ylabel(PRIMARY_LABEL[dataset])
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Performance versus ensemble size (mean ± std over seeds)")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "performance_vs_k.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def plot_efficiency_vs_k(summary: pd.DataFrame, figure_dir: Path) -> None:
    """
    Plot training time, inference time, parameter count and peak memory
    against k.

    Args:
        summary: Summary table.
        figure_dir: Directory for generated figures.
    """
    datasets = ["adult", "covertype", "california"]
    metrics = [
        ("train_time_s", "Training time (s)"),
        ("inference_time_per_sample_ms", "Inference time (ms/sample)"),
        ("n_params", "Trainable parameters"),
        ("peak_memory_mb", "Peak process memory (MB)"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4))
    for axis, (metric, label) in zip(axes, metrics, strict=True):
        for dataset in datasets:
            tabm = summary[
                (summary["dataset"] == dataset) & (summary["model"] == "tabm")
            ].sort_values("k")
            axis.plot(tabm["k"], tabm[metric], marker="o", label=dataset)
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("k")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Efficiency of TabM versus k")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "efficiency_vs_k.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def plot_metric_vs_params(summary: pd.DataFrame, figure_dir: Path) -> None:
    """
    Plot the primary metric against trainable parameter count.

    Args:
        summary: Summary table.
        figure_dir: Directory for generated figures.
    """
    datasets = ["adult", "covertype", "california"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, dataset in zip(axes, datasets, strict=True):
        metric = PRIMARY_METRIC[dataset]
        for model, marker in [("mlp", "s"), ("tabm", "o")]:
            rows = summary[
                (summary["dataset"] == dataset) & (summary["model"] == model)
            ].sort_values("k")
            if rows.empty:
                continue
            axis.errorbar(
                rows["n_params"],
                rows[metric],
                yerr=rows[f"{metric}_std"],
                marker=marker,
                linestyle="none",
                capsize=3,
                label=model.upper(),
            )
            if model == "tabm":
                for _, row in rows.iterrows():
                    axis.annotate(
                        f"k={int(row['k'])}",
                        (row["n_params"], row[metric]),
                        fontsize=7,
                        xytext=(3, 3),
                        textcoords="offset points",
                    )
        axis.set_xscale("linear")
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
        axis.set_title(dataset)
        axis.set_xlabel("Trainable parameters")
        axis.set_ylabel(PRIMARY_LABEL[dataset])
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Performance versus parameter count")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "metric_vs_params.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def plot_member_analysis(results_root: Path, figure_dir: Path) -> None:
    """
    Plot member-average and ensemble metrics plus member diversity.

    Args:
        results_root: Root directory containing raw results.
        figure_dir: Directory for generated figures.
    """
    records = []
    for path in sorted(
        (results_root / "raw").glob("*/tabm_k16_s0/metrics.json")
    ):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return
    classification = [r for r in records if r["task_type"] != "regression"]
    regression = [r for r in records if r["task_type"] == "regression"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    if classification:
        names = [r["dataset"] for r in classification]
        member_acc = [
            r["member_analysis"]["member_accuracy_mean"]
            for r in classification
        ]
        ensemble_acc = [
            r["member_analysis"]["ensemble_accuracy"] for r in classification
        ]
        x = np.arange(len(names))
        axes[0].bar(x - 0.18, member_acc, width=0.35, label="member mean")
        axes[0].bar(x + 0.18, ensemble_acc, width=0.35, label="ensemble")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names)
        axes[0].set_ylabel("Test accuracy")
        axes[0].set_title("Member mean vs TabM ensemble (k=16)")
        axes[0].legend(fontsize=8)
        disagreement = [
            r["member_analysis"]["mean_pairwise_disagreement"]
            for r in classification
        ]
        correlation = [
            r["member_analysis"]["mean_pairwise_error_correlation"]
            for r in classification
        ]
        axes[1].bar(x - 0.18, disagreement, width=0.35, label="disagreement")
        axes[1].bar(
            x + 0.18, correlation, width=0.35, label="error correlation"
        )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names)
        axes[1].set_title("Member diversity (classification)")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No classification records", ha="center")
    if regression:
        names = [r["dataset"] for r in regression]
        member_rmse = [
            r["member_analysis"]["member_rmse_mean"] for r in regression
        ]
        ensemble_rmse = [
            r["member_analysis"]["ensemble_rmse"] for r in regression
        ]
        x = np.arange(len(names))
        axes[2].bar(x - 0.18, member_rmse, width=0.35, label="member mean")
        axes[2].bar(x + 0.18, ensemble_rmse, width=0.35, label="ensemble")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(names)
        axes[2].set_ylabel("Test RMSE")
        axes[2].set_title("Member mean vs TabM ensemble (k=16)")
        axes[2].legend(fontsize=8)
    else:
        axes[2].text(0.5, 0.5, "No regression records", ha="center")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "member_analysis.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def plot_calibration(results_root: Path, figure_dir: Path) -> None:
    """
    Plot reliability diagrams for the k=16 TabM runs.

    Args:
        results_root: Root directory containing raw results.
        figure_dir: Directory for generated figures.
    """
    datasets = []
    for name in ["adult", "covertype"]:
        path = results_root / "raw" / name / "tabm_k16_s0" / "predictions.npz"
        if path.exists():
            datasets.append((name, path))
    if not datasets:
        return
    figure, axes = plt.subplots(
        1, len(datasets), figsize=(6 * len(datasets), 5)
    )
    if len(datasets) == 1:
        axes = [axes]
    for axis, (name, path) in zip(axes, datasets, strict=True):
        arrays = np.load(path)
        y_true = arrays["y_test"]
        probabilities = arrays["probabilities"]
        confidence = probabilities.max(axis=1)
        correct = (probabilities.argmax(axis=1) == y_true).astype(float)
        edges = np.linspace(0, 1, 16)
        bin_conf, bin_acc = [], []
        for index in range(15):
            mask = (confidence > edges[index]) & (
                confidence <= edges[index + 1]
            )
            if mask.any():
                bin_conf.append(confidence[mask].mean())
                bin_acc.append(correct[mask].mean())
        axis.plot(
            [0, 1], [0, 1], linestyle="--", color="grey", label="perfect"
        )
        axis.plot(bin_conf, bin_acc, marker="o", label="TabM k=16 seed 0")
        axis.set_xlabel("Confidence")
        axis.set_ylabel("Accuracy")
        axis.set_title(name)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Reliability diagrams (test split)")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "calibration.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)


def main() -> None:
    """
    Parse CLI arguments and generate all summary figures.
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
    summary = pd.read_csv(summary_root / "all_summary.csv")
    plot_performance_vs_k(summary, figure_dir)
    plot_efficiency_vs_k(summary, figure_dir)
    plot_metric_vs_params(summary, figure_dir)
    plot_member_analysis(results_root, figure_dir)
    plot_calibration(results_root, figure_dir)
    LOGGER.info("Wrote figures to %s", figure_dir)


if __name__ == "__main__":
    main()
