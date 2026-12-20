"""
Aggregate raw per-run metrics into tables.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from tabm_project.config import load_config

LOGGER = logging.getLogger(__name__)


def _flatten(metrics: dict) -> dict:
    """
    Implement the internal helper for flatten.

    Args:
        metrics: Metrics dictionary.

    Returns:
        Dictionary of results.
    """
    row: dict = {
        "dataset": metrics["dataset"],
        "model": metrics["model"],
        "k": metrics.get("k", 1),
        "seed": metrics["seed"],
        "run_id": metrics["run_id"],
        "task_type": metrics["task_type"],
        "n_classes": metrics.get("n_classes"),
        "n_train": metrics.get("n_train"),
        "n_val": metrics.get("n_val"),
        "n_test": metrics.get("n_test"),
        "n_params": metrics.get("n_params"),
        "train_time_s": metrics.get("train_time_s"),
        "inference_time_s": metrics.get("inference_time_s"),
        "inference_time_per_sample_ms": metrics.get(
            "inference_time_per_sample_ms"
        ),
        "peak_memory_mb": metrics.get("peak_memory_mb"),
        "best_epoch": metrics.get("best_epoch"),
        "epochs_run": metrics.get("epochs_run"),
        "n_iter": metrics.get("n_iter"),
    }
    for prefix, key in (("test", "test_metrics"), ("val", "val_metrics")):
        values = metrics.get(key) or {}
        for name, value in values.items():
            row[f"{prefix}_{name}"] = value
    member = metrics.get("member_analysis") or {}
    for name, value in member.items():
        row[name] = value
    return row


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    """
    Implement the internal helper for numeric columns.

    Args:
        frame: Input parameter.

    Returns:
        List of results.
    """
    exclude = {"seed", "k"}
    result = []
    for column in frame.columns:
        if column in exclude:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            result.append(column)
    return result


def build_tables(results_root: Path, summary_root: Path) -> None:
    """
    Read per-run metrics and write all summary tables.

    Args:
        results_root: Root directory containing raw results.
        summary_root: Input parameter.

    Raises:
        SystemExit: Raised when the operation cannot proceed.
    """
    summary_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((results_root / "raw").glob("*/*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append(_flatten(metrics))
    if not rows:
        raise SystemExit(f"No metrics.json found under {results_root / 'raw'}")
    runs = pd.DataFrame(rows)
    runs = runs.sort_values(["dataset", "model", "k", "seed"])
    runs.to_csv(summary_root / "all_runs.csv", index=False)

    numeric = _numeric_columns(runs)
    grouped = runs.groupby(["dataset", "model", "k"], dropna=False)
    means = grouped[numeric].mean()
    stds = grouped[numeric].std(ddof=1).add_suffix("_std")
    summary = pd.concat([means, stds], axis=1).reset_index()
    counts = grouped.size().rename("n_runs").reset_index()
    summary = counts.merge(summary, on=["dataset", "model", "k"], how="left")
    summary.to_csv(summary_root / "all_summary.csv", index=False)

    primary_columns = [
        "dataset",
        "model",
        "k",
        "n_runs",
        "test_accuracy",
        "test_accuracy_std",
        "test_macro_f1",
        "test_macro_f1_std",
        "test_roc_auc",
        "test_roc_auc_std",
        "test_log_loss",
        "test_log_loss_std",
        "test_ece_15",
        "test_ece_15_std",
        "test_rmse",
        "test_rmse_std",
        "test_mae",
        "test_mae_std",
        "test_r2",
        "test_r2_std",
        "train_time_s",
        "train_time_s_std",
        "inference_time_per_sample_ms",
        "inference_time_per_sample_ms_std",
        "n_params",
        "peak_memory_mb",
        "peak_memory_mb_std",
    ]
    primary_columns = [
        column for column in primary_columns if column in summary.columns
    ]
    primary = summary[primary_columns]
    primary.to_csv(summary_root / "main_results.csv", index=False)

    tabm = summary[summary["model"] == "tabm"]
    tabm.to_csv(summary_root / "tabm_k_ablation.csv", index=False)

    member_rows = []
    for path in sorted((results_root / "raw").glob("*/tabm_k*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics.get("member_analysis"):
            member_rows.append(_flatten(metrics))
    if member_rows:
        member = pd.DataFrame(member_rows)
        member = member.sort_values(["dataset", "k", "seed"])
        member.to_csv(summary_root / "member_analysis.csv", index=False)
    LOGGER.info(
        "Wrote %s runs, %s summary rows to %s",
        len(runs),
        len(summary),
        summary_root,
    )


def main() -> None:
    """
    Parse CLI arguments and build summary tables.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    results_root = Path(config.get("paths", {}).get("results", "results"))
    build_tables(results_root, results_root / "summary")


if __name__ == "__main__":
    main()
