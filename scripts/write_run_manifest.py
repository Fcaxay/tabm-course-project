"""
Build a manifest linking every saved run to its config, metrics and code
version.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)


def build_manifest(
    results_root: Path, code_commit: str, experiment_tag: str
) -> pd.DataFrame:
    """
    Read every metrics.json and return one manifest row per run.

    Args:
        results_root: Root directory containing raw results.
        code_commit: Input parameter.
        experiment_tag: Input parameter.

    Returns:
        Result of the operation.
    """
    rows = []
    for metrics_path in sorted(
        (results_root / "raw").glob("*/*/metrics.json")
    ):
        with metrics_path.open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        run_dir = metrics_path.parent
        rows.append(
            {
                "dataset": metrics.get("dataset"),
                "run_id": metrics.get("run_id"),
                "model": metrics.get("model"),
                "k": metrics.get("k"),
                "seed": metrics.get("seed"),
                "task_type": metrics.get("task_type"),
                "config_path": str(
                    (run_dir / "config.json")
                    .relative_to(results_root)
                    .as_posix()
                ),
                "metrics_path": str(
                    metrics_path.relative_to(results_root).as_posix()
                ),
                "run_info_path": str(
                    (run_dir / "run_info.json")
                    .relative_to(results_root)
                    .as_posix()
                ),
                "code_commit": code_commit,
                "experiment_tag": experiment_tag,
                "note": (
                    "run_info.json git_commit is null; "
                    "this manifest records the code version used."
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "model", "k", "seed"])


def main() -> None:
    """
    Write the run manifest CSV.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--code-commit", default="860c505")
    parser.add_argument("--experiment-tag", default="v0.2.1")
    args = parser.parse_args()
    manifest = build_manifest(
        args.results, args.code_commit, args.experiment_tag
    )
    output = args.results / "run_manifest.csv"
    manifest.to_csv(output, index=False)
    LOGGER.info("Wrote %s with %s runs", output, len(manifest))


if __name__ == "__main__":
    main()
