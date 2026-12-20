"""
Command-line entry points for download, preparation and experiments.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from tabm_project.config import load_config
from tabm_project.data import download_all, prepare_dataset
from tabm_project.experiment import run_experiment, run_id

LOGGER = logging.getLogger(__name__)


def _load(path: str) -> dict:
    """
    Implement the internal helper for load.

    Args:
        path: Filesystem path.

    Returns:
        Dictionary of results.
    """
    return load_config(path)


def command_download(args: argparse.Namespace) -> int:
    """
    Download raw datasets defined in the configuration.

    Args:
        args: Input parameter.

    Returns:
        Integer result.
    """
    config = _load(args.config)
    counts = download_all(config)
    for name, count in counts.items():
        LOGGER.info("%s: %s rows", name, count)
    return 0


def command_prepare(args: argparse.Namespace) -> int:
    """
    Prepare and cache all datasets or one selected dataset.

    Args:
        args: Input parameter.

    Returns:
        Integer result.
    """
    config = _load(args.config)
    names = (
        list(config["datasets"]) if args.dataset == "all" else [args.dataset]
    )
    for name in names:
        data = prepare_dataset(name, config)
        LOGGER.info(
            "%s: train=%s val=%s test=%s num=%s cat=%s",
            name,
            len(data.y_train),
            len(data.y_val),
            len(data.y_test),
            data.n_num_features,
            data.cat_cardinalities,
        )
    return 0


def command_run(args: argparse.Namespace) -> int:
    """
    Run one experiment and print its test metrics.

    Args:
        args: Input parameter.

    Returns:
        Integer result.
    """
    config = _load(args.config)
    if getattr(args, "device", None):
        config["device"] = args.device
    payload = run_experiment(
        config,
        args.dataset,
        args.model,
        k=args.k,
        seed=args.seed,
        force=args.force,
    )
    LOGGER.info("%s", payload.get("test_metrics", {}))
    return 0


def _run_commands(
    config_path: str,
    datasets: list[str],
    *,
    force: bool,
    device: str | None,
) -> int:
    """
    Implement the internal helper for run commands.

    Args:
        config_path: Input parameter.
        datasets: Input parameter.
        force: Input parameter.
        device: Input parameter.

    Returns:
        Integer result.
    """
    config = _load(config_path)
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    tabm_ks = [
        int(k) for k in config.get("models", {}).get("tabm", {}).get("ks", [])
    ]
    baselines = list(
        config.get("run", {}).get("run_baselines", ["mlp", "hgb", "dummy"])
    )
    results_root = Path(config.get("paths", {}).get("results", "results"))
    for dataset in datasets:
        jobs: list[tuple[str, int, int]] = []
        for model in baselines:
            model_seeds = [0] if model == "dummy" else seeds
            jobs.extend((model, 1, seed) for seed in model_seeds)
        jobs.extend(("tabm", k, seed) for k in tabm_ks for seed in seeds)
        for model, k, seed in jobs:
            run_name = run_id(model, k, seed)
            metrics_path = (
                results_root / "raw" / dataset / run_name / "metrics.json"
            )
            if metrics_path.exists() and not force:
                LOGGER.info("skip %s/%s (exists)", dataset, run_name)
                continue
            command = [
                sys.executable,
                "-m",
                "tabm_project.cli",
                "run",
                "--config",
                config_path,
                "--dataset",
                dataset,
                "--model",
                model,
                "--k",
                str(k),
                "--seed",
                str(seed),
            ]
            if force:
                command.append("--force")
            if device:
                command.extend(["--device", device])
            LOGGER.info("run %s", " ".join(command))
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                return completed.returncode
    return 0


def command_run_all(args: argparse.Namespace) -> int:
    """
    Run the full configured experiment matrix.

    Args:
        args: Input parameter.

    Returns:
        Integer result.
    """
    config = _load(args.config)
    datasets = (
        list(config["datasets"])
        if args.datasets == "all"
        else args.datasets.split(",")
    )
    return _run_commands(
        args.config, datasets, force=args.force, device=args.device
    )


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser.

    Returns:
        Result of the operation.
    """
    parser = argparse.ArgumentParser(
        description="Course-scale TabM reproduction pipeline."
    )
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download raw datasets")
    download.add_argument("--config", default="configs/default.yaml")
    download.set_defaults(func=command_download)

    prepare = subparsers.add_parser(
        "prepare", help="Prepare and cache datasets"
    )
    prepare.add_argument("--config", default="configs/default.yaml")
    prepare.add_argument("--dataset", default="all")
    prepare.set_defaults(func=command_prepare)

    run = subparsers.add_parser("run", help="Run one experiment")
    run.add_argument("--config", default="configs/default.yaml")
    run.add_argument("--dataset", required=True)
    run.add_argument(
        "--model", required=True, choices=["mlp", "tabm", "hgb", "dummy"]
    )
    run.add_argument("--k", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--force", action="store_true")
    run.add_argument("--device", default=None)
    run.set_defaults(func=command_run)

    run_all = subparsers.add_parser(
        "run-all", help="Run the full configured matrix"
    )
    run_all.add_argument("--config", default="configs/default.yaml")
    run_all.add_argument("--datasets", default="all")
    run_all.add_argument("--force", action="store_true")
    run_all.add_argument("--device", default=None)
    run_all.set_defaults(func=command_run_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    CLI entry point.

    Args:
        argv: Input parameter.

    Returns:
        Integer result.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
