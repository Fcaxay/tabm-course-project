"""
Implement the module.
"""

from __future__ import annotations

from tabm_project.cli import build_parser


def test_run_arguments_parse() -> None:
    """
    Test run arguments parse.
    """
    args = build_parser().parse_args(
        [
            "run",
            "--config",
            "configs/default.yaml",
            "--dataset",
            "adult",
            "--model",
            "tabm",
            "--k",
            "4",
            "--seed",
            "2",
        ]
    )
    assert args.command == "run"
    assert args.dataset == "adult"
    assert args.model == "tabm"
    assert args.k == 4
    assert args.seed == 2


def test_run_all_arguments_parse() -> None:
    """
    Test run all arguments parse.
    """
    args = build_parser().parse_args(
        [
            "run-all",
            "--config",
            "configs/default.yaml",
            "--datasets",
            "adult,covertype",
        ]
    )
    assert args.command == "run-all"
    assert args.datasets == "adult,covertype"
    assert args.force is False
