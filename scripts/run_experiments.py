"""
Convenience wrapper around ``python -m tabm_project.cli run-all``.
"""

from __future__ import annotations

import sys

from tabm_project.cli import main


def run() -> int:
    """
    Forward all CLI arguments to the ``run-all`` subcommand.

    Returns:
        Integer result.
    """
    return main(["run-all", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(run())
