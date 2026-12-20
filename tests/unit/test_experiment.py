"""
Implement the module.
"""

from __future__ import annotations

from tabm_project.experiment import run_id, version_info


def test_run_id_is_deterministic() -> None:
    """
    Test run id is deterministic.
    """
    assert run_id("tabm", 4, 2) == "tabm_k4_s2"
    assert run_id("mlp", 1, 0) == "mlp_s0"
    assert run_id("hgb", 1, 3) == "hgb_s3"


def test_version_info_contains_expected_packages() -> None:
    """
    Test version info contains expected packages.
    """
    versions = version_info()
    for package in ["torch", "tabm", "numpy", "scikit-learn"]:
        assert package in versions
        assert versions[package]
