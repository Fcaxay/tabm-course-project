"""
Shared utilities: seeding, devices, timing and JSON helpers.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


def seed_everything(seed: int) -> None:
    """
    Seed Python, NumPy and PyTorch.

    Args:
        seed: Random seed.
    """
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    """
    Resolve a configured device name.

    Args:
        name: ``auto``, ``cpu`` or ``cuda``.

    Returns:
        The resolved torch device.

    Raises:
        RuntimeError: Raised when the operation cannot proceed.
    """
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but torch.cuda.is_available() is False"
        )
    return torch.device(name)


def sync_if_cuda(device: torch.device) -> None:
    """
    Synchronize CUDA for reliable wall-clock measurements.

    Args:
        device: Input parameter.
    """
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


class PeakMemoryTracker:
    """
    Track the peak working set of the current process (Windows-aware).
    """

    def __init__(self) -> None:
        """
        Initialize the object.
        """
        self._process = None
        try:
            import psutil

            self._process = psutil.Process()
        except Exception:
            self._process = None
        self._torch_peak: float | None = None

    def reset_cuda(self, device: torch.device) -> None:
        """
        Reset CUDA peak-memory statistics for the selected device.

        Args:
            device: Input parameter.
        """
        if device.type == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats(device)

    def peak_mb(self, device: torch.device) -> float | None:
        """
        Return peak memory use in MiB for CUDA or the current process.

        Args:
            device: Input parameter.

        Returns:
            Result of the operation.
        """
        if device.type == "cuda":
            import torch

            peak = torch.cuda.max_memory_allocated(device) / 1024**2
            self._torch_peak = peak
            return float(peak)
        if self._process is None:
            return None
        try:
            info = self._process.memory_info()
            process_peak = getattr(info, "peak_wset", None)
            if process_peak is not None:
                return float(process_peak) / 1024**2
            return float(info.rss) / 1024**2
        except Exception:
            return None


def _sanitize_json(value: Any) -> Any:
    """
    Replace non-finite floats with None so output is strict JSON.

    Args:
        value: Input parameter.

    Returns:
        Result of the operation.
    """
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    """
    Write strict JSON with UTF-8 encoding.

    Args:
        path: Filesystem path.
        payload: Input parameter.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            _sanitize_json(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


def read_json(path: Path) -> Any:
    """
    Read a JSON file.

    Args:
        path: Filesystem path.

    Returns:
        Result of the operation.
    """
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
