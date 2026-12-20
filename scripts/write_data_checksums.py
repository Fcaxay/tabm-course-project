"""
Write SHA256 checksums and sizes for the locally saved raw data files.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
RAW = ROOT / "data" / "raw"

FILES = [
    ("adult.csv", 48842, "pipeline input; OpenML 1590 / Adult"),
    ("covertype.csv", 581012, "pipeline input; OpenML 1596 / Covertype"),
    ("california.csv", 20640, "pipeline input; California Housing"),
    ("adult.pq", None, "OpenML 1590 parquet cache used for local fallback"),
    ("covtype.data.gz", None, "UCI Covertype archive used for local fallback"),
    ("houses.zip", None, "StatLib California Housing archive"),
    ("houses/cadata.txt", None, "StatLib California Housing data text"),
]


def _sha256(path: Path) -> str:
    """
    Implement the internal helper for sha256.

    Args:
        path: Filesystem path.

    Returns:
        String result.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """
    Compute SHA256 checksums and sizes for local raw data files.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = []
    for relative, rows, role in FILES:
        path = RAW / relative
        if not path.exists():
            continue
        files.append(
            {
                "path": f"data/raw/{relative}",
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "rows": rows,
                "role": role,
            }
        )
    payload = {
        "generated_on": date.today().isoformat(),
        "note": (
            "Raw files are local and excluded from git; "
            "these checksums document the saved copies."
        ),
        "files": files,
    }
    output = ROOT / "data" / "checksums.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOGGER.info("Wrote %s with %s files", output, len(files))


if __name__ == "__main__":
    main()
