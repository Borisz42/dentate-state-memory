"""Windows-safe per-sample store filenames (narrativeqa sample ids contain ``:``, an NTFS alternate-data-stream marker).

Only characters invalid in a Windows path component (and ``%`` itself) are percent-encoded, so every id without them
(hex, underscores, digits) keeps its historical path ``<id>.sqlite``.
"""
from __future__ import annotations

from pathlib import Path

_UNSAFE = set('<>:"/' + chr(92) + '|?*%') | {chr(c) for c in range(32)}


def safe_sample_id(sample_id: str) -> str:
    return "".join(f"%{ord(c):02X}" if c in _UNSAFE else c for c in sample_id)


def store_filename(sample_id: str) -> str:
    return f"{safe_sample_id(sample_id)}.sqlite"


def store_path(stores_root: Path | str, suite: str, sample_id: str) -> Path:
    """``<stores_root>/<suite>/<store_filename>`` (stores_root already includes the extractor id where applicable)."""
    return Path(stores_root) / suite / store_filename(sample_id)
