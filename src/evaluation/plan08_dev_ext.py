"""plan08 S0 task 4: ``dev_ext`` split loader (dev-only; never used for test).

Provides :func:`load_dev_ext` so evaluation runners can append the extra dev
samples in ``data/plan08_dev_ext/<suite>.jsonl`` to the plan07 dev split.
Calling it for any split other than ``"dev"`` (in particular ``"test"``) is
explicitly rejected.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from src.core.paths import data_path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_EXT_DIR = data_path("plan08_dev_ext")
DEV_EXT_SPLIT_PATH = data_path("splits", "plan08_dev_ext.json")
PLAN07_SPLIT_PATH = data_path("splits", "plan07_dev_test.json")

R1_R4_DEV_EXT_SUITES: tuple[str, ...] = (
    "ruler_niah_multikey_3",
    "babilong_qa1",
    "babilong_qa2",
    "babilong_qa3",
    "ruler_vt",
    "musique_corpus",
    "2wikimultihopqa_corpus",
    "hotpotqa_corpus",
    "babilong_qa15",
    "babilong_qa16",
)

_UNSET: Any = object()


def dev_ext_split_hash(suites: dict[str, Any]) -> str:
    """Return sha256 of the canonical JSON representation of ``suites``."""
    payload = json.dumps(suites, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_suite_name(suite: str) -> tuple[str, bool]:
    """Return (canonical_name, has_dev_ext). Raises KeyError for unknown suites."""
    key = suite.lower().strip()
    if key in R1_R4_DEV_EXT_SUITES:
        return key, True
    from src.evaluation.plan07_suites.registry import is_plan07_suite

    if is_plan07_suite(key):
        return key, False
    raise KeyError(f"Unknown suite {suite!r}")


def load_dev_ext_split(split_path: Path | None = None) -> dict[str, Any]:
    """Load and verify ``data/splits/plan08_dev_ext.json``."""
    path = Path(split_path) if split_path is not None else DEV_EXT_SPLIT_PATH
    if not path.exists():
        raise FileNotFoundError(f"dev_ext split file missing: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    expected = dev_ext_split_hash(doc["suites"])
    if doc.get("split_hash") != expected:
        raise ValueError(
            f"plan08_dev_ext split_hash mismatch: {doc.get('split_hash')!r} != {expected!r}"
        )
    return doc


def load_dev_ext(
    suite: str,
    split: str = "dev",
    *,
    out_dir: Path | None = None,
    split_path: Path | None = None,
    plan07_split_path: Path | None = _UNSET,
) -> list[dict[str, Any]]:
    """Return the ``dev_ext`` rows for ``suite`` (dev-only; raises for ``split != 'dev'``).

    Always verifies the split file hash and the suite jsonl sha256.
    Suites without ``dev_ext`` (e.g. ``longmemeval_s``) return ``[]``.
    """
    if split != "dev":
        raise ValueError(f"dev_ext is dev-only and must never be used for split={split!r}")
    key, has_dev_ext = _validate_suite_name(suite)
    if not has_dev_ext:
        return []

    sdoc = load_dev_ext_split(split_path)
    if key not in sdoc.get("suites", {}):
        raise KeyError(f"{key!r} is missing from dev_ext split file")
    entry = sdoc["suites"][key]

    base_dir = Path(out_dir) if out_dir is not None else DEV_EXT_DIR
    jsonl_path = base_dir / f"{key}.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"dev_ext file missing for {key!r}: {jsonl_path}")

    actual_sha = _sha256_file(jsonl_path)
    if entry.get("jsonl_sha256") != actual_sha:
        raise ValueError(
            f"{key}: jsonl sha256 {actual_sha} != split entry {entry.get('jsonl_sha256')}"
        )

    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [r["sample_id"] for r in rows]
    if ids != entry.get("dev_ext"):
        raise ValueError(f"{key}: sample_id list differs from split file")

    p7_explicit = plan07_split_path is not _UNSET
    p7 = PLAN07_SPLIT_PATH if not p7_explicit else plan07_split_path
    if p7 is not None:
        p7_path = Path(p7)
        if p7_path.exists():
            with open(p7_path, "r", encoding="utf-8") as fh:
                p7doc = json.load(fh)
            p7_entry = (p7doc.get("suites") or {}).get(key)
            if p7_entry:
                forbidden = set(p7_entry.get("dev", [])) | set(p7_entry.get("test", []))
                clash = set(ids) & forbidden
                if clash:
                    raise ValueError(f"{key}: dev_ext overlaps plan07 split ids: {sorted(clash)[:5]}")
        elif p7_explicit:
            raise FileNotFoundError(f"plan07 split file missing: {p7_path}")

    return rows


def dev_ext_ids(
    suite: str,
    split: str = "dev",
    *,
    split_path: Path | None = None,
) -> list[str]:
    """Return the ordered ``dev_ext`` sample ids from ``plan08_dev_ext.json`` (dev-only)."""
    if split != "dev":
        raise ValueError(f"dev_ext is dev-only and must never be used for split={split!r}")
    key, has_dev_ext = _validate_suite_name(suite)
    if not has_dev_ext:
        return []
    sdoc = load_dev_ext_split(split_path)
    if key not in sdoc["suites"]:
        raise KeyError(f"{key!r} is missing from dev_ext split file")
    return list(sdoc["suites"][key]["dev_ext"])
