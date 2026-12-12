"""plan09 G36: persistent response cache for every Reader call (``AsyncLMStudioClient.complete_chat``).

One entry = one Reader request (canonical JSON of the request body, sha256) -> the final ``CompletionResult`` fields.
Pure functions of the request body only (G34): no ``hash()``, time, randomness or process state. The cache is
Reader-only (G19) and language-neutral (G33): keys are the exact UTF-8 bytes of the request.

Switches: env ``DENTATE_READER_CACHE`` (``off`` disables), env ``DENTATE_READER_CACHE_PATH`` (sqlite file), the
``response_cache`` argument of the client and the per-call ``bypass_cache`` flag.
A hit replays the stored ``latency_ms`` and admission telemetry, so timing / variance scripts must pass ``bypass_cache``. See output/v9_runs/EXP-58/SPEC_cache.md.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import functools
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

from src.core import paths

CACHE_SCHEMA_VERSION = "g36-v1"  # bump whenever the stored field set or the client's post-processing changes
ENV_READER_CACHE = "DENTATE_READER_CACHE"
ENV_READER_CACHE_PATH = "DENTATE_READER_CACHE_PATH"
CACHEABLE_FINISH_REASONS = frozenset({"stop", "length"})

_DDL = "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)"


def canonical_json(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON (sorted keys, no whitespace, no Unicode normalisation)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def cache_key(body: dict) -> str:
    """64 lowercase hex chars: sha256 of the canonical JSON of the request body."""
    return hashlib.sha256(canonical_json(body)).hexdigest()


def default_cache_path() -> Path:
    env = os.environ.get(ENV_READER_CACHE_PATH)
    if env:
        return Path(env)
    return paths.data_rel("cache", "reader_response_cache_v1.sqlite")


def reader_cache_enabled_by_env() -> bool:
    return (os.environ.get(ENV_READER_CACHE) or "").strip().lower() != "off"


def reader_cache_from_env() -> "ResponseCache | None":
    """``None`` when ``DENTATE_READER_CACHE=off``, else a lazily opened cache at ``default_cache_path()``."""
    if not reader_cache_enabled_by_env():
        return None
    return ResponseCache(default_cache_path())


@functools.lru_cache(maxsize=1)
def r2_contract_version() -> str:
    """sha256 (line endings normalised) of the R2 contract code ``src/core/reasoning_schemas.py``, once per process."""
    data = (Path(__file__).resolve().parent / "reasoning_schemas.py").read_bytes()
    data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


class ResponseCache:
    """sqlite (WAL) key -> JSON value store; thread-safe, first-writer-wins, opened lazily on first get/put."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._readonly = False

    # -- connection -------------------------------------------------------------------------------------------
    def _open(self) -> sqlite3.Connection:
        """Caller holds the lock."""
        if self._conn is not None:
            return self._conn
        if paths.is_guarded(self.path):
            # DENTATE_DATA_ROOT without DENTATE_DATA_WRITE=1: read-only like EmbeddingCache, no file is created
            self._readonly = True
            self._conn = paths.open_cache_readonly(self.path, _DDL, check_same_thread=False)
            return self._conn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=60.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 60000;")
        conn.execute(_DDL)
        conn.commit()
        self._conn = conn
        return conn

    # -- API --------------------------------------------------------------------------------------------------
    def get(self, key: str) -> dict | None:
        with self._lock:
            conn = self._open()
            row = conn.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            value = json.loads(row[0])
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    def put(self, key: str, value: dict) -> bool:
        """First writer wins; True iff a new row was written."""
        text = canonical_json(value).decode("utf-8")
        with self._lock:
            conn = self._open()
            if self._readonly:
                paths.warn_once("ResponseCache", "ResponseCache: data root is read-only (DENTATE_DATA_ROOT set); cache writes are skipped")
                return False
            try:
                cur = conn.execute("INSERT OR IGNORE INTO responses (key, value) VALUES (?, ?)", (key, text))
                conn.commit()
            except sqlite3.OperationalError as exc:
                if paths.readonly_write_skipped(exc, "ResponseCache"):
                    return False
                raise
            return cur.rowcount == 1

    def __bool__(self) -> bool:
        return True  # an empty cache is still an enabled cache (len() would open the file)

    def __len__(self) -> int:
        with self._lock:
            if self._conn is None and not self.path.exists():
                return 0
            conn = self._open()
            return int(conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None


# --------------------------------------------------------------------------- per-sample hit tally


@dataclass(slots=True)
class ReaderCacheTally:
    hits: int = 0
    misses: int = 0
    bypassed: int = 0

    @property
    def all_hit(self) -> bool:
        return self.hits > 0 and self.misses == 0 and self.bypassed == 0


_TALLY: contextvars.ContextVar[ReaderCacheTally | None] = contextvars.ContextVar("reader_cache_tally", default=None)


@contextlib.contextmanager
def reader_cache_scope() -> Iterator[ReaderCacheTally]:
    """Count the Reader cache outcome of every ``complete_chat`` call made inside this context (and its asyncio tasks)."""
    tally = ReaderCacheTally()
    token = _TALLY.set(tally)
    try:
        yield tally
    finally:
        _TALLY.reset(token)


def record_cache_outcome(kind: str) -> None:
    """``kind`` in ``hits`` / ``misses`` / ``bypassed``; a no-op outside a scope."""
    tally = _TALLY.get()
    if tally is not None:
        setattr(tally, kind, getattr(tally, kind) + 1)
