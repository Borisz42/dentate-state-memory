"""plan08 S2a (EMB): per-sample pre-computed embedding matrix cache.

Keyed by sha256 of the canonical encoding of ``(model, dim, quantize_int8, kind, ordered texts)``.
The ordered text sequence captures the exact chunking / entity / fact output, so any chunking or
text change invalidates the cache key automatically.

Modes via ``DENTATE_EMB_MATRIX_CACHE``:
- ``off`` (default): delegates directly to ``client.embed_texts`` with identical args and return object.
- ``readwrite``: loads ``<root>/<model_slug>/<key[:2]>/<key>.npy`` on hit; on miss embeds and saves atomically.
- ``require``: loads on hit; raises :class:`CacheMissError` on miss.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import struct
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import sqlite3

from src.core.paths import data_rel, is_guarded, readonly_write_skipped
from src.core.types import CacheMissError
from src.evaluation.corpus_store import embed_model_of, slug

ENV_CACHE_MODE = "DENTATE_EMB_MATRIX_CACHE"
ENV_CACHE_DIR = "DENTATE_EMB_MATRIX_DIR"
DEFAULT_EMB_MATRIX_DIR = data_rel("cache", "emb_matrix_v1")
VALID_MODES: tuple[str, ...] = ("off", "readwrite", "require")

_KEY_DOMAIN = b"dentate_emb_matrix_v1\x00"
_STATS_LOCK = threading.Lock()
_STATS: dict[str, int] = {"hits": 0, "misses": 0, "writes": 0}


def embedding_matrix_cache_mode(mode: str | None = None) -> str:
    """Return active cache mode: ``'off'``, ``'readwrite'``, or ``'require'``."""
    raw = os.environ.get(ENV_CACHE_MODE, "off") if mode is None else mode
    norm = (raw or "off").strip().lower()
    if norm not in VALID_MODES:
        raise ValueError(f"{ENV_CACHE_MODE} must be one of {VALID_MODES}, got {raw!r}")
    return norm


def embedding_matrix_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Return root directory for matrix cache files."""
    if cache_dir is not None:
        return Path(cache_dir)
    raw = os.environ.get(ENV_CACHE_DIR)
    return Path(raw) if raw else DEFAULT_EMB_MATRIX_DIR


def embedding_matrix_cache_stats() -> dict[str, int]:
    """Return a snapshot of ``{hits, misses, writes}`` counters."""
    with _STATS_LOCK:
        return dict(_STATS)


def reset_embedding_matrix_cache_stats() -> None:
    """Reset ``{hits, misses, writes}`` counters to zero."""
    with _STATS_LOCK:
        _STATS["hits"] = 0
        _STATS["misses"] = 0
        _STATS["writes"] = 0


def _record_stat(field: str) -> None:
    with _STATS_LOCK:
        _STATS[field] += 1


def _feed_str(hasher: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    hasher.update(struct.pack(">Q", len(encoded)))
    hasher.update(encoded)


def matrix_key(
    model: str,
    dim: int,
    quantize_int8: bool,
    kind: str,
    texts: Sequence[str],
) -> str:
    """Return sha256 hex digest of the canonical ``(model, dim, quantize_int8, kind, texts)`` tuple."""
    h = hashlib.sha256(_KEY_DOMAIN)
    _feed_str(h, str(model))
    h.update(struct.pack(">q?", int(dim), bool(quantize_int8)))
    _feed_str(h, str(kind))
    h.update(struct.pack(">Q", len(texts)))
    for text in texts:
        _feed_str(h, str(text))
    return h.hexdigest()


def matrix_path(
    model: str,
    dim: int,
    quantize_int8: bool,
    kind: str,
    texts: Sequence[str],
    *,
    cache_dir: Path | str | None = None,
) -> Path:
    """Return the ``.npy`` file path for a matrix cache entry."""
    key = matrix_key(model, dim, quantize_int8, kind, texts)
    root = embedding_matrix_cache_dir(cache_dir)
    return root / slug(model) / key[:2] / f"{key}.npy"


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    if is_guarded(path):  # DENTATE_DATA_ROOT set: the matrix cache is read-only; skip the write
        readonly_write_skipped(sqlite3.OperationalError("readonly"), "embedding_matrix_cache")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _load_npy(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        return np.load(fh, allow_pickle=False)


def _build_call_kwargs(
    matryoshka_dim: int,
    quantize_int8: bool,
    model: str | None,
    embed_kwargs: dict[str, Any],
) -> dict[str, Any]:
    call_kwargs: dict[str, Any] = {
        "matryoshka_dim": matryoshka_dim,
        "quantize_int8": quantize_int8,
    }
    if model is not None:
        call_kwargs["model"] = model
    if embed_kwargs:
        call_kwargs.update(embed_kwargs)
    return call_kwargs


async def embed_texts_cached(
    client: Any,
    texts: Sequence[str],
    *,
    kind: str,
    matryoshka_dim: int = 256,
    quantize_int8: bool = False,
    model: str | None = None,
    mode: str | None = None,
    cache_dir: Path | str | None = None,
    **embed_kwargs: Any,
) -> np.ndarray:
    """Embed ``texts`` with optional disk-backed matrix caching keyed by ``(model, dim, int8, kind, texts)``."""
    active_mode = embedding_matrix_cache_mode(mode)
    call_kwargs = _build_call_kwargs(matryoshka_dim, quantize_int8, model, embed_kwargs)

    if active_mode == "off":
        return await client.embed_texts(texts, **call_kwargs)

    model_id = model if model is not None else embed_model_of(client)
    text_list = list(texts)
    path = matrix_path(
        model_id,
        int(matryoshka_dim),
        bool(quantize_int8),
        kind,
        text_list,
        cache_dir=cache_dir,
    )
    if path.is_file():
        arr = _load_npy(path)
        _record_stat("hits")
        return arr

    _record_stat("misses")
    if active_mode == "require":
        raise CacheMissError(
            f"embedding matrix cache miss for kind={kind!r}, model={model_id!r}, "
            f"dim={matryoshka_dim}, n={len(text_list)} at {path}"
        )

    arr = await client.embed_texts(text_list, **call_kwargs)
    _atomic_save_npy(path, np.asarray(arr))
    _record_stat("writes")
    return arr


async def embed_query_and_texts(
    client: Any,
    formatted_query: str,
    texts: Sequence[str],
    *,
    kind: str,
    matryoshka_dim: int = 256,
    quantize_int8: bool = False,
    model: str | None = None,
    mode: str | None = None,
    cache_dir: Path | str | None = None,
    **embed_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(query_emb_2d, text_embs_2d)`` keeping query on ``embed_texts`` and texts on the matrix cache."""
    active_mode = embedding_matrix_cache_mode(mode)
    call_kwargs = _build_call_kwargs(matryoshka_dim, quantize_int8, model, embed_kwargs)
    text_list = list(texts)
    if active_mode == "off":
        embs = await client.embed_texts([formatted_query] + text_list, **call_kwargs)
        return embs[0:1], embs[1:]

    doc_embs = await embed_texts_cached(
        client,
        text_list,
        kind=kind,
        matryoshka_dim=matryoshka_dim,
        quantize_int8=quantize_int8,
        model=model,
        mode=active_mode,
        cache_dir=cache_dir,
        **embed_kwargs,
    )
    q_embs = await client.embed_texts([formatted_query], **call_kwargs)
    return q_embs, doc_embs
