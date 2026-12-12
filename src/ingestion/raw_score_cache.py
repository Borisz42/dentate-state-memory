"""Raw Score SQLite Sidecar and pure-CPU two-tier relation assembly for Policy Algebra v10 (U.2).

Stores all candidate entities and relations at or above ``RAW_SCORE_CACHE_FLOOR`` (0.30)
in deterministic JSON keyed by ``(chunk_cid, extractor_id)``, enabling CPU-only threshold
sweeps without re-running GLiNER on GPU.

Obeys ``DENTATE_DATA_ROOT`` read-only guards via ``src.core.paths``.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence

from src.core.paths import data_rel, is_guarded, open_cache_readonly, readonly_write_skipped
from src.core.types import HyperEdgeRecord
from src.ingestion.span_relation_models import (
    DEFAULT_V10_ADJACENCY_THRESHOLD,
    DEFAULT_V10_RELATION_THRESHOLD,
    RAW_SCORE_CACHE_FLOOR,
    ExtractedEntity,
    ExtractedRelation,
)

_RAW_SCORE_DDL = (
    "CREATE TABLE IF NOT EXISTS raw_score_cache ("
    "chunk_cid BLOB NOT NULL, "
    "extractor_id TEXT NOT NULL, "
    "payload TEXT NOT NULL, "
    "created_at REAL NOT NULL, "
    "PRIMARY KEY (chunk_cid, extractor_id))"
)


def default_raw_score_cache_path() -> Path:
    """Resolve the default v10 raw score cache path under ``DENTATE_DATA_ROOT``."""
    return data_rel("cache", "raw_scores_v10_0.sqlite")


def edge_tier(edge: HyperEdgeRecord) -> int:
    """Return tier of ``edge`` (1 for Tier-1 and legacy v8/v9 edges, 2 for Tier-2 adjacency edges)."""
    return int((edge.qualifiers or {}).get("tier", 1))


def assemble_tiered_relations(
    raw_relations: Sequence[ExtractedRelation],
    *,
    relation_threshold: float = DEFAULT_V10_RELATION_THRESHOLD,
    adjacency_threshold: float = DEFAULT_V10_ADJACENCY_THRESHOLD,
    build_tier2: bool = True,
) -> tuple[list[ExtractedRelation], list[ExtractedRelation]]:
    """Pure-CPU split of raw candidate relations into Tier 1 (typed) and Tier 2 (adjacency-only).

    - Tier 1: ``rel_score >= relation_threshold``
    - Tier 2: only if ``build_tier2=True``, not in Tier 1, and ``adj_score >= adjacency_threshold``
    """
    tier1: list[ExtractedRelation] = []
    tier2: list[ExtractedRelation] = []
    for rel in raw_relations:
        rel_score = rel.relation_score if rel.relation_score is not None else rel.score
        adj_score = rel.adjacency_score if rel.adjacency_score is not None else rel.score
        if rel_score >= relation_threshold:
            tier1.append(rel)
        elif build_tier2 and adj_score >= adjacency_threshold:
            tier2.append(rel)
    return tier1, tier2


def _serialize_payload(
    entities: Sequence[ExtractedEntity],
    relations: Sequence[ExtractedRelation],
    *,
    floor: float = RAW_SCORE_CACHE_FLOOR,
) -> str:
    ent_rows = [asdict(e) for e in entities]
    rel_rows: list[dict[str, Any]] = []
    for r in relations:
        max_s = max(
            s for s in (r.score, r.relation_score, r.adjacency_score) if s is not None
        )
        if max_s < floor:
            continue
        rel_rows.append(asdict(r))
    return json.dumps(dict(entities=ent_rows, relations=rel_rows), sort_keys=True, separators=(",", ":"))


def _deserialize_payload(payload_str: str) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
    data = json.loads(payload_str)
    entities = [
        ExtractedEntity(
            start=int(e["start"]),
            end=int(e["end"]),
            text=str(e["text"]),
            label=str(e["label"]),
            score=float(e["score"]),
        )
        for e in data.get("entities", [])
    ]
    relations = [
        ExtractedRelation(
            head_text=str(r["head_text"]),
            tail_text=str(r["tail_text"]),
            relation=str(r["relation"]),
            score=float(r["score"]),
            head_span=(int(r["head_span"][0]), int(r["head_span"][1])) if r.get("head_span") is not None else None,
            tail_span=(int(r["tail_span"][0]), int(r["tail_span"][1])) if r.get("tail_span") is not None else None,
            relation_score=float(r["relation_score"]) if r.get("relation_score") is not None else None,
            adjacency_score=float(r["adjacency_score"]) if r.get("adjacency_score") is not None else None,
        )
        for r in data.get("relations", [])
    ]
    return entities, relations


def _open_raw_score_db(db_path: Path | str) -> sqlite3.Connection:
    if str(db_path) == ":memory:":
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.execute(_RAW_SCORE_DDL + ";")
        return conn
    p = Path(db_path)
    if is_guarded(p):
        return open_cache_readonly(p, _RAW_SCORE_DDL, check_same_thread=False)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute(_RAW_SCORE_DDL + ";")
    return conn


class RawScoreCache:
    """SQLite sidecar caching raw GLiNER-Relex entity/relation candidates at or above ``RAW_SCORE_CACHE_FLOOR``."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path: Path | str = default_raw_score_cache_path() if db_path is None else db_path
        self._conn = _open_raw_score_db(self.db_path)

    def put(
        self,
        chunk_cid: bytes,
        extractor_id: str,
        entities: Sequence[ExtractedEntity],
        relations: Sequence[ExtractedRelation],
        *,
        floor: float = RAW_SCORE_CACHE_FLOOR,
    ) -> None:
        payload = _serialize_payload(entities, relations, floor=floor)
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO raw_score_cache (chunk_cid, extractor_id, payload, created_at) "
                "VALUES (?, ?, ?, ?)",
                (chunk_cid, str(extractor_id), payload, time.time()),
            )
            self._conn.commit()
        except sqlite3.OperationalError as exc:
            if not readonly_write_skipped(exc, "RawScoreCache"):
                raise

    def get(
        self,
        chunk_cid: bytes,
        extractor_id: str,
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation]] | None:
        row = self._conn.execute(
            "SELECT payload FROM raw_score_cache WHERE chunk_cid = ? AND extractor_id = ?",
            (chunk_cid, str(extractor_id)),
        ).fetchone()
        if row is None:
            return None
        return _deserialize_payload(row[0])

    def has(self, chunk_cid: bytes, extractor_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM raw_score_cache WHERE chunk_cid = ? AND extractor_id = ?",
            (chunk_cid, str(extractor_id)),
        ).fetchone()
        return row is not None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()

    def __enter__(self) -> RawScoreCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
