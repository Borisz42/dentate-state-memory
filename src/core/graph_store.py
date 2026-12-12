"""SQLite-backed hypergraph store, content-addressed DeltaPageTable, and UnionFindTable.

Provides WAL-mode SQLite persistence for NodeRecord, HyperEdgeRecord,
UnaryAttributeRecord, and EdgeProvenance with multi-entity role bindings
and content-addressed chunk caching (DeltaPageTable) keyed by (chunk_cid, extractor_id).
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

import numpy as np

from src.core.paths import data_rel, guard_write, is_guarded, open_cache_readonly, readonly_write_skipped
from src.core.types import (
    ACTIVE_INFINITY,
    CacheMissError,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    NodeType,
    RoleType,
    UnaryAttributeRecord,
    blake3_cid,
)


class UnionFindTable:
    """Disjoint-Set (Union-Find) table for O(alpha(N)) entity coreference & synonymy closure.

    Maps entity identifiers (bytes or str) to canonical root CIDs with path compression.
    """

    def __init__(self) -> None:
        self._parent: dict[bytes | str, bytes | str] = {}
        self._rank: dict[bytes | str, int] = {}

    def register(self, cid: bytes | str) -> None:
        if cid not in self._parent:
            self._parent[cid] = cid
            self._rank[cid] = 0

    def find(self, cid: bytes | str) -> bytes | str:
        """Find canonical root with path compression."""
        if cid not in self._parent:
            self.register(cid)
            return cid
        root = cid
        while self._parent[root] != root:
            root = self._parent[root]
        curr = cid
        while curr != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, cid_a: bytes | str, cid_b: bytes | str) -> bytes | str:
        """Union two CIDs; returns the winning canonical root."""
        root_a = self.find(cid_a)
        root_b = self.find(cid_b)
        if root_a == root_b:
            return root_a

        rank_a = self._rank.get(root_a, 0)
        rank_b = self._rank.get(root_b, 0)

        if rank_a < rank_b:
            self._parent[root_a] = root_b
            return root_b
        elif rank_a > rank_b:
            self._parent[root_b] = root_a
            return root_a
        else:
            self._parent[root_b] = root_a
            self._rank[root_a] = rank_a + 1
            return root_a

    def are_connected(self, cid_a: bytes | str, cid_b: bytes | str) -> bool:
        return self.find(cid_a) == self.find(cid_b)

    def get_canonical_map(self) -> dict[bytes | str, bytes | str]:
        """Return full mapping of registered CIDs to their canonical roots."""
        return {k: self.find(k) for k in self._parent}


DEFAULT_DELTA_CACHE_PATH: str = data_rel("cache", "delta_cache_v8_0.sqlite").as_posix()
FALLBACK_DELTA_CACHE_PATH: str = data_rel("cache", "delta_cache_v7_1.sqlite").as_posix()
STORE_SCHEMA_VERSION: int = 2


# Store versions that share another version's extraction cache: the extraction (GLiNER-Relex output per chunk) did not
# change, only what ingestion does with it afterwards (interval closure, reconsolidation, store writes). plan07 S6
# (EXP-38) fixes changed closure, so stores moved to gliner_relex_v8_3 while the chunk extractions stay those cached
# under gliner_relex_v8_2.
EXTRACTION_CACHE_ALIASES: dict[str, str] = {"gliner_relex_v8_3": "gliner_relex_v8_2"}


def extraction_cache_id(extractor_id: str) -> str:
    """The extractor id under which chunk extractions are cached for a store version (identity unless aliased)."""
    return EXTRACTION_CACHE_ALIASES.get(extractor_id, extractor_id)


_DELTA_DDL = (
    "CREATE TABLE IF NOT EXISTS delta_page_cache (chunk_cid BLOB NOT NULL, extractor_id TEXT NOT NULL, "
    "payload TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (chunk_cid, extractor_id))"
)


def _open_delta_cache(d_path: Path) -> sqlite3.Connection:
    """Open the persistent chunk cache. Under an env-set data root (DENTATE_DATA_ROOT) it is read-only and puts are
    skipped (see DeltaPageTable.put_*); otherwise exactly the historical WAL read-write connection."""
    if is_guarded(d_path):
        return open_cache_readonly(d_path, _DELTA_DDL, check_same_thread=False)
    conn = sqlite3.connect(str(d_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute(_DELTA_DDL + ";")
    return conn


class DeltaPageTable:
    """Content-addressed chunk cache keyed by (chunk_cid, extractor_id).

    Prevents redundant re-extraction of identical discourse chunks across runs.
    """

    _shared_conn: sqlite3.Connection | None = None
    _shared_mem_cache: dict[tuple[bytes, str], dict[str, Any]] = {}

    def __init__(self, db_conn: sqlite3.Connection | str | Path | None = None) -> None:
        self._is_memory = (isinstance(db_conn, (str, Path)) and str(db_conn) == ":memory:")
        if isinstance(db_conn, (str, Path)):
            cache_path = str(db_conn)
            if cache_path == ":memory:":
                conn = sqlite3.connect(":memory:")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS delta_page_cache (
                        chunk_cid BLOB NOT NULL,
                        extractor_id TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (chunk_cid, extractor_id)
                    );
                    """
                )
                self._conn = conn
            else:
                d_path = Path(cache_path)
                if not is_guarded(d_path):
                    d_path.parent.mkdir(parents=True, exist_ok=True)
                is_default = (str(d_path) == str(Path(DEFAULT_DELTA_CACHE_PATH)))
                if is_default and DeltaPageTable._shared_conn is not None:
                    self._conn = DeltaPageTable._shared_conn
                else:
                    conn = _open_delta_cache(d_path)
                    if is_default:
                        DeltaPageTable._shared_conn = conn
                    self._conn = conn
        elif db_conn is None:
            if DeltaPageTable._shared_conn is None:
                d_path = Path(DEFAULT_DELTA_CACHE_PATH)
                if not is_guarded(d_path):
                    d_path.parent.mkdir(parents=True, exist_ok=True)
                conn = _open_delta_cache(d_path)
                DeltaPageTable._shared_conn = conn
            self._conn = DeltaPageTable._shared_conn
        else:
            self._conn = db_conn
        self._mem_cache: dict[tuple[bytes, str], dict[str, Any]] = {}

    def get_cached_chunk(self, chunk_cid: bytes, extractor_id: str) -> dict[str, Any] | None:
        extractor_id = extraction_cache_id(extractor_id)
        key = (chunk_cid, extractor_id)
        if key in self._mem_cache:
            return self._mem_cache[key]
        if self._conn is None or self._conn is DeltaPageTable._shared_conn:
            if key in DeltaPageTable._shared_mem_cache:
                return DeltaPageTable._shared_mem_cache[key]

        conn = self._conn or DeltaPageTable._shared_conn
        if conn is not None:
            cursor = conn.execute(
                "SELECT payload FROM delta_page_cache WHERE chunk_cid = ? AND extractor_id = ?",
                (chunk_cid, extractor_id),
            )
            row = cursor.fetchone()
            if not row and "_v8_0" in extractor_id:
                v73_id = extractor_id.replace("_v8_0", "_v7_3")
                cursor = conn.execute(
                    "SELECT payload FROM delta_page_cache WHERE chunk_cid = ? AND extractor_id = ?",
                    (chunk_cid, v73_id),
                )
                row = cursor.fetchone()

            if not row and not getattr(self, "_is_memory", False) and "_v8_0" in extractor_id and Path(FALLBACK_DELTA_CACHE_PATH).exists():
                try:
                    fconn = sqlite3.connect(FALLBACK_DELTA_CACHE_PATH)
                    cand_ids = [extractor_id, extractor_id.replace("_v8_0", "_v7_3")]
                    for cand_id in cand_ids:
                        fcur = fconn.execute(
                            "SELECT payload FROM delta_page_cache WHERE chunk_cid = ? AND extractor_id = ?",
                            (chunk_cid, cand_id),
                        )
                        frow = fcur.fetchone()
                        if frow:
                            row = frow
                            try:
                                conn.execute(
                                    "INSERT OR REPLACE INTO delta_page_cache (chunk_cid, extractor_id, payload, created_at) VALUES (?, ?, ?, ?)",
                                    (chunk_cid, extractor_id, row[0], time.time()),
                                )
                                conn.commit()
                            except Exception:
                                pass
                            break
                    fconn.close()
                except Exception:
                    pass

            if row:
                payload = json.loads(row[0])
                self._mem_cache[key] = payload
                if self._conn is None or self._conn is DeltaPageTable._shared_conn:
                    DeltaPageTable._shared_mem_cache[key] = payload
                return payload
        return None

    def put_cached_chunk(
        self,
        chunk_cid: bytes,
        extractor_id: str,
        payload: dict[str, Any],
    ) -> None:
        extractor_id = extraction_cache_id(extractor_id)
        key = (chunk_cid, extractor_id)
        self._mem_cache[key] = payload
        if self._conn is None or self._conn is DeltaPageTable._shared_conn:
            DeltaPageTable._shared_mem_cache[key] = payload

        conn = self._conn or DeltaPageTable._shared_conn
        if conn is not None:
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO delta_page_cache (chunk_cid, extractor_id, payload, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk_cid, extractor_id, json.dumps(payload), time.time()),
                )
                conn.commit()
            except sqlite3.OperationalError as exc:
                if not readonly_write_skipped(exc, "DeltaPageTable"):
                    raise

    def put_cached_chunks_batch(
        self,
        entries: list[tuple[bytes, str, dict[str, Any]]],
    ) -> None:
        if not entries:
            return
        entries = [(cid, extraction_cache_id(xid), payload) for cid, xid, payload in entries]
        now = time.time()
        for chunk_cid, extractor_id, payload in entries:
            key = (chunk_cid, extractor_id)
            self._mem_cache[key] = payload
            if self._conn is None or self._conn is DeltaPageTable._shared_conn:
                DeltaPageTable._shared_mem_cache[key] = payload

        conn = self._conn or DeltaPageTable._shared_conn
        if conn is not None:
            records = [
                (chunk_cid, extractor_id, json.dumps(payload), now)
                for chunk_cid, extractor_id, payload in entries
            ]
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO delta_page_cache (chunk_cid, extractor_id, payload, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    records,
                )
                conn.commit()
            except sqlite3.OperationalError as exc:
                if not readonly_write_skipped(exc, "DeltaPageTable"):
                    raise

    def has_chunk(self, chunk_cid: bytes, extractor_id: str) -> bool:
        return self.get_cached_chunk(chunk_cid, extractor_id) is not None


_INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_edges_active ON hyperedges(t_end);",
    "CREATE INDEX IF NOT EXISTS idx_edges_predicate ON hyperedges(predicate);",
    "CREATE INDEX IF NOT EXISTS idx_edges_active_lookup ON hyperedges(predicate, t_end);",
    "CREATE INDEX IF NOT EXISTS idx_unary_active ON unary_attributes(t_end);",
    "CREATE INDEX IF NOT EXISTS idx_unary_entity ON unary_attributes(entity_cid);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(entity_label);",
)


# Keys under which RB1 event times travel on ``HyperEdgeRecord.qualifiers`` (absent unless the store has them).
EVENT_TIME_START_KEY = "t_valid_start"
EVENT_TIME_END_KEY = "t_valid_end"
EVENT_TIME_GRAN_KEY = "t_valid_gran"


class SQLiteHyperGraphStore:
    """Persistent WAL-mode SQLite hypergraph store for Dentate v7.1."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        delta_cache_path: Path | str | None = DEFAULT_DELTA_CACHE_PATH,
        bulk_pragmas: bool = False,
        check_same_thread: bool = True,
        defer_indexes: bool = False,
    ) -> None:
        self.db_path = str(db_path)
        self._defer_indexes = bool(defer_indexes)
        self._indexes_built = not self._defer_indexes
        self.phase_timings: dict[str, float] = {
            "edge_write": 0.0,
            "interval_update": 0.0,
            "index_build": 0.0,
        }
        _ro_store = False
        if self.db_path != ":memory:" and is_guarded(self.db_path):
            # DENTATE_DATA_ROOT set: an existing store is opened read-only; building a new one is refused
            if not Path(self.db_path).exists():
                guard_write(self.db_path)
            _ro_store = True
            self.conn = sqlite3.connect(f"file:{Path(self.db_path).resolve().as_posix()}?mode=ro", uri=True,
                                        check_same_thread=check_same_thread)
        else:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path, check_same_thread=check_same_thread)
        self.conn.row_factory = sqlite3.Row

        if self.db_path != ":memory:" and not _ro_store:
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            if bulk_pragmas:  # plan07 S5 scale track (default off): large stores, big write transactions
                self.conn.execute("PRAGMA cache_size = -131072;")  # 128 MiB page cache
                self.conn.execute("PRAGMA temp_store = MEMORY;")
                self.conn.execute("PRAGMA wal_autocheckpoint = 20000;")  # fewer checkpoints during a bulk write

        self._init_tables(create_indexes=not self._defer_indexes)
        if delta_cache_path is not None:
            if str(delta_cache_path) == ":memory:":
                self._delta_conn = sqlite3.connect(":memory:")
                self._delta_conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS delta_page_cache (
                        chunk_cid BLOB NOT NULL,
                        extractor_id TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (chunk_cid, extractor_id)
                    );
                    """
                )
            else:
                d_path = Path(delta_cache_path)
                is_default = (str(d_path) == str(Path(DEFAULT_DELTA_CACHE_PATH)))
                if is_default:
                    if DeltaPageTable._shared_conn is None:
                        if not is_guarded(d_path):
                            d_path.parent.mkdir(parents=True, exist_ok=True)
                        conn = _open_delta_cache(d_path)
                        DeltaPageTable._shared_conn = conn
                    self._delta_conn = DeltaPageTable._shared_conn
                else:
                    if not is_guarded(d_path):
                        d_path.parent.mkdir(parents=True, exist_ok=True)
                    self._delta_conn = _open_delta_cache(d_path)
            self.delta_page_table = DeltaPageTable(self._delta_conn)
        else:
            self.delta_page_table = DeltaPageTable(self.conn)
        self.union_find = UnionFindTable()

    def _init_tables(self, create_indexes: bool = True) -> None:
        cur = self.conn.cursor()
        existing_tables = {
            r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        core_tables = {"nodes", "hyperedges", "unary_attributes", "provenance", "synonymy_edges", "delta_page_cache"}
        if core_tables <= existing_tables:
            # opening an existing store stays read-only (G21: as before P8-I); a deferred-index store gets its
            # indexes from ensure_indexes() in the fast-finalise path before it is published
            self._indexes_built = True
            return
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS nodes (
                cid BLOB PRIMARY KEY,
                name TEXT NOT NULL,
                node_type INTEGER NOT NULL,
                entity_label TEXT NOT NULL,
                aliases TEXT NOT NULL,
                embedding BLOB
            );

            CREATE TABLE IF NOT EXISTS hyperedges (
                edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicate TEXT NOT NULL,
                role_bindings TEXT NOT NULL,
                polarity INTEGER NOT NULL,
                t_start INTEGER NOT NULL,
                t_end INTEGER NOT NULL,
                t_qualifier TEXT,
                quantity_val REAL,
                quantity_unit TEXT,
                provenance_id INTEGER,
                confidence REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS unary_attributes (
                attr_id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_cid BLOB NOT NULL,
                attribute TEXT NOT NULL,
                polarity INTEGER NOT NULL,
                t_start INTEGER NOT NULL,
                t_end INTEGER NOT NULL,
                t_qualifier TEXT,
                provenance_id INTEGER,
                confidence REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS provenance (
                provenance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                verbatim_text TEXT NOT NULL,
                chunk_cid BLOB NOT NULL,
                embedding BLOB
            );

            CREATE TABLE IF NOT EXISTS synonymy_edges (
                cid_a BLOB NOT NULL,
                cid_b BLOB NOT NULL,
                confidence REAL NOT NULL,
                PRIMARY KEY (cid_a, cid_b)
            );

            CREATE TABLE IF NOT EXISTS delta_page_cache (
                chunk_cid BLOB NOT NULL,
                extractor_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (chunk_cid, extractor_id)
            );
            """
        )
        if create_indexes:
            self._create_indexes_in_tx()
            self._indexes_built = True
        else:
            self._indexes_built = False
        self.conn.commit()

    def _create_indexes_in_tx(self) -> None:
        """Execute secondary index DDL within the caller's active transaction."""
        for stmt in _INDEX_STATEMENTS:
            self.conn.execute(stmt)

    def ensure_indexes(self) -> float:
        """Create deferred secondary indexes in one transaction; returns elapsed seconds."""
        t0 = time.perf_counter()
        with self.conn:
            self._create_indexes_in_tx()
        self._indexes_built = True
        elapsed = time.perf_counter() - t0
        self.phase_timings["index_build"] += elapsed
        return elapsed

    # -------------------------------------------------------------------------
    # Node operations
    # -------------------------------------------------------------------------

    def upsert_node(self, node: NodeRecord) -> None:
        emb_blob = node.embedding.tobytes() if node.embedding is not None else None
        aliases_json = json.dumps(sorted(node.aliases))
        self.conn.execute(
            """
            INSERT INTO nodes (cid, name, node_type, entity_label, aliases, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(cid) DO UPDATE SET
                name = excluded.name,
                node_type = excluded.node_type,
                entity_label = excluded.entity_label,
                aliases = excluded.aliases,
                embedding = COALESCE(excluded.embedding, nodes.embedding)
            """,
            (node.cid, node.name, int(node.node_type), node.entity_label, aliases_json, emb_blob),
        )
        self.conn.commit()

    def upsert_nodes_batch(self, nodes: Iterable[NodeRecord]) -> None:
        rows = []
        for node in nodes:
            emb_blob = node.embedding.tobytes() if node.embedding is not None else None
            aliases_json = json.dumps(sorted(node.aliases))
            rows.append((node.cid, node.name, int(node.node_type), node.entity_label, aliases_json, emb_blob))
        self.conn.executemany(
            """
            INSERT INTO nodes (cid, name, node_type, entity_label, aliases, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(cid) DO UPDATE SET
                name = excluded.name,
                node_type = excluded.node_type,
                entity_label = excluded.entity_label,
                aliases = excluded.aliases,
                embedding = COALESCE(excluded.embedding, nodes.embedding)
            """,
            rows,
        )
        self.conn.commit()

    def insert_nodes_batch(self, nodes: Iterable[NodeRecord]) -> None:
        """Alias for upsert_nodes_batch to provide uniform batch insert interface."""
        self.upsert_nodes_batch(nodes)

    def get_node(self, cid: bytes) -> NodeRecord | None:
        cur = self.conn.execute("SELECT * FROM nodes WHERE cid = ?", (cid,))
        row = cur.fetchone()
        if not row:
            return None
        return self._row_to_node(row)

    def get_all_nodes(self) -> dict[bytes, NodeRecord]:
        cur = self.conn.execute("SELECT * FROM nodes")
        out: dict[bytes, NodeRecord] = {}
        for row in cur.fetchall():
            node = self._row_to_node(row)
            out[node.cid] = node
        return out

    def _row_to_node(self, row: sqlite3.Row) -> NodeRecord:
        raw_emb = row["embedding"]
        emb = np.frombuffer(raw_emb, dtype=np.int8) if raw_emb else None
        aliases = set(json.loads(row["aliases"])) if row["aliases"] else set()
        return NodeRecord(
            cid=row["cid"],
            name=row["name"],
            node_type=NodeType(row["node_type"]),
            entity_label=row["entity_label"],
            aliases=aliases,
            embedding=emb,
        )

    # -------------------------------------------------------------------------
    # HyperEdge operations
    # -------------------------------------------------------------------------

    def insert_hyperedge(self, edge: HyperEdgeRecord) -> int:
        role_json = json.dumps(
            {str(int(role)): [c.hex() for c in cids] for role, cids in edge.role_bindings.items()}
        )
        if edge.edge_id > 0:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO hyperedges
                (edge_id, predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val, quantity_unit, provenance_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.edge_id,
                    edge.predicate,
                    role_json,
                    int(edge.polarity),
                    edge.t_start,
                    edge.t_end,
                    edge.t_qualifier,
                    edge.quantity_val,
                    edge.quantity_unit,
                    edge.provenance_id,
                    edge.confidence,
                ),
            )
            self.conn.commit()
            return edge.edge_id
        else:
            cur = self.conn.execute(
                """
                INSERT INTO hyperedges
                (predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val, quantity_unit, provenance_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.predicate,
                    role_json,
                    int(edge.polarity),
                    edge.t_start,
                    edge.t_end,
                    edge.t_qualifier,
                    edge.quantity_val,
                    edge.quantity_unit,
                    edge.provenance_id,
                    edge.confidence,
                ),
            )
            self.conn.commit()
            assigned_id = cur.lastrowid or 1
            edge.edge_id = assigned_id
            return assigned_id

    def _insert_edges_in_tx(self, edges: Iterable[HyperEdgeRecord]) -> list[int]:
        """Insert hyperedges inside the caller's active transaction, using executemany when all ids are explicit."""
        edges_list = list(edges)
        if not edges_list:
            return []
        if all(e.edge_id > 0 for e in edges_list):
            rows = [
                (
                    e.edge_id,
                    e.predicate,
                    json.dumps({str(int(r)): [c.hex() for c in cids] for r, cids in e.role_bindings.items()}),
                    int(e.polarity),
                    e.t_start,
                    e.t_end,
                    e.t_qualifier,
                    e.quantity_val,
                    e.quantity_unit,
                    e.provenance_id,
                    e.confidence,
                )
                for e in edges_list
            ]
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO hyperedges
                (edge_id, predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val, quantity_unit, provenance_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return [e.edge_id for e in edges_list]

        assigned_ids: list[int] = []
        cur = self.conn.cursor()
        for edge in edges_list:
            role_json = json.dumps(
                {str(int(role)): [c.hex() for c in cids] for role, cids in edge.role_bindings.items()}
            )
            if edge.edge_id > 0:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO hyperedges
                    (edge_id, predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val, quantity_unit, provenance_id, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edge.edge_id,
                        edge.predicate,
                        role_json,
                        int(edge.polarity),
                        edge.t_start,
                        edge.t_end,
                        edge.t_qualifier,
                        edge.quantity_val,
                        edge.quantity_unit,
                        edge.provenance_id,
                        edge.confidence,
                    ),
                )
                assigned_ids.append(edge.edge_id)
            else:
                cur.execute(
                    """
                    INSERT INTO hyperedges
                    (predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val, quantity_unit, provenance_id, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edge.predicate,
                        role_json,
                        int(edge.polarity),
                        edge.t_start,
                        edge.t_end,
                        edge.t_qualifier,
                        edge.quantity_val,
                        edge.quantity_unit,
                        edge.provenance_id,
                        edge.confidence,
                    ),
                )
                assigned_id = cur.lastrowid or 1
                edge.edge_id = assigned_id
                assigned_ids.append(assigned_id)
        return assigned_ids

    def insert_edges_batch(self, edges: Iterable[HyperEdgeRecord]) -> list[int]:
        """Batch insert hyperedges in a single transaction."""
        with self.conn:
            return self._insert_edges_in_tx(edges)

    def apply_reconsolidation_updates(
        self,
        new_edges: Iterable[HyperEdgeRecord] = (),
        edge_interval_updates: list[tuple[int, int]] | Iterable[tuple[int, int]] = (),
        attr_interval_updates: list[tuple[int, int]] | Iterable[tuple[int, int]] = (),
        *,
        build_indexes: bool = False,
    ) -> None:
        """Apply reconsolidation inserts, interval updates, and deferred index creation in one transaction."""
        new_edges_list = list(new_edges)
        edge_updates_list = list(edge_interval_updates)
        attr_updates_list = list(attr_interval_updates)
        should_build_idx = bool(build_indexes and not self._indexes_built)
        if not new_edges_list and not edge_updates_list and not attr_updates_list and not should_build_idx:
            return
        with self.conn:
            if new_edges_list:
                t_w0 = time.perf_counter()
                self._insert_edges_in_tx(new_edges_list)
                self.phase_timings["edge_write"] += time.perf_counter() - t_w0
            if edge_updates_list:
                self.update_hyperedge_intervals_batch(edge_updates_list, commit=False)
            if attr_updates_list:
                self.update_unary_intervals_batch(attr_updates_list, commit=False)
            if should_build_idx:
                t_idx0 = time.perf_counter()
                self._create_indexes_in_tx()
                self._indexes_built = True
                self.phase_timings["index_build"] += time.perf_counter() - t_idx0

    # -------------------------------------------------------------------------
    # RB1 bi-temporal event time (optional columns, added lazily; epoch days, NULL = unknown / open)
    # -------------------------------------------------------------------------

    def has_event_time_schema(self) -> bool:
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(hyperedges)").fetchall()}
        return "t_valid_start" in cols

    def ensure_event_time_schema(self) -> None:
        """Add the nullable ``t_valid_start`` / ``t_valid_end`` / ``t_valid_gran`` columns (idempotent)."""
        if self.has_event_time_schema():
            return
        with self.conn:
            self.conn.execute("ALTER TABLE hyperedges ADD COLUMN t_valid_start INTEGER;")
            self.conn.execute("ALTER TABLE hyperedges ADD COLUMN t_valid_end INTEGER;")
            self.conn.execute("ALTER TABLE hyperedges ADD COLUMN t_valid_gran TEXT;")

    def update_hyperedge_valid_times_batch(
        self,
        updates: Iterable[tuple[int | None, int | None, str | None, int]],
    ) -> None:
        """Batch write ``(t_valid_start, t_valid_end, t_valid_gran, edge_id)``; adds the columns when missing."""
        rows = list(updates)
        if not rows:
            return
        self.ensure_event_time_schema()
        with self.conn:
            self.conn.executemany(
                "UPDATE hyperedges SET t_valid_start = ?, t_valid_end = ?, t_valid_gran = ? WHERE edge_id = ?",
                rows,
            )

    def update_hyperedge_interval(self, edge_id: int, t_end: int) -> None:
        self.conn.execute(
            "UPDATE hyperedges SET t_end = ? WHERE edge_id = ?",
            (t_end, edge_id),
        )
        self.conn.commit()

    def update_hyperedge_intervals_batch(
        self,
        updates: list[tuple[int, int]],
        *,
        commit: bool = True,
    ) -> None:
        """Batch update t_end for multiple hyperedges in a single transaction (t_end, edge_id)."""
        if not updates:
            return
        t0 = time.perf_counter()
        if commit:
            with self.conn:
                self.conn.executemany(
                    "UPDATE hyperedges SET t_end = ? WHERE edge_id = ?",
                    updates,
                )
        else:
            self.conn.executemany(
                "UPDATE hyperedges SET t_end = ? WHERE edge_id = ?",
                updates,
            )
        self.phase_timings["interval_update"] += time.perf_counter() - t0

    def get_all_edges(self) -> list[HyperEdgeRecord]:
        cur = self.conn.execute("SELECT * FROM hyperedges ORDER BY edge_id ASC")
        return [self._row_to_edge(row) for row in cur.fetchall()]

    def get_active_edges(self) -> list[HyperEdgeRecord]:
        cur = self.conn.execute("SELECT * FROM hyperedges WHERE t_end = ? ORDER BY edge_id ASC", (ACTIVE_INFINITY,))
        return [self._row_to_edge(row) for row in cur.fetchall()]

    def _row_to_edge(self, row: sqlite3.Row) -> HyperEdgeRecord:
        raw_roles = json.loads(row["role_bindings"]) if row["role_bindings"] else {}
        role_bindings: dict[RoleType, list[bytes]] = {
            RoleType(int(k)): [bytes.fromhex(h) for h in hex_list]
            for k, hex_list in raw_roles.items()
        }
        edge = HyperEdgeRecord(
            edge_id=row["edge_id"],
            predicate=row["predicate"],
            role_bindings=role_bindings,
            polarity=EpistemicPolarity(row["polarity"]),
            t_start=row["t_start"],
            t_end=row["t_end"],
            t_qualifier=row["t_qualifier"] or "",
            quantity_val=row["quantity_val"],
            quantity_unit=row["quantity_unit"] or "",
            provenance_id=row["provenance_id"] or 0,
            confidence=row["confidence"],
        )
        # RB1 event-time columns exist only in stores annotated by the RB1 pass; older stores are read unchanged
        if "t_valid_start" in row.keys() and row["t_valid_start"] is not None:
            edge.qualifiers[EVENT_TIME_START_KEY] = int(row["t_valid_start"])
            if row["t_valid_end"] is not None:
                edge.qualifiers[EVENT_TIME_END_KEY] = int(row["t_valid_end"])
            if row["t_valid_gran"] is not None:
                edge.qualifiers[EVENT_TIME_GRAN_KEY] = str(row["t_valid_gran"])
        return edge

    # -------------------------------------------------------------------------
    # Unary Attribute operations
    # -------------------------------------------------------------------------

    def insert_unary_attribute(self, attr: UnaryAttributeRecord) -> int:
        if attr.attr_id > 0:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO unary_attributes
                (attr_id, entity_cid, attribute, polarity, t_start, t_end, t_qualifier, provenance_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attr.attr_id,
                    attr.entity_cid,
                    attr.attribute,
                    int(attr.polarity),
                    attr.t_start,
                    attr.t_end,
                    attr.t_qualifier,
                    attr.provenance_id,
                    attr.confidence,
                ),
            )
            self.conn.commit()
            return attr.attr_id
        else:
            cur = self.conn.execute(
                """
                INSERT INTO unary_attributes
                (entity_cid, attribute, polarity, t_start, t_end, t_qualifier, provenance_id, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attr.entity_cid,
                    attr.attribute,
                    int(attr.polarity),
                    attr.t_start,
                    attr.t_end,
                    attr.t_qualifier,
                    attr.provenance_id,
                    attr.confidence,
                ),
            )
            self.conn.commit()
            assigned_id = cur.lastrowid or 1
            attr.attr_id = assigned_id
            return assigned_id

    def insert_attributes_batch(self, attrs: Iterable[UnaryAttributeRecord]) -> list[int]:
        """Batch insert unary attributes in a single transaction."""
        assigned_ids: list[int] = []
        with self.conn:
            cur = self.conn.cursor()
            for attr in attrs:
                if attr.attr_id > 0:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO unary_attributes
                        (attr_id, entity_cid, attribute, polarity, t_start, t_end, t_qualifier, provenance_id, confidence)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            attr.attr_id,
                            attr.entity_cid,
                            attr.attribute,
                            int(attr.polarity),
                            attr.t_start,
                            attr.t_end,
                            attr.t_qualifier,
                            attr.provenance_id,
                            attr.confidence,
                        ),
                    )
                    assigned_ids.append(attr.attr_id)
                else:
                    cur.execute(
                        """
                        INSERT INTO unary_attributes
                        (entity_cid, attribute, polarity, t_start, t_end, t_qualifier, provenance_id, confidence)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            attr.entity_cid,
                            attr.attribute,
                            int(attr.polarity),
                            attr.t_start,
                            attr.t_end,
                            attr.t_qualifier,
                            attr.provenance_id,
                            attr.confidence,
                        ),
                    )
                    assigned_id = cur.lastrowid or 1
                    attr.attr_id = assigned_id
                    assigned_ids.append(assigned_id)
        return assigned_ids

    def update_unary_interval(self, attr_id: int, t_end: int) -> None:
        self.conn.execute(
            "UPDATE unary_attributes SET t_end = ? WHERE attr_id = ?",
            (t_end, attr_id),
        )
        self.conn.commit()

    def update_unary_intervals_batch(
        self,
        updates: list[tuple[int, int]],
        *,
        commit: bool = True,
    ) -> None:
        """Batch update t_end for multiple unary attributes in a single transaction (t_end, attr_id)."""
        if not updates:
            return
        t0 = time.perf_counter()
        if commit:
            with self.conn:
                self.conn.executemany(
                    "UPDATE unary_attributes SET t_end = ? WHERE attr_id = ?",
                    updates,
                )
        else:
            self.conn.executemany(
                "UPDATE unary_attributes SET t_end = ? WHERE attr_id = ?",
                updates,
            )
        self.phase_timings["interval_update"] += time.perf_counter() - t0

    def get_all_unary_attributes(self) -> list[UnaryAttributeRecord]:
        cur = self.conn.execute("SELECT * FROM unary_attributes ORDER BY attr_id ASC")
        return [self._row_to_unary(row) for row in cur.fetchall()]

    def get_active_unary_attributes(self) -> list[UnaryAttributeRecord]:
        cur = self.conn.execute(
            "SELECT * FROM unary_attributes WHERE t_end = ? ORDER BY attr_id ASC",
            (ACTIVE_INFINITY,),
        )
        return [self._row_to_unary(row) for row in cur.fetchall()]

    def get_unary_attributes_by_entity(self, entity_cid: bytes) -> list[UnaryAttributeRecord]:
        cur = self.conn.execute(
            "SELECT * FROM unary_attributes WHERE entity_cid = ? ORDER BY t_start ASC",
            (entity_cid,),
        )
        return [self._row_to_unary(row) for row in cur.fetchall()]

    def _row_to_unary(self, row: sqlite3.Row) -> UnaryAttributeRecord:
        return UnaryAttributeRecord(
            attr_id=row["attr_id"],
            entity_cid=row["entity_cid"],
            attribute=row["attribute"],
            polarity=EpistemicPolarity(row["polarity"]),
            t_start=row["t_start"],
            t_end=row["t_end"],
            t_qualifier=row["t_qualifier"] or "",
            provenance_id=row["provenance_id"] or 0,
            confidence=row["confidence"],
        )

    # -------------------------------------------------------------------------
    # Provenance operations
    # -------------------------------------------------------------------------

    def insert_provenance(self, prov: EdgeProvenance) -> int:
        emb_blob = prov.embedding.tobytes() if prov.embedding is not None else None
        if prov.provenance_id > 0:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO provenance
                (provenance_id, doc_id, chunk_index, char_start, char_end, verbatim_text, chunk_cid, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prov.provenance_id,
                    prov.doc_id,
                    prov.chunk_index,
                    prov.char_start,
                    prov.char_end,
                    prov.verbatim_text,
                    prov.chunk_cid,
                    emb_blob,
                ),
            )
            self.conn.commit()
            return prov.provenance_id
        else:
            cur = self.conn.execute(
                """
                INSERT INTO provenance
                (doc_id, chunk_index, char_start, char_end, verbatim_text, chunk_cid, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prov.doc_id,
                    prov.chunk_index,
                    prov.char_start,
                    prov.char_end,
                    prov.verbatim_text,
                    prov.chunk_cid,
                    emb_blob,
                ),
            )
            self.conn.commit()
            assigned_id = cur.lastrowid or 1
            prov.provenance_id = assigned_id
            return assigned_id

    def insert_provenance_batch(self, provs: Iterable[EdgeProvenance]) -> list[int]:
        """Batch insert provenance records in a single transaction."""
        assigned_ids: list[int] = []
        with self.conn:
            cur = self.conn.cursor()
            for prov in provs:
                emb_blob = prov.embedding.tobytes() if prov.embedding is not None else None
                if prov.provenance_id > 0:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO provenance
                        (provenance_id, doc_id, chunk_index, char_start, char_end, verbatim_text, chunk_cid, embedding)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            prov.provenance_id,
                            prov.doc_id,
                            prov.chunk_index,
                            prov.char_start,
                            prov.char_end,
                            prov.verbatim_text,
                            prov.chunk_cid,
                            emb_blob,
                        ),
                    )
                    assigned_ids.append(prov.provenance_id)
                else:
                    cur.execute(
                        """
                        INSERT INTO provenance
                        (doc_id, chunk_index, char_start, char_end, verbatim_text, chunk_cid, embedding)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            prov.doc_id,
                            prov.chunk_index,
                            prov.char_start,
                            prov.char_end,
                            prov.verbatim_text,
                            prov.chunk_cid,
                            emb_blob,
                        ),
                    )
                    assigned_id = cur.lastrowid or 1
                    prov.provenance_id = assigned_id
                    assigned_ids.append(assigned_id)
        return assigned_ids

    def commit_chunk_batch(
        self,
        nodes: Iterable[NodeRecord] = (),
        edges: Iterable[HyperEdgeRecord] = (),
        attrs: Iterable[UnaryAttributeRecord] = (),
        provenance: EdgeProvenance | Iterable[EdgeProvenance] | None = None,
    ) -> None:
        """Atomically commit a chunk's nodes, edges, attributes, and provenance in one transaction."""
        with self.conn:
            if nodes:
                self.upsert_nodes_batch(nodes)
            if provenance:
                prov_list = [provenance] if isinstance(provenance, EdgeProvenance) else list(provenance)
                self.insert_provenance_batch(prov_list)
            if edges:
                self.insert_edges_batch(edges)
            if attrs:
                self.insert_attributes_batch(attrs)

    def write_document_batched(
        self,
        nodes: Iterable[NodeRecord] = (),
        provenance: Iterable[EdgeProvenance] = (),
        edges: Iterable[HyperEdgeRecord] = (),
        attrs: Iterable[UnaryAttributeRecord] = (),
        chunk_size: int = 5000,
        edge_interval_updates: list[tuple[int, int]] | None = None,
        attr_interval_updates: list[tuple[int, int]] | None = None,
        build_indexes: bool | None = None,
    ) -> None:
        """Persist a whole document's records in ONE transaction with ``executemany`` (plan07 S5 scale track).

        Same rows as the per-record loop of ``NeuralSpanRelationIngester.ingest_document`` (``upsert_nodes_batch``,
        then ``insert_provenance`` / ``insert_hyperedge`` / ``insert_unary_attribute`` per record, each with its own
        commit): same statements, same order, same explicit ids; only the commits are batched. Records with
        ``id <= 0`` are not supported here (the ingester always assigns ids)."""
        node_rows = []
        for node in nodes:
            emb_blob = node.embedding.tobytes() if node.embedding is not None else None
            node_rows.append(
                (node.cid, node.name, int(node.node_type), node.entity_label, json.dumps(sorted(node.aliases)),
                 emb_blob)
            )
        prov_rows = [
            (p.provenance_id, p.doc_id, p.chunk_index, p.char_start, p.char_end, p.verbatim_text, p.chunk_cid,
             p.embedding.tobytes() if p.embedding is not None else None)
            for p in provenance
        ]  # fmt: skip
        edge_rows = [
            (e.edge_id, e.predicate,
             json.dumps({str(int(r)): [c.hex() for c in cids] for r, cids in e.role_bindings.items()}),
             int(e.polarity), e.t_start, e.t_end, e.t_qualifier, e.quantity_val, e.quantity_unit, e.provenance_id,
             e.confidence)
            for e in edges
        ]  # fmt: skip
        attr_rows = [
            (a.attr_id, a.entity_cid, a.attribute, int(a.polarity), a.t_start, a.t_end, a.t_qualifier, a.provenance_id,
             a.confidence)
            for a in attrs
        ]  # fmt: skip
        if any(r[0] <= 0 for r in prov_rows) or any(r[0] <= 0 for r in edge_rows) or any(r[0] <= 0 for r in attr_rows):
            raise ValueError("write_document_batched needs explicit positive ids; use the per-record inserts otherwise")

        def chunks(rows: list[tuple]) -> Iterable[list[tuple]]:
            for i in range(0, len(rows), max(1, chunk_size)):
                yield rows[i : i + max(1, chunk_size)]

        should_build_idx = self._defer_indexes if build_indexes is None else bool(build_indexes)
        t_write_start = time.perf_counter()
        with self.conn:
            for part in chunks(node_rows):
                self.conn.executemany(
                    """
                    INSERT INTO nodes (cid, name, node_type, entity_label, aliases, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cid) DO UPDATE SET
                        name = excluded.name, node_type = excluded.node_type, entity_label = excluded.entity_label,
                        aliases = excluded.aliases, embedding = COALESCE(excluded.embedding, nodes.embedding)
                    """,
                    part,
                )
            for part in chunks(prov_rows):
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO provenance
                    (provenance_id, doc_id, chunk_index, char_start, char_end, verbatim_text, chunk_cid, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    part,
                )
            for part in chunks(edge_rows):
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO hyperedges
                    (edge_id, predicate, role_bindings, polarity, t_start, t_end, t_qualifier, quantity_val,
                     quantity_unit, provenance_id, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    part,
                )
            for part in chunks(attr_rows):
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO unary_attributes
                    (attr_id, entity_cid, attribute, polarity, t_start, t_end, t_qualifier, provenance_id, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    part,
                )
            t_write_end = time.perf_counter()
            if edge_interval_updates:
                self.update_hyperedge_intervals_batch(edge_interval_updates, commit=False)
            if attr_interval_updates:
                self.update_unary_intervals_batch(attr_interval_updates, commit=False)
            if should_build_idx and not self._indexes_built:
                t_idx_start = time.perf_counter()
                self._create_indexes_in_tx()
                self._indexes_built = True
                self.phase_timings["index_build"] += time.perf_counter() - t_idx_start
        self.phase_timings["edge_write"] += t_write_end - t_write_start

    def get_provenance(self, provenance_id: int) -> EdgeProvenance | None:
        cur = self.conn.execute("SELECT * FROM provenance WHERE provenance_id = ?", (provenance_id,))
        row = cur.fetchone()
        if not row:
            return None
        return self._row_to_provenance(row)

    def get_all_provenance(self) -> dict[int, EdgeProvenance]:
        cur = self.conn.execute("SELECT * FROM provenance")
        out: dict[int, EdgeProvenance] = {}
        for row in cur.fetchall():
            prov = self._row_to_provenance(row)
            out[prov.provenance_id] = prov
        return out

    def _row_to_provenance(self, row: sqlite3.Row) -> EdgeProvenance:
        raw_emb = row["embedding"]
        emb = np.frombuffer(raw_emb, dtype=np.int8) if raw_emb else None
        return EdgeProvenance(
            provenance_id=row["provenance_id"],
            doc_id=row["doc_id"],
            chunk_index=row["chunk_index"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            verbatim_text=row["verbatim_text"],
            chunk_cid=row["chunk_cid"],
            embedding=emb,
        )

    # -------------------------------------------------------------------------
    # Incremental ingestion / schema helpers (plan08 U4)
    # -------------------------------------------------------------------------

    def schema_version(self) -> int:
        """Return the SQLite store schema version (``PRAGMA user_version``)."""
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def ensure_incremental_schema(self) -> None:
        """Lazily add incremental-reingestion schema (removed_at, derived_edges, user_version) to this store."""
        cur = self.conn.cursor()
        changed = False
        if not self._has_provenance_col("removed_at"):
            cur.execute("ALTER TABLE provenance ADD COLUMN removed_at INTEGER;")
            changed = True
        if not self._has_table("derived_edges"):
            cur.execute("CREATE TABLE IF NOT EXISTS derived_edges (edge_id INTEGER PRIMARY KEY);")
            changed = True
        cur_ver = int(cur.execute("PRAGMA user_version").fetchone()[0])
        if cur_ver < STORE_SCHEMA_VERSION:
            cur.execute(f"PRAGMA user_version = {STORE_SCHEMA_VERSION};")
            changed = True
        if changed:
            self.conn.commit()

    def _has_provenance_col(self, col: str) -> bool:
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(provenance)").fetchall()}
        return col in cols

    def _has_table(self, table: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def get_active_provenance_for_doc(self, doc_id: str) -> list[EdgeProvenance]:
        """Return non-removed provenance rows for ``doc_id`` ordered by ``(chunk_index, provenance_id)``."""
        if self._has_provenance_col("removed_at"):
            cur = self.conn.execute(
                "SELECT * FROM provenance WHERE doc_id = ? AND removed_at IS NULL ORDER BY chunk_index ASC, provenance_id ASC",
                (doc_id,),
            )
        else:
            cur = self.conn.execute(
                "SELECT * FROM provenance WHERE doc_id = ? ORDER BY chunk_index ASC, provenance_id ASC",
                (doc_id,),
            )
        return [self._row_to_provenance(row) for row in cur.fetchall()]

    def get_removed_provenance_ids(self, doc_id: str | None = None) -> set[int]:
        """Return provenance IDs marked removed (all docs, or restricted to ``doc_id``)."""
        if not self._has_provenance_col("removed_at"):
            return set()
        if doc_id is None:
            cur = self.conn.execute("SELECT provenance_id FROM provenance WHERE removed_at IS NOT NULL")
        else:
            cur = self.conn.execute(
                "SELECT provenance_id FROM provenance WHERE doc_id = ? AND removed_at IS NOT NULL",
                (doc_id,),
            )
        return {int(r[0]) for r in cur.fetchall()}

    def get_provenance_removed_at(self, provenance_id: int) -> int | None:
        """Return the ``removed_at`` edit clock for ``provenance_id``, or ``None`` if active."""
        if not self._has_provenance_col("removed_at"):
            return None
        row = self.conn.execute(
            "SELECT removed_at FROM provenance WHERE provenance_id = ?",
            (provenance_id,),
        ).fetchone()
        return int(row[0]) if (row is not None and row[0] is not None) else None

    def mark_provenance_removed(self, provenance_ids: Iterable[int], removed_at: int) -> None:
        """Mark disappeared chunk provenance rows as removed at clock ``removed_at`` (kept as history)."""
        ids = [int(pid) for pid in provenance_ids]
        if not ids:
            return
        if not self._has_provenance_col("removed_at"):
            self.conn.execute("ALTER TABLE provenance ADD COLUMN removed_at INTEGER;")
        with self.conn:
            self.conn.executemany(
                "UPDATE provenance SET removed_at = ? WHERE provenance_id = ?",
                [(int(removed_at), pid) for pid in ids],
            )

    def update_provenance_positions_batch(self, updates: list[tuple[int, int, int, int]]) -> None:
        """Batch update ``(chunk_index, char_start, char_end, provenance_id)`` for shifted unchanged chunks."""
        if not updates:
            return
        with self.conn:
            self.conn.executemany(
                "UPDATE provenance SET chunk_index = ?, char_start = ?, char_end = ? WHERE provenance_id = ?",
                updates,
            )

    def update_hyperedge_t_starts_batch(self, updates: list[tuple[int, int]]) -> None:
        """Batch update ``(t_start, edge_id)`` when kept chunks shift around mid-document insertions."""
        if not updates:
            return
        with self.conn:
            self.conn.executemany("UPDATE hyperedges SET t_start = ? WHERE edge_id = ?", updates)

    def update_unary_t_starts_batch(self, updates: list[tuple[int, int]]) -> None:
        """Batch update ``(t_start, attr_id)`` when kept chunks shift around mid-document insertions."""
        if not updates:
            return
        with self.conn:
            self.conn.executemany("UPDATE unary_attributes SET t_start = ? WHERE attr_id = ?", updates)

    def max_clock_t(self) -> int:
        """Return the maximum finite clock ``t`` across hyperedges, unary attributes, and removed provenance."""
        e_start = self.conn.execute("SELECT COALESCE(MAX(t_start), 0) FROM hyperedges").fetchone()[0]
        e_end = self.conn.execute(
            "SELECT COALESCE(MAX(t_end), 0) FROM hyperedges WHERE t_end != ?",
            (ACTIVE_INFINITY,),
        ).fetchone()[0]
        a_start = self.conn.execute("SELECT COALESCE(MAX(t_start), 0) FROM unary_attributes").fetchone()[0]
        a_end = self.conn.execute(
            "SELECT COALESCE(MAX(t_end), 0) FROM unary_attributes WHERE t_end != ?",
            (ACTIVE_INFINITY,),
        ).fetchone()[0]
        p_rem = 0
        if self._has_provenance_col("removed_at"):
            p_rem = self.conn.execute("SELECT COALESCE(MAX(removed_at), 0) FROM provenance").fetchone()[0]
        return int(max(e_start, e_end, a_start, a_end, p_rem, 0))

    def mark_derived_edges(self, edge_ids: Iterable[int]) -> None:
        """Record edge IDs created by reconsolidation (carrier-object derivation) so re-runs stay exact."""
        ids = [(int(eid),) for eid in edge_ids if int(eid) > 0]
        if not ids:
            return
        if not self._has_table("derived_edges"):
            self.conn.execute("CREATE TABLE IF NOT EXISTS derived_edges (edge_id INTEGER PRIMARY KEY);")
        with self.conn:
            self.conn.executemany("INSERT OR IGNORE INTO derived_edges (edge_id) VALUES (?)", ids)

    def get_derived_edge_ids(self) -> set[int]:
        """Return edge IDs recorded as reconsolidation-derived."""
        if not self._has_table("derived_edges"):
            return set()
        return {int(r[0]) for r in self.conn.execute("SELECT edge_id FROM derived_edges").fetchall()}

    # -------------------------------------------------------------------------
    # Synonymy & Lifecycle
    # -------------------------------------------------------------------------

    def insert_synonymy(self, cid_a: bytes, cid_b: bytes, confidence: float = 1.0) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO synonymy_edges (cid_a, cid_b, confidence) VALUES (?, ?, ?)",
            (cid_a, cid_b, confidence),
        )
        self.conn.commit()
        self.union_find.union(cid_a, cid_b)

    def allow_cross_thread(self) -> None:
        """Re-open the main connection with ``check_same_thread=False`` (idempotent; plan07 EXP-39).

        Lets a worker thread read a store that was opened on the event-loop thread. The caller must still use the
        connection from one thread at a time. A file store is re-opened on the same path (WAL, committed data); an
        in-memory store is copied with the sqlite backup API.
        """
        if getattr(self, "_cross_thread", False):
            return
        old = self.conn
        old.commit()
        new = sqlite3.connect(self.db_path, check_same_thread=False)
        if self.db_path == ":memory:":
            old.backup(new)
        new.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            new.execute("PRAGMA synchronous = NORMAL;")
        self.conn = new
        dpt = getattr(self, "delta_page_table", None)
        if dpt is not None and getattr(dpt, "_conn", None) is old:
            dpt._conn = new
        old.close()
        self._cross_thread = True

    def close(self) -> None:
        if getattr(self, "_defer_indexes", False) and not getattr(self, "_indexes_built", True):
            try:
                self.ensure_indexes()
            except sqlite3.ProgrammingError:
                pass
        self.conn.close()
        if getattr(self, "_delta_conn", None) is not None and self._delta_conn is not getattr(DeltaPageTable, "_shared_conn", None):
            try:
                self._delta_conn.close()
            except Exception:
                pass

    @classmethod
    def load_from_file(cls, path: Path | str) -> SQLiteHyperGraphStore:
        """Load an existing SQLiteHyperGraphStore from file path, validating its existence."""
        p = Path(path)
        if not p.exists():
            raise CacheMissError(f"Hypergraph store does not exist at '{p}'")
        return cls(db_path=p)

    def __enter__(self) -> SQLiteHyperGraphStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def active_state_signature(
    store: SQLiteHyperGraphStore,
) -> tuple[tuple[tuple[Any, ...], ...], tuple[tuple[Any, ...], ...]]:
    """Normalized signature of active facts and active unary attributes in document order (plan08 U4 / E8).

    Ignores ``edge_id``, ``attr_id``, ``provenance_id``, and clock values (``t_start`` / ``t_end``), comparing only
    active (``t_end == ACTIVE_INFINITY``) facts as ``(subject, predicate, object, quantity_val, quantity_unit,
    polarity, t_qualifier, provenance_text)`` and active unary attributes as ``(entity, attribute, polarity,
    t_qualifier, provenance_text)``, ordered by document position.
    """
    nodes = store.get_all_nodes()
    prov_by_id = store.get_all_provenance()

    def _norm_cid(cid: bytes) -> str:
        node = nodes.get(cid)
        return node.name.strip().lower() if node is not None else cid.hex()

    def _order_key(prov_id: int, t_start: int, rec_id: int) -> tuple[str, int, int, int]:
        p = prov_by_id.get(prov_id)
        if p is None:
            return ("", -1, t_start, rec_id)
        return (p.doc_id, p.chunk_index, t_start, rec_id)

    active_edges = sorted(
        store.get_active_edges(),
        key=lambda e: _order_key(e.provenance_id, e.t_start, e.edge_id),
    )
    edge_sigs: list[tuple[Any, ...]] = []
    for e in active_edges:
        p = prov_by_id.get(e.provenance_id)
        prov_text = p.verbatim_text if p is not None else ""
        edge_sigs.append(
            (
                tuple(_norm_cid(c) for c in e.subject_cids),
                e.predicate,
                tuple(_norm_cid(c) for c in e.object_cids),
                e.quantity_val,
                e.quantity_unit or "",
                int(e.polarity),
                e.t_qualifier or "",
                prov_text,
            )
        )

    active_attrs = sorted(
        store.get_active_unary_attributes(),
        key=lambda a: _order_key(a.provenance_id, a.t_start, a.attr_id),
    )
    attr_sigs: list[tuple[Any, ...]] = []
    for a in active_attrs:
        p = prov_by_id.get(a.provenance_id)
        prov_text = p.verbatim_text if p is not None else ""
        attr_sigs.append(
            (
                _norm_cid(a.entity_cid),
                a.attribute.strip().lower(),
                int(a.polarity),
                a.t_qualifier or "",
                prov_text,
            )
        )

    return (tuple(edge_sigs), tuple(attr_sigs))
