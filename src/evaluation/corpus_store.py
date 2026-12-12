"""plan07 shared corpus stores for the R3 open-corpus suites (musique_corpus, 2wikimultihopqa_corpus, hotpotqa_corpus).

R3 follows the HippoRAG 2 open-corpus protocol: every question retrieves over ONE shared corpus, and the passage is
the unit. The corpus is therefore ingested once, not once per question:

    data/cache/stores/<extractor_id>/corpus/<corpus_id>/
        graph.sqlite                 the corpus hypergraph (SQLiteHyperGraphStore schema) + ``corpus_passages``
                                     (one checkpoint row per passage, with its OpenIE triples) + ``corpus_meta``
        manifest.json                written when every passage is ingested ("complete")
        embeddings/<model>_d256/     dense passage embeddings, shards of ``EMBED_SHARD`` passages + meta.json
        hipporag2/<model>_d256/      the HippoRAG 2 corpus graph (see ``src.retrieval.hipporag2_faithful``)

``corpus_id`` is the stem of ``metadata.context_ref.corpus_file``. Ingestion is idempotent per passage: a passage
is written (nodes, edges, attributes, provenance, OpenIE row, checkpoint row) in ONE sqlite transaction, so an
interrupted build resumes at the first unfinished passage and ends with the same store as an uninterrupted one.
The extractor id of a plan07 store is ``PLAN07_EXTRACTOR_ID``; the plan06 stores (``PLAN06_EXTRACTOR_ID``) are never
touched. Nothing in here loads a model: the extraction adapter and the embedder are passed in by the caller (G4).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence

import numpy as np

from src.core.paths import data_rel, guard_write, is_guarded
from src.core.types import ACTIVE_INFINITY, ArmFallbackError, CacheMissError

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- store versions (one place) -------------------------------------------------------------------------------
PLAN06_EXTRACTOR_ID = "gliner_relex_v8_0"  # plan06 reproduction stores; never rebuilt or modified
PLAN07_EXTRACTOR_ID = "gliner_relex_v8_3"  # plan07: v8_1 keyword lists removed; v8_2 batched ingestion; v8_3 S6 closure/ingestion fixes (extraction cache aliased to v8_2)
PLAN09_V10_EXTRACTOR_ID = "gliner_relex_v10_0"  # plan09 U.2: policy algebra v10 + two-tier thresholds
PLAN07_GLINER_BATCH = 4  # windows per GPU call for plan07 ingestion (plan06 / v8_0 and v8_1 stores: 1, unchanged)
DEFAULT_STORES_DIR = data_rel("cache", "stores")

CORPUS_SUBDIR = "corpus"
GRAPH_NAME = "graph.sqlite"
MANIFEST_NAME = "manifest.json"
EMBED_DIM = 256
EMBED_SHARD = 512  # passages per embedding shard (the checkpoint unit of the embedding build)
PASSAGE_T_STRIDE = 100_000  # passage i's valid-time axis starts at i * stride: ids and times depend on the index only
SCHEMA_VERSION = 1

EmbedFn = Callable[[list[str]], Awaitable[np.ndarray]]


# --------------------------------------------------------------------------- refs and passages


@dataclass(frozen=True)
class CorpusRef:
    """``metadata.context_ref`` of a corpus-suite sample."""

    corpus_id: str
    corpus_file: str
    sha256: str
    n_passages: int
    n_tokens: int

    @classmethod
    def from_context_ref(cls, ref: dict[str, Any]) -> CorpusRef:
        f = str(ref["corpus_file"])
        return cls(Path(f).stem, f, str(ref.get("sha256", "")), int(ref.get("n_passages", 0)), int(ref.get("n_tokens", 0)))  # noqa: E501

    @property
    def path(self) -> Path:
        p = Path(self.corpus_file)
        return p if p.is_absolute() else REPO_ROOT / p


def corpus_ref_of(sample: Any) -> CorpusRef | None:
    """The corpus a sample retrieves over (``metadata.context_ref``), or None for an ordinary per-question sample."""
    ref = (getattr(sample, "metadata", None) or {}).get("context_ref")
    if isinstance(ref, dict) and ref.get("corpus_file"):
        return CorpusRef.from_context_ref(ref)
    return None


@dataclass(frozen=True)
class CorpusPassage:
    index: int
    passage_id: str
    title: str
    text: str

    @property
    def unit_text(self) -> str:
        """The passage as every arm sees it: ``title\\ntext`` (the HippoRAG 2 passage format)."""
        return f"{self.title}\n{self.text}" if self.title else self.text


CORPUS_CACHE_MAX_ENV = "DENTATE_CORPUS_CACHE_MAX"
DEFAULT_CORPUS_CACHE_MAX = 64
_MISSING = object()


def corpus_cache_max() -> int:
    """Max entries in the process-wide corpus LRU caches (``DENTATE_CORPUS_CACHE_MAX``, default 64)."""
    try:
        return max(1, int(os.environ.get(CORPUS_CACHE_MAX_ENV, str(DEFAULT_CORPUS_CACHE_MAX))))
    except ValueError:
        return DEFAULT_CORPUS_CACHE_MAX


def _lru_get(cache: OrderedDict[Any, Any], lock: threading.RLock, key: Any) -> Any:
    with lock:
        val = cache.get(key, _MISSING)
        if val is not _MISSING:
            cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict[Any, Any], lock: threading.RLock, key: Any, value: Any) -> Any:
    with lock:
        if key in cache:
            cache.move_to_end(key)
            val = cache[key]
        else:
            cache[key] = value
            val = value
        cap = corpus_cache_max()
        while len(cache) > cap:
            cache.popitem(last=False)
        return val


_PASSAGES: OrderedDict[str, list[CorpusPassage]] = OrderedDict()
_PASSAGES_LOCK = threading.RLock()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_passages(ref: CorpusRef) -> list[CorpusPassage]:
    """Corpus passages in file order. The file's sha256 must match the ref (a changed corpus is never read silently)."""
    path = ref.path
    if not path.exists():
        raise CacheMissError(f"corpus file {path} is missing (corpus {ref.corpus_id})")
    key = f"{path.resolve()}|{ref.sha256}"
    cached = _lru_get(_PASSAGES, _PASSAGES_LOCK, key)
    if cached is not _MISSING:
        return cached
    if ref.sha256 and _sha256_file(path) != ref.sha256:
        raise ArmFallbackError(f"corpus file {path} does not match the sha256 of its context_ref; refusing to read it")
    out: list[CorpusPassage] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append(CorpusPassage(len(out), str(r["id"]), str(r.get("title", "")), str(r["text"])))
    if ref.n_passages and len(out) != ref.n_passages:
        raise ArmFallbackError(f"corpus {ref.corpus_id}: {len(out)} passages in the file, {ref.n_passages} in the ref")
    return _lru_put(_PASSAGES, _PASSAGES_LOCK, key, out)


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "model"


def corpus_dir(stores_dir: Path | str, extractor_id: str, corpus_id: str) -> Path:
    return Path(stores_dir) / extractor_id / CORPUS_SUBDIR / corpus_id


# --------------------------------------------------------------------------- the store handle


@dataclass
class Subgraph:
    edges: list[Any]
    nodes: dict[bytes, Any]
    attrs: list[Any]


class CorpusGraphView:
    """The whole corpus graph, loaded once per process, with the read interface the Dentate engine uses.

    ``db_path`` is ``":memory:"`` so arms never close it; the lists are shared between questions (read-only).
    """

    db_path = ":memory:"

    def __init__(self, store: CorpusStore) -> None:
        self._store = store
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()

    def _load(self, key: str, fn: Callable[[Any], Any]) -> Any:
        cached = _lru_get(self._cache, self._lock, key)
        if cached is not _MISSING:
            return cached
        g = self._store.open_graph()
        try:
            val = fn(g)
        finally:
            g.close()
        return _lru_put(self._cache, self._lock, key, val)

    @property
    def cache_key(self) -> tuple[Any, ...]:
        """Identity of this corpus graph + store version: per-corpus structures derived from it (the wavefront
        engine's ``PreparedGraph``) are cached under this key, so a rebuilt store never reuses stale structures."""
        st = self._store
        try:
            ver = (st.manifest_path.stat().st_mtime_ns, st.graph_path.stat().st_size)
        except OSError:
            ver = (0, 0)
        return ("corpus", st.ref.corpus_id, st.ref.sha256, st.extractor_id, SCHEMA_VERSION, *ver)

    def get_all_nodes(self) -> dict[bytes, Any]:
        return self._load("nodes", lambda g: g.get_all_nodes())

    def get_all_edges(self) -> list[Any]:
        return self._load("edges", lambda g: g.get_all_edges())

    def get_all_unary_attributes(self) -> list[Any]:
        return self._load("attrs", lambda g: g.get_all_unary_attributes())

    def get_all_provenance(self) -> dict[int, Any]:
        return self._load("prov", lambda g: g.get_all_provenance())

    def close(self) -> None:  # shared across questions: nothing to close
        return None


_OPEN: OrderedDict[str, CorpusStore] = OrderedDict()
_OPEN_LOCK = threading.RLock()


class CorpusStore:
    """Handle on one corpus store directory (paths, status, passages, in-process caches)."""

    def __init__(self, ref: CorpusRef, stores_dir: Path | str, extractor_id: str) -> None:
        self.ref = ref
        self.stores_dir = Path(stores_dir)
        self.extractor_id = extractor_id
        self.dir = corpus_dir(stores_dir, extractor_id, ref.corpus_id)
        self._texts: list[str] | None = None
        self._joined: str | None = None
        self._view: CorpusGraphView | None = None
        self._bm25: Any = None
        self._matrix: dict[str, np.ndarray] = {}
        self._index_of: dict[str, int] | None = None

    @classmethod
    def open(
        cls, ref: CorpusRef, stores_dir: Path | str, extractor_id: str, *, require_cache: bool = False,
        need_graph: bool = False,
    ) -> CorpusStore:
        """Shared handle for ``ref``. ``need_graph=True`` (Dentate, HippoRAG 2, critics) under ``require_cache``
        raises ``CacheMissError`` unless the graph store is complete (G4: never ingest inside a benchmark loop)."""
        key = str(corpus_dir(stores_dir, extractor_id, ref.corpus_id).resolve()) + "|" + ref.sha256
        st = _lru_get(_OPEN, _OPEN_LOCK, key)
        if st is _MISSING:
            st = _lru_put(_OPEN, _OPEN_LOCK, key, cls(ref, stores_dir, extractor_id))
        if need_graph and require_cache:
            st.require_complete()
        return st

    # -- paths / status
    @property
    def graph_path(self) -> Path:
        return self.dir / GRAPH_NAME

    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST_NAME

    def status(self) -> dict[str, Any]:
        """``{"state": "missing" | "incomplete" | "complete", "done": int, "n_passages": int, "dir": str}``."""
        n = self.ref.n_passages
        if not self.graph_path.exists():
            return {"state": "missing", "done": 0, "n_passages": n, "dir": str(self.dir)}
        if self.manifest_path.exists():
            out = {"state": "complete", "done": n, "n_passages": n, "dir": str(self.dir)}
            try:
                man = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if "label_set_sha256" in man:
                    out["label_set_sha256"] = man["label_set_sha256"]
                    out["induction_config"] = man.get("induction_config", {})
            except (OSError, ValueError):
                pass
            return out
        import sqlite3

        try:
            con = sqlite3.connect(f"file:{self.graph_path.as_posix()}?mode=ro", uri=True)
            try:
                done = int(con.execute("SELECT COUNT(*) FROM corpus_passages").fetchone()[0])
            finally:
                con.close()
        except sqlite3.Error:
            done = 0
        return {"state": "incomplete", "done": done, "n_passages": n, "dir": str(self.dir)}

    def require_complete(self) -> None:
        st = self.status()
        if st["state"] != "complete":
            raise CacheMissError(
                f"corpus store for {self.ref.corpus_id!r} is {st['state']} ({st['done']}/{st['n_passages']} passages) "
                f"at {st['dir']} under require_cache=True; build it with scripts/ingest_all.py --suites "
                f"{self.ref.corpus_id}"
            )
        m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.ref.sha256 and m.get("corpus_sha256") != self.ref.sha256:
            raise CacheMissError(f"corpus store {self.dir} was built from another corpus file (sha256 mismatch)")

    # -- passages
    @property
    def passages(self) -> list[CorpusPassage]:
        return load_passages(self.ref)

    def passage_texts(self) -> list[str]:
        if self._texts is None:
            self._texts = [p.unit_text for p in self.passages]
        return self._texts

    def passage_index(self, passage_id: str) -> int:
        if self._index_of is None:
            self._index_of = {p.passage_id: p.index for p in self.passages}
        return self._index_of[passage_id]

    def joined_text(self) -> str:
        """The corpus as one document (passages in file order, blank-line separated): what the Base LLM is handed."""
        if self._joined is None:
            self._joined = "\n\n".join(self.passage_texts())
        return self._joined

    def visible_passage_indices(self, packed_text: str) -> list[int]:
        """Passages fully visible in a ``head_tail`` window of ``joined_text()`` (head run + tail run)."""
        texts = self.passage_texts()
        marker = "[... middle omitted"
        if marker in packed_text:
            head, _, tail = packed_text.partition(marker)
            tail = tail.split("]", 1)[1] if "]" in tail else tail
        else:
            head, tail = packed_text, ""
        out: list[int] = []
        for i, t in enumerate(texts):
            if t not in head:
                break
            out.append(i)
        if tail:
            for i in range(len(texts) - 1, len(out) - 1, -1):
                if texts[i] not in tail:
                    break
                out.append(i)
        return sorted(set(out))

    # -- graph access
    def open_graph(self, *, writable: bool = False) -> Any:
        from src.core.graph_store import SQLiteHyperGraphStore

        if not writable and not self.graph_path.exists():
            raise CacheMissError(f"corpus graph store missing: {self.graph_path}")
        return SQLiteHyperGraphStore(self.graph_path, delta_cache_path=None)

    def graph_view(self) -> CorpusGraphView:
        if self._view is None:
            self._view = CorpusGraphView(self)
        return self._view

    def subgraph(self, passage_indices: Iterable[int]) -> Subgraph:
        """Extracted graph of the given passages only (their provenance chunks' edges, attributes and nodes)."""
        idx = sorted({int(i) for i in passage_indices})
        if not idx:
            return Subgraph([], {}, [])
        ids = [self.passages[i].passage_id for i in idx]
        g = self.open_graph()
        try:
            conn = g.conn
            prov: list[int] = []
            for k in range(0, len(ids), 500):
                part = ids[k : k + 500]
                q = "SELECT provenance_id FROM provenance WHERE doc_id IN (%s)" % ",".join("?" * len(part))
                prov += [r[0] for r in conn.execute(q, part).fetchall()]
            edges: list[Any] = []
            attrs: list[Any] = []
            for k in range(0, len(prov), 500):
                part = prov[k : k + 500]
                marks = ",".join("?" * len(part))
                for row in conn.execute(f"SELECT * FROM hyperedges WHERE provenance_id IN ({marks})", part).fetchall():
                    edges.append(g._row_to_edge(row))
                for row in conn.execute(f"SELECT * FROM unary_attributes WHERE provenance_id IN ({marks})", part).fetchall():  # noqa: E501
                    attrs.append(g._row_to_unary(row))
            edges.sort(key=lambda e: e.edge_id)
            attrs.sort(key=lambda a: a.attr_id)
            cids: set[bytes] = set()
            for e in edges:
                cids.update(e.all_entity_cids())
            for a in attrs:
                cids.add(a.entity_cid)
            nodes: dict[bytes, Any] = {}
            cl = list(cids)
            for k in range(0, len(cl), 500):
                part = cl[k : k + 500]
                for row in conn.execute(
                    "SELECT * FROM nodes WHERE cid IN (%s)" % ",".join("?" * len(part)), part
                ).fetchall():
                    n = g._row_to_node(row)
                    nodes[n.cid] = n
            return Subgraph(edges, nodes, attrs)
        finally:
            g.close()

    def openie_rows(self) -> list[tuple[list[tuple[str, str, str]], list[str]]]:
        """Per passage (file order): the OpenIE triples and entities extracted at ingestion (HippoRAG 2 input)."""
        g = self.open_graph()
        try:
            rows = g.conn.execute(
                "SELECT idx, triples_json, entities_json FROM corpus_passages ORDER BY idx"
            ).fetchall()
        finally:
            g.close()
        if len(rows) != len(self.passages):
            raise CacheMissError(f"corpus store {self.dir}: {len(rows)} of {len(self.passages)} passages ingested")
        return [([tuple(t) for t in json.loads(r[1])], list(json.loads(r[2]))) for r in rows]

    # -- BM25 (built once per corpus, shared by every question)
    def bm25_scores(self, query: str, tokenize: Callable[[str], list[str]]) -> np.ndarray:
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(t) for t in self.passage_texts()])
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float64)

    # -- dense embeddings
    def embedding_dir(self, model: str, dim: int = EMBED_DIM) -> Path:
        return self.dir / "embeddings" / f"{slug(model)}_d{dim}"

    def passage_matrix(self, model: str, dim: int = EMBED_DIM, mmap: bool = False) -> np.ndarray | None:
        """The complete passage embedding matrix (n_passages x dim, float32), or None while the cache is incomplete.

        ``mmap=True`` (plan07 S5 scale track, default off): the shards are consolidated ONCE into a single
        ``matrix_f32.npy`` (atomic write) and returned as a read-only ``np.memmap``, so a 10M-token corpus matrix is
        paged in by the OS instead of being concatenated into RAM. Same values and shape as the in-memory matrix."""
        if mmap:
            return self._passage_matrix_mmap(model, dim)
        key = f"{model}|{dim}"
        if key in self._matrix:
            return self._matrix[key]
        d = self.embedding_dir(model, dim)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("corpus_sha256") != self.ref.sha256 or int(meta.get("n_passages", -1)) != len(self.passages):
            raise CacheMissError(f"embedding cache {d} belongs to another corpus file (sha256 / size mismatch)")
        n, shard = len(self.passages), int(meta["shard"])
        parts: list[np.ndarray] = []
        for start in range(0, n, shard):
            f = d / f"shard_{start:07d}.npy"
            if not f.exists():
                return None
            parts.append(np.load(f))
        mat = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        if mat.shape != (n, dim):
            raise CacheMissError(f"embedding cache {d} has shape {mat.shape}, expected {(n, dim)}")
        self._matrix[key] = mat
        return mat

    def _passage_matrix_mmap(self, model: str, dim: int) -> np.ndarray | None:
        key = f"{model}|{dim}|mmap"
        if key in self._matrix:
            return self._matrix[key]
        d = self.embedding_dir(model, dim)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("corpus_sha256") != self.ref.sha256 or int(meta.get("n_passages", -1)) != len(self.passages):
            raise CacheMissError(f"embedding cache {d} belongs to another corpus file (sha256 / size mismatch)")
        n, shard = len(self.passages), int(meta["shard"])
        shards = [d / f"shard_{start:07d}.npy" for start in range(0, n, shard)]
        if not all(f.exists() for f in shards):
            return None
        out = d / "matrix_f32.npy"
        tag = d / "matrix_f32.json"
        want = {"corpus_sha256": self.ref.sha256, "n_passages": n, "dim": dim, "shard": shard}
        fresh = False
        if out.exists() and tag.exists():
            try:
                fresh = json.loads(tag.read_text(encoding="utf-8")) == want
            except ValueError:
                fresh = False
        if not fresh:
            if is_guarded(d):  # read-only data root: do not materialise matrix_f32.npy; use the in-memory matrix
                return self.passage_matrix(model, dim, mmap=False)
            tmp = out.with_name("matrix_f32.tmp.npy")
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, dim))
            row = 0
            for f in shards:
                part = np.load(f, mmap_mode="r")
                mm[row : row + part.shape[0]] = part
                row += part.shape[0]
            if row != n:
                raise CacheMissError(f"embedding cache {d} has {row} rows, expected {n}")
            mm.flush()
            del mm
            os.replace(tmp, out)
            _atomic_write(tag, json.dumps(want).encode("utf-8"))
        mat = np.load(out, mmap_mode="r")
        if mat.shape != (n, dim):
            raise CacheMissError(f"embedding cache {d} has shape {mat.shape}, expected {(n, dim)}")
        self._matrix[key] = mat
        return mat

    def embeddings_complete(self, model: str, dim: int = EMBED_DIM) -> bool:
        """True when meta.json and every shard of the (corpus, embedder) cache exist (nothing is loaded)."""
        d = self.embedding_dir(model, dim)
        if not (d / "meta.json").exists():
            return False
        n = self.ref.n_passages or len(self.passages)
        shard = int(json.loads((d / "meta.json").read_text(encoding="utf-8")).get("shard", EMBED_SHARD))
        return all((d / f"shard_{start:07d}.npy").exists() for start in range(0, n, shard))

    async def ensure_embeddings(
        self, embed: EmbedFn, model: str, dim: int = EMBED_DIM, *, shard: int = EMBED_SHARD,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Embed every passage exactly once and checkpoint per shard; returns the number of shards computed now."""
        d = self.embedding_dir(model, dim)
        texts = self.passage_texts()
        n = len(texts)
        if not ((d / "meta.json").exists() and all((d / f"shard_{s:07d}.npy").exists() for s in range(0, n, shard))):
            guard_write(d)  # building embeddings writes under d; a complete cache is only read
        d.mkdir(parents=True, exist_ok=True)
        meta = {"corpus_id": self.ref.corpus_id, "corpus_sha256": self.ref.sha256, "n_passages": n, "model": model,
                "dim": dim, "shard": shard}  # fmt: skip
        meta_path = d / "meta.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if any(old.get(k) != meta[k] for k in ("corpus_sha256", "n_passages", "model", "dim", "shard")):
                raise CacheMissError(f"embedding cache {d} was built with other settings: {old} vs {meta}")
        else:
            _atomic_write(meta_path, json.dumps(meta, indent=1).encode("utf-8"))
        built = 0
        for start in range(0, n, shard):
            f = d / f"shard_{start:07d}.npy"
            if f.exists():
                continue
            vecs = np.asarray(await embed(texts[start : start + shard]), dtype=np.float32)
            if vecs.shape != (len(texts[start : start + shard]), dim):
                raise ArmFallbackError(f"embedder returned shape {vecs.shape} for shard {start}, expected dim {dim}")
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, vecs)
            os.replace(tmp, f)
            built += 1
            if on_progress:
                on_progress(min(start + shard, n), n)
        self._matrix.pop(f"{model}|{dim}", None)
        return built


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def embed_model_of(client: Any) -> str:
    """The embedder id a client addresses (``config.embed_model``); it names the embedding cache."""
    cfg = getattr(client, "config", None)
    name = getattr(cfg, "embed_model", None)
    return name if isinstance(name, str) and name else "default-embedder"


async def corpus_passage_matrix(
    store: CorpusStore, client: Any, *, require_cache: bool, dim: int = EMBED_DIM, mmap: bool = False
) -> np.ndarray | None:
    """Passage embeddings of a corpus: from the cache; computed ONCE (and cached) when a healthy client exists and
    ``require_cache`` is off; ``CacheMissError`` under ``require_cache``; None when there is no embedder at all
    (the caller then decides whether a lexical test fallback is allowed)."""
    model = embed_model_of(client)
    mat = store.passage_matrix(model, dim, mmap=mmap)
    if mat is not None:
        return mat
    if require_cache:
        raise CacheMissError(
            f"dense embeddings of corpus {store.ref.corpus_id!r} (model {model!r}) are not cached at "
            f"{store.embedding_dir(model, dim)} under require_cache=True; build them with scripts/ingest_all.py"
        )
    if client is None or not getattr(client, "is_healthy", False):
        return None

    async def embed(texts: list[str]) -> np.ndarray:
        return await client.embed_texts(texts, matryoshka_dim=dim, quantize_int8=False)

    await store.ensure_embeddings(embed, model, dim)
    return store.passage_matrix(model, dim, mmap=mmap)


# --------------------------------------------------------------------------- ingestion (resumable, per passage)


_PASSAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS corpus_passages (
    idx INTEGER PRIMARY KEY,
    passage_id TEXT NOT NULL UNIQUE,
    text_sha TEXT NOT NULL,
    n_nodes INTEGER NOT NULL, n_edges INTEGER NOT NULL, n_attrs INTEGER NOT NULL, n_prov INTEGER NOT NULL,
    edge_off INTEGER NOT NULL, attr_off INTEGER NOT NULL, prov_off INTEGER NOT NULL,
    triples_json TEXT NOT NULL,
    entities_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_edges_prov ON hyperedges(provenance_id);
CREATE INDEX IF NOT EXISTS idx_unary_prov ON unary_attributes(provenance_id);
CREATE INDEX IF NOT EXISTS idx_prov_doc ON provenance(doc_id);
"""


def passage_openie(nodes: dict[bytes, Any], edges: Sequence[Any]) -> tuple[list[tuple[str, str, str]], list[str]]:
    """OpenIE view of one ingested passage (HippoRAG 2 input): subject-predicate-object triples of its edges, entity
    names; with the lead-entity fallback ``scripts/ingest_all.py`` uses when a passage produced no triple."""
    ents = list(dict.fromkeys(n.name for n in nodes.values()))
    triples: list[tuple[str, str, str]] = []
    for e in edges:
        for s in e.subject_cids:
            for o in e.object_cids:
                if s in nodes and o in nodes:
                    triples.append((nodes[s].name, e.predicate.replace("_", " "), nodes[o].name))
    triples = list(dict.fromkeys(triples))
    if not triples and len(ents) >= 2:
        triples = [(ents[i], "associated with", ents[i + 1]) for i in range(min(5, len(ents) - 1))]
    return triples, ents


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_CHUNK_META_KEYS = ("chunk_size_tokens", "chunk_overlap_tokens", "batch_token_budget")


def _chunking_meta(ingester: Any) -> dict[str, int]:
    """plan08 token-aware chunking settings of the ingester; empty = legacy word chunker (no keys are recorded)."""
    size = getattr(ingester, "chunk_size_tokens", None)
    if size is None:
        return {}
    out = {"chunk_size_tokens": int(size), "chunk_overlap_tokens": int(getattr(ingester, "chunk_overlap_tokens", 64))}
    budget = getattr(ingester, "batch_token_budget", None)
    if budget is not None:
        out["batch_token_budget"] = int(budget)
    return out


def _check_meta(
    conn: Any, store: CorpusStore, gliner_batch: int = 1, label_set_sha: str | None = None,
    chunking: dict[str, int] | None = None,
) -> None:
    want = {"corpus_id": store.ref.corpus_id, "corpus_sha256": store.ref.sha256, "extractor_id": store.extractor_id,
            "n_passages": str(len(store.passages)), "schema_version": str(SCHEMA_VERSION)}  # fmt: skip
    if gliner_batch != 1:  # absent = 1 (legacy per-chunk calls), so B=1 stores stay byte-identical to before
        want["gliner_batch"] = str(gliner_batch)
    if label_set_sha:  # plan08 S4: absent = core labels only, so flag-off stores stay byte-identical
        want["label_set_sha256"] = label_set_sha
    for k, v in (chunking or {}).items():  # plan08: absent = legacy word chunker, so those stores stay byte-identical
        want[k] = str(v)
    have = dict(conn.execute("SELECT key, value FROM corpus_meta").fetchall())
    if not have:
        with conn:
            conn.executemany("INSERT INTO corpus_meta (key, value) VALUES (?, ?)", list(want.items()))
        return
    for k, v in want.items():
        if have.get(k) != v:
            raise ValueError(f"corpus store {store.dir} has {k}={have.get(k)!r}, this build wants {v!r}; refusing to mix")  # noqa: E501
    if "gliner_batch" in have and "gliner_batch" not in want:
        raise ValueError(f"corpus store {store.dir} was built with gliner_batch={have['gliner_batch']}, this build uses 1; refusing to mix")  # noqa: E501
    for k in _CHUNK_META_KEYS:
        if k in have and k not in want:
            raise ValueError(f"corpus store {store.dir} was built with {k}={have[k]}, this build does not set it; refusing to mix")  # noqa: E501
    if "label_set_sha256" in have and "label_set_sha256" not in want:
        raise ValueError(f"corpus store {store.dir} was built with an induced label set, this build uses core labels only; refusing to mix")  # noqa: E501


def _shift(pid: int, off: int) -> int:
    return pid + off if pid and pid > 0 else 0


def _commit_passage(
    conn: Any, idx: int, passage: CorpusPassage, nodes: dict[bytes, Any], edges: list[Any], attrs: list[Any],
    prov: dict[int, Any], off: dict[str, int],
) -> None:
    """One passage, one transaction: graph rows with globally unique, index-determined ids + checkpoint row."""
    t_off = idx * PASSAGE_T_STRIDE
    triples, ents = passage_openie(nodes, edges)
    # The ingester's local ids can have gaps (document-level event dedup / reconsolidation drop records after their
    # id was assigned), while the next passage's offset advances by the record COUNT: ids must be dense 1..n here or
    # the last ids collide with the next passage's first. Rank-renumber (order kept, nothing dropped).
    edge_rank = {i: r for r, i in enumerate(sorted(e.edge_id for e in edges), start=1)}
    attr_rank = {i: r for r, i in enumerate(sorted(a.attr_id for a in attrs), start=1)}
    if len(edge_rank) != len(edges) or len(attr_rank) != len(attrs):
        raise ValueError(f"passage {idx}: duplicate local edge/attr ids within one passage")
    with conn:  # commits on success, rolls back on any exception: no half-written passage
        conn.executemany(
            """INSERT INTO nodes (cid, name, node_type, entity_label, aliases, embedding) VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(cid) DO UPDATE SET name = excluded.name, node_type = excluded.node_type,
               entity_label = excluded.entity_label, aliases = excluded.aliases,
               embedding = COALESCE(excluded.embedding, nodes.embedding)""",
            [(n.cid, n.name, int(n.node_type), n.entity_label, json.dumps(sorted(n.aliases)), None) for n in nodes.values()],  # noqa: E501
        )
        conn.executemany(
            """INSERT INTO provenance (provenance_id, doc_id, chunk_index, char_start, char_end, verbatim_text,
               chunk_cid, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)""",
            [(p.provenance_id + off["prov"], p.doc_id, p.chunk_index, p.char_start, p.char_end, p.verbatim_text,
              p.chunk_cid) for p in prov.values()],
        )  # fmt: skip
        conn.executemany(
            """INSERT INTO hyperedges (edge_id, predicate, role_bindings, polarity, t_start, t_end, t_qualifier,
               quantity_val, quantity_unit, provenance_id, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    edge_rank[e.edge_id] + off["edge"], e.predicate,
                    json.dumps({str(int(r)): [c.hex() for c in cids] for r, cids in e.role_bindings.items()}),
                    int(e.polarity), e.t_start + t_off, e.t_end if e.t_end == ACTIVE_INFINITY else e.t_end + t_off,
                    e.t_qualifier, e.quantity_val, e.quantity_unit, _shift(e.provenance_id, off["prov"]), e.confidence,
                )
                for e in edges
            ],
        )  # fmt: skip
        conn.executemany(
            """INSERT INTO unary_attributes (attr_id, entity_cid, attribute, polarity, t_start, t_end, t_qualifier,
               provenance_id, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    attr_rank[a.attr_id] + off["attr"], a.entity_cid, a.attribute, int(a.polarity), a.t_start + t_off,
                    a.t_end if a.t_end == ACTIVE_INFINITY else a.t_end + t_off, a.t_qualifier,
                    _shift(a.provenance_id, off["prov"]), a.confidence,
                )
                for a in attrs
            ],
        )  # fmt: skip
        conn.execute(
            """INSERT INTO corpus_passages (idx, passage_id, text_sha, n_nodes, n_edges, n_attrs, n_prov, edge_off,
               attr_off, prov_off, triples_json, entities_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (idx, passage.passage_id, _text_sha(passage.unit_text), len(nodes), len(edges), len(attrs), len(prov),
             off["edge"], off["attr"], off["prov"], json.dumps(triples, ensure_ascii=False),
             json.dumps(ents, ensure_ascii=False)),
        )  # fmt: skip


def ingest_corpus(
    store: CorpusStore,
    ingester: Any,
    *,
    delta_table: Any | None = None,
    reconsolidator: Any | None = None,
    limit: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    progress_every: int = 100,
) -> dict[str, Any]:
    """Ingest the corpus passage by passage into ``store`` (resumable; idempotent per passage).

    Each passage is extracted like an ordinary per-sample document (``ingester.ingest_document`` on a scratch store,
    then the per-passage reconsolidation pass of ``scripts/ingest_all.py``) and committed atomically with its
    checkpoint row. Passages already checkpointed are skipped, so the same call after an interruption (crash, Ctrl-C,
    ``limit``) continues where it stopped and yields the same store. No cross-passage reconsolidation is applied:
    unrelated passages must not close each other's intervals. ``limit`` stops after that many passages in total.
    """
    from src.core.graph_store import DeltaPageTable, SQLiteHyperGraphStore
    from src.ingestion.ontology import UpdatePolicy
    from src.ingestion.reconsolidate import MemoryReconsolidationEngine

    if getattr(ingester, "induce_labels", False) is True and getattr(ingester, "label_set", None) is None:
        raise ValueError("induce_labels=True needs a precomputed label_set for corpus ingestion (Q12: one frozen set)")
    passages = store.passages
    guard_write(store.dir)
    store.dir.mkdir(parents=True, exist_ok=True)
    delta = delta_table if delta_table is not None else DeltaPageTable()
    recon = reconsolidator or MemoryReconsolidationEngine(policy=UpdatePolicy.INTERVAL_CLOSE)
    g = store.open_graph(writable=True)
    try:
        conn = g.conn
        conn.executescript(_PASSAGE_SCHEMA)
        gliner_batch = int(getattr(ingester, "batch_size", 1))
        induced = getattr(ingester, "induce_labels", False) is True
        ls = getattr(ingester, "label_set", None) if induced else None
        _check_meta(conn, store, gliner_batch, getattr(ls, "sha256", None), _chunking_meta(ingester))
        done = {r[0] for r in conn.execute("SELECT idx FROM corpus_passages").fetchall()}
        last = conn.execute(
            "SELECT edge_off + n_edges, attr_off + n_attrs, prov_off + n_prov FROM corpus_passages "
            "ORDER BY idx DESC LIMIT 1"
        ).fetchone()
        off = {"edge": last[0], "attr": last[1], "prov": last[2]} if last else {"edge": 0, "attr": 0, "prov": 0}
        built = skipped = 0
        t0 = time.perf_counter()
        for p in passages:
            if limit is not None and p.index >= limit:
                break
            if p.index in done:
                skipped += 1
                continue
            scratch = SQLiteHyperGraphStore(":memory:", delta_cache_path=":memory:")
            scratch.delta_page_table = delta  # the shared (chunk_cid, extractor_id) extraction cache
            try:
                ingester.ingest_document(
                    doc_id=p.passage_id, context_text=p.unit_text, query="", store=scratch, reconsolidator=recon,
                    extractor_id=store.extractor_id,
                )
                recon.reconsolidate_graph_store(scratch)
                nodes, edges = scratch.get_all_nodes(), scratch.get_all_edges()
                attrs, prov = scratch.get_all_unary_attributes(), scratch.get_all_provenance()
            finally:
                scratch.close()
            _commit_passage(conn, p.index, p, nodes, edges, attrs, prov, off)
            off = {"edge": off["edge"] + len(edges), "attr": off["attr"] + len(attrs), "prov": off["prov"] + len(prov)}
            built += 1
            if on_progress and (built % progress_every == 0):
                on_progress(len(done) + built, len(passages))
        n_done = conn.execute("SELECT COUNT(*) FROM corpus_passages").fetchone()[0]
        complete = n_done == len(passages)
        if complete:
            _write_manifest(store, g, gliner_batch, ls, _chunking_meta(ingester))
        return {"built": built, "skipped_resume": skipped, "done": int(n_done), "n_passages": len(passages),
                "complete": complete, "elapsed_s": round(time.perf_counter() - t0, 2)}  # fmt: skip
    finally:
        g.close()


def _write_manifest(
    store: CorpusStore, g: Any, gliner_batch: int = 1, label_set: Any = None, chunking: dict[str, int] | None = None
) -> None:
    c = g.conn
    m = {
        "corpus_id": store.ref.corpus_id, "corpus_sha256": store.ref.sha256, "extractor_id": store.extractor_id,
        "gliner_batch": gliner_batch, "n_passages": len(store.passages), "schema_version": SCHEMA_VERSION,
        "n_nodes": c.execute("SELECT COUNT(*) FROM nodes").fetchone()[0],
        "n_edges": c.execute("SELECT COUNT(*) FROM hyperedges").fetchone()[0],
        "n_attrs": c.execute("SELECT COUNT(*) FROM unary_attributes").fetchone()[0],
        "n_provenance": c.execute("SELECT COUNT(*) FROM provenance").fetchone()[0],
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    m.update(chunking or {})  # plan08: absent for legacy word-chunker stores
    if label_set is not None:  # plan08 S4: absent for core-label stores
        m["label_set_sha256"] = label_set.sha256
        m["induction_config"] = dict(label_set.thresholds)
    _atomic_write(store.manifest_path, json.dumps(m, indent=2).encode("utf-8"))


def dump_store(store: CorpusStore) -> dict[str, list[tuple]]:
    """Every content row of the graph db (for equality checks between builds; excludes the manifest timestamp)."""
    g = store.open_graph()
    try:
        out: dict[str, list[tuple]] = {}
        for t, order in (
            ("nodes", "cid"), ("hyperedges", "edge_id"), ("unary_attributes", "attr_id"), ("provenance", "provenance_id"),  # noqa: E501
            ("corpus_passages", "idx"), ("corpus_meta", "key"),
        ):  # fmt: skip
            out[t] = [tuple(r) for r in g.conn.execute(f"SELECT * FROM {t} ORDER BY {order}").fetchall()]
        return out
    finally:
        g.close()


# --------------------------------------------------------------------------- estimates (no loading)


def estimate_ingestion(ref: CorpusRef) -> dict[str, Any]:
    """Size of the ingestion from the ref alone (no file read, no model): passages, cl100k tokens, chunk lower bound."""
    return {
        "corpus_id": ref.corpus_id, "passages": ref.n_passages, "tokens": ref.n_tokens,
        "mean_tokens_per_passage": round(ref.n_tokens / ref.n_passages, 1) if ref.n_passages else 0.0,
        "min_chunks": ref.n_passages,
    }  # fmt: skip


def hipporag_dir(store: CorpusStore, model: str, dim: int = EMBED_DIM) -> Path:
    return store.dir / "hipporag2" / f"{slug(model)}_d{dim}"


__all__ = [
    "PLAN06_EXTRACTOR_ID", "PLAN07_EXTRACTOR_ID", "PLAN07_GLINER_BATCH", "DEFAULT_STORES_DIR", "CorpusRef",
    "CorpusPassage", "CorpusStore",
    "CorpusGraphView", "Subgraph", "corpus_ref_of", "load_passages", "ingest_corpus", "corpus_passage_matrix",
    "embed_model_of", "dump_store", "estimate_ingestion", "passage_openie", "hipporag_dir",
]
