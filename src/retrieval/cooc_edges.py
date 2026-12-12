"""plan08 S5 / RB5: sentence co-occurrence edges between key nouns (flag ``rb5_cooc``, off by default).

Retrieval scoring only: the pairs built here are extra weighted node-node links handed to the wavefront PPR transition
matrices (``ForwardBackwardWavefrontPPR.search(cooc_pairs=...)``). They are never hyperedges: nothing here writes to the
store's ``hyperedges`` table, so ``functional_state``, ``reconsolidate_all`` and the Stream 1 fact-chain renderer (which
read edges from the store) cannot see them.

Key nouns. The key nouns of a sentence are the store's own entity nodes mentioned in it (a node name or alias occurring
as a whole-token n-gram, longest match first, no overlap). Chosen over spaCy noun-chunk heads because (a) an edge needs
graph nodes as endpoints anyway, so noun chunks would have to be mapped onto nodes by string match afterwards, (b) it
needs no model, runs in pure Python on CPU at any store size and adds no dependency to the retrieval path, and (c) it
uses only the store's data (G14: no word list). Sentences are split on terminal punctuation followed by white space.

Caps (module constants, provisional): at most ``MAX_PAIRS_PER_SENTENCE`` pairs per sentence (closest mentions first,
ties by rarity); a node whose document frequency (share of sentences of the store containing it) exceeds
``DF_LIMIT`` is dropped before pairing (``DF_MIN_COUNT`` keeps tiny stores from dropping every node).

Cache: ``cooc_<store hash>_<parameter hash>.json`` beside the store (sidecar), keyed by a hash of the store's nodes and
provenance text and by the RB5 parameters; stale sidecars are never read.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

LEVER = "rb5_cooc"
MAX_PAIRS_PER_SENTENCE = 6  # provisional: pairs kept per sentence
DF_LIMIT = 0.10  # provisional: nodes in more than this share of the store's sentences are dropped
DF_MIN_COUNT = 5  # a node is only dropped when it also occurs in more than this many sentences
COOC_WEIGHT = 0.3  # provisional: transition weight of a co-occurrence link (a graph hyperedge link has weight 1)
MAX_NAME_TOKENS = 6  # longest node name (in tokens) looked for in a sentence
MIN_NAME_CHARS = 2
SCHEMA = 1
SIDECAR_ENV = "DENTATE_RB5_SIDECAR_DIR"  # optional: put every sidecar in this folder instead of beside the store

_TOKEN = re.compile(r"\w+", re.UNICODE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

Pair = tuple[bytes, bytes, float]


def params_dict(
    max_pairs: int = MAX_PAIRS_PER_SENTENCE, df_limit: float = DF_LIMIT, df_min_count: int = DF_MIN_COUNT,
    weight: float = COOC_WEIGHT,
) -> dict[str, Any]:
    return {"schema": SCHEMA, "max_pairs": int(max_pairs), "df_limit": float(df_limit),
            "df_min_count": int(df_min_count), "weight": float(weight)}


def params_hash(params: Mapping[str, Any]) -> str:
    return hashlib.blake2b(json.dumps(dict(params), sort_keys=True).encode(), digest_size=6).hexdigest()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s and s.strip()]


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def name_index(nodes: Mapping[bytes, Any]) -> tuple[dict[tuple[str, ...], list[bytes]], int]:
    """``{token tuple: [cids]}`` over node names and aliases (a surface shared by several nodes keeps all of them) and the
    longest surface length used."""
    idx: dict[tuple[str, ...], list[bytes]] = {}
    longest = 1
    for cid, node in nodes.items():
        for surface in {node.name, *getattr(node, "aliases", ())}:
            toks = tuple(_tokens(str(surface)))
            if not toks or len(toks) > MAX_NAME_TOKENS or sum(len(t) for t in toks) < MIN_NAME_CHARS:
                continue
            lst = idx.setdefault(toks, [])
            if cid not in lst:
                lst.append(cid)
            longest = max(longest, len(toks))
    return idx, longest


def mentions(sentence: str, idx: Mapping[tuple[str, ...], list[bytes]], longest: int) -> list[bytes]:
    """Node cids mentioned in ``sentence`` in order of first mention (longest surface first, no overlap, deduplicated).
    A surface naming several nodes contributes the first one (store order): the ambiguity is the store's own."""
    toks = _tokens(sentence)
    out: list[bytes] = []
    i = 0
    while i < len(toks):
        hit = None
        for n in range(min(longest, len(toks) - i), 0, -1):
            cids = idx.get(tuple(toks[i:i + n]))
            if cids:
                hit = (n, cids[0])
                break
        if hit is None:
            i += 1
            continue
        if hit[1] not in out:
            out.append(hit[1])
        i += hit[0]
    return out


@dataclass
class CoocEdges:
    pairs: list[Pair] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    n_sentences: int = 0
    n_nodes_seen: int = 0
    n_nodes_dropped_df: int = 0
    n_capped_sentences: int = 0
    build_ms: float = 0.0
    from_cache: bool = False

    def stats(self) -> dict[str, Any]:
        return {"n_pairs": len(self.pairs), "n_sentences": self.n_sentences, "n_nodes_seen": self.n_nodes_seen,
                "n_nodes_dropped_df": self.n_nodes_dropped_df, "n_capped_sentences": self.n_capped_sentences,
                "build_ms": round(self.build_ms, 3), "from_cache": self.from_cache, "params": self.params}


def build_cooc_pairs(
    nodes: Mapping[bytes, Any], provenance: Mapping[int, Any], *, max_pairs: int = MAX_PAIRS_PER_SENTENCE,
    df_limit: float = DF_LIMIT, df_min_count: int = DF_MIN_COUNT, weight: float = COOC_WEIGHT,
) -> CoocEdges:
    """Co-occurrence links of one store. Each unordered node pair appears once (cid order), with ``weight``."""
    import time

    t0 = time.perf_counter()
    idx, longest = name_index(nodes)
    sent_mentions: list[list[bytes]] = []
    n_sent = 0
    for p in provenance.values():
        for s in split_sentences(str(getattr(p, "verbatim_text", "") or "")):
            n_sent += 1
            m = mentions(s, idx, longest)
            if m:
                sent_mentions.append(m)
    df: dict[bytes, int] = {}
    for m in sent_mentions:
        for c in m:
            df[c] = df.get(c, 0) + 1
    limit = max(float(df_min_count), df_limit * max(1, n_sent))
    dropped = {c for c, k in df.items() if k > limit}
    seen: dict[tuple[bytes, bytes], None] = {}
    capped = 0
    for m in sent_mentions:
        keep = [c for c in m if c not in dropped]
        cand = []
        for a in range(len(keep)):
            for b in range(a + 1, len(keep)):
                cand.append((b - a, df[keep[a]] + df[keep[b]], keep[a], keep[b]))
        if len(cand) > max_pairs:
            capped += 1
        cand.sort(key=lambda t: (t[0], t[1], t[2], t[3]))  # closest first, then rarest, then cid (deterministic)
        for _d, _f, c1, c2 in cand[:max_pairs]:
            seen.setdefault((c1, c2) if c1 <= c2 else (c2, c1), None)
    pairs = [(a, b, float(weight)) for a, b in seen]
    return CoocEdges(
        pairs=pairs, params=params_dict(max_pairs, df_limit, df_min_count, weight), n_sentences=n_sent,
        n_nodes_seen=len(df), n_nodes_dropped_df=len(dropped), n_capped_sentences=capped,
        build_ms=(time.perf_counter() - t0) * 1000.0,
    )


# --------------------------------------------------------------------------- store hash and sidecar cache


def store_hash(nodes: Mapping[bytes, Any], provenance: Mapping[int, Any]) -> str:
    """Hash of what the co-occurrence edges depend on: node cids / names / aliases and provenance ids / text."""
    h = hashlib.blake2b(digest_size=8)
    for cid in sorted(nodes):
        n = nodes[cid]
        h.update(cid)
        h.update(str(n.name).encode())
        for a in sorted(getattr(n, "aliases", ())):
            h.update(b"\x01" + str(a).encode())
    for pid in sorted(provenance):
        h.update(str(pid).encode() + b"\x02" + str(getattr(provenance[pid], "verbatim_text", "")).encode())
    return h.hexdigest()


def sidecar_dir_of(graph_store: Any) -> Path | None:
    """The directory beside the store file (SQLite ``db_path`` or a corpus view's graph file); None for in-memory stores."""
    import os

    override = os.environ.get(SIDECAR_ENV)
    if override:  # sweeps write the sidecars under their own output folder, never beside a read-only data/ store
        d = Path(override)
        d.mkdir(parents=True, exist_ok=True)
        return d
    p = getattr(graph_store, "db_path", None)
    if p is None:
        st = getattr(graph_store, "_store", None)
        p = getattr(st, "graph_path", None)
    if p is None or str(p) == ":memory:":
        return None
    return Path(str(p)).parent


def sidecar_path(directory: Path, shash: str, params: Mapping[str, Any]) -> Path:
    return directory / f"cooc_{shash}_{params_hash(params)}.json"


def write_sidecar(path: Path, edges: CoocEdges, shash: str) -> None:
    doc = {"store_hash": shash, "params": edges.params,
           "stats": {k: v for k, v in edges.stats().items() if k not in ("params", "from_cache")},
           "pairs": [[a.hex(), b.hex()] for a, b, _w in edges.pairs]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(path)


def read_sidecar(path: Path, shash: str, params: Mapping[str, Any]) -> CoocEdges | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if doc.get("store_hash") != shash or doc.get("params") != dict(params):
        return None
    st = doc.get("stats", {})
    w = float(params["weight"])
    return CoocEdges(
        pairs=[(bytes.fromhex(a), bytes.fromhex(b), w) for a, b in doc["pairs"]], params=dict(params),
        n_sentences=int(st.get("n_sentences", 0)), n_nodes_seen=int(st.get("n_nodes_seen", 0)),
        n_nodes_dropped_df=int(st.get("n_nodes_dropped_df", 0)), n_capped_sentences=int(st.get("n_capped_sentences", 0)),
        build_ms=float(st.get("build_ms", 0.0)), from_cache=True,
    )


_MEMO_LOCK = threading.Lock()


def cooc_edges_for(
    graph_store: Any, nodes: Mapping[bytes, Any], provenance: Mapping[int, Any], *, memo_owner: dict[str, Any] | None = None,
    memo_key: Any = None, use_sidecar: bool = True, **params: Any,
) -> CoocEdges:
    """Co-occurrence edges of a graph: process memo (``memo_owner``, keyed by ``memo_key``) -> sidecar -> build (+ write).
    Sidecar I/O failures never fail retrieval."""
    full = params_dict(**params)
    with _MEMO_LOCK:
        if memo_owner is not None:
            m = memo_owner.get("_rb5_memo")
            if m is not None and m[0] == (memo_key, params_hash(full)) and m[1] is provenance:
                return m[2]
        shash = store_hash(nodes, provenance)
        directory = sidecar_dir_of(graph_store) if use_sidecar else None
        edges = None
        if directory is not None:
            edges = read_sidecar(sidecar_path(directory, shash, full), shash, full)
        if edges is None:
            edges = build_cooc_pairs(nodes, provenance, **params)
            if directory is not None:
                try:
                    write_sidecar(sidecar_path(directory, shash, full), edges, shash)
                except OSError:
                    pass
        if memo_owner is not None:
            memo_owner["_rb5_memo"] = ((memo_key, params_hash(full)), provenance, edges)
        return edges
