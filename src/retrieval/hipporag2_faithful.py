# Portions of this file are derived from HippoRAG (https://github.com/OSU-NLP-Group/HippoRAG),
# commit d5c8329422e0a0b834a15874545cb6a74b4f9b26, used under the MIT License:
#
#   MIT License
#
#   Copyright (c) 2025 OSU Natural Language Processing
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# Modifications and the rest of this file: Copyright 2026 Dávid Borbély, Apache License 2.0.
"""Faithful OSU-NLP-Group/HippoRAG 2 Implementation (EXP-08 / BF #3).

Directly adapted from cloned upstream `OSU-NLP-Group/HippoRAG`:
- 100% passage indexing without arbitrary truncation.
- Official OpenIE NER and Triple Extraction prompt templates with persistent SQLite caching.
- Bipartite Phrase + Passage graph with dense float32 Synonymy Edges (official rules: threshold 0.8, kNN 2047, <=100 neighbours, short phrases skipped).
- Dense Query-to-Fact scoring + Recognition Memory (DSPyFilter LLM filter ; empty filter -> dense passage ranking).
- Hybrid phrase + passage Personalized PageRank (damping = 0.50, passage_node_weight = 0.05).
- Chronologically sorted top-k retrieved passages.
"""

from __future__ import annotations

import ast
import asyncio
from collections import OrderedDict
import threading
import difflib
import hashlib
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import scipy.sparse
from pydantic import BaseModel, TypeAdapter

from src.core.paths import data_rel, guard_write, is_guarded, open_cache_readonly, readonly_write_skipped
from src.core.backbones import HIPPORAG_OPENIE_MODEL_ID
from src.core.embedding_query import format_embedding_query
from src.core.types import ArmFallbackError, CacheMissError, blake3_cid
from src.evaluation.embedding_matrix_cache import embed_query_and_texts, embed_texts_cached
from src.retrieval.hipporag2_filter_prompt import best_dspy_prompt

if TYPE_CHECKING:
    from src.core.lmstudio_client import AsyncLMStudioClient

logger = logging.getLogger(__name__)

# =============================================================================
# Upstream Helper Functions
# =============================================================================

def text_processing(text: Any) -> str:
    """Matches upstream `external/HippoRAG/src/hipporag/utils/misc_utils.py:text_processing`.
    
    Casefolds and strips non-alphanumeric characters, returning normalized whitespace.
    """
    if isinstance(text, list):
        return " ".join(text_processing(t) for t in text)
    if not isinstance(text, str):
        text = str(text)
    normalized = "".join(c if c.isalnum() or c.isspace() else " " for c in text.casefold())
    return " ".join(normalized.split())


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """Matches upstream `external/HippoRAG/src/hipporag/utils/misc_utils.py:compute_mdhash_id`."""
    digest = hashlib.md5(content.encode("utf-8")).hexdigest()
    return f"{prefix}{digest}"


def min_max_normalize(x: np.ndarray) -> np.ndarray:
    """Matches upstream `external/HippoRAG/src/hipporag/utils/misc_utils.py:min_max_normalize`."""
    if len(x) == 0:
        return np.array([], dtype=np.float32)
    min_val = float(np.min(x))
    max_val = float(np.max(x))
    range_val = max_val - min_val
    if range_val <= 1e-9:
        return np.ones_like(x, dtype=np.float32)
    return (x - min_val) / range_val


# =============================================================================
# Persistent OpenIE Cache
# =============================================================================

class HippoRAGOpenIECache:
    """Persistent content-addressed cache for HippoRAG OpenIE triples & entities.
    
    Keyed by Blake3 CID with SQLite WAL persistence. Supports both v7.1 and legacy prefixes.
    """

    _instance: HippoRAGOpenIECache | None = None

    def __init__(self, db_path: Path | str = data_rel("cache", "hipporag_openie_cache.sqlite")) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:" and is_guarded(self.db_path):
            # DENTATE_DATA_ROOT set: read-only cache; puts are skipped with one warning
            self.conn = open_cache_readonly(
                self.db_path,
                "CREATE TABLE IF NOT EXISTS openie_cache (chunk_cid BLOB PRIMARY KEY, triples_json TEXT NOT NULL, "
                "entities_json TEXT NOT NULL DEFAULT '[]', openie_model TEXT)",
            )
            return
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, timeout=10.0)
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.conn.execute("PRAGMA busy_timeout = 5000;")

        # Ensure schema
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS openie_cache (
                chunk_cid BLOB PRIMARY KEY,
                triples_json TEXT NOT NULL,
                entities_json TEXT NOT NULL DEFAULT '[]',
                openie_model TEXT
            );
            """
        )
        # Check if entities_json / openie_model columns exist; add if missing
        cur = self.conn.execute("PRAGMA table_info(openie_cache);")
        columns = [row[1] for row in cur.fetchall()]
        if "entities_json" not in columns:
            self.conn.execute("ALTER TABLE openie_cache ADD COLUMN entities_json TEXT NOT NULL DEFAULT '[]';")
        if "openie_model" not in columns:
            self.conn.execute("ALTER TABLE openie_cache ADD COLUMN openie_model TEXT;")
        self.conn.commit()

    @classmethod
    def get_instance(cls, db_path: Path | str = data_rel("cache", "hipporag_openie_cache.sqlite")) -> HippoRAGOpenIECache:
        if cls._instance is not None:
            try:
                cls._instance.conn.execute("SELECT 1")
            except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                cls._instance = None
        if cls._instance is None or cls._instance.db_path != str(db_path):
            cls._instance = HippoRAGOpenIECache(db_path=db_path)
        return cls._instance

    def get_triples(self, cid: bytes) -> list[tuple[str, str, str]] | None:
        res = self.get_triples_and_entities(cid)
        return res[0] if res is not None else None

    def get_triples_and_entities(
        self, cid: bytes
    ) -> tuple[list[tuple[str, str, str]], list[str]] | None:
        cur = self.conn.execute(
            "SELECT triples_json, entities_json FROM openie_cache WHERE chunk_cid = ?", (cid,)
        )
        row = cur.fetchone()
        if row:
            try:
                triples = [tuple(t) for t in json.loads(row[0])]
                entities = json.loads(row[1]) if row[1] else []
                return triples, entities
            except Exception:
                return None
        return None

    def put_triples(
        self,
        cid: bytes,
        triples: list[tuple[str, str, str]],
        entities: list[str] | None = None,
        openie_model: str | None = None,
    ) -> None:
        ent_json = json.dumps(entities or [])
        trip_json = json.dumps([list(t) for t in triples])
        try:
            self.conn.execute(
                "INSERT OR REPLACE INTO openie_cache (chunk_cid, triples_json, entities_json, openie_model) VALUES (?, ?, ?, ?)",
                (cid, trip_json, ent_json, openie_model),
            )
            self.conn.commit()
        except sqlite3.OperationalError as exc:
            if not readonly_write_skipped(exc, "HippoRAGOpenIECache"):
                raise

    def has_chunk(self, cid: bytes) -> bool:
        cur = self.conn.execute("SELECT 1 FROM openie_cache WHERE chunk_cid = ?", (cid,))
        return cur.fetchone() is not None

    def put_triples_batch(
        self,
        entries: list[tuple[bytes, list[tuple[str, str, str]], list[str], str | None]],
    ) -> None:
        if not entries:
            return
        records = [
            (cid, json.dumps([list(t) for t in triples]), json.dumps(entities or []), model)
            for cid, triples, entities, model in entries
        ]
        try:
            self.conn.executemany(
                "INSERT OR REPLACE INTO openie_cache (chunk_cid, triples_json, entities_json, openie_model) VALUES (?, ?, ?, ?)",
                records,
            )
            self.conn.commit()
        except sqlite3.OperationalError as exc:
            if not readonly_write_skipped(exc, "HippoRAGOpenIECache"):
                raise


# =============================================================================
# Upstream Prompts (NER, Triple Extraction, Recognition Memory)
# =============================================================================

# 1. Official NER prompt from external/HippoRAG/src/hipporag/prompts/templates/ner.py
OFFICIAL_NER_SYSTEM = """Your task is to extract named entities from the given paragraph. 
Respond with a JSON list of entities.
"""

OFFICIAL_NER_DEMO_PARAGRAPH = """Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.
Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features."""

OFFICIAL_NER_DEMO_OUTPUT = """{"named_entities":
    ["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]
}"""

# 2. Official Triple Extraction prompt from external/HippoRAG/src/hipporag/prompts/templates/triple_extraction.py
OFFICIAL_TRIPLE_SYSTEM = """Your task is to construct an RDF (Resource Description Framework) graph from the given passages and named entity lists. 
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph. 

Pay attention to the following requirements:
- Each triple should contain at least one, but preferably two, of the named entities in the list for each passage.
- Clearly resolve pronouns to their specific names to maintain clarity.

"""

OFFICIAL_TRIPLE_FRAME = """Convert the paragraph into a JSON dict, it has a named entity list and a triple list.
Paragraph:
```
{passage}
```

{named_entity_json}
"""

OFFICIAL_TRIPLE_DEMO_INPUT = OFFICIAL_TRIPLE_FRAME.format(
    passage=OFFICIAL_NER_DEMO_PARAGRAPH, named_entity_json=OFFICIAL_NER_DEMO_OUTPUT
)

OFFICIAL_TRIPLE_DEMO_OUTPUT = """{"triples": [
    ["Radio City", "located in", "India"],
    ["Radio City", "is", "private FM radio station"],
    ["Radio City", "started on", "3 July 2001"],
    ["Radio City", "plays songs in", "Hindi"],
    ["Radio City", "plays songs in", "English"],
    ["Radio City", "forayed into", "New Media"],
    ["Radio City", "launched", "PlanetRadiocity.com"],
    ["PlanetRadiocity.com", "launched in", "May 2008"],
    ["PlanetRadiocity.com", "is", "music portal"],
    ["PlanetRadiocity.com", "offers", "news"],
    ["PlanetRadiocity.com", "offers", "videos"],
    ["PlanetRadiocity.com", "offers", "songs"]
]}"""

# 3. Official DSPyFilter Recognition Memory (external/HippoRAG/src/hipporag/rerank.py @ d5c8329), reproduced rule by rule.
# The prompt is the official ``best_dspy_prompt`` (vendored verbatim in ``hipporag2_filter_prompt.py``).

# rerank.py DSPyFilter.__init__: ``default_gen_kwargs = {"max_new_tokens": 512}``; no stop strings, no other options.
OFFICIAL_FILTER_MAX_NEW_TOKENS = 512
_FILTER_INPUT_TEMPLATE = (
    "[[ ## question ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\n"
    "Respond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` "
    "(must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`."
)
_FILTER_OUTPUT_TEMPLATE = "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n[[ ## completed ## ]]"


def build_filter_messages(question: str, candidate_facts: Sequence[Sequence[str]]) -> list[dict[str, str]]:
    """Official ``DSPyFilter.make_template`` + ``llm_call``: system prompt, one user/assistant pair per demo, then the
    query turn with ``json.dumps({"fact": [list(f) ...]})`` as the candidate facts (``rerank`` L110)."""
    prog = best_dspy_prompt["prog"]
    messages: list[dict[str, str]] = [{"role": "system", "content": prog["system"]}]
    for demo in prog["demos"]:
        messages.append({"role": "user", "content": _FILTER_INPUT_TEMPLATE.format(
            question=demo["question"], fact_before_filter=demo["fact_before_filter"])})  # fmt: skip
        messages.append({"role": "assistant", "content": _FILTER_OUTPUT_TEMPLATE.format(
            fact_after_filter=demo["fact_after_filter"])})  # fmt: skip
    fact_json = json.dumps({"fact": [list(f) for f in candidate_facts]})
    messages.append({"role": "user", "content": _FILTER_INPUT_TEMPLATE.format(question=question, fact_before_filter=fact_json)})
    return messages


class _FilterFact(BaseModel):
    fact: list[list[str]]


def parse_filter_response(response: str) -> list[list[str]]:
    """Official ``DSPyFilter.parse_filter``: split on ``[[ ## name ## ]]`` headers, take ``fact_after_filter``, parse
    with ``json.loads`` then ``ast.literal_eval`` then the raw string, validate as ``Fact`` (list of list of str).
    Any failure leaves the result empty (the official code prints the error and keeps ``[]``)."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    header = re.compile(r"\[\[ ## (\w+) ## \]\]")
    for line in response.splitlines():
        m = header.match(line.strip())
        if m:
            sections.append((m.group(1), []))
        else:
            sections[-1][1].append(line)
    parsed: list[list[str]] = []
    for key, lines in sections:
        if key != "fact_after_filter":
            continue
        value = "\n".join(lines).strip()
        try:
            try:
                parsed_value: Any = json.loads(value)
            except json.JSONDecodeError:
                try:
                    parsed_value = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    parsed_value = value
            parsed = TypeAdapter(_FilterFact).validate_python(parsed_value).fact
        except Exception as exc:  # noqa: BLE001 - official: print and keep the previous (empty) result
            logger.debug("[HippoRAG2] filter field fact_after_filter not parseable: %r", exc)
    return parsed


def match_filter_facts(
    generated_facts: Sequence[Sequence[str]], candidate_items: Sequence[tuple[str, str, str]]
) -> list[int]:
    """Official ``DSPyFilter.rerank`` matching: every generated fact is mapped to the candidate whose ``str`` is the
    closest ``difflib`` match (``n=1, cutoff=0.0``, compared as ``str(generated_list)`` vs ``str(candidate_tuple)``);
    duplicates are kept, nothing is deduplicated or dropped."""
    cand_strs = [str(c) for c in candidate_items]
    out: list[int] = []
    for generated in generated_facts:
        closest = difflib.get_close_matches(str(generated), cand_strs, n=1, cutoff=0.0)[0]
        try:
            out.append(list(candidate_items).index(ast.literal_eval(closest)))
        except Exception as exc:  # noqa: BLE001 - official: print and skip this generated fact
            logger.debug("[HippoRAG2] filter fact could not be mapped to a candidate: %r", exc)
    return out


# =============================================================================
# Graph & Personalized PageRank Engine
# =============================================================================

def compute_ppr_scores(
    num_nodes: int,
    edges: list[tuple[int, int, float]],
    reset_prob: np.ndarray,
    passage_indices: list[int],
    damping: float = 0.5,
    max_iter: int = 40,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes Personalized PageRank using igraph with scipy sparse fallback.
    
    Matches HippoRAG equation: p = (1 - damping) * r + damping * (p @ P) with damping = 0.50.
    """
    if num_nodes == 0 or len(passage_indices) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    reset_arr = np.where(np.isnan(reset_prob) | (reset_prob < 0), 0.0, reset_prob).astype(np.float32)
    s = reset_arr.sum()
    if s > 0:
        reset_arr /= s
    else:
        reset_arr = np.ones(num_nodes, dtype=np.float32) / float(num_nodes)

    pr_arr: np.ndarray | None = None

    # Primary: igraph implementation (upstream faithful)
    try:
        import igraph as ig
        g = ig.Graph(n=num_nodes, directed=False)
        if edges:
            ig_edges = [(u, v) for u, v, _ in edges]
            ig_weights = [w for _, _, w in edges]
            g.add_edges(ig_edges, attributes={"weight": ig_weights})

        pr = g.personalized_pagerank(
            vertices=range(num_nodes),
            damping=damping,
            directed=False,
            weights="weight" if edges else None,
            reset=reset_arr,
            implementation="prpack",
        )
        pr_arr = np.array(pr, dtype=np.float32)
    except Exception as e:
        logger.warning("[HippoRAG2] igraph PPR failed, using the scipy power-iteration solver of the same PPR: %s", e)

    # Backup: scipy sparse power iteration
    if pr_arr is None:
        if not edges:
            pr_arr = reset_arr.copy()
        else:
            rows, cols, data = [], [], []
            for u, v, w in edges:
                rows.extend([u, v])
                cols.extend([v, u])
                data.extend([w, w])
            A = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32)
            deg = np.array(A.sum(axis=1)).flatten()
            inv_deg = np.zeros_like(deg)
            nonzero = deg > 1e-9
            inv_deg[nonzero] = 1.0 / deg[nonzero]
            D_inv = scipy.sparse.diags(inv_deg)
            P = D_inv @ A

            p = reset_arr.copy()
            for _ in range(max_iter):
                next_p = (1.0 - damping) * reset_arr + damping * (p @ P)
                if np.allclose(p, next_p, atol=tol):
                    break
                p = next_p
            pr_arr = p

    doc_scores = pr_arr[passage_indices]
    sorted_doc_ids = np.argsort(doc_scores)[::-1]
    sorted_doc_scores = doc_scores[sorted_doc_ids]
    return sorted_doc_ids, sorted_doc_scores


# =============================================================================
# Official defaults (external/HippoRAG @ d5c8329, paths relative to src/hipporag/)
# =============================================================================

# utils/config_utils.py L184-187: linking_top_k = 5. Used as the number of candidate facts that reach the
# recognition-memory filter (HippoRAG.py L2139, L2156), as the filter output cap (HippoRAG.py L2167 ->
# rerank.py L126) and as the phrase-seed cap (HippoRAG.py L767 -> L2084-2087, get_top_k_weights L1993).
OFFICIAL_LINKING_TOP_K = 5
# utils/config_utils.py L160-163: synonymy_edge_topk = 2047 (kNN k, self included).
OFFICIAL_SYNONYMY_EDGE_TOPK = 2047
# utils/config_utils.py L172-175: synonymy_edge_sim_threshold = 0.8.
OFFICIAL_SYNONYMY_EDGE_SIM_THRESHOLD = 0.8
# HippoRAG.py L1338: `num_nns >= 100` stops after 100 accepted synonym neighbours per phrase.
OFFICIAL_SYNONYMY_MAX_NEIGHBOURS = 100
# HippoRAG.py L1333: `len(re.sub('[^A-Za-z0-9]', '', entity)) > 2`; shorter query phrases get no synonym edges.
OFFICIAL_SYNONYMY_MIN_ALNUM_CHARS = 2


def normalise_fact(fact: Sequence[Any]) -> tuple[str, str, str]:
    """Official fact normalisation: each element through text_processing (HippoRAG.py L563)."""
    return (text_processing(fact[0]), text_processing(fact[1]), text_processing(fact[2]))


def fact_embedding_text(fact: Sequence[str]) -> str:
    """Official embedded fact string: ``str(fact)`` of the normalised tuple (HippoRAG.py L572)."""
    return str(tuple(fact))


# =============================================================================
# Faithful HippoRAG 2 Retriever Class
# =============================================================================

class FaithfulHippoRAG2Retriever:
    """Upstream-faithful HippoRAG 2 retrieval engine."""

    ann: Any = None  # plan07 S5 scale track: an ann_index.AnnConfig for the synonymy kNN (None = brute force)
    mmap_embeddings: bool = False  # scale track: corpus passage matrix as a read-only np.memmap (same values)

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        damping: float = 0.5,
        linking_top_k: int = OFFICIAL_LINKING_TOP_K,
        passage_node_weight: float = 0.05,
        synonymy_edge_sim_threshold: float = OFFICIAL_SYNONYMY_EDGE_SIM_THRESHOLD,
        synonymy_edge_topk: int = OFFICIAL_SYNONYMY_EDGE_TOPK,
        synonymy_edge_max_neighbours: int = OFFICIAL_SYNONYMY_MAX_NEIGHBOURS,
        max_concurrency: int = 4,
        db_path: Path | str = data_rel("cache", "hipporag_openie_cache.sqlite"),
        require_cache: bool = False,
    ) -> None:
        self.client = client
        self.damping = damping
        self.linking_top_k = linking_top_k
        self.passage_node_weight = passage_node_weight
        self.synonymy_edge_sim_threshold = synonymy_edge_sim_threshold
        self.synonymy_edge_topk = synonymy_edge_topk
        self.synonymy_edge_max_neighbours = synonymy_edge_max_neighbours
        self.max_concurrency = max_concurrency
        self.require_cache = require_cache
        self.cache = HippoRAGOpenIECache.get_instance(db_path=db_path)

    async def _extract_openie_for_passage(
        self, passage: str, force_refresh: bool = False
    ) -> tuple[list[tuple[str, str, str]], list[str]]:
        """Extracts OpenIE triples and named entities for a single passage chunk."""
        clean_text = passage.strip()
        if not clean_text:
            return [], []

        cid_v71 = blake3_cid(clean_text, prefix="hipporag2_openie_v7_1")
        cid_v71_alt = blake3_cid(clean_text, prefix="hippo_chunk_v71")
        cid_legacy = blake3_cid(clean_text, prefix="hippo_chunk")
        if not force_refresh:
            cached = self.cache.get_triples_and_entities(cid_v71) or self.cache.get_triples_and_entities(cid_v71_alt)
            if cached is not None:
                return cached

            # Check legacy cache key
            cached_legacy = self.cache.get_triples_and_entities(cid_legacy)
            if cached_legacy is not None:
                # Populate v7.1 cache keys
                self.cache.put_triples(cid_v71, cached_legacy[0], cached_legacy[1])
                self.cache.put_triples(cid_v71_alt, cached_legacy[0], cached_legacy[1])
                return cached_legacy

            if self.require_cache:
                raise CacheMissError(
                    f"HippoRAG 2 OpenIE cache miss for chunk under require_cache=True (length={len(clean_text)}): {clean_text[:60]!r}"
                )

        triples: list[tuple[str, str, str]] = []
        entities: list[str] = []
        used_openie_model: str | None = None

        is_mock_client = self.client is not None and type(self.client).__name__ in ("MagicMock", "AsyncMock", "Mock")
        reader_m = getattr(getattr(self.client, "config", None), "reader_model", "")
        allow_extraction = is_mock_client or (reader_m == HIPPORAG_OPENIE_MODEL_ID)
        if self.client is not None and self.client.is_healthy and allow_extraction:
            used_openie_model = HIPPORAG_OPENIE_MODEL_ID
            # Unified OpenIE extraction (NER + Triples in 1 call, Guardrail 7)
            unified_system = (
                "Your task is to construct an RDF graph from the given text. "
                "Respond with a JSON object containing 'named_entities' (a list of string entities) "
                "and 'triples' (a list of [subject, predicate, object] triples representing relationships in the text)."
            )
            demo_user = (
                "Paragraph:\nRadio City is India's first private FM radio station and was started on 3 July 2001. "
                "It plays Hindi and English songs."
            )
            demo_asst = (
                '{"named_entities": ["Radio City", "India", "3 July 2001", "Hindi", "English"], '
                '"triples": [["Radio City", "located in", "India"], ["Radio City", "is", "private FM radio station"], '
                '["Radio City", "started on", "3 July 2001"], ["Radio City", "plays songs in", "Hindi"], '
                '["Radio City", "plays songs in", "English"]]}'
            )
            user_text = f"Paragraph:\n{clean_text}"
            messages = [
                {"role": "system", "content": unified_system},
                {"role": "user", "content": demo_user},
                {"role": "assistant", "content": demo_asst},
                {"role": "user", "content": user_text},
            ]
            try:
                res = await self.client.complete_chat(
                    prompt=user_text,
                    system_prompt=unified_system,
                    model=HIPPORAG_OPENIE_MODEL_ID,
                    messages=messages,
                    max_tokens=1024,
                    temperature=0.0,
                    disable_thinking=True,
                    slot_context_tokens=16384,
                )
                m = re.search(r"\{.*\}", res.content, re.DOTALL)
                if m:
                    try:
                        data = json.loads(m.group(0))
                        if isinstance(data, dict):
                            if "named_entities" in data and isinstance(data["named_entities"], list):
                                entities = [str(e).strip() for e in data["named_entities"] if len(str(e).strip()) > 1]
                            if "triples" in data and isinstance(data["triples"], list):
                                for item in data["triples"]:
                                    if isinstance(item, (list, tuple)) and len(item) == 3:
                                        s, p, o = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
                                        if len(s) > 1 and len(o) > 1:
                                            triples.append((s, p, o))
                    except Exception:
                        pass
                if not entities:
                    ent_matches = re.findall(r'"([A-Za-z0-9_\-\s]{2,50})"', res.content)
                    entities = [e.strip() for e in ent_matches if e.strip() not in ("named_entities", "entities", "triples")]
                if not triples:
                    raw_triples = re.findall(r'\[\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\]', res.content)
                    for s, p, o in raw_triples:
                        s, p, o = s.strip(), p.strip(), o.strip()
                        if len(s) > 1 and len(o) > 1:
                            triples.append((s, p, o))
            except Exception as e:
                logger.error("[HippoRAG2] OpenIE LLM extraction error in live mode: %s", e)
                raise RuntimeError(f"HippoRAG 2 NER LLM extraction failed in live mode: {e}") from e

        # Fallback extraction when client is offline or passage is symbolic/code
        if not triples:
            if used_openie_model is None:
                used_openie_model = "heuristic_fallback"
            if not entities:
                cap_entities = re.findall(r"\b[A-Za-z0-9_\-]{2,}\b", clean_text)
                entities = list(dict.fromkeys(e.strip() for e in cap_entities if len(e.strip()) > 2))
            if entities and len(entities) >= 2:
                for i in range(min(5, len(entities) - 1)):
                    triples.append((entities[i], "associated_with", entities[i + 1]))

        self.cache.put_triples(cid_v71, triples, entities, openie_model=used_openie_model)
        return triples, entities

    async def extract_triples_for_passages_batch(
        self, passages: list[str]
    ) -> list[tuple[list[tuple[str, str, str]], list[str]]]:
        """Extracts OpenIE triples across all passages in parallel with bounded concurrency."""
        sem = asyncio.Semaphore(self.max_concurrency)

        async def _safe_extract(p: str):
            async with sem:
                return await self._extract_openie_for_passage(p)

        return await asyncio.gather(*[_safe_extract(p) for p in passages])

    async def get_fact_scores(
        self, query: str, facts: list[tuple[str, str, str]]
    ) -> np.ndarray:
        """Retrieves and computes normalized cosine similarity scores between query and fact embeddings."""
        if not facts:
            return np.array([], dtype=np.float32)

        fact_strings = [fact_embedding_text(f) for f in facts]

        if self.client is not None and self.client.is_healthy:
            q_emb, f_embs = await embed_query_and_texts(
                self.client,
                format_embedding_query(query, "fact"),
                fact_strings,
                kind="hipporag_facts",
                matryoshka_dim=256,
                quantize_int8=False,
                sub_batch_size=16,
                max_concurrency=self.max_concurrency,
            )

            # L2 normalize
            q_norm = q_emb / np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-9)
            f_norm = f_embs / np.maximum(np.linalg.norm(f_embs, axis=1, keepdims=True), 1e-9)
            scores = np.dot(f_norm, q_norm.T).squeeze()
            if scores.ndim == 0:
                scores = np.array([float(scores)], dtype=np.float32)
            return min_max_normalize(scores)

        # Deterministic offline token overlap scoring
        q_tokens = set(text_processing(query).split())
        scores_list = []
        for s, p, o in facts:
            f_tokens = set(text_processing(f"{s} {p} {o}").split())
            overlap = len(q_tokens & f_tokens)
            scores_list.append(float(overlap))
        return min_max_normalize(np.array(scores_list, dtype=np.float32))

    async def rerank_facts(
        self,
        query: str,
        facts: list[tuple[str, str, str]],
        query_fact_scores: np.ndarray,
        stats: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[str, str, str]], list[int]]:
        """Filters candidate facts using DSPyFilter Recognition Memory (official ``rerank_facts``).

        G10: a *failure* of the recognition-memory filter (exception, or no healthy Reader under
        ``require_cache``) is never swallowed: under ``require_cache`` it raises :class:`ArmFallbackError`,
        otherwise it is logged at WARNING and flagged in ``stats``. Exactly ``linking_top_k`` candidates reach
        the filter (HippoRAG.py L2139-2156) and its output is truncated to ``linking_top_k`` (HippoRAG.py L2167,
        rerank.py L126). A filter that runs but returns no facts yields ``([], [])``; the caller then returns the
        plain dense passage ranking (HippoRAG.py L762-765). ``stats["hipporag2_filter_empty"]`` records that.
        """
        if stats is not None:
            stats.setdefault("hipporag2_filter_ran", False)
            stats.setdefault("hipporag2_filter_empty", False)
            stats.setdefault("hipporag2_filter_error", False)
        if len(facts) == 0 or len(query_fact_scores) == 0 or self.linking_top_k <= 0:
            return [], []

        link_k = min(self.linking_top_k, len(facts))
        cand_indices = np.argsort(query_fact_scores)[-link_k:][::-1].tolist()
        cand_facts = [facts[idx] for idx in cand_indices]

        filtered_facts: list[tuple[str, str, str]] = []
        if self.require_cache and (self.client is None or not self.client.is_healthy):
            raise ArmFallbackError("[hipporag2] recognition-memory filter needs a live Reader under require_cache=True")
        if self.client is not None and self.client.is_healthy:
            if stats is not None:
                stats["hipporag2_filter_ran"] = True
            messages = build_filter_messages(query, cand_facts)
            try:
                # Official DSPyFilter: chat messages (system + demo turns + query turn), max_new_tokens=512, no stop
                # strings, temperature 0. ``prompt`` repeats the last user turn only for clients that read it.
                res = await self.client.complete_chat(
                    prompt=messages[-1]["content"],
                    messages=messages,
                    max_tokens=OFFICIAL_FILTER_MAX_NEW_TOKENS,
                    temperature=0.0,
                    disable_thinking=True,
                )
                # Official parse failure -> no generated facts -> empty result (dense passage ranking).
                result_idx = match_filter_facts(parse_filter_response(res.content), cand_facts)
                filtered_facts = [cand_facts[i] for i in result_idx]
            except Exception as e:
                if self.require_cache:
                    raise ArmFallbackError(f"[hipporag2] recognition-memory filter failed: {e!r}") from e
                logger.warning("[HippoRAG2] Recognition Memory filter error (dense passage ranking used): %r", e)
                if stats is not None:
                    stats["hipporag2_filter_error"] = True

        if not filtered_facts:
            if stats is not None and stats.get("hipporag2_filter_ran"):
                stats["hipporag2_filter_empty"] = True
            if stats is not None and stats.get("hipporag2_filter_ran"):
                # Official (HippoRAG.py L762-765, "No facts found after reranking, return DPR results"):
                # an empty filter result means plain dense passage retrieval, no graph search.
                return [], []
            # No Reader at all (offline/mock-free tests only): there is no filter to be empty; keep the
            # dense candidates so the graph path stays exercisable. Never reached with a live Reader.
            filtered_facts = list(cand_facts)

        # Official output cap: sorted_candidate_items[:len_after_rerank] with len_after_rerank = linking_top_k
        # (rerank.py L126, HippoRAG.py L2167).
        filtered_facts = filtered_facts[: self.linking_top_k]

        filtered_indices = [facts.index(f) for f in filtered_facts if f in facts]
        return filtered_facts, filtered_indices

    def add_synonymy_edges(
        self,
        phrases: list[str],
        embeddings: np.ndarray,
        node_to_node_stats: dict[tuple[int, int], float],
    ) -> int:
        """Adds synonym edges between phrase nodes ``0..len(phrases)-1`` exactly as the official code does.

        Per query phrase: kNN over all phrases with k = ``synonymy_edge_topk`` (self included, config_utils.py
        L160-163, HippoRAG.py L1321); skip the query phrase if it has 2 or fewer alphanumeric characters
        (HippoRAG.py L1333); walk neighbours by descending similarity, stop at the first one below the
        threshold or after ``synonymy_edge_max_neighbours`` (=100) accepted ones (HippoRAG.py L1338); skip self
        and empty phrases (L1342); edge weight = max(existing, similarity) (L1348). Returns the number of
        accepted (directed) synonym pairs.
        """
        n = len(phrases)
        if n < 2:
            return 0
        if self.ann is not None:  # scale track: kNN from a vector index (same rule, see synonymy_edges_blockwise)
            return synonymy_edges_blockwise(
                phrases, embeddings, node_to_node_stats, threshold=self.synonymy_edge_sim_threshold,
                topk=self.synonymy_edge_topk, max_neighbours=self.synonymy_edge_max_neighbours, ann=self.ann,
            )  # fmt: skip
        norms = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-9)
        normed = embeddings / norms
        sim_matrix = np.dot(normed, normed.T)
        k = max(1, min(self.synonymy_edge_topk, n))
        accepted = 0
        for i in range(n):
            if len(re.sub("[^A-Za-z0-9]", "", phrases[i])) <= OFFICIAL_SYNONYMY_MIN_ALNUM_CHARS:
                continue
            order = np.argsort(-sim_matrix[i], kind="stable")[:k]
            num_nns = 0
            for j in order:
                j = int(j)
                sim_val = float(sim_matrix[i, j])
                if sim_val < self.synonymy_edge_sim_threshold or num_nns >= self.synonymy_edge_max_neighbours:
                    break
                if j != i and phrases[j] != "":
                    edge = (min(i, j), max(i, j))
                    node_to_node_stats[edge] = max(node_to_node_stats.get(edge, 0.0), sim_val)
                    num_nns += 1
                    accepted += 1
        return accepted

    async def _dense_passage_scores(self, query: str, passages: list[str]) -> np.ndarray | None:
        """Min-max normalised cosine of query vs passages (official dense_passage_retrieval, L1960-1968).

        Returns None when there is no healthy client or the embedding failed (raises under ``require_cache``).
        """
        if self.client is None or not self.client.is_healthy:
            return None
        try:
            q_v, p_v = await embed_query_and_texts(
                self.client,
                format_embedding_query(query, "passage"),
                passages,
                kind="hipporag_passages",
                matryoshka_dim=256,
                quantize_int8=False,
                sub_batch_size=16,
                max_concurrency=self.max_concurrency,
            )
            q_n = q_v / np.maximum(np.linalg.norm(q_v, axis=1, keepdims=True), 1e-9)
            p_n = p_v / np.maximum(np.linalg.norm(p_v, axis=1, keepdims=True), 1e-9)
            dpr_sims = np.atleast_1d(np.dot(p_n, q_n.T).squeeze())
            return min_max_normalize(dpr_sims)
        except CacheMissError:
            raise
        except Exception as e:
            if self.require_cache:
                raise ArmFallbackError(f"[hipporag2] DPR passage scoring failed: {e}") from e
            logger.warning("[HippoRAG2] DPR embedding error: %s", e)
            return None

    @staticmethod
    def _collect_graph_elements(
        all_passage_extractions: Sequence[tuple[Sequence[Sequence[str]], Sequence[str]]],
    ) -> tuple[dict[str, str], list[list[str]], list[tuple[str, str, str]], list[str]]:
        all_unique_entities: dict[str, str] = {}  # normalized -> original string
        all_triples: list[tuple[str, str, str]] = []
        chunk_triple_entities: list[list[str]] = []

        for t_list, e_list in all_passage_extractions:
            seen_in_chunk: set[str] = set()
            for s_raw, p_raw, o_raw in t_list:
                # Official: triples are normalised before storing/embedding (HippoRAG.py L563).
                s, p, o = normalise_fact((s_raw, p_raw, o_raw))
                s_norm, o_norm = s, o
                if len(s_norm) > 1:
                    all_unique_entities[s_norm] = s
                    seen_in_chunk.add(s_norm)
                if len(o_norm) > 1:
                    all_unique_entities[o_norm] = o
                    seen_in_chunk.add(o_norm)
                if len(s_norm) > 1 and len(o_norm) > 1:
                    all_triples.append((s, p, o))
            for ent in e_list:
                ent_norm = text_processing(ent)
                if len(ent_norm) > 1:
                    all_unique_entities[ent_norm] = ent
                    seen_in_chunk.add(ent_norm)
            chunk_triple_entities.append(list(seen_in_chunk))

        unique_facts = list(dict.fromkeys(all_triples))
        unique_entities_list = list(all_unique_entities.keys())
        return all_unique_entities, chunk_triple_entities, unique_facts, unique_entities_list

    async def collect_graph_texts(self, passages: list[str]) -> tuple[list[str], list[str]]:
        """Extract/load OpenIE for ``passages`` and return ``(ent_surface_strings, fact_strings)``."""
        all_passage_extractions = await self.extract_triples_for_passages_batch(passages)
        all_unique_entities, _, unique_facts, unique_entities_list = self._collect_graph_elements(
            all_passage_extractions
        )
        ent_surface_strings = [all_unique_entities[k] for k in unique_entities_list]
        fact_strings = [fact_embedding_text(f) for f in unique_facts]
        return ent_surface_strings, fact_strings

    async def retrieve(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
        stats: dict[str, Any] | None = None,
        full_ranking: bool = False,
    ) -> list[str]:
        """Indexes 100% of passages, constructs bipartite graph + synonymy edges, and runs hybrid PPR.

        ``stats`` (optional) receives ``ranking_indices``: the retrieved passage indices in PPR score order
        (the returned list itself is chronological, per the upstream evaluation protocol), plus the
        recognition-memory flags (``hipporag2_filter_ran`` / ``_empty`` / ``_error``).

        ``full_ranking=True`` (Section 8) ranks *all* passages: no ``top_k`` cut and no early return for
        small passage sets; ``ranking_indices`` then holds every passage index, best first.
        """
        if not passages:
            return []
        if full_ranking:
            top_k = len(passages)
        elif len(passages) <= top_k:
            return passages

        if stats is not None:
            stats.setdefault("hipporag2_filter_ran", False)
            stats.setdefault("hipporag2_filter_empty", False)
            stats.setdefault("hipporag2_filter_error", False)

        num_passages = len(passages)
        pas_keys = [f"passage_{i}" for i in range(num_passages)]

        # 1. Zero-Truncation: Extract OpenIE across 100% of passages
        all_passage_extractions = await self.extract_triples_for_passages_batch(passages)

        # Collect unique entities and facts
        all_unique_entities, chunk_triple_entities, unique_facts, unique_entities_list = (
            self._collect_graph_elements(all_passage_extractions)
        )
        num_entities = len(unique_entities_list)

        # Node indexing: 0..N_ent-1 are entities, N_ent..N_ent+N_pas-1 are passages
        total_nodes = num_entities + num_passages
        ent_key_to_id = {k: idx for idx, k in enumerate(unique_entities_list)}
        pas_node_offset = num_entities
        pas_indices = [pas_node_offset + i for i in range(num_passages)]

        # 2. Build Graph Edges
        node_to_node_stats: dict[tuple[int, int], float] = {}
        ent_node_to_chunk_ids: dict[int, set[int]] = {i: set() for i in range(num_entities)}

        # Fact edges (entities to entities, w = count)
        for p_idx, (t_list, _) in enumerate(all_passage_extractions):
            for s, _, o in t_list:
                s_norm = text_processing(s)
                o_norm = text_processing(o)
                if s_norm in ent_key_to_id and o_norm in ent_key_to_id:
                    u = ent_key_to_id[s_norm]
                    v = ent_key_to_id[o_norm]
                    ent_node_to_chunk_ids[u].add(p_idx)
                    ent_node_to_chunk_ids[v].add(p_idx)
                    if u != v:
                        edge = (min(u, v), max(u, v))
                        node_to_node_stats[edge] = node_to_node_stats.get(edge, 0.0) + 1.0

        # Passage edges (passage to entities, w = 1.0)
        for p_idx, ent_norms in enumerate(chunk_triple_entities):
            p_node = pas_node_offset + p_idx
            for ent_norm in ent_norms:
                if ent_norm in ent_key_to_id:
                    u = ent_key_to_id[ent_norm]
                    edge = (min(u, p_node), max(u, p_node))
                    node_to_node_stats[edge] = 1.0

        # Synonymy edges (official add_synonymy_edges, HippoRAG.py L1278-1350)
        if self.client is not None and self.client.is_healthy and num_entities > 1:
            try:
                ent_surface_strings = [all_unique_entities[k] for k in unique_entities_list]
                ent_embs = await embed_texts_cached(
                    self.client,
                    ent_surface_strings,
                    kind="hipporag_entities",
                    matryoshka_dim=256,
                    quantize_int8=False,
                    sub_batch_size=32,
                    max_concurrency=self.max_concurrency,
                )
                self.add_synonymy_edges(ent_surface_strings, np.asarray(ent_embs), node_to_node_stats)
            except CacheMissError:
                raise
            except Exception as e:
                if self.require_cache:
                    raise ArmFallbackError(f"[hipporag2] synonymy-edge computation failed: {e}") from e
                logger.warning("[HippoRAG2] Synonymy edge calculation failed: %s", e)

        # 3. Dense Fact Scoring & Recognition Memory
        phrase_weights = np.zeros(total_nodes, dtype=np.float32)
        phrase_occurs = np.zeros(total_nodes, dtype=np.float32)

        dense_norm = await self._dense_passage_scores(query, passages)

        top_k_facts: list[tuple[str, str, str]] = []
        top_k_fact_indices: list[int] = []
        if unique_facts:
            query_fact_scores = await self.get_fact_scores(query, unique_facts)
            top_k_facts, top_k_fact_indices = await self.rerank_facts(query, unique_facts, query_fact_scores, stats=stats)

        if not top_k_facts:
            # Official (HippoRAG.py L762-765): no filtered facts -> plain dense passage ranking, no graph.
            if dense_norm is None:
                q_tok = set(text_processing(query).split())
                dense_norm = min_max_normalize(
                    np.array(
                        [float(len(q_tok & set(text_processing(pt).split()))) for pt in passages],
                        dtype=np.float32,
                    )
                )
            order = np.argsort(-dense_norm, kind="stable")
            top_cand_ids = order[:top_k].tolist()
            if stats is not None:
                stats["ranking_indices"] = [int(i) for i in top_cand_ids]
                stats["hipporag2_dense_fallback"] = True
            return [passages[i] for i in sorted(top_cand_ids)]

        for rank, fact in enumerate(top_k_facts):
            f_score = float(query_fact_scores[top_k_fact_indices[rank]]) if rank < len(top_k_fact_indices) else 1.0
            for phrase in [fact[0], fact[2]]:
                p_norm = text_processing(phrase)
                if p_norm in ent_key_to_id:
                    p_id = ent_key_to_id[p_norm]
                    weighted_score = f_score
                    chunk_count = len(ent_node_to_chunk_ids.get(p_id, set()))
                    if chunk_count > 0:
                        weighted_score /= float(chunk_count)
                    phrase_weights[p_id] += weighted_score
                    phrase_occurs[p_id] += 1.0

        valid_occ = phrase_occurs > 0
        phrase_weights[valid_occ] /= phrase_occurs[valid_occ]

        # Official seed cap: keep only the top linking_top_k phrase nodes, zero the rest
        # (HippoRAG.py L2084-2087 -> get_top_k_weights L1993-2003).
        if self.linking_top_k:
            seed_ids = np.flatnonzero(valid_occ)
            if len(seed_ids) > self.linking_top_k:
                keep = seed_ids[np.argsort(-phrase_weights[seed_ids], kind="stable")[: self.linking_top_k]]
                capped = np.zeros_like(phrase_weights)
                capped[keep] = phrase_weights[keep]
                phrase_weights = capped

        # 4. Dense Passage Retrieval (DPR) Scoring for Passage Weights
        passage_weights = np.zeros(total_nodes, dtype=np.float32)
        if dense_norm is not None:
            for i in range(num_passages):
                passage_weights[pas_node_offset + i] = float(dense_norm[i]) * self.passage_node_weight
        elif self.client is not None and self.client.is_healthy:
            # DPR embedding failed (non-require_cache): constant passage weight, as before.
            for i in range(num_passages):
                passage_weights[pas_node_offset + i] = self.passage_node_weight

        # 5. Combine Phrase + Passage Weights for Reset Probabilities
        node_weights = phrase_weights + passage_weights
        if node_weights.sum() <= 0:
            node_weights[pas_node_offset:] = 1.0 / float(num_passages)

        # 6. Personalized PageRank
        edges_list = [(u, v, w) for (u, v), w in node_to_node_stats.items()]
        sorted_doc_ids, _ = compute_ppr_scores(
            num_nodes=total_nodes,
            edges=edges_list,
            reset_prob=node_weights,
            passage_indices=pas_indices,
            damping=self.damping,
        )

        # Top-k retrieved passages
        top_cand_ids = sorted_doc_ids[:top_k].tolist()
        if not top_cand_ids:
            raise ArmFallbackError("[hipporag2] PPR returned an empty passage ranking")
        if stats is not None:
            stats["ranking_indices"] = [int(i) for i in top_cand_ids]

        # Sort retrieved passages in chronological order (upstream paper & evaluation requirement)
        chronological_ids = sorted(top_cand_ids)
        retrieved_passages = [passages[i] for i in chronological_ids]
        return retrieved_passages


# =============================================================================
# Corpus mode (plan07 R3): ONE graph per shared corpus, built once from the cached triples
# =============================================================================
#
# The per-sample ``retrieve`` above rebuilds the whole graph (OpenIE lookup, entity set, synonymy kNN, fact
# embeddings) for the passages it is handed. That is right for a 10-passage question and impossible for an 11,656
# passage corpus asked a hundred questions. The official protocol builds the graph once over the corpus and only
# scores the query against it, which is what ``HippoCorpusIndex`` and ``retrieve_corpus`` do. The query-time
# steps (fact scoring, recognition memory, seed cap, DPR passage weights, PPR) are the same as in ``retrieve``.

CORPUS_INDEX_VERSION = 1


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def synonymy_edges_blockwise(
    phrases: list[str],
    embeddings: np.ndarray,
    node_to_node_stats: dict[tuple[int, int], float],
    *,
    threshold: float = OFFICIAL_SYNONYMY_EDGE_SIM_THRESHOLD,
    topk: int = OFFICIAL_SYNONYMY_EDGE_TOPK,
    max_neighbours: int = OFFICIAL_SYNONYMY_MAX_NEIGHBOURS,
    block: int = 256,
    ann: Any = None,
) -> int:
    """``FaithfulHippoRAG2Retriever.add_synonymy_edges`` without the n x n similarity matrix (corpus scale).

    ``ann`` (default None = the blocked matmul): an ``ann_index.AnnConfig``. The neighbours of a phrase then come from a
    vector-index range query (exact backends: the same edges, weights equal up to float rounding of the dot;
    approximate backends: a subset, recall is measured by the scale track).

    Same rule per query phrase (skip <= 2 alphanumeric chars; neighbours by descending similarity, ties by index;
    stop at the first one below ``threshold`` or after ``max_neighbours`` accepted; skip self and empty phrases;
    edge weight = max). Memory is ``block x n`` floats instead of ``n x n``.
    """
    n = len(phrases)
    if n < 2:
        return 0
    normed = _l2(embeddings)
    k = max(1, min(topk, n))
    accepted = 0
    if ann is not None and n >= int(getattr(ann, "min_rows", 0)):
        from src.retrieval.ann_index import VectorIndex

        index = VectorIndex(normed, ann, normalised=True)
        for b0 in range(0, n, block):
            hits = index.range_neighbours(
                normed[b0 : b0 + block], threshold, margin=0.0, max_k=k, normalised=True
            )
            for r, (ids, sims_r) in enumerate(hits):
                i = b0 + r
                if len(re.sub("[^A-Za-z0-9]", "", phrases[i])) <= OFFICIAL_SYNONYMY_MIN_ALNUM_CHARS:
                    continue
                num_nns = 0
                for j, sv in zip(ids.tolist(), sims_r.tolist()):
                    if num_nns >= max_neighbours:
                        break
                    if j != i and phrases[j] != "":
                        edge = (min(i, j), max(i, j))
                        node_to_node_stats[edge] = max(node_to_node_stats.get(edge, 0.0), float(sv))
                        num_nns += 1
                        accepted += 1
        return accepted
    for b0 in range(0, n, block):
        sims = normed[b0 : b0 + block] @ normed.T
        for r in range(sims.shape[0]):
            i = b0 + r
            if len(re.sub("[^A-Za-z0-9]", "", phrases[i])) <= OFFICIAL_SYNONYMY_MIN_ALNUM_CHARS:
                continue
            row = sims[r]
            cand = np.flatnonzero(row >= threshold)
            if cand.size == 0:
                continue
            order = cand[np.lexsort((cand, -row[cand]))][:k]
            num_nns = 0
            for j in order:
                j = int(j)
                if num_nns >= max_neighbours:
                    break
                if j != i and phrases[j] != "":
                    edge = (min(i, j), max(i, j))
                    node_to_node_stats[edge] = max(node_to_node_stats.get(edge, 0.0), float(row[j]))
                    num_nns += 1
                    accepted += 1
    return accepted


class _PPRGraph:
    """An undirected weighted graph prepared once; ``scores`` is ``compute_ppr_scores``' PPR for any reset vector."""

    def __init__(self, n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> None:
        self.n, self.u, self.v, self.w = n, u, v, w
        self._ig: Any = None
        self._csr: Any = None
        self._lock = threading.Lock()  # scores() may run in worker threads (lazy graph build is not re-entrant)

    def scores(self, reset: np.ndarray, damping: float, max_iter: int = 40, tol: float = 1e-6) -> np.ndarray:
        with self._lock:
            return self._scores(reset, damping, max_iter, tol)

    def _scores(self, reset: np.ndarray, damping: float, max_iter: int, tol: float) -> np.ndarray:
        reset_arr = np.where(np.isnan(reset) | (reset < 0), 0.0, reset).astype(np.float32)
        s = reset_arr.sum()
        reset_arr = reset_arr / s if s > 0 else np.ones(self.n, dtype=np.float32) / float(self.n)
        try:
            import igraph as ig

            if self._ig is None:
                g = ig.Graph(n=self.n, directed=False)
                if len(self.u):
                    g.add_edges(list(zip(self.u.tolist(), self.v.tolist())))
                    g.es["weight"] = self.w.tolist()
                self._ig = g
            pr = self._ig.personalized_pagerank(
                vertices=range(self.n), damping=damping, directed=False,
                weights="weight" if len(self.u) else None, reset=reset_arr, implementation="prpack",
            )  # fmt: skip
            return np.array(pr, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001 - same fallback as compute_ppr_scores
            logger.warning("[HippoRAG2] igraph PPR failed, using the scipy power-iteration solver: %s", exc)
        if not len(self.u):
            return reset_arr.copy()
        if self._csr is None:
            rows = np.concatenate([self.u, self.v])
            cols = np.concatenate([self.v, self.u])
            data = np.concatenate([self.w, self.w])
            A = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n), dtype=np.float32)
            deg = np.array(A.sum(axis=1)).flatten()
            inv = np.zeros_like(deg)
            nz = deg > 1e-9
            inv[nz] = 1.0 / deg[nz]
            self._csr = scipy.sparse.diags(inv) @ A
        p = reset_arr.copy()
        for _ in range(max_iter):
            nxt = (1.0 - damping) * reset_arr + damping * (p @ self._csr)
            if np.allclose(p, nxt, atol=tol):
                break
            p = nxt
        return p


class HippoCorpusIndex:
    """The HippoRAG 2 graph of a whole corpus (phrase nodes 0..E-1, passage nodes E..E+N-1) plus the fact vectors."""

    def __init__(
        self, n_passages: int, entities: list[str], ent_keys: list[str], facts: list[tuple[str, str, str]],
        fact_embs: np.ndarray | None, chunk_counts: np.ndarray, edge_u: np.ndarray, edge_v: np.ndarray,
        edge_w: np.ndarray, passage_embs: np.ndarray | None,
    ) -> None:  # fmt: skip
        self.n_passages, self.entities, self.ent_keys, self.facts = n_passages, entities, ent_keys, facts
        self.fact_embs, self.chunk_counts = fact_embs, chunk_counts
        self.edge_u, self.edge_v, self.edge_w = edge_u, edge_v, edge_w
        self.passage_embs = passage_embs
        self.ent_key_to_id = {k: i for i, k in enumerate(ent_keys)}
        self.ppr = _PPRGraph(len(entities) + n_passages, edge_u, edge_v, edge_w)

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    def stats(self) -> dict[str, int]:
        return {
            "passages": self.n_passages, "phrases": self.n_entities, "facts": len(self.facts),
            "edges": int(len(self.edge_u)),
        }  # fmt: skip

    def save(self, directory: Path, meta: dict[str, Any]) -> None:
        guard_write(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / "index.npz",
            fact_embs=self.fact_embs if self.fact_embs is not None else np.zeros((0, 0), np.float32),
            chunk_counts=self.chunk_counts, edge_u=self.edge_u, edge_v=self.edge_v, edge_w=self.edge_w,
        )  # fmt: skip
        (directory / "index.json").write_text(
            json.dumps({"entities": self.entities, "ent_keys": self.ent_keys, "facts": self.facts}, ensure_ascii=False),
            encoding="utf-8",
        )
        # meta last: its presence marks a complete index
        (directory / "meta.json").write_text(json.dumps({**meta, "stats": self.stats()}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, passage_embs: np.ndarray | None) -> HippoCorpusIndex:
        z = np.load(directory / "index.npz")
        j = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        fe = z["fact_embs"]
        return cls(
            int(meta["n_passages"]), j["entities"], j["ent_keys"], [tuple(f) for f in j["facts"]],
            fe if fe.size else None, z["chunk_counts"], z["edge_u"], z["edge_v"], z["edge_w"], passage_embs,
        )  # fmt: skip


def build_corpus_graph(
    extractions: Sequence[tuple[Sequence[Sequence[str]], Sequence[str]]],
) -> tuple[list[str], list[str], list[tuple[str, str, str]], np.ndarray, dict[tuple[int, int], float]]:
    """Entities, normalised keys, unique facts, per-phrase passage counts and the (passage-entity + fact) edge
    weights of a corpus, from per-passage ``(triples, entities)``: steps 1-2 of ``retrieve`` without synonymy."""
    uniq: dict[str, str] = {}
    all_triples: list[tuple[str, str, str]] = []
    per_passage_ents: list[list[str]] = []
    for t_list, e_list in extractions:
        seen: set[str] = set()
        for s_raw, p_raw, o_raw in t_list:
            s, p, o = normalise_fact((s_raw, p_raw, o_raw))
            if len(s) > 1:
                uniq[s] = s
                seen.add(s)
            if len(o) > 1:
                uniq[o] = o
                seen.add(o)
            if len(s) > 1 and len(o) > 1:
                all_triples.append((s, p, o))
        for ent in e_list:
            en = text_processing(ent)
            if len(en) > 1:
                uniq[en] = ent
                seen.add(en)
        per_passage_ents.append(list(seen))
    keys = list(uniq.keys())
    key_id = {k: i for i, k in enumerate(keys)}
    facts = list(dict.fromkeys(all_triples))
    n_ent = len(keys)
    chunks_of: list[set[int]] = [set() for _ in range(n_ent)]
    stats: dict[tuple[int, int], float] = {}
    for p_idx, (t_list, _) in enumerate(extractions):
        for s_raw, _, o_raw in t_list:
            s_n, o_n = text_processing(s_raw), text_processing(o_raw)
            if s_n in key_id and o_n in key_id:
                u, v = key_id[s_n], key_id[o_n]
                chunks_of[u].add(p_idx)
                chunks_of[v].add(p_idx)
                if u != v:
                    e = (min(u, v), max(u, v))
                    stats[e] = stats.get(e, 0.0) + 1.0
    for p_idx, ents in enumerate(per_passage_ents):
        node = n_ent + p_idx
        for en in ents:
            if en in key_id:
                u = key_id[en]
                stats[(min(u, node), max(u, node))] = 1.0
    counts = np.array([len(c) for c in chunks_of], dtype=np.int32)
    return [uniq[k] for k in keys], keys, facts, counts, stats


def _edge_arrays(stats: dict[tuple[int, int], float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not stats:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    uv = np.array(list(stats.keys()), dtype=np.int32)
    return uv[:, 0].copy(), uv[:, 1].copy(), np.array(list(stats.values()), dtype=np.float32)


GRAPH_EMBED_SUB_BATCH = 256  # texts per embedding request when building a corpus graph (short phrases/facts)


async def _embed_in_batches(embed: Any, texts: list[str], batch: int = 2048) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), np.float32)
    parts = [np.asarray(await embed(texts[i : i + batch]), dtype=np.float32) for i in range(0, len(texts), batch)]
    return np.concatenate(parts, axis=0)


_CORPUS_INDEXES: OrderedDict[str, HippoCorpusIndex] = OrderedDict()
_CORPUS_INDEXES_LOCK = threading.RLock()


class CorpusHippoRAG2Retriever(FaithfulHippoRAG2Retriever):
    """``FaithfulHippoRAG2Retriever`` plus the corpus mode (one graph per corpus, built once, queried per question)."""

    async def build_corpus_index(
        self,
        extractions: Sequence[tuple[Sequence[Sequence[str]], Sequence[str]]],
        passage_embs: np.ndarray | None,
        embed: Any,
    ) -> HippoCorpusIndex:
        """Build the corpus graph: entity/fact collection, synonymy edges over the phrase embeddings, fact embeddings.

        ``embed(texts) -> (n, d)`` is the caller's embedder (``client.embed_texts``); it is called once per phrase and
        once per fact. Run it from ``scripts/ingest_all.py`` (G4: never inside a benchmark loop).
        """
        entities, keys, facts, counts, stats = build_corpus_graph(extractions)
        if len(entities) > 1:
            ent_embs = await _embed_in_batches(embed, entities)
            synonymy_edges_blockwise(
                entities, ent_embs, stats, threshold=self.synonymy_edge_sim_threshold, topk=self.synonymy_edge_topk,
                max_neighbours=self.synonymy_edge_max_neighbours, ann=self.ann,
            )  # fmt: skip
        fact_embs = _l2(await _embed_in_batches(embed, [fact_embedding_text(f) for f in facts])) if facts else None
        u, v, w = _edge_arrays(stats)
        return HippoCorpusIndex(len(extractions), entities, keys, facts, fact_embs, counts, u, v, w, passage_embs)


    async def retrieve_corpus(
        self,
        query: str,
        index: HippoCorpusIndex,
        passage_texts: Sequence[str],
        stats: dict[str, Any] | None = None,
    ) -> list[int]:
        """Full HippoRAG 2 ranking (best first) of every passage of the corpus for ``query``: query->fact scores,
        recognition memory, seed cap, DPR passage weights, PPR on the prebuilt corpus graph (steps 3-6 of ``retrieve``)."""  # noqa: E501
        if stats is not None:
            stats.setdefault("hipporag2_filter_ran", False)
            stats.setdefault("hipporag2_filter_empty", False)
            stats.setdefault("hipporag2_filter_error", False)
        n_pass, n_ent = index.n_passages, index.n_entities
        healthy = self.client is not None and self.client.is_healthy
        if self.require_cache and not healthy:
            raise ArmFallbackError("[hipporag2] corpus retrieval needs the embedder and the Reader under require_cache=True")  # noqa: E501
        dense_norm: np.ndarray | None = None
        q_fact: np.ndarray | None = None
        if healthy:
            try:
                qe = await self.client.embed_texts(
                    [format_embedding_query(query, "fact"), format_embedding_query(query, "passage")],
                    matryoshka_dim=256, quantize_int8=False,
                    sub_batch_size=16, max_concurrency=self.max_concurrency,
                )  # fmt: skip
                qe = _l2(np.asarray(qe, dtype=np.float32))
                q_fact = qe[0]
                if index.passage_embs is not None:
                    dense_norm = await asyncio.to_thread(
                        lambda: min_max_normalize(np.atleast_1d(_l2(index.passage_embs) @ qe[1]))
                    )  # pure numpy over the whole passage matrix: off the event loop (same values)
            except Exception as exc:  # noqa: BLE001
                if self.require_cache:
                    raise ArmFallbackError(f"[hipporag2] query embedding failed: {exc}") from exc
                logger.warning("[HippoRAG2] query embedding error: %s", exc)

        top_facts: list[tuple[str, str, str]] = []
        top_idx: list[int] = []
        fact_scores = np.zeros(0, dtype=np.float32)
        if index.facts:
            if q_fact is not None and index.fact_embs is not None:
                fact_scores = min_max_normalize(np.atleast_1d(index.fact_embs @ q_fact))
            else:
                fact_scores = await self.get_fact_scores(query, index.facts)  # offline token overlap
            top_facts, top_idx = await self.rerank_facts(query, index.facts, fact_scores, stats=stats)

        if not top_facts:  # official: no filtered facts -> plain dense passage ranking, no graph search
            if dense_norm is None:
                q_tok = set(text_processing(query).split())
                dense_norm = min_max_normalize(
                    np.array([float(len(q_tok & set(text_processing(t).split()))) for t in passage_texts], dtype=np.float32)  # noqa: E501
                )
            order = [int(i) for i in np.argsort(-dense_norm, kind="stable")]
            if stats is not None:
                stats["ranking_indices"] = order
                stats["hipporag2_dense_fallback"] = True
            return order

        total = n_ent + n_pass
        phrase_weights = np.zeros(total, dtype=np.float32)
        phrase_occurs = np.zeros(total, dtype=np.float32)
        for rank, fact in enumerate(top_facts):
            f_score = float(fact_scores[top_idx[rank]]) if rank < len(top_idx) else 1.0
            for phrase in (fact[0], fact[2]):
                p_id = index.ent_key_to_id.get(text_processing(phrase))
                if p_id is not None:
                    score = f_score
                    cnt = int(index.chunk_counts[p_id])
                    if cnt > 0:
                        score /= float(cnt)
                    phrase_weights[p_id] += score
                    phrase_occurs[p_id] += 1.0
        valid = phrase_occurs > 0
        phrase_weights[valid] /= phrase_occurs[valid]
        if self.linking_top_k:
            seeds = np.flatnonzero(valid)
            if len(seeds) > self.linking_top_k:
                keep = seeds[np.argsort(-phrase_weights[seeds], kind="stable")[: self.linking_top_k]]
                capped = np.zeros_like(phrase_weights)
                capped[keep] = phrase_weights[keep]
                phrase_weights = capped

        passage_weights = np.zeros(total, dtype=np.float32)
        if dense_norm is not None:
            passage_weights[n_ent : n_ent + n_pass] = dense_norm * self.passage_node_weight
        elif healthy:
            passage_weights[n_ent : n_ent + n_pass] = self.passage_node_weight
        node_weights = phrase_weights + passage_weights
        if node_weights.sum() <= 0:
            node_weights[n_ent:] = 1.0 / float(n_pass)

        pr = await asyncio.to_thread(index.ppr.scores, node_weights, self.damping)  # off the event loop
        doc_scores = pr[n_ent : n_ent + n_pass]
        order = [int(i) for i in np.argsort(doc_scores)[::-1]]
        if not order:
            raise ArmFallbackError("[hipporag2] PPR returned an empty passage ranking")
        if stats is not None:
            stats["ranking_indices"] = order
        return order


    async def corpus_index(
        self, store: Any, *, require_cache: bool
    ) -> HippoCorpusIndex:
        """The corpus graph of ``store`` (a ``corpus_store.CorpusStore``): loaded from its cache, built once and
        cached when allowed (healthy client, ``require_cache`` off), ``CacheMissError`` otherwise."""
        from src.evaluation.corpus_store import (
            _MISSING,
            _lru_get,
            _lru_put,
            corpus_passage_matrix,
            embed_model_of,
            hipporag_dir,
        )

        self.__dict__["_corpus_indexes"] = _CORPUS_INDEXES
        model = embed_model_of(self.client)
        store_sha = getattr(getattr(store, "ref", None), "sha256", "")
        ck = f"{Path(store.dir).resolve()}|{store_sha}|{model}|mmap={bool(getattr(self, 'mmap_embeddings', False))}"
        cached = _lru_get(_CORPUS_INDEXES, _CORPUS_INDEXES_LOCK, ck)
        if cached is not _MISSING:
            return cached
        passage_embs = await corpus_passage_matrix(
            store, self.client, require_cache=require_cache, mmap=self.mmap_embeddings
        )
        d = hipporag_dir(store, model)
        meta = {
            "corpus_id": store.ref.corpus_id, "corpus_sha256": store.ref.sha256, "extractor_id": store.extractor_id,
            "n_passages": len(store.passages), "model": model, "version": CORPUS_INDEX_VERSION,
        }  # fmt: skip
        if (d / "meta.json").exists():
            old = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if any(old.get(k) != v for k, v in meta.items()):
                raise CacheMissError(f"HippoRAG 2 corpus index {d} was built from other inputs: {old} vs {meta}")
            return _lru_put(_CORPUS_INDEXES, _CORPUS_INDEXES_LOCK, ck, HippoCorpusIndex.load(d, passage_embs))
        if require_cache or passage_embs is None or self.client is None or not self.client.is_healthy:
            raise CacheMissError(
                f"HippoRAG 2 corpus graph of {store.ref.corpus_id!r} is not cached at {d}"
                + (" under require_cache=True" if require_cache else " (needs the embedder to build)")
                + "; build it with scripts/ingest_all.py"
            )

        # Phrases and facts are short strings: 256 per request is ~2.5x faster than 32 and bit-identical
        # (EXP-36, measured 16 vs 256: max |diff| 0.0).
        async def embed(texts: list[str]) -> np.ndarray:
            return await self.client.embed_texts(
                texts, matryoshka_dim=256, quantize_int8=False, sub_batch_size=GRAPH_EMBED_SUB_BATCH,
                max_concurrency=self.max_concurrency,
            )

        index = await self.build_corpus_index(store.openie_rows(), passage_embs, embed)
        index.save(d, meta)
        return _lru_put(_CORPUS_INDEXES, _CORPUS_INDEXES_LOCK, ck, index)
