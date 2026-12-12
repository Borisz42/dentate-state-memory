"""Forward-Backward Steiner Wavefront CSR PPR Engine for Dentate v7.0 (Section 4).

Solves the 3-hop / 4-hop bridge entity blind spot (Flaw 5 / RC #5) via:
1. Sparse 1D CSR vectorized power-iteration PPR (np.bincount) in < 3 ms on CPU.
2. Forward wavefront (p_fwd) diffusing from query seeds & dense passage seeds.
3. Backward target wavefront (p_bwd) diffusing from query target semantic signatures.
4. Steiner wavefront intersection s_wave = alpha_fwd * p_fwd + alpha_bwd * p_bwd + gamma_bridge * sqrt(p_fwd * p_bwd).
5. Connected multi-hop HyperPath chain extraction (1 <= hops <= 4) with temporal monotonicity.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import os
import re
import threading
import time
from typing import Any, Hashable, Sequence
import numpy as np

from src.core.types import (
    ACTIVE_INFINITY,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    HyperPath,
    NodeRecord,
    NodeType,
    RoleType,
    UnaryAttributeRecord,
    blake3_cid,
)
from src.ingestion.ontology import CORE_ENTITY_LABELS
from src.retrieval.graph_search import AdjacencyIndex, BidirectionalYenGraphSearch
from src.retrieval.levers import lever_signature, lever_value

QUERY_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "shall", "should", "will", "would", "may", "might", "must", "that", "which", "who",
    "whom", "this", "these", "those", "what", "where", "when", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "just", "don",
    "shouldn", "now", "mon", "tue", "wed", "thu", "fri", "sat", "sun", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "session",
    "current", "date", "time", "user", "assistant", "question", "answer",
})


PREPARED_GRAPH_CACHE_ENV = "DENTATE_PREPARED_GRAPH_CACHE"
STRUCTURAL_LEVERS: tuple[str, ...] = ("L8", "C1", "rb5_cooc")  # levers whose flags change the PreparedGraph template / weights
RULE_PREDICATE = "implies_rule"  # the ingester's Horn-rule hyperedge (ANTECEDENT roles -> CONSEQUENT role)
BRIDGE_TOP_EDGES = 5  # L5: entities of this many top-ranked edges become the new seeds
BRIDGE_MAX_SEEDS = 8
BRIDGE_REPORTED = 3  # L5: expansion entities added to ``bridge_cids``


def prepared_graph_cache_size() -> int:
    """Max number of corpora whose :class:`PreparedGraph` stays in memory (LRU), from the environment variable
    ``DENTATE_PREPARED_GRAPH_CACHE`` (default 1: the runner processes one corpus at a time, and a 90K-node corpus's
    prepared structures are ~1.5 GB, so keeping all three R3 corpora pushed RSS to ~4.8 GB). Invalid/<1 -> 1."""
    try:
        return max(1, int(os.environ.get(PREPARED_GRAPH_CACHE_ENV, "1")))
    except ValueError:
        return 1


@dataclass(slots=True)
class WavefrontPPRResult:
    """Complete result container for Forward-Backward Wavefront PPR retrieval."""

    fwd_node_scores: dict[bytes, float]
    bwd_node_scores: dict[bytes, float]
    wave_node_scores: dict[bytes, float]
    fwd_passage_scores: dict[int, float]
    bwd_passage_scores: dict[int, float]
    wave_passage_scores: dict[int, float]
    ranked_paths: list[HyperPath]
    ranked_passages: list[tuple[int, float]]
    ranked_edges: list[HyperEdgeRecord]
    bridge_cids: list[bytes]
    latency_ms: float
    seed_cids: list[bytes]
    target_cids: list[bytes]
    target_entity_label: str
    is_forward_only: bool = False
    seed_passage_ids: list[int] = field(default_factory=list)
    lever_trace: dict[str, Any] = field(default_factory=dict)  # plan07 S5: what each active lever did ({} when none)

    @property
    def paths(self) -> list[HyperPath]:
        return self.ranked_paths


_WORD2 = re.compile(r"\b\w{2,}\b")
_WORD3 = re.compile(r"\b\w{3,}\b")
_WORD_ID2 = re.compile(r"\b[a-zA-Z0-9_\-]{2,}\b")

_MONTHS: dict[str, str] = {
    "january": "01", "jan": "01", "february": "02", "feb": "02",
    "march": "03", "mar": "03", "april": "04", "apr": "04",
    "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
    "august": "08", "aug": "08", "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10", "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}


# plan07 S5 / C1: ONE general rule decides whether a query asks for the current state or for history, over the query's
# own parse. History iff the query carries (a) a time anchor (a year, a month name, a numeric date) or (b) a temporal
# relation word (a closed class of English function words: ordering / anteriority / recurrence), else current. No
# suite, task or domain word takes part (G14).
TEMPORAL_RELATION_MARKERS: frozenset[str] = frozenset({
    "before", "after", "prior", "previous", "previously", "earlier", "earliest", "formerly", "former",
    "originally", "initially", "first", "until", "since", "ago", "once", "past", "afterwards", "beforehand",
})
_TIME_ANCHOR_NUMERIC = re.compile(r"\b(?:19|20)\d\d\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_USED_TO = re.compile(r"\bused\s+to\b")
_MONTH_NAMES: frozenset[str] = frozenset({
    "january", "february", "april", "june", "july", "august", "september", "october", "november", "december",
})  # "may" / "march" are also ordinary words: they anchor a time only next to a number
_AMBIGUOUS_MONTH_WITH_NUMBER = re.compile(r"\b(?:may|march)\s+\d|\d\s+(?:may|march)\b")


def query_temporal_scope(query_text: str) -> str:
    """``"history"`` when the query has a time anchor or a temporal relation word, else ``"current"`` (C1's rule)."""
    q_l = query_text.lower()
    if _TIME_ANCHOR_NUMERIC.search(q_l) or _USED_TO.search(q_l) or _AMBIGUOUS_MONTH_WITH_NUMBER.search(q_l):
        return "history"
    words = set(re.findall(r"[a-z]+", q_l))
    if words & TEMPORAL_RELATION_MARKERS or words & _MONTH_NAMES:
        return "history"
    return "current"


class PreparedGraph:
    """Query-independent structures of one (nodes, provenance, edges, attributes) graph, built once and reused by every
    question over the same graph (plan07 R3 corpus: ~10^5 hyperedges, ~10^5 nodes).

    Every structure is computed by the loops ``ForwardBackwardWavefrontPPR`` runs per question on an ordinary graph,
    in the same order, so ``search(..., graph_key=k)`` returns results identical to ``search(...)``. The inputs are held
    by reference: :meth:`matches` is False as soon as a caller passes other objects (e.g. the
    ``ablate_interval_closure`` edge copy), and the cache is then bypassed.
    """

    def __init__(
        self,
        ppr: ForwardBackwardWavefrontPPR,
        nodes: dict[bytes, NodeRecord],
        provenance: dict[int, EdgeProvenance],
        edges: list[HyperEdgeRecord],
        unary: list[UnaryAttributeRecord] | None,
    ) -> None:
        self.ppr, self.nodes, self.provenance, self.edges, self.unary = ppr, nodes, provenance, edges, unary
        self._memo: dict[str, Any] = {}
        # Concurrent samples of one corpus (retrieval runs in worker threads) build each structure once; re-entrant
        # because a build reads other memoised structures.
        self._lock = threading.RLock()
        self.build_s: dict[str, float] = {}
        self.cooc_pairs: list[tuple[bytes, bytes, float]] | None = None  # plan08 RB5 (set once, only under the lever)

    def matches(self, nodes: Any, provenance: Any, edges: Any, unary: Any) -> bool:
        return nodes is self.nodes and provenance is self.provenance and edges is self.edges and unary is self.unary

    def _get(self, name: str, fn: Any) -> Any:
        if name not in self._memo:
            with self._lock:
                if name not in self._memo:
                    t = time.perf_counter()
                    value = fn()
                    self.build_s[name] = time.perf_counter() - t
                    self._memo[name] = value  # published last: a lock-free reader never sees a half-built value
        return self._memo[name]

    # -- node level
    @property
    def generic_tokens(self) -> set[str]:
        return self._get("generic", lambda: self.ppr._generic_name_tokens(self.nodes))

    @property
    def synonymy_pairs(self) -> list[tuple[bytes, bytes, float]]:
        return self._get("syn", lambda: self.ppr.build_synonymy_pairs(self.nodes, ann=getattr(self.ppr, "ann", None)))

    @property
    def generic_noun_cids(self) -> set[bytes]:
        """Nodes that are generic common nouns (candidate filter of the target signature)."""
        gt = self.generic_tokens
        return self._get(
            "generic_nouns",
            lambda: {c for c, n in self.nodes.items() if self.ppr._is_generic_common_noun(n.name, gt)},
        )

    @property
    def node_surface(self) -> list[tuple[bytes, str, list[str], frozenset[str], frozenset[str]]]:
        """Per node (dict order): cid, lowered stripped name, lowered stripped aliases, 2+ and 3+ char name tokens."""

        def build() -> list[Any]:
            out = []
            for cid, node in self.nodes.items():
                name_l = node.name.lower().strip()
                out.append((
                    cid, name_l, [a.lower().strip() for a in node.aliases],
                    frozenset(_WORD2.findall(name_l)), frozenset(_WORD3.findall(name_l)),
                ))
            return out

        return self._get("surface", build)

    # -- edge level
    @property
    def node_degree(self) -> dict[bytes, int]:
        """``compute_seed_weights`` degree: edge incidences per node of ``nodes`` (every edge, any polarity)."""

        def build() -> dict[bytes, int]:
            deg: dict[bytes, int] = {cid: 0 for cid in self.nodes}
            for e in self.edges:
                for c in e.all_entity_cids():
                    if c in deg:
                        deg[c] += 1
            return deg

        return self._get("node_degree", build)

    @property
    def target_index(self) -> tuple[dict[bytes, int], dict[bytes, set[str]], dict[bytes, list[int]]]:
        """``extract_query_target_signature`` indexes: incidence degree, incident predicate tokens, provenance ids."""

        def build() -> Any:
            deg: dict[bytes, int] = {}
            preds: dict[bytes, set[str]] = {}
            by_cid: dict[bytes, list[int]] = {}
            prov = self.provenance
            for e in self.edges:
                cids = e.all_entity_cids()
                pred_tokens = set(_WORD_ID2.findall(e.predicate.lower().replace("_", " ")))
                for c in cids:
                    deg[c] = deg.get(c, 0) + 1
                    preds.setdefault(c, set()).update(pred_tokens)
                    if prov and e.provenance_id in prov:
                        by_cid.setdefault(c, []).append(e.provenance_id)
            return deg, preds, by_cid

        return self._get("target_index", build)

    @property
    def edge_cid_lists(self) -> list[list[bytes]]:
        """``e.all_entity_cids()`` per edge, in ``edges`` order."""
        return self._get("edge_cids", lambda: [e.all_entity_cids() for e in self.edges])

    @property
    def incident_edges(self) -> dict[bytes, list[int]]:
        """Entity cid -> indexes of the non-FALSE edges that contain it (hop-1 neighbourhood of the target signature)."""

        def build() -> dict[bytes, list[int]]:
            out: dict[bytes, list[int]] = {}
            for k, (e, cids) in enumerate(zip(self.edges, self.edge_cid_lists)):
                if e.polarity != EpistemicPolarity.FALSE:
                    for c in cids:
                        out.setdefault(c, []).append(k)
            return out

        return self._get("incident", build)

    @property
    def adjacency_index(self) -> AdjacencyIndex:
        return self._get("adjacency", lambda: AdjacencyIndex(self.edges))

    @property
    def edge_score_index(self) -> dict[str, Any]:
        """Padded node-index matrix of every edge's entities (+ its chunk's passage index), for the vectorised edge ranking."""

        def build() -> dict[str, Any]:
            tpl_nodes = list(self.nodes.keys())
            cid_to_idx = {c: i for i, c in enumerate(tpl_nodes)}
            n = len(tpl_nodes)  # padding slot: score 0.0
            lists = self.edge_cid_lists
            width = max((len(c) for c in lists), default=0)
            mat = np.full((len(lists), max(width, 1)), n, dtype=np.int64)
            for k, cids in enumerate(lists):
                for j, c in enumerate(cids):
                    mat[k, j] = cid_to_idx.get(c, n)
            return {
                "cid_to_idx": cid_to_idx, "mat": mat, "n": n,
                "active": np.asarray([e.is_active for e in self.edges], dtype=bool),
                "prov": [e.provenance_id for e in self.edges],
            }

        return self._get("edge_score", build)

    @property
    def entities_by_prov(self) -> dict[int, dict[bytes, None]]:
        def build() -> dict[int, dict[bytes, None]]:
            # Insertion-ordered dict keys avoid PYTHONHASHSEED-dependent summation order across worker processes.
            out: dict[int, dict[bytes, None]] = {}
            for e in self.edges:
                if e.provenance_id in self.provenance and e.polarity != EpistemicPolarity.FALSE:
                    bucket = out.setdefault(e.provenance_id, {})
                    for cid in e.all_entity_cids():
                        bucket[cid] = None
            for ua in self.unary or ():
                if ua.provenance_id in self.provenance and ua.polarity != EpistemicPolarity.FALSE:
                    out.setdefault(ua.provenance_id, {})[ua.entity_cid] = None
            return out

        return self._get("ebp", build)

    @property
    def prov_tokens(self) -> dict[int, frozenset[str]]:
        """Provenance id -> 2+ char word tokens of the lowered chunk text (seed matching and passage ranking)."""
        return self._get(
            "prov_tokens",
            lambda: {pid: frozenset(_WORD2.findall(p.verbatim_text.lower())) for pid, p in self.provenance.items()},
        )

    @property
    def prov_tokens_id(self) -> dict[int, frozenset[str]]:
        """Provenance id -> identifier-style tokens (``[a-zA-Z0-9_-]{2,}``): target-signature provenance features."""
        return self._get(
            "prov_tokens_id",
            lambda: {pid: frozenset(_WORD_ID2.findall(p.verbatim_text.lower())) for pid, p in self.provenance.items()},
        )

    @property
    def rule_index(self) -> tuple[dict[bytes, list[list[bytes]]], set[bytes], set[str]]:
        """C2: ``(rule heads -> antecedent lists, entities of non-rule edges, lowered unary attribute strings)``."""
        return self._get("rules", lambda: ForwardBackwardWavefrontPPR._rule_index(self.edges, self.unary))

    # -- transition template (the query-independent structure of _build_sparse_transition_arrays)
    @property
    def template(self) -> dict[str, Any]:
        return self._get("template", self._build_template)

    def _build_template(self) -> dict[str, Any]:
        """The loops of ``_build_sparse_transition_arrays`` with each weight recorded as ``(base_w[k] * c1) * c2``
        (``k``: valid-edge index, ``len(valid)``: the constant slot) instead of evaluated; a query only changes
        ``base_w`` (temporal boost). Entry order is the original append order, so ``bincount`` sums match exactly."""
        ppr = self.ppr
        nodes, prov, edges = self.nodes, self.provenance, self.edges
        node_cids = list(nodes.keys())
        prov_ids = list(prov.keys())
        n_entities, n_passages = len(node_cids), len(prov_ids)
        total_n = n_entities + n_passages
        cid_to_idx = {cid: i for i, cid in enumerate(node_cids)}
        pid_to_idx = {pid: n_entities + i for i, pid in enumerate(prov_ids)}
        degrees = np.ones(total_n, dtype=np.float32)
        valid: list[HyperEdgeRecord] = []
        for e in edges:
            if e.polarity == EpistemicPolarity.FALSE or e.polarity == EpistemicPolarity.UNCERTAIN:
                continue
            valid.append(e)
            for cid in e.all_entity_cids():
                if cid in cid_to_idx:
                    degrees[cid_to_idx[cid]] += 1.0
            if e.provenance_id in pid_to_idx:
                degrees[pid_to_idx[e.provenance_id]] += 1.0
        hub = 1.0 / np.log2(2.0 + degrees * ppr.hub_penalty_weight)
        l8 = lever_value(getattr(ppr, "levers", None), "L8")
        if l8 is not None:  # plan07 S5 L8: IDF specificity of the entity on top of the degree penalty
            hub = (hub.astype(np.float64) * ForwardBackwardWavefrontPPR._l8_specificity(degrees, len(valid), n_entities, l8)).astype(np.float32)  # noqa: E501
        hubf = hub.astype(np.float64)  # the float32 hub factor, exactly (python float * np.float32 is float64)
        const_slot = len(valid)
        pc = ppr.passage_coupling

        fs: list[int] = []
        fd: list[int] = []
        fk: list[int] = []
        f1: list[float] = []
        f2: list[float] = []
        bs: list[int] = []
        bd: list[int] = []
        bk: list[int] = []
        b1: list[float] = []
        b2: list[float] = []

        def add_f(s: int, d: int, k: int, c1: float, c2: float = 1.0) -> None:
            fs.append(s)
            fd.append(d)
            fk.append(k)
            f1.append(c1)
            f2.append(c2)

        def add_b(s: int, d: int, k: int, c1: float, c2: float = 1.0) -> None:
            bs.append(s)
            bd.append(d)
            bk.append(k)
            b1.append(c1)
            b2.append(c2)

        for k, e in enumerate(valid):
            subjs = [cid_to_idx[c] for c in (e.get_role_cids(RoleType.SUBJECT) + e.get_role_cids(RoleType.ANTECEDENT)) if c in cid_to_idx]  # noqa: E501
            objs = [
                cid_to_idx[c]
                for c in (
                    e.get_role_cids(RoleType.OBJECT)
                    + e.get_role_cids(RoleType.TARGET_LOCATION)
                    + e.get_role_cids(RoleType.RECIPIENT)
                    + e.get_role_cids(RoleType.CONSEQUENT)
                    + e.get_role_cids(RoleType.ATTRIBUTE)
                )
                if c in cid_to_idx
            ]
            if subjs and objs:
                for s_ in subjs:
                    for o in objs:
                        if s_ == o:
                            continue
                        add_f(s_, o, k, hubf[o])
                        add_b(o, s_, k, hubf[s_])
            else:
                all_idx = [cid_to_idx[c] for c in e.all_entity_cids() if c in cid_to_idx]
                if len(all_idx) >= 2:
                    for u in all_idx:
                        for v in all_idx:
                            if u == v:
                                continue
                            add_f(u, v, k, hubf[v])
                            add_b(v, u, k, hubf[u])
            if e.provenance_id in pid_to_idx:
                p_idx = pid_to_idx[e.provenance_id]
                for c in e.all_entity_cids():
                    if c in cid_to_idx:
                        u_idx = cid_to_idx[c]
                        add_f(u_idx, p_idx, k, pc)
                        add_f(p_idx, u_idx, k, pc, hubf[u_idx])
                        add_b(p_idx, u_idx, k, pc, hubf[u_idx])
                        add_b(u_idx, p_idx, k, pc)

        for attr in self.unary or ():
            if attr.polarity == EpistemicPolarity.FALSE:
                continue
            if attr.entity_cid in cid_to_idx and attr.provenance_id in pid_to_idx:
                u_idx = cid_to_idx[attr.entity_cid]
                p_idx = pid_to_idx[attr.provenance_id]
                w = float(attr.confidence * pc)
                add_f(u_idx, p_idx, const_slot, w)
                add_f(p_idx, u_idx, const_slot, w * hub[u_idx])
                add_b(p_idx, u_idx, const_slot, w * hub[u_idx])
                add_b(u_idx, p_idx, const_slot, w)

        for c1_, c2_, sim in self.synonymy_pairs:
            if c1_ in cid_to_idx and c2_ in cid_to_idx and c1_ != c2_:
                u1, u2 = cid_to_idx[c1_], cid_to_idx[c2_]
                w = float(sim)
                add_f(u1, u2, const_slot, w * hub[u2])
                add_f(u2, u1, const_slot, w * hub[u1])
                add_b(u2, u1, const_slot, w * hub[u1])
                add_b(u1, u2, const_slot, w * hub[u2])

        for c1_, c2_, w_ in self.cooc_pairs or ():  # plan08 RB5: sentence co-occurrence links (scoring only)
            if c1_ in cid_to_idx and c2_ in cid_to_idx and c1_ != c2_:
                u1, u2 = cid_to_idx[c1_], cid_to_idx[c2_]
                w = float(w_)
                add_f(u1, u2, const_slot, w * hub[u2])
                add_f(u2, u1, const_slot, w * hub[u1])
                add_b(u2, u1, const_slot, w * hub[u1])
                add_b(u1, u2, const_slot, w * hub[u2])

        i32, i64, f64 = np.int32, np.int64, np.float64
        return {
            "total_n": total_n, "cid_to_idx": cid_to_idx, "pid_to_idx": pid_to_idx, "n_valid": len(valid),
            "conf": np.asarray([e.confidence for e in valid], dtype=f64),
            "active": np.asarray([e.is_active for e in valid], dtype=bool),
            "valid_edges": valid,
            "tq": [e.t_qualifier.lower().strip() if e.t_qualifier else "" for e in valid],
            "closed": np.asarray([not e.is_active for e in valid], dtype=bool),
            "fwd": (np.asarray(fs, i32), np.asarray(fd, i32), np.asarray(fk, i64), np.asarray(f1, f64), np.asarray(f2, f64)),  # noqa: E501
            "bwd": (np.asarray(bs, i32), np.asarray(bd, i32), np.asarray(bk, i64), np.asarray(b1, f64), np.asarray(b2, f64)),  # noqa: E501
        }

    def transition_arrays(self, query_text: str, time_scope: Any = None) -> tuple[Any, ...]:
        """Same return value as ``_build_sparse_transition_arrays(..., synonymy_pairs=self.synonymy_pairs)``."""
        ppr = self.ppr
        tpl = self.template
        total_n = tpl["total_n"]
        if total_n == 0:
            empty_i = np.zeros(0, dtype=np.int32)
            empty_f = np.zeros(0, dtype=np.float32)
            return empty_i, empty_i, empty_f, empty_i, empty_i, empty_f, {}, {}
        is_hist = ppr.is_historical_query(query_text)
        q_l = query_text.lower()
        q_years = set(re.findall(r"\b(19\d\d|20\d\d)\b", q_l))
        q_months: set[str] = set()
        for m_name, m_num in _MONTHS.items():
            if re.search(rf"\b{m_name}\b", q_l):
                q_months.add(m_num)
        q_month_years = {f"{yr}-{mo}" for yr in q_years for mo in q_months}
        q_temporal_specified = bool(q_month_years or q_years or q_months)

        def q_match(e_tq: str) -> bool:
            if not e_tq:
                return False
            if q_month_years:
                return any(q_my in e_tq for q_my in q_month_years)
            if q_years:
                return any(yr in e_tq for yr in q_years)
            if q_months:
                return any(mo in e_tq for mo in q_months)
            return e_tq in q_l

        n_valid = tpl["n_valid"]
        match_of = {tq: q_match(tq) for tq in set(tpl["tq"])}
        matched = np.fromiter((match_of[tq] for tq in tpl["tq"]), dtype=bool, count=n_valid)
        active = tpl["active"]
        if q_temporal_specified:
            boost = np.where(matched, 2.5, 0.4)
        elif is_hist:
            boost = np.where(matched, 2.5, np.where(active, 0.5, 1.8))
        else:
            boost = np.where(matched, 2.5, np.where(active, 1.5, 0.35))
        base_w = np.ones(n_valid + 1, dtype=np.float64)
        base_w[:n_valid] = tpl["conf"] * boost
        rb2 = ppr._rb2_boost(time_scope, tpl["valid_edges"], self.nodes)  # plan08 RB2 (None: off or unresolved)
        if rb2 is not None:
            base_w[:n_valid] *= np.asarray(rb2, dtype=np.float64)

        base_w_fwd = base_w
        eta = ppr.superseded_edge_eta(query_text, time_scope)  # plan07 S5 C1 (None: off, or a history query)
        if eta is not None:
            base_w_fwd = base_w.copy()
            base_w_fwd[:n_valid] = np.where(tpl["closed"], base_w[:n_valid] * (1.0 - eta), base_w[:n_valid])

        def norm(side: tuple[np.ndarray, ...], bw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            src, dst, k, c1, c2 = side
            if len(src) == 0:
                return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            w_arr = ((bw[k] * c1) * c2).astype(np.float32)
            out_sums = np.bincount(src, weights=w_arr, minlength=total_n)
            norm_w = np.zeros_like(w_arr)
            valid_mask = out_sums[src] > 1e-9
            norm_w[valid_mask] = w_arr[valid_mask] / out_sums[src[valid_mask]]
            return src, dst, norm_w

        f_src, f_dst, f_w = norm(tpl["fwd"], base_w_fwd)
        b_src, b_dst, b_w = norm(tpl["bwd"], base_w)
        return f_src, f_dst, f_w, b_src, b_dst, b_w, tpl["cid_to_idx"], tpl["pid_to_idx"]


class ForwardBackwardWavefrontPPR:
    """Vectorized sparse 1D CSR Forward-Backward Steiner Wavefront PPR Engine."""

    # Historical query cue tokens
    HISTORICAL_CUES: tuple[str, ...] = (
        "originally",
        "initially",
        "first phase",
        "before",
        "prior to",
        "transferred from",
        "arrive from",
        "where did",
        "where was",
        "was stationed",
        "was located",
        "was born",
        "was living",
        "previous",
        "formerly",
        "in the past",
    )

    # A name/query token is "generic" by corpus frequency (IDF), not by a word list: it is a token of at
    # least GENERIC_TOKEN_MIN_FRACTION of the graph's node names (and of at least GENERIC_TOKEN_MIN_COUNT).
    GENERIC_TOKEN_MIN_FRACTION: float = 0.02
    GENERIC_TOKEN_MIN_COUNT: int = 3

    @staticmethod
    def _is_generic_common_noun(name: str, generic_tokens: set[str]) -> bool:
        """A single-token node name is a generic common noun when it is a low-IDF token of this graph or is
        written as a plain lowercase word (orthography of a common noun, as opposed to a capitalized proper name)."""
        name = name.strip()
        if len(re.findall(r"[a-z0-9]+", name.lower())) != 1:
            return False
        return name.lower() in generic_tokens or (name.isalpha() and name == name.lower())

    @classmethod
    def _generic_name_tokens(cls, nodes_by_cid: dict[bytes, NodeRecord]) -> set[str]:
        """Tokens that occur in many node names of this graph (low IDF): generic, poorly discriminative words."""
        doc_freq: dict[str, int] = {}
        for node in nodes_by_cid.values():
            for t in {t for t in re.findall(r"[a-z0-9]+", node.name.lower()) if len(t) >= 2}:
                doc_freq[t] = doc_freq.get(t, 0) + 1
        cutoff = max(cls.GENERIC_TOKEN_MIN_COUNT, math.ceil(cls.GENERIC_TOKEN_MIN_FRACTION * len(nodes_by_cid)))
        return {t for t, c in doc_freq.items() if c >= cutoff}

    def __init__(
        self,
        damping_alpha: float = 0.15,
        hub_penalty_weight: float = 1.0,
        max_iter: int = 15,
        tol: float = 1e-6,
        alpha_fwd: float = 1.0,
        alpha_bwd: float = 0.0,
        gamma_bridge: float = 1.2,
        passage_coupling: float = 0.5,
        max_path_hops: int = 4,
        max_paths: int = 8,
    ) -> None:
        self.damping_alpha = damping_alpha
        self.hub_penalty_weight = hub_penalty_weight
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_fwd = alpha_fwd
        self.alpha_bwd = alpha_bwd
        self.gamma_bridge = gamma_bridge
        self.passage_coupling = passage_coupling
        self.max_path_hops = max_path_hops
        self.max_paths = max_paths
        self.graph_search = BidirectionalYenGraphSearch(
            max_paths=self.max_paths,
            max_hops=self.max_path_hops,
            gamma_bridge=self.gamma_bridge,
        )
        self._prepared: OrderedDict[Hashable, PreparedGraph] = OrderedDict()
        self._prepared_lock = threading.RLock()
        self.prepared_cache_size = prepared_graph_cache_size()

    def prepared_graph(
        self,
        graph_key: Hashable | None,
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
        edges: list[HyperEdgeRecord],
        unary_attributes: list[UnaryAttributeRecord] | None,
    ) -> PreparedGraph | None:
        """The per-graph cache entry for ``graph_key`` (built on first use), or None when no key is given or the
        arguments are not the objects the entry was built from (then the query is computed from scratch)."""
        if graph_key is None:
            return None
        # plan07 S5: a lever that changes the cached template (L8, C1) is part of the key, so a flag change never reuses
        # a template built under other flags (flags off: the key is unchanged).
        sig = lever_signature(getattr(self, "levers", None), STRUCTURAL_LEVERS)
        if sig:
            graph_key = (graph_key, sig)
        with self._prepared_lock:  # worker threads of concurrent samples share one entry per corpus
            prep = self._prepared.get(graph_key)
            if prep is None:
                prep = PreparedGraph(self, nodes_by_cid, provenance_by_id, edges, unary_attributes)
                self._prepared[graph_key] = prep
                while len(self._prepared) > self.prepared_cache_size:  # LRU: drop (and free) the least recently used corpus
                    self._prepared.popitem(last=False)
                return prep
            self._prepared.move_to_end(graph_key)
        return prep if prep.matches(nodes_by_cid, provenance_by_id, edges, unary_attributes) else None

    # ------------------------------------------------------------------ plan07 S5 levers (flags default off)
    @staticmethod
    def _l8_specificity(degrees: np.ndarray, n_edges: int, n_entities: int, gamma: float) -> np.ndarray:
        """L8: per-node specificity ``(ln(1 + E / df) / ln(1 + E)) ** gamma`` (an IDF over the graph's own co-occurrence
        counts: ``df`` = number of usable hyperedges containing the entity, ``E`` = number of usable hyperedges); 1 for
        an entity seen once, small for a hub that sits in most edges, 1 for passages. Multiplies the degree penalty."""
        spec = np.ones(len(degrees), dtype=np.float64)
        if n_edges <= 0 or n_entities <= 0:
            return spec
        df = np.maximum(degrees[:n_entities].astype(np.float64) - 1.0, 1.0)
        idf = np.log1p(n_edges / df) / math.log1p(n_edges)
        spec[:n_entities] = np.maximum(idf**gamma, 1e-3)
        return spec

    def _rb2_boost(
        self, time_scope: Any, valid_edges: Sequence[HyperEdgeRecord], nodes_by_cid: dict[bytes, NodeRecord]
    ) -> list[float] | None:
        """plan08 RB2: per valid edge, a soft multiplier (>= 1, never 0) for the edges of the asked entity whose interval
        holds the start time of the state the shared time scope selected. ``time_scope`` is the engine's ONE resolved scope
        (never re-resolved here). ``None`` when the lever is off or the scope is unresolved / selected nothing, so the
        weights stay byte-identical (G21)."""
        if time_scope is None or not time_scope.active or lever_value(getattr(self, "levers", None), "RB2") is None:
            return None
        from src.verification.time_scope import edge_overlap_boost

        return edge_overlap_boost(time_scope, valid_edges, nodes_by_cid)

    def superseded_edge_eta(self, query_text: str, time_scope: Any = None) -> float | None:
        """C1: eta (forward weight of a closed-interval edge is multiplied by ``1 - eta``) when the lever is on and the
        query is a current-state query (:func:`query_temporal_scope`); ``None`` otherwise (history queries keep every
        weight)."""
        eta = lever_value(getattr(self, "levers", None), "C1")
        if eta is None:
            return None
        if (
            time_scope is not None and time_scope.active  # plan08 RB2: a RESOLVED shared scope is a history query
            and lever_value(getattr(self, "levers", None), "RB2") is not None
        ):
            return None
        if query_temporal_scope(query_text) != "current":
            return None
        return min(max(float(eta), 0.0), 1.0)

    @staticmethod
    def _rule_index(
        edges: Sequence[HyperEdgeRecord], unary: Sequence[UnaryAttributeRecord] | None
    ) -> tuple[dict[bytes, list[list[bytes]]], set[bytes], set[str]]:
        heads: dict[bytes, list[list[bytes]]] = {}
        plain: set[bytes] = set()
        for e in edges:
            if e.predicate == RULE_PREDICATE:
                ante = list(e.get_role_cids(RoleType.ANTECEDENT))
                for h in e.get_role_cids(RoleType.CONSEQUENT):
                    heads.setdefault(h, []).append(ante)
            else:
                plain.update(e.all_entity_cids())
        attrs = {str(a.attribute).lower().strip() for a in (unary or ())}
        return heads, plain, attrs

    def _horn_antecedents(
        self,
        seed_cids: list[bytes],
        nodes_by_cid: dict[bytes, NodeRecord],
        edges: list[HyperEdgeRecord],
        unary: list[UnaryAttributeRecord] | None,
        prep: PreparedGraph | None,
    ) -> list[bytes]:
        """C2: ONE backward step over the document's own Horn rules. A query seed that is a rule head and is stated
        by no fact (no non-rule edge holds it, no unary attribute carries its name) adds its rules' antecedents."""
        heads, plain, attr_names = prep.rule_index if prep is not None else self._rule_index(edges, unary)
        if not heads:
            return []
        have = set(seed_cids)
        out: list[bytes] = []
        for c in seed_cids:
            if c not in heads or c in plain:
                continue
            node = nodes_by_cid.get(c)
            if node is not None and node.name.lower().strip() in attr_names:
                continue
            for ante in heads[c]:
                for a in ante:
                    if a not in have and a in nodes_by_cid:
                        have.add(a)
                        out.append(a)
        return out

    def _bridge_expand(
        self,
        s_wave: np.ndarray,
        f_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        n_entities: int,
        cid_to_idx: dict[bytes, int],
        pid_to_idx: dict[int, int],
        seed_cids: list[bytes],
        edges: list[HyperEdgeRecord],
        prep: PreparedGraph | None,
        beta: float,
    ) -> tuple[np.ndarray, list[bytes]]:
        """L5: one more forward PPR step seeded at the entities of the top-ranked edges (no LLM call). Edges are scored
        like ``ranked_edges`` (entity mass + half the passage mass); their entities, minus the query seeds, weighted by
        edge score, seed a second personalised walk ``p2``; the merged score is ``s_wave + beta * p2``."""
        total_n = len(s_wave)
        if prep is not None:
            ix = prep.edge_score_index
            vals = np.zeros(ix["n"] + 1, dtype=np.float64)
            vals[:n_entities] = s_wave[:n_entities]
            sc = vals[ix["mat"]].sum(axis=1)
            pidx = np.fromiter((pid_to_idx.get(p, -1) for p in ix["prov"]), dtype=np.int64, count=len(ix["prov"]))
            sc = sc + 0.5 * np.where(pidx >= 0, s_wave[np.maximum(pidx, 0)], 0.0)
            edge_list: Sequence[HyperEdgeRecord] = prep.edges
        else:
            edge_list = edges
            sc = np.zeros(len(edges), dtype=np.float64)
            for k, e in enumerate(edges):
                v = sum(float(s_wave[cid_to_idx[c]]) for c in e.all_entity_cids() if c in cid_to_idx)
                pi = pid_to_idx.get(e.provenance_id)
                sc[k] = v + (0.5 * float(s_wave[pi]) if pi is not None else 0.0)
        if len(sc) == 0:
            return s_wave, []
        order = np.argsort(-sc, kind="stable")[:BRIDGE_TOP_EDGES]
        seeds_set = set(seed_cids)
        weight: dict[bytes, float] = {}
        for k in order.tolist():
            if sc[k] <= 0.0:
                break
            for c in edge_list[k].all_entity_cids():
                if c in cid_to_idx and c not in seeds_set:
                    weight[c] = weight.get(c, 0.0) + float(sc[k])
        if not weight:
            return s_wave, []
        chosen = sorted(weight.items(), key=lambda kv: (-kv[1], cid_to_idx[kv[0]]))[:BRIDGE_MAX_SEEDS]
        vec = np.zeros(total_n, dtype=np.float32)
        for c, w in chosen:
            vec[cid_to_idx[c]] = w
        vec /= np.sum(vec)
        p2 = self._power_iteration(
            src=f_arrays[0], dst=f_arrays[1], norm_w=f_arrays[2], seed_vec=vec, n_nodes=total_n,
            damping_alpha=self.damping_alpha, max_iter=self.max_iter, tol=self.tol,
        )
        return s_wave + beta * p2, [c for c, _ in chosen[:BRIDGE_REPORTED]]

    @staticmethod
    def is_historical_query(query_text: str) -> bool:
        """Determine if the query asks for historical / superseded state."""
        q_l = query_text.lower()
        if "currently" in q_l or "now" in q_l or "at present" in q_l or "active" in q_l:
            return False
        return any(cue in q_l for cue in ForwardBackwardWavefrontPPR.HISTORICAL_CUES)

    @staticmethod
    def build_synonymy_pairs(
        nodes_by_cid: dict[bytes, NodeRecord],
        sim_threshold: float = 0.80,
        ann: Any = None,
    ) -> list[tuple[bytes, bytes, float]]:
        """Sub-span and dense synonymy pairs across nodes (DV #7 fix); identical output (pairs, weights AND order) to
        :meth:`build_synonymy_pairs_reference`, without its O(N^2) Python double loop (93K nodes: ~4e9 iterations).

        Sub-span pairs come from an inverted token index: a node ``a`` can only be a strict token-subset of a node that
        contains its rarest token, so only that posting list is scanned. Dense pairs come from blocked matmuls, with
        every candidate re-verified by the exact ``np.dot`` the reference uses. Pairs are emitted in (i, j) order.

        ``ann`` (plan07 S5 scale track, default None = the blocked matmul below): an ``AnnConfig`` of
        ``src/retrieval/ann_index.py``. The dense candidates then come from a range query on a vector index (FAISS or
        the exact backend) instead of the n x n blocks; every candidate is still re-verified with ``np.dot``, so an
        exact-search backend returns the identical pairs, an approximate one a subset (recall is measured, not assumed).
        """
        node_items = list(nodes_by_cid.items())
        n = len(node_items)
        if n < 2:
            return []

        norm_names: list[str] = []
        toks: list[frozenset[str]] = []
        emb_rows: list[int] = []
        emb_vecs: list[np.ndarray] = []
        for i, (_cid, node) in enumerate(node_items):
            norm_name = re.sub(r"^(?:the|a|an)\s+", "", node.name.lower(), flags=re.IGNORECASE).strip()
            norm_names.append(norm_name)
            toks.append(frozenset(re.findall(r"\b\w{2,}\b", norm_name)))
            if node.embedding is not None and len(node.embedding) > 0:
                if isinstance(node.embedding, bytes):
                    emb = np.frombuffer(node.embedding, dtype=np.float32)
                else:
                    emb = np.asarray(node.embedding, dtype=np.float32)
                norm = np.linalg.norm(emb)
                if norm > 1e-9:
                    emb_rows.append(i)
                    emb_vecs.append(emb / norm)

        found: dict[tuple[int, int], float] = {}

        # 1. Sub-span linking via the inverted token index
        eligible = [i for i in range(n) if len(norm_names[i]) >= 3 and toks[i]]
        postings: dict[str, list[int]] = {}
        for i in eligible:
            for t in toks[i]:
                postings.setdefault(t, []).append(i)
        for a in eligible:
            ta = toks[a]
            rarest = min(ta, key=lambda t: len(postings[t]))
            for b in postings[rarest]:
                if b != a and ta < toks[b]:  # strict subset: a is the sub-span, b the super-span
                    found[(a, b) if a < b else (b, a)] = 0.85

        # 2. Dense embedding synonymy (pairs already linked by sub-span keep the sub-span weight)
        if len(emb_vecs) >= 2:
            dims = {v.shape[0] for v in emb_vecs}
            if len(dims) != 1:
                return ForwardBackwardWavefrontPPR.build_synonymy_pairs_reference(nodes_by_cid, sim_threshold)
            mat = np.stack(emb_vecs).astype(np.float32, copy=False)
            m = mat.shape[0]
            block = 256
            if ann is not None and m >= int(getattr(ann, "min_rows", 0)):
                from src.retrieval.ann_index import VectorIndex

                index = VectorIndex(mat, ann, normalised=True)
                for start in range(0, m, block):
                    hits = index.range_neighbours(mat[start : start + block], sim_threshold, normalised=True)
                    for off, (ids, _s) in enumerate(hits):
                        r = start + off
                        for c in ids.tolist():
                            if c <= r:
                                continue
                            i, j = emb_rows[r], emb_rows[c]
                            if (i, j) in found:
                                continue
                            cos_sim = float(np.dot(emb_vecs[r], emb_vecs[c]))
                            if cos_sim >= sim_threshold:
                                found[(i, j)] = cos_sim
                return [(node_items[i][0], node_items[j][0], w) for (i, j), w in sorted(found.items())]
            for start in range(0, m, block):
                sims = mat[start : start + block] @ mat.T
                rr, cc = np.nonzero(sims >= sim_threshold - 1e-4)
                for r, c in zip(rr.tolist(), cc.tolist()):
                    r += start
                    if c <= r:
                        continue
                    i, j = emb_rows[r], emb_rows[c]
                    if (i, j) in found:
                        continue
                    cos_sim = float(np.dot(emb_vecs[r], emb_vecs[c]))
                    if cos_sim >= sim_threshold:
                        found[(i, j)] = cos_sim

        return [(node_items[i][0], node_items[j][0], w) for (i, j), w in sorted(found.items())]

    @staticmethod
    def build_synonymy_pairs_reference(
        nodes_by_cid: dict[bytes, NodeRecord],
        sim_threshold: float = 0.80,
    ) -> list[tuple[bytes, bytes, float]]:
        """Original O(N^2) construction (kept as the equality oracle of :meth:`build_synonymy_pairs`).

        Constructs sub-span and dense synonymy pairs across nodes (DV #7 fix).

        1. Sub-span linking: if node u's clean tokens are a strict subset of node v's clean tokens
           and min(len(u), len(v)) >= 3, add bidirectional edge with weight 0.85 (e.g. 'the brown suitcase' -> 'suitcase').
        2. Dense synonymy linking: if both nodes have embeddings, add edge if cosine similarity >= sim_threshold.
        """
        pairs: list[tuple[bytes, bytes, float]] = []
        node_items = list(nodes_by_cid.items())
        n = len(node_items)
        if n < 2:
            return pairs

        cleaned_tokens: dict[bytes, tuple[str, set[str]]] = {}
        embeddings: dict[bytes, np.ndarray] = {}

        for cid, node in node_items:
            norm_name = re.sub(r"^(?:the|a|an)\s+", "", node.name.lower(), flags=re.IGNORECASE).strip()
            toks = set(re.findall(r"\b\w{2,}\b", norm_name))
            cleaned_tokens[cid] = (norm_name, toks)
            if node.embedding is not None and len(node.embedding) > 0:
                if isinstance(node.embedding, bytes):
                    emb = np.frombuffer(node.embedding, dtype=np.float32)
                else:
                    emb = np.asarray(node.embedding, dtype=np.float32)
                norm = np.linalg.norm(emb)
                if norm > 1e-9:
                    embeddings[cid] = emb / norm

        seen_pairs: set[tuple[bytes, bytes]] = set()

        for i in range(n):
            cid_a, node_a = node_items[i]
            norm_a, toks_a = cleaned_tokens[cid_a]
            emb_a = embeddings.get(cid_a)

            for j in range(i + 1, n):
                cid_b, node_b = node_items[j]
                norm_b, toks_b = cleaned_tokens[cid_b]
                emb_b = embeddings.get(cid_b)

                pair_key = (min(cid_a, cid_b), max(cid_a, cid_b))
                if pair_key in seen_pairs:
                    continue

                # 1. Sub-span linking
                if len(norm_a) >= 3 and len(norm_b) >= 3 and toks_a and toks_b:
                    if (toks_a < toks_b) or (toks_b < toks_a):
                        pairs.append((cid_a, cid_b, 0.85))
                        seen_pairs.add(pair_key)
                        continue

                # 2. Dense embedding synonymy
                if emb_a is not None and emb_b is not None:
                    cos_sim = float(np.dot(emb_a, emb_b))
                    if cos_sim >= sim_threshold:
                        pairs.append((cid_a, cid_b, cos_sim))
                        seen_pairs.add(pair_key)

        return pairs

    def extract_query_target_signature(
        self,
        query_text: str,
        nodes_by_cid: dict[bytes, NodeRecord],
        seed_cids: set[bytes] | None = None,
        provenance_by_id: dict[int, EdgeProvenance] | None = None,
        edges: list[HyperEdgeRecord] | None = None,
        query_embedding: np.ndarray | None = None,
        prepared: PreparedGraph | None = None,
    ) -> tuple[str, list[bytes]]:
        """Infer target answer entity type and identify matching candidate target nodes (DV #8 & DV-MH #3 fix).

        Ensures backward wavefront seeds s_bwd:
        1. Do NOT copy or duplicate forward seeds or Hop-1 forward neighbors.
        2. Require overlap >= 1 between non-seed query constraint tokens and the candidate node's
           name, incident relation types, or provenance text.
        3. Never fall back to returning arbitrary high-degree hubs (e.g. Mongolia) when overlap == 0.
        """
        q_l = query_text.lower()
        seeds = set(seed_cids) if seed_cids else set()

        # Compute Hop-1 forward neighbors to prevent trivial immediate wavefront collision
        hop1_neighbors: set[bytes] = set()
        if prepared is not None and edges and seeds:
            inc, lists = prepared.incident_edges, prepared.edge_cid_lists
            for sd in seeds:
                for k in inc.get(sd, ()):
                    hop1_neighbors.update(c for c in lists[k] if c not in seeds)
        elif edges and seeds:
            for e in edges:
                if e.polarity != EpistemicPolarity.FALSE:
                    e_cids = set(e.all_entity_cids())
                    if e_cids & seeds:
                        hop1_neighbors.update(e_cids - seeds)

        # Excluded CIDs for backward wavefront seeds: seeds + hop1_neighbors
        excluded_cids = seeds | hop1_neighbors

        expected_label = "entity"
        # Lexical pattern mapping to BFO / DOLCE core entity labels
        if re.search(r"\b(where|county|city|country|state|place|territory|region|capital|island|location)\b", q_l):
            expected_label = "location"
        elif re.search(r"\b(who|whom|whose|person|founder|author|inventor|ceo|president|director|actor|leader)\b", q_l):
            expected_label = "person"
        elif re.search(r"\b(company|organization|institution|university|agency|corporation|firm|club)\b", q_l):
            expected_label = "organization"
        elif re.search(r"\b(when|year|date|century|decade|month|day|time|born in what year|founded in)\b", q_l):
            expected_label = "date_or_time"
        elif re.search(r"\b(how many|how much|count|amount|number|total|sum|balance|cost|price|revenue)\b", q_l):
            expected_label = "quantity_or_money"
        elif re.search(r"\b(key|secret|passcode|code|variable|value of)\b", q_l):
            expected_label = "security_key_or_code"
        elif re.search(r"\b(stadium|airport|station|building|hospital|prison|site|facility)\b", q_l):
            expected_label = "facility"
        elif re.search(r"\b(film|movie|book|album|song|software|work|product|novel)\b", q_l):
            expected_label = "product_or_work"

        # DV-MH #3: Compute non_seed_constraint_tokens
        _query_stopwords = {
            "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
            "is", "was", "are", "were", "be", "been", "being",
            "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
            "by", "from", "as", "into", "about", "against", "between", "through", "after", "before",
            "did", "do", "does", "have", "has", "had",
            "that", "this", "these", "those", "it", "its", "their", "there", "here",
            "tell", "name", "give", "find", "identify", "show", "list",
            "can", "could", "would", "should", "will",
            "not", "no", "yes",
        }
        generic_tokens = prepared.generic_tokens if prepared is not None else self._generic_name_tokens(nodes_by_cid)
        seed_surface_tokens: set[str] = set()
        for s in seeds:
            if s in nodes_by_cid:
                s_node = nodes_by_cid[s]
                for w in re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", s_node.name.lower()):
                    seed_surface_tokens.add(w)
                for alias in s_node.aliases:
                    for w in re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", alias.lower()):
                        seed_surface_tokens.add(w)

        all_query_words = set(re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", q_l))
        non_seed_constraint_tokens = {
            w for w in all_query_words
            if w not in _query_stopwords
            and w not in seed_surface_tokens
            and w not in generic_tokens
        }

        # If there are no non-seed constraints (open-target query), return target_cids = []
        # to avoid seeding backward wavefront from arbitrary high-degree type hubs.
        if not non_seed_constraint_tokens:
            return expected_label, []

        candidate_cids: list[bytes] = []
        generic_noun_cids = prepared.generic_noun_cids if prepared is not None else None
        for cid, node in nodes_by_cid.items():
            if cid in excluded_cids:
                continue
            if generic_noun_cids is not None:
                if cid in generic_noun_cids:
                    continue
            elif self._is_generic_common_noun(node.name, generic_tokens):
                continue
            if expected_label == "entity":
                candidate_cids.append(cid)
            elif node.entity_label == expected_label:
                candidate_cids.append(cid)
            elif expected_label == "location" and node.node_type == NodeType.ENTITY and "location" in node.entity_label:
                candidate_cids.append(cid)
            elif expected_label == "date_or_time" and node.node_type == NodeType.TIME:
                candidate_cids.append(cid)
            elif expected_label == "quantity_or_money" and node.node_type == NodeType.QUANTITY:
                candidate_cids.append(cid)

        if not candidate_cids:
            return expected_label, []

        # Index node degree, incident relation tokens, and provenance chunk IDs
        deg: dict[bytes, int] = {}
        node_incident_preds: dict[bytes, set[str]] = {}
        edges_by_cid: dict[bytes, list[int]] = {}
        if prepared is not None:
            deg, node_incident_preds, edges_by_cid = prepared.target_index
        elif edges:
            for e in edges:
                cids = e.all_entity_cids() if callable(getattr(e, "all_entity_cids", None)) else getattr(e, "all_entity_cids", [])
                pred_tokens = set(re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", e.predicate.lower().replace("_", " ")))
                for c in cids:
                    deg[c] = deg.get(c, 0) + 1
                    node_incident_preds.setdefault(c, set()).update(pred_tokens)
                    if provenance_by_id and e.provenance_id in provenance_by_id:
                        edges_by_cid.setdefault(c, []).append(e.provenance_id)

        matching_candidates: list[tuple[bytes, float]] = []
        prov_tokens_id = prepared.prov_tokens_id if prepared is not None else None
        for c in candidate_cids:
            c_node = nodes_by_cid[c]
            # 1. Candidate node's name & aliases
            c_name_tokens = set(re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", c_node.name.lower()))
            for alias in c_node.aliases:
                c_name_tokens.update(re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", alias.lower()))

            # 2. Incident relation types
            c_rel_tokens = node_incident_preds.get(c, set())

            # 3. Provenance chunk text
            c_prov_tokens: set[str] = set()
            pids = edges_by_cid.get(c, [])
            if pids and provenance_by_id:
                for pid in pids:
                    if pid in provenance_by_id:
                        if prov_tokens_id is not None:
                            c_prov_tokens.update(prov_tokens_id[pid])
                        else:
                            c_prov_tokens.update(re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", provenance_by_id[pid].verbatim_text.lower()))  # noqa: E501

            candidate_feature_tokens = c_name_tokens | c_rel_tokens | c_prov_tokens
            overlap = len(candidate_feature_tokens & non_seed_constraint_tokens)
            if overlap >= 1:
                d = deg.get(c, 1)
                hub_penalized_conn = float(d) / (1.0 + 0.5 * d)
                score = overlap * 2.0 + hub_penalized_conn
                matching_candidates.append((c, score))

        if not matching_candidates:
            return expected_label, []

        matching_candidates.sort(key=lambda item: item[1], reverse=True)
        return expected_label, [c for c, _ in matching_candidates[:6]]

    def extract_query_seeds(
        self,
        query_text: str,
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance] | None = None,
        query_embedding: np.ndarray | None = None,
        prepared: PreparedGraph | None = None,
    ) -> tuple[list[bytes], list[int]]:
        """Identify forward entity seeds (S_fwd) and passage seeds (S_P) from query text (DV #8 fix)."""
        q_l = query_text.lower()
        matched_entity_cids: list[bytes] = []
        q_tokens = set(re.findall(r"\b\w{2,}\b", q_l))

        if prepared is not None and query_embedding is None:
            return self._extract_query_seeds_prepared(q_l, q_tokens, prepared, provenance_by_id)

        # 1. Exact surface name & alias matching + Token Jaccard overlap
        for cid, node in nodes_by_cid.items():
            name_l = node.name.lower().strip()
            if not name_l:
                continue
            if len(name_l) >= 3 and name_l in q_l:
                matched_entity_cids.append(cid)
                continue
            # Check aliases
            matched_alias = False
            for alias in node.aliases:
                a_l = alias.lower().strip()
                if len(a_l) >= 3 and a_l in q_l:
                    matched_entity_cids.append(cid)
                    matched_alias = True
                    break
            if matched_alias:
                continue
            # Token overlap for multi-word entity names
            n_tokens = set(re.findall(r"\b\w{2,}\b", name_l))
            if n_tokens and n_tokens.issubset(q_tokens):
                matched_entity_cids.append(cid)

        # Fallback if no exact entity matched: check char 3-gram or partial token overlap
        if not matched_entity_cids:
            for cid, node in nodes_by_cid.items():
                name_l = node.name.lower().strip()
                n_tokens = set(re.findall(r"\b\w{3,}\b", name_l))
                if n_tokens & q_tokens:
                    matched_entity_cids.append(cid)

        # Dense embedding query matching (DV #8 fix)
        if query_embedding is not None and len(query_embedding) > 0:
            q_emb_norm = np.array(query_embedding, dtype=np.float32)
            q_norm = np.linalg.norm(q_emb_norm)
            if q_norm > 1e-9:
                q_emb_norm = q_emb_norm / q_norm
                for cid, node in nodes_by_cid.items():
                    if cid in matched_entity_cids:
                        continue
                    if node.embedding is not None and len(node.embedding) > 0:
                        if isinstance(node.embedding, bytes):
                            n_emb = np.frombuffer(node.embedding, dtype=np.float32)
                        else:
                            n_emb = np.asarray(node.embedding, dtype=np.float32)
                        n_norm = np.linalg.norm(n_emb)
                        if n_norm > 1e-9:
                            sim = float(np.dot(q_emb_norm, n_emb / n_norm))
                            if sim >= 0.70:
                                matched_entity_cids.append(cid)

        # 2. Passage seed matching via lexical word overlap
        matched_pids: list[int] = []
        content_q_tokens = {
            t for t in re.findall(r"\b\w{2,}\b", q_l)
            if t not in QUERY_STOPWORDS and not t.isdigit()
        }
        if provenance_by_id and content_q_tokens:
            p_scores: list[tuple[int, int]] = []
            for pid, prov in provenance_by_id.items():
                p_text_l = prov.verbatim_text.lower()
                p_tokens = set(re.findall(r"\b\w{2,}\b", p_text_l))
                overlap = len(p_tokens & content_q_tokens)
                if overlap > 0:
                    p_scores.append((pid, overlap))
            p_scores.sort(key=lambda x: x[1], reverse=True)
            if p_scores:
                best_score = p_scores[0][1]
                threshold = max(2, best_score - 1) if best_score >= 2 else 1
                matched_pids = [pid for pid, sc in p_scores[:5] if sc >= threshold]

        return matched_entity_cids, matched_pids

    def _extract_query_seeds_prepared(
        self, q_l: str, q_tokens: set[str], prep: PreparedGraph, provenance_by_id: dict[int, EdgeProvenance] | None,
    ) -> tuple[list[bytes], list[int]]:
        """:meth:`extract_query_seeds` (no query embedding) over the cached per-node / per-chunk token sets."""
        matched_entity_cids: list[bytes] = []
        surface = prep.node_surface
        for cid, name_l, aliases_l, n_tokens, _n3 in surface:
            if not name_l:
                continue
            if len(name_l) >= 3 and name_l in q_l:
                matched_entity_cids.append(cid)
                continue
            if any(len(a_l) >= 3 and a_l in q_l for a_l in aliases_l):
                matched_entity_cids.append(cid)
                continue
            if n_tokens and n_tokens.issubset(q_tokens):
                matched_entity_cids.append(cid)
        if not matched_entity_cids:
            for cid, _name_l, _al, _n2, n_tokens3 in surface:
                if n_tokens3 & q_tokens:
                    matched_entity_cids.append(cid)
        matched_pids: list[int] = []
        content_q_tokens = {
            t for t in re.findall(r"\b\w{2,}\b", q_l)
            if t not in QUERY_STOPWORDS and not t.isdigit()
        }
        if provenance_by_id and content_q_tokens:
            ptok = prep.prov_tokens
            p_scores: list[tuple[int, int]] = []
            for pid in provenance_by_id:
                overlap = len(ptok[pid] & content_q_tokens)
                if overlap > 0:
                    p_scores.append((pid, overlap))
            p_scores.sort(key=lambda x: x[1], reverse=True)
            if p_scores:
                best_score = p_scores[0][1]
                threshold = max(2, best_score - 1) if best_score >= 2 else 1
                matched_pids = [pid for pid, sc in p_scores[:5] if sc >= threshold]
        return matched_entity_cids, matched_pids

    def compute_seed_weights(
        self,
        query_text: str,
        seed_cids: list[bytes],
        nodes_by_cid: dict[bytes, NodeRecord],
        edges: Sequence[HyperEdgeRecord],
        prepared: PreparedGraph | None = None,
    ) -> dict[bytes, float]:
        """Weight forward seed nodes by lexical specificity, named-entity casing, and inverse node degree."""
        if not seed_cids:
            return {}

        # Compute node degree in hypergraph
        if prepared is not None:
            deg = prepared.node_degree
        else:
            deg = {cid: 0 for cid in nodes_by_cid}
            for e in edges:
                cids = e.all_entity_cids() if callable(getattr(e, "all_entity_cids", None)) else getattr(e, "all_entity_cids", [])  # noqa: E501
                for c in cids:
                    if c in deg:
                        deg[c] += 1

        q_lower = query_text.lower()
        generic_tokens = prepared.generic_tokens if prepared is not None else self._generic_name_tokens(nodes_by_cid)
        weights: dict[bytes, float] = {}
        for cid in seed_cids:
            node = nodes_by_cid.get(cid)
            if node is None:
                weights[cid] = 0.1
                continue
            name = node.name.strip()
            name_l = name.lower()
            tokens = [t for t in re.findall(r"[a-z0-9]+", name_l) if len(t) >= 2]

            # Down-weight single-word generic common nouns (e.g. "city", "film", "company")
            if len(tokens) <= 1 and self._is_generic_common_noun(name, generic_tokens):
                base_w = 0.08
            else:
                # Boost multi-word phrases, capitalized proper nouns, and exact query substrings
                base_w = 1.0 + 0.5 * min(len(tokens), 4)
                if any(ch.isupper() for ch in name[1:]):
                    base_w *= 1.5
                if name_l in q_lower and len(name_l) >= 4:
                    base_w *= 2.0

            # Inverse log-degree dampening so high-degree hubs don't monopolize seed mass
            node_deg = deg.get(cid, 0)
            inv_deg = 1.0 / math.log2(2.0 + node_deg)
            weights[cid] = float(base_w * inv_deg)

        total = sum(weights.values())
        if total > 0:
            return {k: v / total for k, v in weights.items()}
        uniform = 1.0 / len(seed_cids)
        return {cid: uniform for cid in seed_cids}

    def _build_sparse_transition_arrays(
        self,
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
        edges: list[HyperEdgeRecord],
        unary_attributes: list[UnaryAttributeRecord] | None = None,
        synonymy_pairs: list[tuple[bytes, bytes, float]] | None = None,
        query_text: str = "",
        include_uncertain: bool = False,
        cooc_pairs: list[tuple[bytes, bytes, float]] | None = None,
        time_scope: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[bytes, int], dict[int, int]]:
        """Construct normalized directed 1D CSR arrays for forward and backward graphs."""
        node_cids = list(nodes_by_cid.keys())
        prov_ids = list(provenance_by_id.keys())
        n_entities = len(node_cids)
        n_passages = len(prov_ids)
        total_n = n_entities + n_passages

        if total_n == 0:
            empty_i = np.zeros(0, dtype=np.int32)
            empty_f = np.zeros(0, dtype=np.float32)
            return empty_i, empty_i, empty_f, empty_i, empty_i, empty_f, {}, {}

        cid_to_idx = {cid: i for i, cid in enumerate(node_cids)}
        pid_to_idx = {pid: n_entities + i for i, pid in enumerate(prov_ids)}

        # Degree counting across entities and passages for hub penalty
        degrees = np.ones(total_n, dtype=np.float32)

        is_hist = self.is_historical_query(query_text)
        q_l = query_text.lower()
        q_years = set(re.findall(r"\b(19\d\d|20\d\d)\b", q_l))

        # Month and date resolution
        month_map = {
            "january": "01", "jan": "01", "february": "02", "feb": "02",
            "march": "03", "mar": "03", "april": "04", "apr": "04",
            "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
            "august": "08", "aug": "08", "september": "09", "sep": "09", "sept": "09",
            "october": "10", "oct": "10", "november": "11", "nov": "11",
            "december": "12", "dec": "12",
        }
        q_months: set[str] = set()
        for m_name, m_num in month_map.items():
            if re.search(rf"\b{m_name}\b", q_l):
                q_months.add(m_num)

        # Build specific month-year targets if query mentioned both (e.g. "june 2024" -> "2024-06")
        q_month_years: set[str] = set()
        for yr in q_years:
            for mo in q_months:
                q_month_years.add(f"{yr}-{mo}")

        q_temporal_specified = bool(q_month_years or q_years or q_months)

        # Filter usable edges
        valid_edges: list[HyperEdgeRecord] = []
        for e in edges:
            if e.polarity == EpistemicPolarity.FALSE:
                continue
            if e.polarity == EpistemicPolarity.UNCERTAIN and not include_uncertain:
                continue
            valid_edges.append(e)

            # Degree contribution
            for cid in e.all_entity_cids():
                if cid in cid_to_idx:
                    degrees[cid_to_idx[cid]] += 1.0
            if e.provenance_id in pid_to_idx:
                degrees[pid_to_idx[e.provenance_id]] += 1.0

        fwd_src_list: list[int] = []
        fwd_dst_list: list[int] = []
        fwd_w_list: list[float] = []

        bwd_src_list: list[int] = []
        bwd_dst_list: list[int] = []
        bwd_w_list: list[float] = []

        # Hub penalty function: 1 / log2(2 + deg)
        hub_factors = 1.0 / np.log2(2.0 + degrees * self.hub_penalty_weight)
        l8 = lever_value(getattr(self, "levers", None), "L8")
        if l8 is not None:  # plan07 S5 L8 (same operation as PreparedGraph._build_template)
            hub_factors = (hub_factors.astype(np.float64) * self._l8_specificity(degrees, len(valid_edges), n_entities, l8)).astype(np.float32)  # noqa: E501
        c1_eta = self.superseded_edge_eta(query_text, time_scope)  # plan07 S5 C1: forward weights of closed-interval edges
        rb2_list = self._rb2_boost(time_scope, valid_edges, nodes_by_cid)  # plan08 RB2 (None: off or unresolved)
        rb2_w = {id(e): w for e, w in zip(valid_edges, rb2_list)} if rb2_list is not None else None

        for e in valid_edges:
            # Temporal weighting
            t_boost = 1.0
            e_tq = e.t_qualifier.lower().strip() if e.t_qualifier else ""

            edge_q_match = False
            if e_tq:
                if q_month_years:
                    edge_q_match = any(q_my in e_tq for q_my in q_month_years)
                elif q_years:
                    edge_q_match = any(yr in e_tq for yr in q_years)
                elif q_months:
                    edge_q_match = any(mo in e_tq for mo in q_months)
                elif e_tq in q_l:
                    edge_q_match = True

            if edge_q_match:
                t_boost = 2.5
            elif q_temporal_specified:
                # Query asked for a specific date window, and this edge is outside that window
                t_boost = 0.4
            elif is_hist:
                # Historical query without specific date: prefer earlier states, dampen current
                t_boost = 1.8 if not e.is_active else 0.5
            else:
                # Default: current state query prefers active states, dampens historical
                if e.is_active:
                    t_boost = 1.5
                else:
                    t_boost = 0.35

            base_w = float(e.confidence * t_boost)
            if rb2_w is not None:
                base_w *= rb2_w[id(e)]
            base_w_f = base_w * (1.0 - c1_eta) if (c1_eta is not None and not e.is_active) else base_w

            # Entity-to-entity directed transitions
            subjs = [cid_to_idx[c] for c in (e.get_role_cids(RoleType.SUBJECT) + e.get_role_cids(RoleType.ANTECEDENT)) if c in cid_to_idx]
            objs = [
                cid_to_idx[c]
                for c in (
                    e.get_role_cids(RoleType.OBJECT)
                    + e.get_role_cids(RoleType.TARGET_LOCATION)
                    + e.get_role_cids(RoleType.RECIPIENT)
                    + e.get_role_cids(RoleType.CONSEQUENT)
                    + e.get_role_cids(RoleType.ATTRIBUTE)
                )
                if c in cid_to_idx
            ]

            if subjs and objs:
                for s in subjs:
                    for o in objs:
                        if s == o:
                            continue
                        # Forward transition: s -> o with hub penalty on o
                        fwd_src_list.append(s)
                        fwd_dst_list.append(o)
                        fwd_w_list.append(base_w_f * hub_factors[o])
                        # Backward transition: o -> s with hub penalty on s
                        bwd_src_list.append(o)
                        bwd_dst_list.append(s)
                        bwd_w_list.append(base_w * hub_factors[s])
            else:
                all_indices = [cid_to_idx[c] for c in e.all_entity_cids() if c in cid_to_idx]
                if len(all_indices) >= 2:
                    for u in all_indices:
                        for v in all_indices:
                            if u == v:
                                continue
                            fwd_src_list.append(u)
                            fwd_dst_list.append(v)
                            fwd_w_list.append(base_w_f * hub_factors[v])

                            bwd_src_list.append(v)
                            bwd_dst_list.append(u)
                            bwd_w_list.append(base_w * hub_factors[u])

            # Bipartite Entity-to-Passage links (HippoRAG 2 formulation)
            if e.provenance_id in pid_to_idx:
                p_idx = pid_to_idx[e.provenance_id]
                for c in e.all_entity_cids():
                    if c in cid_to_idx:
                        u_idx = cid_to_idx[c]
                        # Forward: u -> p and p -> u
                        fwd_src_list.append(u_idx)
                        fwd_dst_list.append(p_idx)
                        fwd_w_list.append(base_w_f * self.passage_coupling)

                        fwd_src_list.append(p_idx)
                        fwd_dst_list.append(u_idx)
                        fwd_w_list.append(base_w_f * self.passage_coupling * hub_factors[u_idx])

                        # Backward: p -> u and u -> p
                        bwd_src_list.append(p_idx)
                        bwd_dst_list.append(u_idx)
                        bwd_w_list.append(base_w * self.passage_coupling * hub_factors[u_idx])

                        bwd_src_list.append(u_idx)
                        bwd_dst_list.append(p_idx)
                        bwd_w_list.append(base_w * self.passage_coupling)

        # Unary attributes bipartite provenance links
        if unary_attributes:
            for attr in unary_attributes:
                if attr.polarity == EpistemicPolarity.FALSE:
                    continue
                if attr.entity_cid in cid_to_idx and attr.provenance_id in pid_to_idx:
                    u_idx = cid_to_idx[attr.entity_cid]
                    p_idx = pid_to_idx[attr.provenance_id]
                    w = float(attr.confidence * self.passage_coupling)
                    fwd_src_list.extend([u_idx, p_idx])
                    fwd_dst_list.extend([p_idx, u_idx])
                    fwd_w_list.extend([w, w * hub_factors[u_idx]])

                    bwd_src_list.extend([p_idx, u_idx])
                    bwd_dst_list.extend([u_idx, p_idx])
                    bwd_w_list.extend([w * hub_factors[u_idx], w])

        # Synonymy links
        if synonymy_pairs:
            for c1, c2, sim in synonymy_pairs:
                if c1 in cid_to_idx and c2 in cid_to_idx and c1 != c2:
                    u1 = cid_to_idx[c1]
                    u2 = cid_to_idx[c2]
                    w = float(sim)
                    fwd_src_list.extend([u1, u2])
                    fwd_dst_list.extend([u2, u1])
                    fwd_w_list.extend([w * hub_factors[u2], w * hub_factors[u1]])

                    bwd_src_list.extend([u2, u1])
                    bwd_dst_list.extend([u1, u2])
                    bwd_w_list.extend([w * hub_factors[u1], w * hub_factors[u2]])

        # plan08 RB5 co-occurrence links (same form as the synonymy links; absent unless the lever supplies them)
        if cooc_pairs:
            for c1, c2, w_ in cooc_pairs:
                if c1 in cid_to_idx and c2 in cid_to_idx and c1 != c2:
                    u1 = cid_to_idx[c1]
                    u2 = cid_to_idx[c2]
                    w = float(w_)
                    fwd_src_list.extend([u1, u2])
                    fwd_dst_list.extend([u2, u1])
                    fwd_w_list.extend([w * hub_factors[u2], w * hub_factors[u1]])

                    bwd_src_list.extend([u2, u1])
                    bwd_dst_list.extend([u1, u2])
                    bwd_w_list.extend([w * hub_factors[u1], w * hub_factors[u2]])

        # Convert to numpy arrays & row-normalize
        def _normalize(src_l: list[int], dst_l: list[int], w_l: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not src_l:
                return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            src_arr = np.array(src_l, dtype=np.int32)
            dst_arr = np.array(dst_l, dtype=np.int32)
            w_arr = np.array(w_l, dtype=np.float32)

            out_sums = np.bincount(src_arr, weights=w_arr, minlength=total_n)
            norm_w = np.zeros_like(w_arr)
            valid_mask = out_sums[src_arr] > 1e-9
            norm_w[valid_mask] = w_arr[valid_mask] / out_sums[src_arr[valid_mask]]
            return src_arr, dst_arr, norm_w

        f_src, f_dst, f_norm_w = _normalize(fwd_src_list, fwd_dst_list, fwd_w_list)
        b_src, b_dst, b_norm_w = _normalize(bwd_src_list, bwd_dst_list, bwd_w_list)

        return f_src, f_dst, f_norm_w, b_src, b_dst, b_norm_w, cid_to_idx, pid_to_idx

    @staticmethod
    def _power_iteration(
        src: np.ndarray,
        dst: np.ndarray,
        norm_w: np.ndarray,
        seed_vec: np.ndarray,
        n_nodes: int,
        damping_alpha: float = 0.15,
        max_iter: int = 15,
        tol: float = 1e-6,
    ) -> np.ndarray:
        """Fast vectorized 1D CSR Personalized PageRank power iteration (< 3 ms)."""
        if n_nodes == 0:
            return np.zeros(0, dtype=np.float32)
        if len(src) == 0:
            return seed_vec.copy()

        r = seed_vec.copy()
        alpha = damping_alpha

        for _ in range(max_iter):
            # Transposed transition step via vectorized bincount
            r_trans = np.bincount(dst, weights=norm_w * r[src], minlength=n_nodes)
            # Leakage from dangling nodes (nodes without outgoing edges)
            leak = float(max(0.0, 1.0 - np.sum(r_trans)))
            r_next = (1.0 - alpha) * (r_trans + leak * seed_vec) + alpha * seed_vec

            if np.sum(np.abs(r_next - r)) < tol:
                break
            r = r_next

        # Ensure L1 normalization
        s = float(np.sum(r))
        if s > 1e-9:
            r /= s
        return r

    def _assemble_multihop_hyperpaths(
        self,
        seed_cids: list[bytes],
        target_cids: list[bytes],
        edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord],
        fwd_scores: dict[bytes, float],
        bwd_scores: dict[bytes, float],
        wave_scores: dict[bytes, float],
        provenance_by_id: dict[int, EdgeProvenance],
        max_paths: int = 8,
        is_historical: bool = False,
        adjacency_index: AdjacencyIndex | None = None,
    ) -> list[HyperPath]:
        """Extract connected loopless HyperPaths using Bidirectional Dijkstra & Yen's algorithm (Task 4.2)."""
        graph_search = getattr(self, "graph_search", None) or BidirectionalYenGraphSearch(
            max_paths=max_paths,
            max_hops=self.max_path_hops,
            gamma_bridge=self.gamma_bridge,
        )
        return graph_search.search(
            seed_cids=seed_cids,
            target_cids=target_cids,
            edges=edges,
            fwd_scores=fwd_scores,
            bwd_scores=bwd_scores,
            wave_scores=wave_scores,
            provenance_by_id=provenance_by_id,
            nodes_by_cid=nodes_by_cid,
            is_historical=is_historical,
            **({"adjacency_index": adjacency_index} if adjacency_index is not None else {}),
        )

    @staticmethod
    def _rank_edges_prepared(
        prep: PreparedGraph, wave_node_scores: dict[bytes, float], wave_passage_scores: dict[int, float],
    ) -> list[HyperEdgeRecord]:
        """``sorted(edges, key=_score_edge, reverse=True)`` as array arithmetic: the same left-to-right float64 additions
        (padding adds exact zeros) and a stable descending sort, so scores and tie order are identical."""
        ix = prep.edge_score_index
        n = ix["n"]
        vals = np.zeros(n + 1, dtype=np.float64)
        for i, c in enumerate(prep.nodes):
            vals[i] = wave_node_scores.get(c, 0.0)
        mat = ix["mat"]
        sc = np.zeros(mat.shape[0], dtype=np.float64)
        for j in range(mat.shape[1]):
            sc = sc + vals[mat[:, j]]
        wps = wave_passage_scores
        has = np.fromiter((p in wps for p in ix["prov"]), dtype=bool, count=len(ix["prov"]))
        pv = np.fromiter((wps.get(p, 0.0) for p in ix["prov"]), dtype=np.float64, count=len(ix["prov"]))
        sc = np.where(has, sc + 0.5 * pv, sc)
        sc = np.where(ix["active"], sc * 1.2, sc)
        order = np.argsort(-sc, kind="stable")
        edges = prep.edges
        return [edges[i] for i in order.tolist()]

    def search(
        self,
        query_text: str,
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
        edges: list[HyperEdgeRecord],
        unary_attributes: list[UnaryAttributeRecord] | None = None,
        synonymy_pairs: list[tuple[bytes, bytes, float]] | None = None,
        query_embedding: np.ndarray | None = None,
        forward_only: bool = False,
        graph_key: Hashable | None = None,
        cooc_pairs: list[tuple[bytes, bytes, float]] | None = None,
        time_scope: Any = None,
    ) -> WavefrontPPRResult:
        """Execute Forward-Backward Steiner Wavefront PPR retrieval.

        ``time_scope`` (plan08 RB2): the engine's shared, resolved time scope; read only under the RB2 lever.

        ``graph_key`` (e.g. the plan07 corpus id + store version) names a graph that many queries share: its
        query-independent structures are built once and reused (:class:`PreparedGraph`); the result is identical to
        a call without the key."""
        t0 = time.perf_counter()
        prep = None
        if graph_key is not None and synonymy_pairs is None and query_embedding is None:
            prep = self.prepared_graph(graph_key, nodes_by_cid, provenance_by_id, edges, unary_attributes)
            if prep is not None and cooc_pairs is not None and prep.cooc_pairs is None:
                prep.cooc_pairs = cooc_pairs  # the lever signature is part of the prepared-graph key: one value per entry

        n_entities = len(nodes_by_cid)
        n_passages = len(provenance_by_id)
        total_n = n_entities + n_passages

        if total_n == 0:
            return WavefrontPPRResult(
                fwd_node_scores={},
                bwd_node_scores={},
                wave_node_scores={},
                fwd_passage_scores={},
                bwd_passage_scores={},
                wave_passage_scores={},
                ranked_paths=[],
                ranked_passages=[],
                ranked_edges=[],
                bridge_cids=[],
                latency_ms=0.0,
                seed_cids=[],
                target_cids=[],
                target_entity_label="entity",
                is_forward_only=forward_only,
                seed_passage_ids=[],
            )

        # 1. Build transition matrices (with automatic sub-span and embedding synonymy pairs)
        if prep is not None:
            f_src, f_dst, f_norm_w, b_src, b_dst, b_norm_w, cid_to_idx, pid_to_idx = prep.transition_arrays(query_text, time_scope)
        else:
            if synonymy_pairs is None:
                synonymy_pairs = self.build_synonymy_pairs(nodes_by_cid, ann=getattr(self, "ann", None))

            f_src, f_dst, f_norm_w, b_src, b_dst, b_norm_w, cid_to_idx, pid_to_idx = (
                self._build_sparse_transition_arrays(
                    nodes_by_cid=nodes_by_cid,
                    provenance_by_id=provenance_by_id,
                    edges=edges,
                    unary_attributes=unary_attributes,
                    synonymy_pairs=synonymy_pairs,
                    query_text=query_text,
                    cooc_pairs=cooc_pairs,
                    time_scope=time_scope,
                )
            )

        idx_to_cid = {idx: cid for cid, idx in cid_to_idx.items()}
        idx_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

        # 2. Extract query entity seeds & passage seeds (Forward Wavefront Seeds)
        seed_cids, seed_pids = self.extract_query_seeds(
            query_text=query_text,
            nodes_by_cid=nodes_by_cid,
            provenance_by_id=provenance_by_id,
            query_embedding=query_embedding,
            prepared=prep,
        )

        levers = getattr(self, "levers", None)
        lever_trace: dict[str, Any] = {}
        horn_cids: list[bytes] = []
        if cooc_pairs is not None:
            lever_trace["rb5_cooc"] = {"n_edges": len(cooc_pairs)}
        if lever_value(levers, "C2") is not None:  # plan07 S5 C2: rule antecedents join the seeds (one backward step)
            horn_cids = self._horn_antecedents(seed_cids, nodes_by_cid, edges, unary_attributes, prep)
            if horn_cids:
                seed_cids = list(seed_cids) + horn_cids
            lever_trace["C2"] = {"n_antecedent_seeds": len(horn_cids)}
        if lever_value(levers, "C1") is not None:
            eta_c1 = self.superseded_edge_eta(query_text, time_scope)
            lever_trace["C1"] = {"scope": query_temporal_scope(query_text), "eta": eta_c1 or 0.0}
        if lever_value(levers, "L8") is not None:
            lever_trace["L8"] = {"gamma": lever_value(levers, "L8")}

        fwd_seed_vec = np.zeros(total_n, dtype=np.float32)
        if seed_cids:
            seed_weights = self.compute_seed_weights(query_text, seed_cids, nodes_by_cid, edges, prepared=prep)
            for c in seed_cids:
                if c in cid_to_idx:
                    fwd_seed_vec[cid_to_idx[c]] += seed_weights.get(c, 1.0)
        if seed_pids:
            for p in seed_pids:
                if p in pid_to_idx:
                    fwd_seed_vec[pid_to_idx[p]] += 0.5

        if np.sum(fwd_seed_vec) > 1e-9:
            fwd_seed_vec /= np.sum(fwd_seed_vec)
        else:
            # Fallback uniform over entity nodes
            if n_entities > 0:
                fwd_seed_vec[:n_entities] = 1.0 / n_entities
            else:
                fwd_seed_vec[:] = 1.0 / total_n

        # 3. Extract query target signature (Backward Wavefront Seeds)
        target_label, target_cids = self.extract_query_target_signature(
            query_text=query_text,
            nodes_by_cid=nodes_by_cid,
            seed_cids=set(seed_cids),
            provenance_by_id=provenance_by_id,
            edges=edges,
            query_embedding=query_embedding,
            prepared=prep,
        )

        if horn_cids:  # C2: the antecedents are also backward-wavefront seeds
            target_cids = list(target_cids) + [c for c in horn_cids if c not in set(target_cids)]

        bwd_seed_vec = np.zeros(total_n, dtype=np.float32)
        if target_cids:
            for c in target_cids:
                if c in cid_to_idx:
                    bwd_seed_vec[cid_to_idx[c]] += 1.0

        if np.sum(bwd_seed_vec) > 1e-9:
            bwd_seed_vec /= np.sum(bwd_seed_vec)
        else:
            # Fallback uniform over all non-seed entities
            non_seeds = [cid_to_idx[c] for c in nodes_by_cid if c not in seed_cids and c in cid_to_idx]
            if non_seeds:
                bwd_seed_vec[non_seeds] = 1.0 / len(non_seeds)
            else:
                bwd_seed_vec[:n_entities] = 1.0 / max(1, n_entities)

        # 4. Power Iteration: Forward Wavefront
        p_fwd = self._power_iteration(
            src=f_src,
            dst=f_dst,
            norm_w=f_norm_w,
            seed_vec=fwd_seed_vec,
            n_nodes=total_n,
            damping_alpha=self.damping_alpha,
            max_iter=self.max_iter,
            tol=self.tol,
        )

        # 5. Power Iteration: Backward Wavefront (if not forward_only)
        if forward_only:
            p_bwd = np.zeros_like(p_fwd)
            s_wave = p_fwd.copy()
        else:
            p_bwd = self._power_iteration(
                src=b_src,
                dst=b_dst,
                norm_w=b_norm_w,
                seed_vec=bwd_seed_vec,
                n_nodes=total_n,
                damping_alpha=self.damping_alpha,
                max_iter=self.max_iter,
                tol=self.tol,
            )

            # Steiner Wavefront Intersection formula:
            # s_wave(v) = alpha_fwd * p_fwd(v) + alpha_bwd * p_bwd(v) + gamma_bridge * sqrt(p_fwd(v) * p_bwd(v))
            geom_mean = np.sqrt(np.maximum(0.0, p_fwd * p_bwd))
            s_wave = (
                self.alpha_fwd * p_fwd
                + self.alpha_bwd * p_bwd
                + self.gamma_bridge * geom_mean
            )

        # plan07 S5 L5: bridge expansion (one more forward step from the entities of the top-ranked edges)
        l5 = lever_value(levers, "L5")
        l5_bridges: list[bytes] = []
        if l5 is not None:
            s_wave, l5_bridges = self._bridge_expand(
                s_wave, (f_src, f_dst, f_norm_w), n_entities=n_entities, cid_to_idx=cid_to_idx, pid_to_idx=pid_to_idx,
                seed_cids=seed_cids, edges=edges, prep=prep, beta=float(l5),
            )
            lever_trace["L5"] = {"n_expansion_seeds": len(l5_bridges), "beta": float(l5)}

        # Map back to dictionaries
        fwd_node_scores = {idx_to_cid[i]: float(p_fwd[i]) for i in range(n_entities) if i in idx_to_cid}
        bwd_node_scores = {idx_to_cid[i]: float(p_bwd[i]) for i in range(n_entities) if i in idx_to_cid}
        wave_node_scores = {idx_to_cid[i]: float(s_wave[i]) for i in range(n_entities) if i in idx_to_cid}

        fwd_passage_scores = {idx_to_pid[i]: float(p_fwd[i]) for i in range(n_entities, total_n) if i in idx_to_pid}
        bwd_passage_scores = {idx_to_pid[i]: float(p_bwd[i]) for i in range(n_entities, total_n) if i in idx_to_pid}
        wave_passage_scores = {idx_to_pid[i]: float(s_wave[i]) for i in range(n_entities, total_n) if i in idx_to_pid}

        # 6. Detect bridge nodes with highest geometric mean (meeting points of forward & backward wavefronts)
        seeds_set = set(seed_cids)
        bridge_candidates = [
            (idx_to_cid[i], float(math.sqrt(p_fwd[i] * p_bwd[i])))
            for i in range(n_entities)
            if i in idx_to_cid and idx_to_cid[i] not in seeds_set
        ]
        bridge_candidates.sort(key=lambda t: t[1], reverse=True)
        top_bridges = [cid for cid, gm in bridge_candidates[:5] if gm > 1e-6]
        top_bridges += [c for c in l5_bridges if c not in top_bridges]  # L5: expansion entities are bridge units

        # 7. Passage Ranking (combines bipartite passage score + incident entity wave scores + content overlap boost)
        if prep is not None:
            entities_by_prov = prep.entities_by_prov
            prov_tokens = prep.prov_tokens
        else:
            prov_tokens = None
            entities_by_prov = {}
            for e in edges:
                if e.provenance_id in provenance_by_id and e.polarity != EpistemicPolarity.FALSE:
                    bucket = entities_by_prov.setdefault(e.provenance_id, {})
                    for cid in e.all_entity_cids():
                        bucket[cid] = None
            if unary_attributes:
                for ua in unary_attributes:
                    if ua.provenance_id in provenance_by_id and ua.polarity != EpistemicPolarity.FALSE:
                        entities_by_prov.setdefault(ua.provenance_id, {})[ua.entity_cid] = None

        q_l = query_text.lower()
        content_q_tokens = {
            t for t in re.findall(r"\b\w{2,}\b", q_l)
            if t not in QUERY_STOPWORDS and not t.isdigit()
        }

        passage_scores_list = []
        for pid, prov in provenance_by_id.items():
            p_score = wave_passage_scores.get(pid, 0.0)
            cids_in_p = entities_by_prov.get(pid, ())
            if cids_in_p:
                p_score += sum(wave_node_scores.get(c, 0.0) for c in cids_in_p)
            if content_q_tokens:
                p_toks = prov_tokens[pid] if prov_tokens is not None else set(re.findall(r"\b\w{2,}\b", prov.verbatim_text.lower()))  # noqa: E501
                lex_score = len(p_toks & content_q_tokens)
                p_score += 0.5 * lex_score
            passage_scores_list.append((pid, p_score))

        passage_scores_list.sort(key=lambda item: item[1], reverse=True)

        # 8. Edge Ranking
        def _score_edge(e: HyperEdgeRecord) -> float:
            cids = e.all_entity_cids()
            sc = sum(wave_node_scores.get(c, 0.0) for c in cids)
            if e.provenance_id in wave_passage_scores:
                sc += 0.5 * wave_passage_scores[e.provenance_id]
            if e.is_active:
                sc *= 1.2
            return sc

        if prep is not None:
            ranked_edges = self._rank_edges_prepared(prep, wave_node_scores, wave_passage_scores)
        else:
            ranked_edges = sorted(edges, key=_score_edge, reverse=True)

        # 9. Assemble Multi-hop HyperPaths
        is_hist = self.is_historical_query(query_text)
        ranked_paths = self._assemble_multihop_hyperpaths(
            seed_cids=seed_cids,
            target_cids=target_cids,
            edges=edges,
            nodes_by_cid=nodes_by_cid,
            fwd_scores=fwd_node_scores,
            bwd_scores=bwd_node_scores,
            wave_scores=wave_node_scores,
            provenance_by_id=provenance_by_id,
            max_paths=self.max_paths,
            is_historical=is_hist,
            adjacency_index=prep.adjacency_index if prep is not None else None,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return WavefrontPPRResult(
            fwd_node_scores=fwd_node_scores,
            bwd_node_scores=bwd_node_scores,
            wave_node_scores=wave_node_scores,
            fwd_passage_scores=fwd_passage_scores,
            bwd_passage_scores=bwd_passage_scores,
            wave_passage_scores=wave_passage_scores,
            ranked_paths=ranked_paths,
            ranked_passages=passage_scores_list,
            ranked_edges=ranked_edges,
            bridge_cids=top_bridges,
            latency_ms=latency_ms,
            seed_cids=seed_cids,
            target_cids=target_cids,
            target_entity_label=target_label,
            is_forward_only=forward_only,
            seed_passage_ids=seed_pids,
            lever_trace=lever_trace,
        )


class ForwardOnlyWavefrontPPR(ForwardBackwardWavefrontPPR):
    """Module R ablation: forward wavefront only, no bridge term and a single (shortest) path instead of Yen's k paths."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("alpha_bwd", 0.0)
        kwargs.setdefault("gamma_bridge", 0.0)
        kwargs.setdefault("max_paths", 1)
        super().__init__(**kwargs)

    def search(self, *args: Any, **kwargs: Any) -> WavefrontPPRResult:  # type: ignore[override]
        kwargs["forward_only"] = True
        return super().search(*args, **kwargs)
