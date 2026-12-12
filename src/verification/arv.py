"""ARV: answer re-ingestion verification (plan09 step 1.2; spec ``output/v9_runs/EXP-49/SPEC_arv.md``).

The Reader's output is treated as an untrusted document: its reasoning is ingested with the store's own LLM-free
ingester and every claim is checked against the sample's store ``G`` at the shared time scope ``t_q``. The result is a
verdict (CERTIFIED / CONTRADICTED / UNSUPPORTED / UNVERIFIABLE) with a why-provenance certificate.

ARV is a verifier only (G34): deterministic, LLM-free, never a gate and never a retry; it adds trace keys and changes
nothing else (G21: lever ``ARV`` off = byte-identical). No natural-language word is tested anywhere (G33): text is
normalised by Unicode properties, lists are split on punctuation, numerals read from Unicode decimal values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import functools
import json
import re
from typing import Any, Callable, Mapping, Protocol, Sequence
import unicodedata

import numpy as np

from src.core.types import (
    ACTIVE_INFINITY,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    NodeType,
)
from src.retrieval.levers import lever_value
from src.verification.functional_state import attribute_family, build_slots

INCOMPLETE_SCOPE = "INCOMPLETE_SCOPE"  # TGMS truncation taint; the ledger class (U.2) will set it
FAULT_KINDS = (
    "wrong_value", "superseded_value", "wrong_entity", "wrong_order", "dropped_list_member", "wrong_citation",
)

# fixed constants (G22: never tuned on any outcome)
LINK_TAU = 0.85  # same as lever L4
LINK_MARGIN = 0.05
PRED_TAU = 0.85
TIE_EPS = 1e-9
MAX_HOPS = 3
MAX_PATH_EXPANSIONS = 100_000
NLI_CONTRA = 0.5
LIST_SEPARATORS = (",", ";", "\n", "、", "，", "；", "|")
SENTENCE_TERMINALS = ".!?。！？।؟"
DOC_REASONING = "arv_reasoning"
DOC_SUFFICIENCY = "arv_sufficiency"

# interface tokens (not natural-language decisions): sources, certificate kinds, QP operations, citation states
SRC_ANSWER = "answer"
SRC_REASONING = "reasoning"
KIND_PATH = "path"
KIND_LEDGER = "ledger"
OP_COUNT = "count"
OP_SUM = "sum"
CITE_MATCH = "MATCH"
CITE_MISMATCH = "MISMATCH"
CITE_NONE = "NONE"
R_SUPERSEDED = "superseded"

_LIST_SPLIT = re.compile("[" + "".join(re.escape(c) for c in LIST_SEPARATORS) + "]")
_NUMBER_GROUP = re.compile("(?<=\\d)[,_\u00a0\u202f](?=\\d{3}(?!\\d))")
_NUMBER = re.compile("-?\\d+(?:\\.\\d+)?")


class Verdict(str, Enum):
    CERTIFIED = "CERTIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNVERIFIABLE = "UNVERIFIABLE"


class ClaimVerdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class ArvStore:
    """Read-only view of the sample's store G."""

    nodes: Mapping[bytes, NodeRecord]
    edges: Sequence[HyperEdgeRecord]
    provenance: Mapping[int, EdgeProvenance] = field(default_factory=dict)


@dataclass(frozen=True)
class LedgerComputation:
    """Count / sum result computed by the existing ledger path (QP), injected."""

    value: float
    edge_ids: tuple[int, ...]
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ArvCase:
    """V.1 inputs of one row."""

    question: str
    answer: str
    reasoning: str = ""
    t_q: int | None = None
    evidence_text: str | None = None
    answer_items: tuple[str, ...] | None = None
    operation: str | None = None
    ledger: LedgerComputation | None = None


class ArvExtractor(Protocol):
    def entity_spans(self, text: str) -> list[str]: ...

    def ingest(
        self, doc_id: str, text: str
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], dict[int, EdgeProvenance]]: ...


Embedder = Callable[[Sequence[str]], np.ndarray]
NliScorer = Callable[[str, str], tuple[float, float, float]]


@dataclass(frozen=True)
class Claim:
    s: str
    p: str
    o: str
    source: str
    verdict: ClaimVerdict
    edge_id: int | None
    reason: str
    s_cid: bytes | None
    o_cid: bytes | None


@dataclass(frozen=True)
class Certificate:
    kind: str
    edge_ids: tuple[int, ...]
    intervals: tuple[tuple[int, int], ...]
    provenance_ids: tuple[int, ...]
    paths: tuple[tuple[int, ...], ...]
    question_entity: bytes | None
    answer_nodes: tuple[bytes, ...]
    value: float | None = None


def _hex(b: bytes | None) -> str | None:
    return None if b is None else b.hex()


def _cert_trace(c: Certificate | None) -> dict | None:
    if c is None:
        return None
    return dict(
        kind=c.kind,
        edge_ids=list(c.edge_ids),
        intervals=[[int(a), int(b)] for a, b in c.intervals],
        provenance_ids=list(c.provenance_ids),
        paths=[list(p) for p in c.paths],
        question_entity=_hex(c.question_entity),
        answer_nodes=[b.hex() for b in c.answer_nodes],
        value=None if c.value is None else round(float(c.value), 6),
    )


def _claim_trace(c: Claim) -> dict:
    return dict(
        s=c.s, p=c.p, o=c.o, source=c.source, verdict=c.verdict.value, edge_id=c.edge_id, reason=c.reason,
        s_cid=_hex(c.s_cid), o_cid=_hex(c.o_cid),
    )


@dataclass(frozen=True)
class ArvResult:
    verdict: Verdict
    certificate: Certificate | None
    claims: tuple[Claim, ...]
    reason: str
    citation: str
    nli: tuple[tuple[float, float, float], ...] | None = None

    def to_trace(self) -> dict:
        out: dict[str, Any] = {
            "arv_verdict": self.verdict.value,
            "arv_certificate": _cert_trace(self.certificate),
            "arv_claims": [_claim_trace(c) for c in self.claims],
            "arv_reason": self.reason,
            "arv_citation": self.citation,
        }
        if self.nli is not None:
            out["arv_nli"] = [[round(float(x), 6) for x in t] for t in self.nli]
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_trace(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------- text helpers (Unicode properties only)


def _ascii_digits(text: str) -> str:
    return "".join(str(d) if (d := unicodedata.decimal(ch, None)) is not None else ch for ch in text)


@functools.lru_cache(maxsize=400_000)
def _arv_norm_str(text: str) -> str:
    t = _ascii_digits(unicodedata.normalize("NFKC", text)).casefold()
    t = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in t)
    return " ".join(t.split())


def arv_norm(text: str) -> str:
    """NFKC, decimal digits -> ASCII, casefold, punctuation -> space, whitespace collapsed, stripped.

    Pure function, memoised per process by exact input (a corpus store holds ~1e5 node names that every verify call
    normalises again)."""
    return _arv_norm_str(text if type(text) is str else str(text))


def parse_number(text: str) -> float | None:
    """First number of the text (Unicode decimal digits, thousands separators removed); None if there is none."""
    t = _ascii_digits(unicodedata.normalize("NFKC", str(text)))
    t = _NUMBER_GROUP.sub("", t)
    m = _NUMBER.search(t)
    return float(m.group(0)) if m else None


def edge_tier(edge: HyperEdgeRecord) -> int:
    """Tier of an edge (``qualifiers["tier"]``, default 1; U.2 will set it)."""
    return int((edge.qualifiers or {}).get("tier", 1))


def arv_enabled(levers: Mapping[str, Any] | None) -> bool:
    return lever_value(levers or {}, "ARV") is not None


def _label(p: str) -> str:
    return p.replace("_", " ")


def _ends(e: HyperEdgeRecord) -> list[tuple[bytes, bytes]]:
    seen: list[tuple[bytes, bytes]] = []
    for s in e.subject_cids:
        for o in e.object_cids:
            if (s, o) not in seen:
                seen.append((s, o))
    return seen


def split_sentences(text: str) -> list[str]:
    """Split after runs of Unicode sentence-terminal characters; whitespace-only parts are dropped."""
    out: list[str] = []
    cur: list[str] = []
    prev_term = False
    for ch in text:
        is_term = ch in SENTENCE_TERMINALS
        if prev_term and not is_term:
            part = "".join(cur).strip()
            if part:
                out.append(part)
            cur = []
        cur.append(ch)
        prev_term = is_term
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _flat_strings(v: Any) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, Mapping):
        return [s for x in v.values() for s in _flat_strings(x)]
    if isinstance(v, (list, tuple)):
        return [s for x in v for s in _flat_strings(x)]
    return []


def reasoning_from_raw(raw: str) -> tuple[str, str | None]:
    """``(flattened reasoning, evidence text)`` of a Reader JSON object (R2 contract); ``("", None)`` if not JSON.

    The reasoning is every string of the object except ``final_answer`` (keys and list items in order); the evidence is
    the ``evidence`` field, or the ``evidence`` of every step.
    """
    try:
        obj = json.loads(raw or "", strict=False)
    except (ValueError, TypeError):
        return "", None
    if not isinstance(obj, dict):
        return "", None
    parts = [s for k, v in obj.items() if k != "final_answer" for s in _flat_strings(v)]
    ev = _flat_strings(obj.get("evidence"))
    steps = obj.get("steps")
    if isinstance(steps, list):
        for st in steps:
            if isinstance(st, dict):
                ev.extend(_flat_strings(st.get("evidence")))
    ev_text = "\n".join(s for s in ev if s.strip())
    return "\n".join(s for s in parts if s.strip()), (ev_text or None)


# --------------------------------------------------------------------------- embedding helper


class _Embed:
    """Memoising wrapper: L2-normalised rows, a zero row has cosine 0 with everything."""

    def __init__(self, fn: Embedder | None):
        self.fn = fn
        self.memo: dict[str, np.ndarray | None] = {}

    @property
    def on(self) -> bool:
        return self.fn is not None

    def vecs(self, texts: Sequence[str]) -> list[np.ndarray | None]:
        if self.fn is None:
            return [None] * len(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self.memo))
        if missing:
            arr = np.asarray(self.fn(missing), dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            for t, row in zip(missing, arr):
                n = float(np.linalg.norm(row))
                self.memo[t] = row / n if n > 0.0 else None
        return [self.memo.get(t) for t in texts]

    def cos(self, a: str, b: str) -> float:
        va, vb = self.vecs([a, b])
        if va is None or vb is None:
            return 0.0
        return float(np.dot(va, vb))


# --------------------------------------------------------------------------- verify


class _SearchCap(Exception):
    pass


def verify(
    case: ArvCase,
    store: ArvStore,
    *,
    extractor: ArvExtractor | None,
    embedder: Embedder | None = None,
    nli_scorer: NliScorer | None = None,
) -> ArvResult:
    """V.2 steps 1-6 (+ V.2b when ``nli_scorer`` is given). Never mutates ``store``."""
    emb = _Embed(embedder)
    t = case.t_q if case.t_q is not None else ACTIVE_INFINITY - 1
    nodes: dict[bytes, NodeRecord] = dict(store.nodes)
    g1 = sorted(
        (e for e in store.edges if e.polarity == EpistemicPolarity.TRUE and edge_tier(e) == 1), key=lambda e: e.edge_id
    )
    edge_by_id = {e.edge_id: e for e in g1}

    # ---- slots, validity at t
    slots = build_slots(g1, nodes)
    slot_by_key = {(s.subject_cid, s.attribute): s for s in slots}
    functional_key_of: dict[int, tuple[bytes, str]] = {}
    for s in slots:
        if s.functional:
            for ev in s.events:
                if ev.edge is not None:
                    functional_key_of[ev.edge.edge_id] = (s.subject_cid, s.attribute)

    def valid(e: HyperEdgeRecord) -> bool:
        if not (e.t_start <= t < e.t_end):
            return False
        key = functional_key_of.get(e.edge_id)
        if key is None:
            return True
        at = slot_by_key[key].at_time(t)
        if at is None or at.edge is None:
            return False
        return at.edge.edge_id == e.edge_id or set(at.edge.object_cids) == set(e.object_cids)

    valid_edges = [e for e in g1 if valid(e)]

    # ---- linking
    linkable = sorted((c for c, n in nodes.items() if n.node_type != NodeType.PASSAGE))
    exact_index: dict[str, bytes] = {}
    for c in linkable:
        n = nodes[c]
        for key in [arv_norm(n.name), *sorted(arv_norm(a) for a in n.aliases)]:
            if key:
                exact_index.setdefault(key, c)
    node_names = [nodes[c].name for c in linkable]

    def link(text: str) -> bytes | None:
        k = arv_norm(text)
        if not k:
            return None
        hit = exact_index.get(k)
        if hit is not None:
            return hit
        if not emb.on or not linkable:
            return None
        vt, *vn = emb.vecs([text, *node_names])
        if vt is None:
            return None
        cands = sorted(((0.0 if v is None else float(np.dot(vt, v))), c) for v, c in zip(vn, linkable))
        cands.sort(key=lambda x: (-x[0], x[1]))
        c1 = cands[0][0]
        c2 = cands[1][0] if len(cands) > 1 else -1.0
        if c1 >= LINK_TAU and c1 - c2 >= LINK_MARGIN:
            return cands[0][1]
        return None

    # ---- step 1: question
    if extractor is None:
        return ArvResult(Verdict.UNVERIFIABLE, None, (), "no_extractor", CITE_NONE)
    spans = [s for s in extractor.entity_spans(case.question) if arv_norm(s)]
    span_cids = [link(s) for s in spans]
    if not any(c is not None for c in span_cids):
        return ArvResult(Verdict.UNVERIFIABLE, None, (), "no_question_entity", CITE_NONE)

    masked = case.question
    for sp in sorted(set(spans), key=lambda x: (-len(x), x)):
        masked = masked.replace(sp, " ")
    masked = " ".join(masked.split())

    preds = sorted({e.predicate for e in g1})
    score: dict[str, float] = {p: 0.0 for p in preds}
    if emb.on and masked and preds:
        for p in preds:
            score[p] = emb.cos(masked, _label(p))
    ranked = sorted(preds, key=lambda p: (-score[p], p))
    p_star: str | None = None
    if ranked and (len(ranked) == 1 or score[ranked[0]] > score[ranked[1]] + TIE_EPS):
        p_star = ranked[0]

    preds_at: dict[bytes, set[str]] = {}
    for e in valid_edges:
        for a, b in _ends(e):
            preds_at.setdefault(a, set()).add(e.predicate)
            preds_at.setdefault(b, set()).add(e.predicate)

    def rank1(p: str, u: bytes) -> bool:
        pu = preds_at.get(u, set())
        return p in pu and all(score[p] > score[o] + TIE_EPS for o in pu if o != p)

    # ---- step 2: answer items
    ans = case.answer
    items: list[tuple[str, bytes | None]]
    whole = link(ans)
    if whole is not None:
        items = [(ans, whole)]
    else:
        if case.answer_items:
            texts = list(case.answer_items)
        else:
            parts = [x.strip() for x in _LIST_SPLIT.split(ans)]
            parts = [x for x in parts if x]
            texts = parts if len(parts) >= 2 else [ans]
        items = [(x, link(x)) for x in texts]
    item_cids = {c for _, c in items if c is not None}
    item_norms = {arv_norm(x) for x, _ in items if arv_norm(x)}

    q_list: list[bytes] = []
    for c in span_cids:
        if c is not None and c not in item_cids and c not in q_list:
            q_list.append(c)

    # ---- step 3: reasoning claims
    raw_claims: list[tuple[str, str, str]] = []
    if case.reasoning.strip():
        r_nodes, r_edges, _r_prov = extractor.ingest(DOC_REASONING, case.reasoning)
        trip: list[tuple[int, str, str, str]] = []
        for e in r_edges:
            if e.polarity != EpistemicPolarity.TRUE:
                continue
            for a, b in _ends(e):
                sn = r_nodes[a].name if a in r_nodes else a.hex()
                on = r_nodes[b].name if b in r_nodes else b.hex()
                trip.append((e.edge_id, sn, on, e.predicate))
        trip.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        raw_claims = [(sn, p, on) for _, sn, on, p in trip]

    # ---- step 4: check claims
    incident: dict[bytes, list[HyperEdgeRecord]] = {}
    for e in g1:
        for a, b in _ends(e):
            incident.setdefault(a, []).append(e)
            incident.setdefault(b, []).append(e)

    def check(s: str, p: str, o: str, source: str) -> Claim:
        cs, co = link(s), link(o)

        def mk(v: ClaimVerdict, eid: int | None, reason: str) -> Claim:
            return Claim(s, p, o, source, v, eid, reason, cs, co)

        if cs is None:
            return mk(ClaimVerdict.UNSUPPORTED, None, "s_unlinked")
        inc_preds = sorted({e.predicate for e in incident.get(cs, [])})
        sims: list[tuple[float, str]] = []
        for q in inc_preds:
            if arv_norm(_label(p)) == arv_norm(_label(q)):
                sims.append((1.0, q))
            else:
                sims.append((emb.cos(_label(p), _label(q)) if emb.on else 0.0, q))
        sims.sort(key=lambda x: (-x[0], x[1]))
        p_hat: str | None = None
        if sims and sims[0][0] >= PRED_TAU and (len(sims) == 1 or sims[0][0] > sims[1][0] + TIE_EPS):
            p_hat = sims[0][1]
        if p_hat is None:
            return mk(ClaimVerdict.UNSUPPORTED, None, "no_predicate_match")
        if co is not None:
            pair = frozenset((cs, co))
            same = [
                e for e in incident.get(cs, [])
                if e.predicate == p_hat and any(frozenset(x) == pair for x in _ends(e))
            ]
            ok = [e for e in same if valid(e)]
            if ok:
                return mk(ClaimVerdict.SUPPORTED, min(e.edge_id for e in ok), "valid_edge")
            old = [e for e in same if e.t_end <= t]
            if old:
                best = sorted(old, key=lambda e: (-e.t_end, e.edge_id))[0]
                return mk(ClaimVerdict.CONTRADICTED, best.edge_id, R_SUPERSEDED)
        fam = attribute_family(p_hat)
        slot = slot_by_key.get((cs, fam)) if fam is not None else None
        if slot is not None and slot.functional:
            ev = slot.at_time(t)
            if ev is not None and ev.edge is not None:
                differs = (set(ev.edge.object_cids) != {co}) if co is not None else (arv_norm(ev.value) != arv_norm(o))
                if differs:
                    return mk(ClaimVerdict.CONTRADICTED, ev.edge.edge_id, "functional_other_value")
        return mk(ClaimVerdict.UNSUPPORTED, None, "o_unlinked" if co is None else "no_edge")

    claims: list[Claim] = []
    answer_claims: list[Claim] = []
    for sc in q_list:
        if p_star is None or not any(e.predicate == p_star for e in incident.get(sc, [])):
            continue
        for text, _c in items:
            answer_claims.append(check(nodes[sc].name, p_star, text, SRC_ANSWER))
    claims.extend(answer_claims)
    relevant: list[Claim] = []
    for s, p, o in raw_claims:
        cl = check(s, p, o, SRC_REASONING)
        claims.append(cl)
        if (cl.o_cid is not None and cl.o_cid in item_cids) or (arv_norm(o) and arv_norm(o) in item_norms):
            relevant.append(cl)

    # ---- step 5: certificate
    cert: Certificate | None = None
    cert_reason = ""
    ledger_other = False
    if case.operation in (OP_COUNT, OP_SUM):
        lg = case.ledger
        number = parse_number(ans)
        if lg is None:
            cert_reason = "no_ledger"
        elif INCOMPLETE_SCOPE in lg.flags:
            cert_reason = "incomplete_scope"
        elif any(i not in edge_by_id for i in lg.edge_ids):
            cert_reason = "ledger_edge_missing"
        elif number is None:
            cert_reason = "answer_not_numeric"
        elif abs(lg.value - number) <= 1e-9:
            ids = tuple(sorted(lg.edge_ids))
            cert = Certificate(
                kind=KIND_LEDGER, edge_ids=ids,
                intervals=tuple((edge_by_id[i].t_start, edge_by_id[i].t_end) for i in ids),
                provenance_ids=tuple(edge_by_id[i].provenance_id for i in ids),
                paths=(ids,), question_entity=None, answer_nodes=(), value=float(lg.value),
            )
        else:
            ledger_other = True
            cert_reason = "ledger_other_value"
    else:
        try:
            cert, cert_reason = _path_certificate(
                items, q_list, valid_edges, edge_by_id, rank1, item_cids
            )
        except _SearchCap:
            cert, cert_reason = None, "search_cap"

    # ---- step 6: verdict
    verdict: Verdict
    reason = ""
    contra = next((c for c in [*answer_claims, *relevant] if c.verdict == ClaimVerdict.CONTRADICTED), None)
    if contra is not None:
        verdict, reason = Verdict.CONTRADICTED, contra.reason
    elif ledger_other:
        verdict, reason = Verdict.CONTRADICTED, cert_reason
    elif cert is not None:
        verdict = Verdict.CERTIFIED
    else:
        verdict, reason = Verdict.UNSUPPORTED, cert_reason

    # ---- V.2b NLI
    nli_out: tuple[tuple[float, float, float], ...] | None = None
    prov_texts = _witness_texts(cert, store) if cert is not None else []
    if verdict == Verdict.CERTIFIED and nli_scorer is not None and prov_texts:
        premise = "\n".join(prov_texts)
        hyps = [s for s in split_sentences(case.reasoning) if any(n and n in arv_norm(s) for n in item_norms)]
        if not hyps:
            hyps = [ans]
        triples = [tuple(float(x) for x in nli_scorer(premise, h)) for h in hyps]
        nli_out = tuple(triples)  # type: ignore[arg-type]
        if any(c >= NLI_CONTRA and c > e for e, _n, c in triples):
            verdict, reason = Verdict.CONTRADICTED, "nli_contradiction"

    keep_cert = cert if verdict == Verdict.CERTIFIED or reason == "nli_contradiction" else None

    # ---- citation
    citation = CITE_NONE
    ev_norm = arv_norm(case.evidence_text) if case.evidence_text else ""
    if keep_cert is not None and ev_norm:
        citation = CITE_MISMATCH
        for w in prov_texts:
            wn = arv_norm(w)
            if wn and (wn in ev_norm or ev_norm in wn):
                citation = CITE_MATCH
                break
    return ArvResult(verdict, keep_cert, tuple(claims), reason, citation, nli_out)


def _witness_texts(cert: Certificate | None, store: ArvStore) -> list[str]:
    if cert is None:
        return []
    out: list[str] = []
    seen: set[int] = set()
    for pid in cert.provenance_ids:
        if pid in seen:
            continue
        seen.add(pid)
        rec = store.provenance.get(pid)
        if rec is not None and rec.verbatim_text:
            out.append(rec.verbatim_text)
    return out


def _path_certificate(
    items: list[tuple[str, bytes | None]],
    q_list: list[bytes],
    valid_edges: list[HyperEdgeRecord],
    edge_by_id: dict[int, HyperEdgeRecord],
    rank1: Callable[[str, bytes], bool],
    item_cids: set[bytes],
) -> tuple[Certificate | None, str]:
    adj: dict[bytes, list[tuple[int, bytes]]] = {}
    for e in valid_edges:
        for a, b in _ends(e):
            if a == b:
                continue
            adj.setdefault(a, []).append((e.edge_id, b))
            adj.setdefault(b, []).append((e.edge_id, a))
    for u in adj:
        adj[u].sort()
    expansions = 0
    pending: dict[bytes, tuple[int, int, tuple[int, ...], bytes, bytes]] = {}
    best: dict[bytes, tuple[int, int, tuple[int, ...], bytes, bytes]] = {}  # a -> (hops, qi, ids, q, penultimate)

    # hop-ordered search: depth d only after every path of depth d-1 was seen; stop once every item node has its
    # shortest candidate. The candidate order (hops, index of q, edge ids) is the spec's path-choice rule.
    frontier = [(q, qi, q, (q,), ()) for qi, q in enumerate(q_list)]
    for _depth in range(MAX_HOPS):
        if not frontier or all(a in best for a in item_cids):
            break
        nxt_frontier = []
        for q, qi, node, visited, ids in frontier:
            for eid, nxt in adj.get(node, ()):
                expansions += 1
                if expansions > MAX_PATH_EXPANSIONS:
                    raise _SearchCap
                if nxt in visited:
                    continue
                nids = ids + (eid,)
                if nxt in item_cids and nxt not in best and rank1(edge_by_id[eid].predicate, node):
                    cand = (len(nids), qi, nids, q, node)
                    cur = pending.get(nxt)
                    if cur is None or cand[:3] < cur[:3]:
                        pending[nxt] = cand
                nxt_frontier.append((q, qi, nxt, visited + (nxt,), nids))
        best.update(pending)  # all candidates of this depth are in: the minimum of (qi, ids) is chosen
        pending.clear()
        frontier = nxt_frontier

    chosen: list[tuple[int, ...]] = []
    ends: list[bytes] = []
    first_q: bytes | None = None
    for _text, a in items:
        if a is None:
            return None, "answer_unlinked"
        cand = best.get(a)
        if cand is None:
            return None, "no_path"
        _h, _qi, ids, q, u = cand
        last = edge_by_id[ids[-1]]
        forward = u in last.subject_cids and a in last.object_cids
        reach: set[bytes] = set()
        for e in valid_edges:
            if e.predicate != last.predicate:
                continue
            src, dst = (e.subject_cids, e.object_cids) if forward else (e.object_cids, e.subject_cids)
            if u in src:
                reach.update(dst)
        reach.discard(u)
        if len(reach) > 1 and not reach <= item_cids:
            return None, "incomplete_list"
        chosen.append(ids)
        ends.append(a)
        if first_q is None:
            first_q = q
    witness: list[int] = []
    for ids in chosen:
        for i in ids:
            if i not in witness:
                witness.append(i)
    cert = Certificate(
        kind=KIND_PATH, edge_ids=tuple(witness),
        intervals=tuple((edge_by_id[i].t_start, edge_by_id[i].t_end) for i in witness),
        provenance_ids=tuple(edge_by_id[i].provenance_id for i in witness),
        paths=tuple(chosen), question_entity=first_q, answer_nodes=tuple(ends),
    )
    return cert, ""


# --------------------------------------------------------------------------- V.6 certificate faithfulness (E-N2)


def necessity(
    case: ArvCase, store: ArvStore, result: ArvResult, *, extractor: ArvExtractor | None,
    embedder: Embedder | None = None, nli_scorer: NliScorer | None = None,
) -> bool | None:
    """True iff removing the witness edges makes the answer no longer CERTIFIED; None unless a CERTIFIED path."""
    cert = result.certificate
    if result.verdict != Verdict.CERTIFIED or cert is None or cert.kind != KIND_PATH:
        return None
    drop = set(cert.edge_ids)
    reduced = ArvStore(store.nodes, [e for e in store.edges if e.edge_id not in drop], store.provenance)
    again = verify(case, reduced, extractor=extractor, embedder=embedder, nli_scorer=nli_scorer)
    return again.verdict != Verdict.CERTIFIED


def sufficiency(
    case: ArvCase, store: ArvStore, result: ArvResult, *, extractor: ArvExtractor | None,
    embedder: Embedder | None = None, nli_scorer: NliScorer | None = None,
) -> bool | None:
    """True iff re-ingesting only the cited sentences still CERTIFIES the answer; None unless CERTIFIED with texts."""
    texts = _witness_texts(result.certificate, store)
    if result.verdict != Verdict.CERTIFIED or not texts or extractor is None:
        return None
    mini = extractor.ingest(DOC_SUFFICIENCY, "\n".join(texts))
    again = verify(
        replace(case, t_q=None), ArvStore(*mini), extractor=extractor, embedder=embedder, nli_scorer=nli_scorer
    )
    return again.verdict == Verdict.CERTIFIED


def error_trace(exc: BaseException) -> dict:
    """Trace of an ARV failure: the answer is never affected."""
    return {
        "arv_verdict": Verdict.UNVERIFIABLE.value,
        "arv_certificate": None,
        "arv_claims": [],
        "arv_reason": f"error:{type(exc).__name__}",
        "arv_citation": CITE_NONE,
    }


def __getattr__(name: str) -> Any:  # the real adapter lives in its own module (keeps this one free of ingester imports)
    if name == "IngesterExtractor":
        from src.verification.arv_extractor import IngesterExtractor

        return IngesterExtractor
    raise AttributeError(name)
