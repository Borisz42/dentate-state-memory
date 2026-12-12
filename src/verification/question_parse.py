"""plan08 S5 QP: structured question parsing (lever ``QP``, default off).

``parse_question`` turns a question into a typed query ``(entity, attribute, operation, time scope)``:

* entity: a store node name found in the question, chosen from the dependency parse (subject / possessor of the
  question first), never "the longest name"; the anchor of a temporal operator ("before Y": Y) is not the asked entity;
* attribute: the slot family (``functional_state.attribute_family``) whose family name or raw labels share a lemma with
  the question's content words (input-driven: the labels come from the store; the wh-word "where" maps to the movement
  family, a closed-class cue). No match -> ``None`` (every slot of the entity is a candidate);
* time scope: RB2's ``TimeScope`` (the one shared parse, resolved ``t_q`` when the caller has one);
* operation: ``current | at | previous | count | sum | list_all`` from structural cues only (wh-word + quantifier, the
  temporal operator of the time scope, a few closed-class function words). No content-word list, no suite word (G14).

``answer_query`` computes that query over ``StateSlot`` objects (and the ledger edges for count / sum) and returns the
asked value with its provenance sentences, or ``None`` when the slots do not answer it (the caller then adds NO QP
derivation and keeps today's rendering). "count" of a single-valued (functional) attribute is the number of RECORDED
events of the slot (each recorded event is one set / move; the first one is not subtracted); of a multi-valued one, the
number of distinct values it holds now. Ledger direction: only a verb that is a word of the edges' predicate ("deposit",
"withdraw") selects a direction; a synonym that differs from the predicate ("buy" vs "bought") is not decided: None. A state question needs an explicit attribute match, or a state operation
(previous / at) with an active time scope; "current" is never replaced by QP (today's derivation keeps it). spaCy is
the process-wide lazy singleton of ``label_induction`` (loaded once under a lock).

Scope limits: first-person questions ("my", "I") are out of scope unless the store already holds a node for the
speaker (a node name found in the question); no pronoun / speaker word list is used. A fronted anchor ("Before Y,
where was X?") is parsed (the entity is read after the anchor clause) and answers only when the shared scope resolves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
import threading
from typing import Any, Iterable, Mapping, Sequence

from src.core.types import EpistemicPolarity, HyperEdgeRecord
from src.ingestion.reconsolidate import LEDGER_ADD_PREDICATES, LEDGER_INIT_PREDICATES, LEDGER_SUB_PREDICATES
from src.verification.functional_state import StateEvent, StateSlot, norm_value
from src.verification.time_scope import TimeScope, match_anchor, parse_time_scope

logger = logging.getLogger(__name__)

OPERATIONS: tuple[str, ...] = ("current", "at", "previous", "count", "sum", "list_all")
QP_HEADER = "[VERIFIED SYMBOLIC DERIVATION: QUESTION-SPECIFIC ANSWER]"  # only a QP derivation starts a block with this
QP_MARKER = "Verified Query Answer:"  # the answer line of a QP derivation (rows and the renderer read it)
QP_OPERATION_MARKER = "Query Operation:"
MAX_PROVENANCE = 6
_LOCATION_FAMILY = "location"  # functional_state's movement family: the target of the closed-class wh-word "where"
_PRONOUNS = frozenset({
    "he", "she", "it", "i", "we", "they", "you", "him", "her", "them", "us", "here", "there", "where", "who", "what",
    "which", "when", "someone", "something", "this", "that", "these", "those",
})  # fmt: skip
_COUNT_RE = re.compile(r"\bhow\s+many\b", re.IGNORECASE)
_SUM_RE = re.compile(r"\bhow\s+much\b|\b(?:total|sum|altogether|combined)\b", re.IGNORECASE)
_ALL_RE = re.compile(r"(?<!after )\b(?:all|every|each|list)\b", re.IGNORECASE)
_HELD_RE = re.compile(r"\b(?:have|has|had)\b", re.IGNORECASE)
_WH_RE = re.compile(r"\b(where|who|whom|whose|what|which|when|how\s+many|how\s+much|how)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+(?:['-]\w+)*")
_CLOSED = frozenset({
    "the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "with", "from", "is", "are", "was", "were", "be", "been",
    "do", "does", "did", "has", "have", "had", "and", "or", "not", "it", "its", "his", "her", "their", "my", "your",
    "as", "than", "that", "this", "these", "those", "there", "here", "any", "some", "now", "currently", "current",
    "before", "after", "until", "since", "prior", "all", "every", "each", "many", "much", "total", "sum",
})  # fmt: skip  (closed-class function words: grammar, not domain vocabulary)

_NLP_LOCK = threading.Lock()
_LEMMA_CACHE: dict[str, str] = {}


@dataclass(frozen=True)
class TypedQuery:
    """A parsed question. ``attribute`` is a slot family or ``None`` (not determined); ``time_scope`` is RB2's scope."""

    entity: str
    operation: str = "current"
    attribute: str | None = None
    time_scope: TimeScope = field(default_factory=TimeScope)
    wh: str = ""
    held: bool = False  # the question asks what is held now (have / has / had): a net ledger quantity
    terms: frozenset = frozenset()  # content lemmas of the question outside the entity and the anchor (count / sum focus)
    source: str = "rules"  # "spacy" | "rules": what ranked the entity candidates

    def trace(self) -> dict[str, Any]:
        return {"entity": self.entity, "operation": self.operation, "attribute": self.attribute,
                "scope": self.time_scope.kind, "source": self.source}


@dataclass
class QueryAnswer:
    """The answer of a typed query: ``values`` (one for current / at / previous / count / sum), the slot events (or
    ledger edges) it rests on, and their provenance sentences."""

    operation: str
    values: list[str]
    attribute: str = ""
    sentences: list[str] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)
    history: list[str] = field(default_factory=list)  # RB2's marked history lines of the slots (previous / at answers)

    @property
    def value_text(self) -> str:
        return ", ".join(self.values)


# --------------------------------------------------------------------------- spaCy (lazy, once per process)


_LOAD_LOCK = threading.Lock()


def _default_nlp() -> Any | None:
    try:
        from src.ingestion.label_induction import _get_nlp

        with _LOAD_LOCK:  # one load per process even under concurrent samples
            return _get_nlp()
    except Exception as exc:  # no spaCy / no model: the rule parse still works
        logger.debug("QP: spaCy unavailable (%s); rule parse", exc)
        return None


def _doc(nlp: Any, text: str) -> Any | None:
    try:
        with _NLP_LOCK:
            return nlp(text)
    except Exception as exc:  # a failing parse never breaks answering
        logger.debug("QP: spaCy parse failed (%s)", exc)
        return None


def _lemma(word: str, nlp: Any | None) -> str:
    w = word.lower()
    if nlp is None:
        return w
    hit = _LEMMA_CACHE.get(w)
    if hit is None:
        d = _doc(nlp, w)
        hit = d[0].lemma_.lower() if d is not None and len(d) else w
        if len(_LEMMA_CACHE) < 100_000:
            _LEMMA_CACHE[w] = hit
    return hit


# --------------------------------------------------------------------------- entity


def _name_spans(text: str, names: Iterable[str]) -> list[tuple[int, int, str]]:
    """Whole-word occurrences of store node names in ``text``; a span inside a longer matched span is dropped."""
    seen: set[str] = set()
    spans: list[tuple[int, int, str]] = []
    low = text.lower()
    for n in names:
        nl = n.strip().lower()
        if len(nl) < 2 or nl in _PRONOUNS or nl in seen or nl not in low:
            continue
        seen.add(nl)
        for m in re.finditer(rf"(?<!\w){re.escape(nl)}(?!\w)", low):
            spans.append((m.start(), m.end(), n))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    kept = [s for s in spans if not any(o is not s and o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0]) for o in spans)]  # noqa: E501
    return kept


_ROLE_RANK = {"nsubj": 0, "nsubjpass": 0, "poss": 0, "pobj": 1}


def _role_rank(doc: Any, start: int, end: int) -> int:
    span = doc.char_span(start, end, alignment_mode="expand")
    if span is None or not len(span):
        return 3
    tok = span.root
    for _ in range(3):  # compound / appositive chains: the head decides
        if tok.dep_ in ("compound", "appos", "flat", "nmod") and tok.head is not tok:
            tok = tok.head
        else:
            break
    return _ROLE_RANK.get(tok.dep_, 2)


def _pick_entity(
    q: str, region: tuple[int, int], all_spans: Sequence[tuple[int, int, str]], candidates: set[str],
    anchor_name: str | None, doc: Any | None,
) -> str | None:
    """``all_spans``: spans of EVERY node name (the longer-span filter ran over all of them); only spans of a subject
    candidate can be the entity, so a candidate inside a longer object-only name never wins."""
    spans = [s for s in all_spans if region[0] <= s[0] < region[1] and s[2].strip().lower() in candidates]
    if anchor_name is not None:
        rest = [s for s in spans if s[2].strip().lower() != anchor_name.strip().lower()]
        spans = rest
    if not spans:
        return None
    ranked = sorted(
        spans, key=lambda s: ((_role_rank(doc, s[0], s[1]) if doc is not None else 0), s[0], -(s[1] - s[0]))
    )
    return ranked[0][2]


# --------------------------------------------------------------------------- attribute


def _content_lemmas(q: str, spans: Sequence[tuple[int, int, str]], doc: Any | None, nlp: Any | None) -> set[str]:
    out: set[str] = set()
    if doc is not None:
        for t in doc:
            if t.pos_ not in ("NOUN", "VERB", "ADJ", "PROPN", "NUM") or (t.is_stop and t.pos_ != "VERB") or t.lower_ in _CLOSED:
                continue
            if any(s[0] <= t.idx < s[1] for s in spans):
                continue
            out.add(t.lemma_.lower())
        return out
    for m in _WORD_RE.finditer(q):
        w = m.group(0).lower()
        if w in _CLOSED or w in _PRONOUNS or any(s[0] <= m.start() < s[1] for s in spans):
            continue
        out.add(_lemma(w, nlp))
    return out


def _label_lemmas(family: str, labels: Iterable[str], nlp: Any | None) -> set[str]:
    out: set[str] = set()
    for text in (family, *labels):
        for w in re.split(r"[_\s\-]+", str(text).lower()):
            if len(w) >= 2 and w not in _CLOSED:
                out.add(_lemma(w, nlp))
    return out


def _pick_attribute(
    q: str, wh: str, families: Mapping[str, Iterable[str]], spans: Sequence[tuple[int, int, str]],
    doc: Any | None, nlp: Any | None,
) -> str | None:
    if not families:
        return None
    qlem = _content_lemmas(q, spans, doc, nlp)
    scores: dict[str, int] = {}
    for fam, labels in families.items():
        s = len(qlem & _label_lemmas(fam, labels, nlp))
        if s > 0:
            scores[fam] = s
    if not scores:
        # no lexical evidence at all: the closed-class wh-word "where" selects the movement family (never over a
        # family another content word of the question points to)
        return _LOCATION_FAMILY if wh == "where" and _LOCATION_FAMILY in families else None
    top = max(scores.values())
    best = [f for f, s in scores.items() if s == top]
    return best[0] if len(best) == 1 else None  # a tie is ambiguous: no attribute, every slot is a candidate


# --------------------------------------------------------------------------- operation


def _operation(q: str, scope: TimeScope) -> str:
    if _COUNT_RE.search(q):
        return "count"
    if _SUM_RE.search(q):
        return "sum"
    if _ALL_RE.search(q):
        return "list_all"
    if scope.kind in ("before", "history"):
        return "previous"
    if scope.kind in ("after", "at"):
        return "at"
    return "current"


def parse_question(
    query_text: str,
    node_names: Iterable[str],
    attribute_families: Mapping[str, Iterable[str]] | None,
    time_scope: TimeScope | None = None,
    nlp: Any = None,
    anchor_names: Iterable[str] | None = None,
) -> TypedQuery | None:
    """Typed query of a question, or ``None`` when no store entity can be identified in it.

    ``node_names``: the entity candidates (the store's nodes that occur as a subject; ``anchor_names``: every node name, for
    the anchor lookup, default ``node_names``). ``attribute_families``: slot family -> its raw labels in the store.
    ``time_scope``: RB2's (resolved) scope; ``None`` parses the question's own. ``nlp``: a spaCy pipeline; ``None`` the
    process-wide lazy singleton; ``False`` forces the rule parse (no dependency parse)."""
    q = query_text or ""
    if not q.strip():
        return None
    scope = time_scope if time_scope is not None else parse_time_scope(q)
    names = [n for n in dict.fromkeys(node_names) if n]
    pipe = None if nlp is False else (nlp if nlp is not None else _default_nlp())
    doc = _doc(pipe, q) if pipe is not None else None
    anchor = match_anchor(scope, list(anchor_names) if anchor_names is not None else names) if scope.kind in ("before", "after") else None
    region = (0, len(q))
    if scope.kind in ("before", "after") and scope.operator:
        m = re.search(rf"\b{re.escape(scope.operator)}\b", q, re.IGNORECASE)
        if m is not None:
            if q[: m.start()].strip():
                region = (0, m.start())  # the asked entity is the subject part, not the anchor's
            else:  # fronted anchor ("Before Y, where was X?"): the entity is read after the anchor clause
                comma = q.find(",", m.end())
                region = (comma + 1, len(q)) if comma >= 0 else (m.end(), len(q))
    spans = _name_spans(q, list(dict.fromkeys([*names, *(anchor_names or [])])))
    entity = _pick_entity(q, region, spans, {n.strip().lower() for n in names}, anchor, doc)
    if entity is None:
        return None
    wm = _WH_RE.search(q)
    wh = re.sub(r"\s+", " ", wm.group(1).lower()) if wm else ""
    attr = _pick_attribute(q, wh, attribute_families or {}, spans, doc, pipe)
    skip = [s for s in spans if s[2] == entity or (anchor is not None and s[2] == anchor)]
    terms = frozenset(_stem(t) for t in _content_lemmas(q, skip, doc, pipe))
    return TypedQuery(
        entity=entity, operation=_operation(q, scope), attribute=attr, time_scope=scope, wh=wh, terms=terms,
        held=bool(_HELD_RE.search(q)),
        source="spacy" if doc is not None else "rules",
    )


# --------------------------------------------------------------------------- answer


MAX_SENTENCE_CHARS = 200


def _word_in(needle: str, hay: str) -> bool:
    n = needle.strip().lower()
    return bool(n) and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", hay.lower()) is not None


def _fact_sentence(text: str, subject: str, value: str) -> str:
    """The shortest sentence of the provenance text that names the subject AND the value (word-bounded, any case),
    capped at ``MAX_SENTENCE_CHARS``; ``""`` when no sentence does (a stored chunk can be a long unrelated passage)."""
    from src.retrieval.cooc_edges import split_sentences

    hits = [" ".join(x.split()) for x in split_sentences(str(text or "")) if _word_in(subject, x) and _word_in(value, x)]
    if not hits:
        return ""
    best = min(hits, key=len)
    return best if len(best) <= MAX_SENTENCE_CHARS else best[: MAX_SENTENCE_CHARS - 3].rstrip() + "..."


def _sentence(ev: Any, prov: Mapping[int, Any] | None, subject: str, label: str) -> str:
    edge = getattr(ev, "edge", None)
    pid = getattr(edge, "provenance_id", None)
    value = getattr(ev, "value", "")
    if prov and pid is not None and pid in prov:
        hit = _fact_sentence(getattr(prov[pid], "verbatim_text", ""), subject, value)
        if hit:
            return hit
    return f"{subject} {label}: {value} (recorded from time {getattr(ev, 't_start', '?')})"


def _ledger_sign(pred_canon: str, qty: float) -> float:
    if pred_canon in LEDGER_SUB_PREDICATES:
        return -abs(qty)
    return qty


def _stem(word: str) -> str:
    """Plural-insensitive comparison key (structural: a trailing plural 's' is dropped)."""
    w = word.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _entry_terms(obj: str, unit: str) -> set[str]:
    return {_stem(w) for w in _WORD_RE.findall(f"{obj} {unit}".lower()) if w not in _CLOSED}


def _scoped_ledger(scope: TimeScope, led: list[tuple[str, str, HyperEdgeRecord]]) -> list[tuple[str, str, HyperEdgeRecord]] | None:
    """Ledger entries inside the question's time scope; ``None`` when a scope was asked but did not resolve."""
    if scope.kind in ("before", "after", "at"):
        if not scope.active:
            return None
        t = int(scope.t_q)  # type: ignore[arg-type]
        if scope.kind == "before":
            return [x for x in led if x[2].t_start < t]
        if scope.kind == "after":
            return [x for x in led if x[2].t_start > t]
        return [x for x in led if x[2].t_start <= t]
    return led


def _ledger_answer(
    tq: TypedQuery, led: list[tuple[str, str, HyperEdgeRecord]], prov: Mapping[int, Any] | None
) -> QueryAnswer | None:
    """count / sum over the ledger edges of the asked object (or unit) only: the question's content terms must match the
    object / unit of the edges. A sum without any matching term needs ONE (object, unit) group; mixed units never add."""
    led = _scoped_ledger(tq.time_scope, led)  # type: ignore[assignment]
    if not led:
        return None
    matched = [x for x in led if tq.terms & _entry_terms(x[1], x[2].quantity_unit)]
    if matched:
        group = matched
    elif tq.operation == "sum":
        keys = {(_stem(x[1]), x[2].quantity_unit.lower()) for x in led}
        if len(keys) != 1:
            return None
        group = led
    else:
        return None
    units = {x[2].quantity_unit.lower() for x in group}
    if len(units) > 1:
        return None
    from src.ingestion.ontology import normalize_predicate

    # direction: the question's verb names the operation (its lemma is a word of the edges' predicate: "deposit",
    # "withdraw"): add |quantity| of those edges only. Otherwise only a net-holding question (have / has / had) is
    # answerable (signed total); any other direction is not decidable here: no answer.
    by_verb = [x for x in group if tq.terms & {_stem(w) for w in re.split(r"[_\s\-]+", x[2].predicate.lower())}]
    if by_verb:
        group = by_verb
        total = sum(abs(float(x[2].quantity_val or 0.0)) for x in group)
    elif tq.held:
        total = sum(_ledger_sign(normalize_predicate(x[2].predicate)[0], float(x[2].quantity_val or 0.0)) for x in group)
    else:
        return None
    unit = next((x[2].quantity_unit for x in group if x[2].quantity_unit), "")
    val = f"{total:g}" + (f" {unit}" if unit and tq.operation == "sum" else "")
    return QueryAnswer(tq.operation, [val], "ledger", _dedup(_edge_sentence(x[2], prov, x[0], x[1]) for x in group),
                       [x[2] for x in group])


def answer_query(
    tq: TypedQuery,
    slots: Sequence[StateSlot],
    ledger: Sequence[tuple[str, str, HyperEdgeRecord]] = (),
    prov: Mapping[int, Any] | None = None,
) -> QueryAnswer | None:
    """The value the typed query asks for, with its provenance sentences; ``None`` when the slots do not answer it.

    ``ledger``: ``(subject name, object name, edge)`` of the quantity-bearing ledger edges (count / sum): only edges of
    the asked object / unit, with true polarity, inside the time scope, are added. A state question without an explicit
    attribute match answers only as a state operation (previous / at) with a resolved scope (or an unanchored history
    question); never as a plain "current" / "all" (the caller keeps today's derivation for those)."""
    ent = norm_value(tq.entity)
    mine = [s for s in slots if norm_value(s.subject) == ent]
    if tq.attribute is not None:
        mine = [s for s in mine if s.attribute == tq.attribute]
    op, scope = tq.operation, tq.time_scope

    if op in ("count", "sum"):
        led = [x for x in ledger if norm_value(x[0]) == ent and x[2].polarity == EpistemicPolarity.TRUE]
        if tq.attribute is None:
            return _ledger_answer(tq, led, prov) if led else None
        if op == "sum" or not mine:
            return None
        if len(mine) != 1:
            return None
        s0 = mine[0]
        if any(getattr(e.edge, "quantity_val", None) is not None for e in s0.events):
            return None  # the edges carry quantities: "how many" asks an amount, which is the ledger's job, not a value count
        if s0.functional:  # a single-valued attribute: how many times it was set = the number of recorded events
            evs = list(s0.events)
            n = len(evs)
        else:  # a multi-valued attribute: how many distinct values it holds now
            evs = _values_now(s0)
            n = len({norm_value(e.value) for e in evs})
        if not evs:
            return None
        return QueryAnswer("count", [str(n)], s0.label(), _dedup(_sentence(e, prov, s0.subject, s0.label()) for e in evs), evs)

    if not mine:
        return None
    explicit = tq.attribute is not None
    if not explicit and op in ("current", "list_all"):
        return None
    cand = [s for s in mine if s.functional or (explicit and op in ("current", "list_all"))]
    if not cand:
        return None
    if not explicit and len(cand) != 1:  # without an attribute, never mix the values of unrelated slots
        return None
    picked: list[tuple[StateSlot, StateEvent]] = []
    if op == "current":
        picked = [(s, e) for s in cand for e in _values_now(s)]
    elif op == "list_all":  # the full history: every value the slot ever held, oldest first
        picked = [(s, e) for s in cand for e in s.events]
    elif op in ("previous", "at"):
        if scope.active and scope.kind in ("before", "after", "at"):
            for s in cand:
                ev = s.scoped_value(scope.kind, int(scope.t_q), scope.anchor)  # type: ignore[arg-type]
                if ev is not None:
                    picked.append((s, ev))
        elif op == "previous" and scope.kind == "history" and not scope.anchor and explicit:
            picked = [(s, e) for s in cand if s.functional for e in s.events]  # full history, not just the last value
    if not picked:
        return None
    picked.sort(key=lambda se: (se[1].t_start, se[1].order))
    vals = list(dict.fromkeys(e.value for _, e in picked))
    hist: list[str] = []
    if op in ("previous", "at"):
        hist = list(dict.fromkeys(s.history_line() for s, _ in picked if s.superseded))
    return QueryAnswer(op, vals, picked[0][0].label(), _dedup(_sentence(e, prov, s.subject, s.label()) for s, e in picked),
                       [e for _, e in picked], hist)


def _values_now(s: StateSlot) -> list[StateEvent]:
    """The events holding now: the current event of a functional slot, every open event of any other slot."""
    if s.functional:
        return [s.current] if s.current is not None else []
    seen: dict[str, StateEvent] = {}
    for e in s.events:
        if e.active:
            seen.setdefault(norm_value(e.value), e)
    return list(seen.values())


def _edge_sentence(e: HyperEdgeRecord, prov: Mapping[int, Any] | None, subject: str, obj: str = "") -> str:
    if prov and e.provenance_id in prov and obj:
        hit = _fact_sentence(getattr(prov[e.provenance_id], "verbatim_text", ""), subject, obj)
        if hit:
            return hit
    unit = f" {e.quantity_unit}" if e.quantity_unit else ""
    return f"{subject} {e.predicate} {e.quantity_val:g}{unit}"


def _dedup(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))[:MAX_PROVENANCE]


def render_query_answer(tq: TypedQuery, ans: QueryAnswer) -> str:
    """Stream 1 derivation block of a QP-answered query: the asked value plus its provenance sentences."""
    sc = tq.time_scope
    lines = [
        QP_HEADER,
        f"{QP_OPERATION_MARKER} {tq.operation}",
        f"Entity: {tq.entity}",
    ]
    if ans.attribute:
        lines.append(f"Attribute: {ans.attribute}")
    if sc.active and tq.operation in ("previous", "at"):
        what = f"{sc.operator} {sc.anchor}".strip() if sc.operator else sc.kind
        lines.append(f"Asked time: {what} (not the current state)")
    lines.append(f"{QP_MARKER} {ans.value_text}")
    if ans.history:
        lines.append("Full history (context only):")
        lines.extend(f"- {h}" for h in ans.history)
    if ans.sentences:
        lines.append("Source evidence:")
        lines.extend(f"- {s}" for s in ans.sentences)
    return "\n".join(lines)
