"""plan08 S5 RB2: ONE parse of a question's time scope, shared by derivation, critics and retrieval (lever ``RB2``).

``parse_time_scope(query)`` replaces the divergent temporal regexes (``metrics.query_asks_history``,
``wavefront_ppr.query_temporal_scope``, the entropy router's temporal cue, the Horn critic's point-in-time test) for a
question whose scope RESOLVES. Only structural cues take part: the temporal operators ("before" / "after" / "prior to" /
"until" / "since"), calendar tokens, relative-time phrases and a closed class of anteriority function words. No suite,
task or domain word (G14), no gold (G2).

``t_q`` is the one shared query time, on the memory's own clock (``t_start`` / ``t_end`` of the records): the latest
occurrence of the anchor entity ("before Y": Y) in the timeline of the asked entity. The asked entity is the subject of
the question (the text before the operator). A scope is *active* only when ``t_q`` resolved; an unresolved scope (a
calendar or relative scope, an anchor the memory never names, "which of the following", "my first name") changes NOTHING:
every consumer then behaves exactly as with the lever off. The retrieval boost is a soft multiplier (>= 1), never a mask.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import re
from typing import Any, Iterable, Sequence

from src.verification.functional_state import slots_from_events

# Soft retrieval boost (multiplied into the transition weight of an edge of the asked entity whose interval holds the
# start time of the selected state). One documented constant, chosen a priori (not tuned on any benchmark).
RB2_OVERLAP_BOOST = 1.5

_BEFORE_OPS = ("before", "prior to", "until", "till")
_OPERATOR_RE = re.compile(r"\b(before|prior to|until|till|after|since)\b", re.IGNORECASE)
_HISTORY_CUE_RE = re.compile(
    r"\b(?:previously|previous|formerly|former|earlier|earliest|originally|initially|first|once|ago|past|"
    r"afterwards|beforehand|used\s+to)\b",
    re.IGNORECASE,
)
_YEAR = r"(?:19|20)\d\d"
_YEAR_RE = re.compile(rf"\b{_YEAR}\b")
_NUMERIC_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_ALL_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
)
_UNAMBIGUOUS_MONTH = (
    "january|february|april|june|july|august|september|october|november|december|"
    "jan|feb|apr|jun|jul|aug|sept|sep|oct|nov|dec"
)
_MONTH_RE = re.compile(
    rf"\b(?:in|during|of)\s+(?:(?:{_UNAMBIGUOUS_MONTH}|may|march|mar)\b)|\b(?:{_UNAMBIGUOUS_MONTH})\b|"
    r"\b(?:may|march|mar)\s+\d|\d\s+(?:may|march|mar)\b",
    re.IGNORECASE,
)
# An anchor that STARTS with a month name, a year or a numeric date is a calendar anchor, never an entity.
_CALENDAR_ANCHOR_RE = re.compile(rf"^(?:(?:{_ALL_MONTHS})\b|{_YEAR}\b|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b)", re.IGNORECASE)
_RELATIVE_RE = re.compile(
    r"\b(?:last|past|previous|this|next)\s+(?:week|month|year|weekend|night)\b|\b(?:yesterday|recently|lately)\b",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_TRAIL_RE = re.compile(r"[\s?.!,;:]+$")
# Function words that never name an anchor entity ("after all", "since then").
_NOT_AN_ENTITY = frozenset({"all", "any", "this", "that", "these", "those", "then", "now", "it", "he", "she", "they", "i", "we", "you"})  # noqa: E501
MIN_NAME_CHARS = 3


@dataclass(frozen=True)
class TimeScope:
    """Parse of a question's time scope. ``kind``: current | history | at | before | after."""

    kind: str = "current"
    operator: str = ""  # the matched operator ("before", "prior to", ...); "" for a scope without one
    anchor: str = ""  # text after the operator ("kitchen"); "" without an operator
    subject_text: str = ""  # text the asked entity is read from: before the operator, else the whole question
    calendar: str = ""  # a year / month token of the question ("2024", "march"); "" if none
    relative: str = ""  # "last week" and the like; "" if none
    t_q: int | None = None  # resolved query time on the memory's clock (None = unresolved)
    subject: str = ""  # resolved asked entity (its timeline name); "" if only the edge fallback resolved t_q
    points: tuple[int, ...] = ()  # start times of the states selected for the asked entity (the boost's time points)
    t_now: int | None = None  # plan09 S.2 TT: epoch day of the structured question date (never parsed from text)

    @property
    def scoped(self) -> bool:
        """True iff the question is not a plain current-state question (parse only; says nothing about resolution)."""
        return self.kind != "current"

    @property
    def anchored(self) -> bool:
        """True iff the scope names an anchor entity ("before Y" / "after Y"), not a calendar or function word."""
        return self.kind in ("before", "after") and _anchor_key(self.anchor) != ""

    @property
    def active(self) -> bool:
        """True iff ``t_q`` resolved. Every RB2 consumer is gated on this: an unresolved scope changes nothing."""
        return self.t_q is not None and self.kind in ("before", "after", "at")

    def with_t_q(self, t_q: int | None) -> "TimeScope":
        return replace(self, t_q=t_q)


@lru_cache(maxsize=200_000)
def _norm(text: str) -> str:
    return _ARTICLE_RE.sub("", " ".join(str(text).lower().split())).strip()


def _anchor_key(anchor: str) -> str:
    """Normalised anchor entity name, ``""`` when the anchor is a calendar token, a function word or too short."""
    a = _norm(anchor)
    if len(a) < MIN_NAME_CHARS or a in _NOT_AN_ENTITY or _CALENDAR_ANCHOR_RE.match(a):
        return ""
    return a


def _clean_anchor(raw: str) -> str:
    a = _TRAIL_RE.sub("", raw.strip())
    a = re.split(r"[,;?]|\s(?:and|but|then)\s", a, maxsplit=1)[0]
    return _ARTICLE_RE.sub("", a.strip()).strip()


def parse_time_scope(query_text: str) -> TimeScope:
    """Rule-parse the time scope of a question (before / after / at / history / current)."""
    q = query_text or ""
    q_l = q.lower()
    cal = ""
    ym = _YEAR_RE.search(q_l) or _NUMERIC_DATE_RE.search(q_l)
    mm = _MONTH_RE.search(q_l)
    if ym:
        cal = ym.group(0)
    elif mm:
        cal = re.sub(r"^(?:in|during|of)\s+", "", mm.group(0))
    rel = _RELATIVE_RE.search(q_l)
    relative = rel.group(0) if rel else ""

    op = _OPERATOR_RE.search(q)
    if op:
        name = op.group(1).lower()
        anchor = _clean_anchor(q[op.end():])
        if not cal and _CALENDAR_ANCHOR_RE.match(anchor.lower()):
            cal = anchor.split()[0].lower()
        return TimeScope(
            kind="before" if name in _BEFORE_OPS else "after",
            operator=name,
            anchor=anchor,
            subject_text=q[: op.start()],
            calendar=cal,
            relative=relative,
        )
    if cal or relative:
        return TimeScope(kind="at", subject_text=q, calendar=cal, relative=relative)
    if _HISTORY_CUE_RE.search(q_l):
        return TimeScope(kind="history", subject_text=q)
    return TimeScope(kind="current", subject_text=q)


def pick_subject(scope: TimeScope, names: Iterable[str], stopwords: Iterable[str] = ()) -> str | None:
    """The asked entity: the longest name found in the question's subject part (before the temporal operator), so that
    "Where was X before Y?" picks X even when Y is the longer name. ``None`` when no name occurs there (the caller keeps
    today's whole-question rule)."""
    stop = {s.lower() for s in stopwords}
    seg = (scope.subject_text or "").lower()
    best: str | None = None
    for n in names:
        n_l = n.strip().lower()
        if len(n_l) < 2 or n_l in stop:
            continue
        if re.search(rf"\b{re.escape(n_l)}\b", seg) and (best is None or len(n_l) > len(best.strip())):
            best = n
    return best


def names_match(anchor: str, name: str) -> bool:
    """The anchor text names this entity / value: equal after lower-casing and article stripping. Anchors shorter than
    ``MIN_NAME_CHARS``, function words and calendar tokens never match."""
    key = _anchor_key(anchor)
    return bool(key) and _norm(name) == key


def _matching_cids(key: str, nodes_by_cid: dict[bytes, Any]) -> set[bytes]:
    return {cid for cid, n in nodes_by_cid.items() if _norm(n.name) == key}


_WORD_RE = re.compile(r"\w+(?:[-']\w+)*")


def match_anchor(scope: TimeScope, names: Iterable[str]) -> str | None:
    """The known name the anchor refers to. The whole anchor equals a name; else a PHRASE anchor ("moving to Berlin")
    refers to the longest name that is a whole-word span of it. Names under ``MIN_NAME_CHARS``, function words and
    calendar tokens never match. Structural only (token spans against the memory's own names, no word list)."""
    key = _anchor_key(scope.anchor) if scope.kind in ("before", "after") else ""
    if not key:
        return None
    known: dict[str, str] = {}
    for n in names:
        nn = _norm(n)
        if len(nn) >= MIN_NAME_CHARS and nn not in _NOT_AN_ENTITY and not _CALENDAR_ANCHOR_RE.match(nn):
            known.setdefault(nn, n)
    if key in known:
        return known[key]
    toks = _WORD_RE.findall(key)
    for width in range(len(toks) - 1, 0, -1):  # longest span first (the full-anchor case was handled above)
        for i in range(len(toks) - width + 1):
            span = " ".join(toks[i : i + width])
            if span in known:
                return known[span]
    return None


def _t_q_in_events(scope: TimeScope, events: Sequence[dict[str, Any]]) -> tuple[int, str] | None:
    name = match_anchor(scope, {str(ev.get("target", "")) for ev in events})
    if name is None:
        return None
    key = _norm(name)
    ts = [int(ev["t_start"]) for ev in events if _norm(str(ev.get("target", ""))) == key]
    return (max(ts), name) if ts else None


def resolve_t_q_from_events(scope: TimeScope, events: Sequence[dict[str, Any]]) -> int | None:
    """``t_q`` over timeline dicts (``target`` / ``t_start``): the latest occurrence of the anchor among the events."""
    hit = _t_q_in_events(scope, events)
    return hit[0] if hit else None


def _t_q_in_edges(scope: TimeScope, edges: Sequence[Any], nodes_by_cid: dict[bytes, Any]) -> tuple[int, str] | None:
    name = match_anchor(scope, (n.name for n in nodes_by_cid.values()))
    if name is None:
        return None
    cids = _matching_cids(_norm(name), nodes_by_cid)
    ts = [e.t_start for e in edges if any(c in cids for c in e.all_entity_cids())]
    return (max(ts), name) if ts else None


def resolve_t_q_from_edges(scope: TimeScope, edges: Sequence[Any], nodes_by_cid: dict[bytes, Any]) -> int | None:
    """``t_q`` over hyperedge records: the latest ``t_start`` of an edge that has the anchor entity in any role."""
    hit = _t_q_in_edges(scope, edges, nodes_by_cid)
    return hit[0] if hit else None


def resolve_time_scope(
    scope: TimeScope,
    timelines: dict[str, list[dict[str, Any]]],
    edges: Sequence[Any],
    nodes_by_cid: dict[bytes, Any],
    stopwords: Iterable[str] = (),
) -> TimeScope:
    """The ONE resolution of a query's time scope (computed once per query, before retrieval).

    ``before`` / ``after`` with an entity anchor: the asked entity's own timeline first (the subject part of the question;
    ``t_q`` = latest anchor occurrence there, ``points`` = start times of the states the scope selects); the edge-level
    anchor lookup only when the asked entity has no such timeline. Anything else stays unresolved (``active`` is False)."""
    if not scope.anchored:
        return scope
    subject = pick_subject(scope, timelines.keys(), stopwords)
    if subject is not None:
        hit = _t_q_in_events(scope, timelines[subject])
        if hit is not None:
            t_q, name = hit
            pts: list[int] = []
            for slot in slots_from_events(subject, timelines[subject]):
                if not slot.functional:
                    continue
                ev = slot.scoped_value(scope.kind, t_q, name)
                if ev is not None:
                    pts.append(ev.t_start)
            # the anchor becomes the matched name (a phrase anchor "moving to Berlin" -> "Berlin") for every consumer
            return replace(scope, anchor=name, t_q=t_q, subject=subject, points=tuple(sorted(set(pts))))
    hit_e = _t_q_in_edges(scope, edges, nodes_by_cid)
    return replace(scope, anchor=hit_e[1], t_q=hit_e[0]) if hit_e else scope


def edge_overlap_boost(scope: TimeScope, edges: Sequence[Any], nodes_by_cid: dict[bytes, Any]) -> list[float] | None:
    """Per edge: ``RB2_OVERLAP_BOOST`` when the edge involves the asked entity and its interval ``[t_start, t_end)`` holds
    the start time of a state the scope selected, else 1.0. Multiplier only (>= 1): never a zero weight. ``None`` when
    the scope is inactive or selected no state (nothing to boost)."""
    if not scope.active or not scope.points or not scope.subject:
        return None
    cids = _matching_cids(_norm(scope.subject), nodes_by_cid)
    if not cids:
        return None
    pts = scope.points
    return [
        RB2_OVERLAP_BOOST
        if any(c in cids for c in e.all_entity_cids()) and any(e.t_start <= p < e.t_end for p in pts)
        else 1.0
        for e in edges
    ]
