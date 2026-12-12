"""RB1 bi-temporal facts: a rule-based event-time parser and the CPU annotation pass (plan08 S4).

``t_start`` / ``t_end`` stay the document-order clock. This module adds the *event* clock: ``t_valid_start`` /
``t_valid_end`` (epoch days, ``NULL`` = unknown / open) read from absolute dates, session dates and relative
expressions resolved against an anchor date. Pure rules, no LLM, no word lists beyond the calendar names (G14, G19).

Storage decision: epoch days (days since 1970-01-01, ``int``), ``t_valid_end`` exclusive. Before closure
``t_valid_end`` is ``NULL`` (the fact is open); the extent of the parsed expression is kept as ``t_valid_gran``
(``day`` / ``week`` / ``month`` / ``year``) so a coarse date ("in 2019") is not mistaken for a day.
"""

from __future__ import annotations

import calendar
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Iterable, Sequence

EPOCH = date(1970, 1, 1)

MONTH_NUMBERS: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10,
    "nov": 11, "dec": 12,
}
MONTH_ZERO_PADDED: dict[str, str] = {k: f"{v:02d}" for k, v in list(MONTH_NUMBERS.items())[:12]}  # full names only
_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

_MON = r"(?P<mon>" + "|".join(sorted(MONTH_NUMBERS, key=len, reverse=True)) + r")\.?"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?P<year>\d{4})"
_WDAY = r"(?P<wd>" + "|".join(_WEEKDAYS) + r")"
_UNIT = r"(?P<unit>day|week|month|year)s?"
_NUM = r"(?P<num>\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")"


@dataclass(frozen=True)
class EventInterval:
    """Event time ``[start, end)`` with its granularity and the rule that produced it."""

    start: date
    end: date
    granularity: str  # day | week | month | year
    rule: str = ""

    @property
    def start_days(self) -> int:
        return to_epoch_days(self.start)

    @property
    def end_days(self) -> int:
        return to_epoch_days(self.end)


def to_epoch_days(d: date) -> int:
    return (d - EPOCH).days


def from_epoch_days(n: int) -> date:
    return EPOCH + timedelta(days=int(n))


def _day(d: date, rule: str) -> EventInterval:
    return EventInterval(d, d + timedelta(days=1), "day", rule)


def _month(y: int, m: int, rule: str) -> EventInterval:
    last = calendar.monthrange(y, m)[1]
    return EventInterval(date(y, m, 1), date(y, m, last) + timedelta(days=1), "month", rule)


def _year(y: int, rule: str) -> EventInterval:
    return EventInterval(date(y, 1, 1), date(y + 1, 1, 1), "year", rule)


def _week(d: date, rule: str) -> EventInterval:
    mon = d - timedelta(days=d.weekday())
    return EventInterval(mon, mon + timedelta(days=7), "week", rule)


def _shift_month(y: int, m: int, delta: int) -> tuple[int, int]:
    idx = y * 12 + (m - 1) + delta
    return idx // 12, idx % 12 + 1


def _month_token_ok(token: str) -> bool:
    # month words are ordinary words too ("may", "mar", "dec"): only the capitalised spelling counts as a month
    return token[:1].isupper()


# closed-class words that may follow a year without making it a quantity ("in 2019 we moved")
_AFTER_YEAR = frozenset(
    "and or but nor so yet when while as at on to through until till before after since by from with the a an "
    "he she it we they i you who which that then there this these those was were is are had has have".split()
)


def _year_is_quantity(text: str, end: int) -> bool:
    """A 4-digit number followed by a lowercase open-class word ("2000 steps") is a quantity, not a year."""
    m = re.match(r"\s+([A-Za-z]+)", text[end:])
    if m is None:
        return False
    w = m.group(1)
    return w[:1].islower() and w.lower() not in _AFTER_YEAR and w.lower() not in MONTH_NUMBERS


_ANCHOR_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")


def parse_anchor_date(text: str | None) -> date | None:
    """Anchor (session / turn) date from strings such as ``2023/05/20 (Sat) 02:21`` or ``2023-05-20``."""
    if not text:
        return None
    m = _ANCHOR_RE.search(str(text))
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    iv = parse_event_time(str(text), None)
    return iv.start if iv is not None and iv.granularity == "day" else None


def _absolute_candidates(text: str) -> list[tuple[int, int, EventInterval]]:
    out: list[tuple[int, int, EventInterval]] = []

    def add(m: re.Match[str], iv: EventInterval | None) -> None:
        if iv is not None:
            out.append((m.start(), m.end(), iv))

    def safe(fn: Callable[[], EventInterval]) -> EventInterval | None:
        try:
            return fn()
        except ValueError:
            return None

    for m in re.finditer(r"(?<![\d/-])(\d{4})[-/](\d{2})[-/](\d{2})(?![\d])", text):
        add(m, safe(lambda: _day(date(int(m.group(1)), int(m.group(2)), int(m.group(3))), "iso_day")))
    for m in re.finditer(r"(?<![\d/-])(\d{4})-(\d{2})(?![\d-])", text):
        add(m, safe(lambda: _month(int(m.group(1)), int(m.group(2)), "iso_month")) if 1 <= int(m.group(2)) <= 12 else None)
    for m in re.finditer(rf"\b{_MON}\s+{_DAY}\s*,?\s+{_YEAR}\b", text, re.IGNORECASE):
        if _month_token_ok(m.group("mon")):
            add(m, safe(lambda: _day(date(int(m.group("year")), MONTH_NUMBERS[m.group("mon").lower()], int(m.group("day"))), "month_day_year")))
    for m in re.finditer(rf"\b{_DAY}\s+(?:of\s+)?{_MON}\s*,?\s+{_YEAR}\b", text, re.IGNORECASE):
        if _month_token_ok(m.group("mon")):
            add(m, safe(lambda: _day(date(int(m.group("year")), MONTH_NUMBERS[m.group("mon").lower()], int(m.group("day"))), "day_month_year")))
    for m in re.finditer(rf"\b{_MON}\s*,?\s+{_YEAR}\b", text, re.IGNORECASE):
        if _month_token_ok(m.group("mon")):
            add(m, safe(lambda: _month(int(m.group("year")), MONTH_NUMBERS[m.group("mon").lower()], "month_year")))
    for m in re.finditer(
        r"\b(?:in|since|during|from|until|by|circa|c\.)\s+(?P<year>1[5-9]\d\d|20\d\d)\b", text, re.IGNORECASE
    ):
        if not _year_is_quantity(text, m.end()):
            add(m, safe(lambda: _year(int(m.group("year")), "year")))
    for m in re.finditer(r"\bthe\s+year\s+(?P<year>1[5-9]\d\d|20\d\d)\b", text, re.IGNORECASE):
        add(m, safe(lambda: _year(int(m.group("year")), "year")))
    stripped = text.strip().strip(".,;")
    if re.fullmatch(r"(?:1[5-9]|20)\d\d", stripped):
        m = re.search(r"\d{4}", text)
        if m:
            add(m, _year(int(m.group(0)), "year"))
    return out


def _relative_candidates(text: str, anchor: date) -> list[tuple[int, int, EventInterval]]:
    out: list[tuple[int, int, EventInterval]] = []

    def add(m: re.Match[str], iv: EventInterval | None) -> None:
        if iv is not None:
            out.append((m.start(), m.end(), iv))

    for m in re.finditer(r"\bthe day before yesterday\b", text, re.IGNORECASE):
        add(m, _day(anchor - timedelta(days=2), "rel_day"))
    for m in re.finditer(r"\bthe day after tomorrow\b", text, re.IGNORECASE):
        add(m, _day(anchor + timedelta(days=2), "rel_day"))
    for m in re.finditer(r"\b(?:yesterday|last night)\b", text, re.IGNORECASE):
        add(m, _day(anchor - timedelta(days=1), "rel_day"))
    for m in re.finditer(r"\btomorrow\b", text, re.IGNORECASE):
        add(m, _day(anchor + timedelta(days=1), "rel_day"))
    for m in re.finditer(
        r"\b(?:today|tonight|earlier today|this (?:morning|afternoon|evening))\b", text, re.IGNORECASE
    ):
        add(m, _day(anchor, "rel_day"))

    def shifted(sign: int, n: int, unit: str, rule: str) -> EventInterval | None:
        unit = unit.lower()
        try:
            if unit == "day":
                return _day(anchor + timedelta(days=sign * n), rule)
            if unit == "week":
                return _week(anchor + timedelta(days=7 * sign * n), rule)
            if unit == "month":
                y, mo = _shift_month(anchor.year, anchor.month, sign * n)
                return _month(y, mo, rule)
            return _year(anchor.year + sign * n, rule)
        except (ValueError, OverflowError):
            return None

    def number(tok: str) -> int:
        t = tok.lower()
        return int(t) if t.isdigit() else _NUMBER_WORDS[t]

    for m in re.finditer(rf"\b{_NUM}\s+{_UNIT}\s+ago\b", text, re.IGNORECASE):
        add(m, shifted(-1, number(m.group("num")), m.group("unit"), "rel_ago"))
    for m in re.finditer(rf"\bin\s+{_NUM}\s+{_UNIT}(?:'?\s*time)?\b", text, re.IGNORECASE):
        add(m, shifted(+1, number(m.group("num")), m.group("unit"), "rel_in"))
    for m in re.finditer(rf"\b(?P<dir>last|previous|next|this|coming|past)\s+{_UNIT}\b", text, re.IGNORECASE):
        d = m.group("dir").lower()
        sign = -1 if d in ("last", "previous", "past") else (1 if d in ("next", "coming") else 0)
        add(m, shifted(sign, 1 if sign else 0, m.group("unit"), "rel_unit"))
    for m in re.finditer(rf"\b(?P<dir>last|next|this)\s+{_WDAY}\b", text, re.IGNORECASE):
        wd = _WEEKDAYS[m.group("wd").lower()]
        d = m.group("dir").lower()
        if d == "last":
            delta = -(((anchor.weekday() - wd) % 7) or 7)
        elif d == "next":
            delta = ((wd - anchor.weekday()) % 7) or 7
        else:
            delta = (wd - anchor.weekday()) % 7
        add(m, _day(anchor + timedelta(days=delta), "rel_weekday"))
    for m in re.finditer(rf"\b(?P<dir>last|next|this|in|during|since)\s+{_MON}\b(?!\s*,?\s*(?:\d{{1,2}}\b|\d{{4}}))", text, re.IGNORECASE):
        if not _month_token_ok(m.group("mon")):
            continue
        mo = MONTH_NUMBERS[m.group("mon").lower()]
        d = m.group("dir").lower()
        cur = anchor.year * 12 + anchor.month - 1
        tgt = anchor.year * 12 + mo - 1
        if d == "next":
            idx = tgt if tgt > cur else tgt + 12
        elif d == "this":
            idx = tgt
        else:  # last / in / during / since: most recent such month (last: strictly before the anchor month)
            idx = tgt if tgt < cur else tgt - 12
            if d != "last" and tgt == cur:
                idx = cur
        add(m, _month(idx // 12, idx % 12 + 1, "rel_month"))
    for m in re.finditer(rf"\b(?:on\s+)?{_MON}\s+{_DAY}\b(?!\s*,?\s*\d{{4}})", text, re.IGNORECASE):
        if not _month_token_ok(m.group("mon")):
            continue
        out.extend(_month_day_no_year(m, anchor, MONTH_NUMBERS[m.group("mon").lower()], int(m.group("day"))))
    for m in re.finditer(rf"\b{_DAY}\s+(?:of\s+)?{_MON}\b(?!\s*,?\s*\d{{4}})", text, re.IGNORECASE):
        if not _month_token_ok(m.group("mon")):
            continue
        out.extend(_month_day_no_year(m, anchor, MONTH_NUMBERS[m.group("mon").lower()], int(m.group("day"))))
    return out


def _month_day_no_year(m: re.Match[str], anchor: date, mo: int, dd: int) -> list[tuple[int, int, EventInterval]]:
    for y in (anchor.year, anchor.year - 1):
        try:
            d = date(y, mo, dd)
        except ValueError:
            return []
        if d <= anchor:
            return [(m.start(), m.end(), _day(d, "rel_month_day"))]
    return []


def parse_event_time(text: str | None, anchor: date | None = None) -> EventInterval | None:
    """Parse the first temporal expression in ``text``.

    Absolute dates need no anchor; relative expressions are resolved against ``anchor`` (without one they give
    ``None``). Returns ``None`` when nothing parseable is found.
    """
    if not text:
        return None
    s = str(text)
    cands = _absolute_candidates(s)
    if anchor is not None:
        cands += _relative_candidates(s, anchor)
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    return cands[0][2]


def normalise_qualifier(qualifier: str | None, anchor: date | None = None) -> EventInterval | None:
    """Event time of a ``t_qualifier`` string (``YYYY``, ``YYYY-MM``, ``YYYY-MM-DD`` or any parseable date text)."""
    q = (qualifier or "").strip()
    if not q:
        return None
    if re.fullmatch(r"\d{4}", q):
        return _year(int(q), "qualifier_year")
    return parse_event_time(q, anchor)


def qualifiers_differ(a: str | None, b: str | None) -> bool:
    """True when two qualifier strings denote different event times (string compare if either is unparseable)."""
    ia, ib = normalise_qualifier(a), normalise_qualifier(b)
    if ia is not None and ib is not None:
        return (ia.start, ia.end) != (ib.start, ib.end)
    return (a or "").strip().lower() != (b or "").strip().lower()


# --------------------------------------------------------------------------------------------------------------
# edge accessors (event times travel on ``HyperEdgeRecord.qualifiers``)
# --------------------------------------------------------------------------------------------------------------

K_START, K_END, K_GRAN = "t_valid_start", "t_valid_end", "t_valid_gran"


def edge_valid_start(edge: Any) -> int | None:
    return (getattr(edge, "qualifiers", None) or {}).get(K_START)


def edge_valid_end(edge: Any) -> int | None:
    return (getattr(edge, "qualifiers", None) or {}).get(K_END)


def set_edge_valid(edge: Any, start: int | None, end: int | None, gran: str | None = None) -> None:
    q = edge.qualifiers
    for key, val in ((K_START, start), (K_END, end), (K_GRAN, gran)):
        if val is None:
            q.pop(key, None)
        else:
            q[key] = val


# --------------------------------------------------------------------------------------------------------------
# CPU annotation pass
# --------------------------------------------------------------------------------------------------------------

_DATE_HEADER_RE = re.compile(r"(?:^|\n)(?:Session )?Date: ([^\n]*)")


def session_anchor_ranges(context_text: str) -> list[tuple[int, int, date]]:
    """``[(start, end, date)]`` character ranges of dated session blocks in ``context_text.strip()``."""
    raw = str(context_text or "").strip()
    heads: list[tuple[int, date]] = []
    for m in _DATE_HEADER_RE.finditer(raw):
        d = parse_anchor_date(m.group(1))
        if d is None:
            continue
        pos = m.start() + (1 if m.group(0).startswith("\n") else 0)
        prev = raw[:pos].rstrip("\n")
        line_start = prev.rfind("\n") + 1
        if prev[line_start:].startswith("#"):  # the "### Session N:" line belongs to the block it titles
            pos = line_start
        heads.append((pos, d))
    if heads:
        heads[0] = (0, heads[0][1])
    out = []
    for i, (p, d) in enumerate(heads):
        out.append((p, heads[i + 1][0] if i + 1 < len(heads) else len(raw), d))
    return out


def anchor_from_ranges(ranges: Sequence[tuple[int, int, date]], char_pos: int) -> date | None:
    for s, e, d in ranges:
        if s <= char_pos < e:
            return d
    return None


def edge_sentence(text: str, names: Sequence[str]) -> str:
    """The sentence of ``text`` that mentions most of ``names`` (whole text when none does)."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(sents) <= 1 or not names:
        return text
    low = [n.lower() for n in names if n]
    best, best_score = text, 0
    for s in sents:
        sc = sum(1 for n in low if n in s.lower())
        if sc > best_score:
            best, best_score = s, sc
    return best


def derive_event_time(
    sentence: str, qualifier: str, anchor: date | None
) -> tuple[EventInterval, str] | None:
    """Event time of one fact and the source tier: sentence expression, then session anchor, then qualifier."""
    iv = parse_event_time(sentence, anchor)
    if iv is not None:
        return iv, "sentence"
    if anchor is not None:
        return _day(anchor, "session_date"), "session"
    iv = normalise_qualifier(qualifier)
    if iv is not None:
        return iv, "qualifier"
    return None


def apply_event_times(
    store: Any,
    *,
    anchor_for: Callable[[Any], date | None] | None = None,
    overwrite: bool = False,
) -> Counter:
    """Fill ``t_valid_start`` / ``t_valid_gran`` of every edge of ``store`` (must be a copy, never the source).

    ``anchor_for(provenance)`` gives the session date of an edge's provenance (``None`` = no anchor; the provenance
    text itself is scanned for a date header as a fallback). Returns counts: ``edges``, ``dated`` and one counter
    per source tier / rule (``src_<tier>``, ``rule_<rule>``).
    """
    store.ensure_event_time_schema()
    provs = store.get_all_provenance()
    nodes = store.get_all_nodes()
    counts: Counter = Counter()
    rows: list[tuple[int | None, int | None, str | None, int]] = []
    for e in store.get_all_edges():
        counts["edges"] += 1
        if not overwrite and edge_valid_start(e) is not None:
            counts["already_dated"] += 1
            continue
        prov = provs.get(e.provenance_id)
        text = prov.verbatim_text if prov is not None else ""
        anchor = anchor_for(prov) if (anchor_for is not None and prov is not None) else None
        if anchor is None and text:
            ranges = session_anchor_ranges(text)
            anchor = ranges[0][2] if ranges else None
        names = [nodes[c].name for cids in e.role_bindings.values() for c in cids if c in nodes]
        got = derive_event_time(edge_sentence(text, names), e.t_qualifier, anchor)
        if got is None:
            counts["undated"] += 1
            continue
        iv, tier = got
        counts["dated"] += 1
        counts[f"src_{tier}"] += 1
        counts[f"rule_{iv.rule}"] += 1
        rows.append((iv.start_days, None, iv.granularity, e.edge_id))
    store.update_hyperedge_valid_times_batch(rows)
    return counts


def make_anchor_resolver(docs_path: str | Path | None, doc_id_of_store: str) -> Callable[[Any], date | None] | None:
    """Session-date resolver for one store from a suite jsonl (``sample_id`` + ``context_text`` per line)."""
    if not docs_path:
        return None
    ranges: list[tuple[int, int, date]] = []
    with open(docs_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("sample_id")) == doc_id_of_store:
                ranges = session_anchor_ranges(str(row.get("context_text") or ""))
                break
    if not ranges:
        return None
    return lambda prov: anchor_from_ranges(ranges, int(prov.char_start))


def copy_store_readonly(src: str | Path, dst: str | Path, *, finalize: bool = True) -> Path:
    """Copy a SQLite store with the backup API (source opened read-only).

    ``finalize=False`` leaves the copy at ``<dst>.tmp`` (returned) so the caller can annotate it before the rename.
    """
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    s = sqlite3.connect(f"file:{src.resolve().as_posix()}?mode=ro", uri=True)
    try:
        d = sqlite3.connect(str(tmp))
        try:
            s.backup(d)
        finally:
            d.close()
    finally:
        s.close()
    if not finalize:
        return tmp
    tmp.replace(dst)
    return dst


def _store_is_annotated(path: Path) -> bool:
    try:
        c = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        try:
            return "t_valid_start" in {r[1] for r in c.execute("PRAGMA table_info(hyperedges)")}
        finally:
            c.close()
    except sqlite3.Error:
        return False


def annotate_store_copy(
    src: str | Path,
    dst: str | Path,
    *,
    docs_path: str | Path | None = None,
    resume: bool = True,
) -> Counter:
    """Copy ``src`` to ``dst`` and annotate the copy; an annotated ``dst`` is skipped when ``resume``.

    The annotation runs on ``<dst>.tmp`` and the rename comes last, so an interrupted run never leaves an
    unannotated ``dst``; a ``dst`` without the event-time columns counts as incomplete and is redone.
    """
    from src.core.graph_store import SQLiteHyperGraphStore

    dst = Path(dst)
    if Path(src).resolve() == dst.resolve():
        raise ValueError("refusing to annotate the source store in place")
    if resume and dst.exists() and _store_is_annotated(dst):
        return Counter({"skipped_existing": 1})
    tmp = copy_store_readonly(src, dst, finalize=False)
    store = SQLiteHyperGraphStore(tmp, delta_cache_path=":memory:")
    try:
        counts = apply_event_times(store, anchor_for=make_anchor_resolver(docs_path, Path(src).stem))
    finally:
        store.close()
    tmp.replace(dst)
    counts["stores"] += 1
    return counts


# --------------------------------------------------------------------------------------------------------------
# E15 sampler
# --------------------------------------------------------------------------------------------------------------


def sample_dated_edges(
    store_paths: Iterable[str | Path],
    n: int = 100,
    seed: int = 0,
    *,
    docs_path: str | Path | None = None,
    tiers: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic sample of dated edges as ``date_parse`` judge items (id, sentence, anchor, parsed interval).

    Stores are RB1-annotated copies; only edges with a ``t_valid_start`` are eligible. ``tiers`` (e.g. ``("sentence",)``)
    keeps only edges whose event time comes from that source tier of :func:`derive_event_time` (re-derived here the
    same way the apply pass derives it); ``None`` keeps every dated edge.
    """
    import random

    from src.core.graph_store import SQLiteHyperGraphStore

    pool: list[dict[str, Any]] = []
    for p in sorted(str(x) for x in store_paths):
        store = SQLiteHyperGraphStore(p, delta_cache_path=":memory:")
        try:
            if not store.has_event_time_schema():
                continue
            provs = store.get_all_provenance()
            nodes = store.get_all_nodes()
            resolver = make_anchor_resolver(docs_path, Path(p).stem)
            for e in store.get_all_edges():
                vs = edge_valid_start(e)
                prov = provs.get(e.provenance_id)
                if vs is None or prov is None:
                    continue
                names = [nodes[c].name for cids in e.role_bindings.values() for c in cids if c in nodes]
                sent = edge_sentence(prov.verbatim_text, names)
                anchor = resolver(prov) if resolver else None
                if anchor is None:
                    rs = session_anchor_ranges(prov.verbatim_text)
                    anchor = rs[0][2] if rs else None
                if tiers is not None:
                    got = derive_event_time(sent, e.t_qualifier or "", anchor)
                    if got is None or got[1] not in tiers:
                        continue
                gran = (e.qualifiers or {}).get(K_GRAN) or "day"
                start = from_epoch_days(vs)
                pool.append(
                    {
                        "id": f"{Path(p).stem}:{e.edge_id}",
                        "sentence": sent,
                        "anchor_date": anchor.isoformat() if anchor else "none",
                        "parsed": f"{start.isoformat()} ({gran})",
                    }
                )
        finally:
            store.close()
    rng = random.Random(seed)
    if len(pool) > n:
        pool = rng.sample(pool, n)
    return pool
