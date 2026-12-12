"""Benchmark-neutral structured session/question timestamp helpers (plan09 S.1, G14/G21/G37).

All helpers are gated strictly on structured sample metadata (``question_date`` / ``haystack_dates``)
and never inspect ``sample.suite`` or parse dates from free prose.
"""

from __future__ import annotations

import bisect
import re
from datetime import date as _date
from typing import Any, Sequence

_SESSION_HEADER_RE = re.compile(
    r"(?:^|\n)### Session (\d+):\nSession Date: ([^\n]*)\nSession Content:\n"
)

_PREFIXED_SESSION_HEADER_RE = re.compile(r"^### Session \d+:\nSession Date:")


def session_char_ranges(context_text: str) -> list[tuple[int, int, str, str]]:
    """Return ``[(start, end, session_num, date), ...]`` character ranges in ``context_text.strip()``."""
    raw = str(context_text or "").strip()
    if not raw:
        return []
    matches = list(_SESSION_HEADER_RE.finditer(raw))
    if not matches:
        return []
    starts = [m.start() + (1 if m.group(0).startswith("\n") else 0) for m in matches]
    out: list[tuple[int, int, str, str]] = []
    for i, m in enumerate(matches):
        end = starts[i + 1] if i + 1 < len(starts) else len(raw)
        out.append((starts[i], end, m.group(1), m.group(2).strip()))
    return out


def sample_question_date(sample: Any) -> str:
    """Return structured ``metadata['question_date']`` stripped, or ``""`` when absent."""
    meta = (sample.get("metadata") if isinstance(sample, dict) else getattr(sample, "metadata", None)) or {}
    return str(meta.get("question_date") or "").strip()


def sample_haystack_dates(sample: Any) -> list[str]:
    """Return non-empty strings from ``metadata['haystack_dates']`` when present as a list, else ``[]``."""
    meta = (sample.get("metadata") if isinstance(sample, dict) else getattr(sample, "metadata", None)) or {}
    raw = meta.get("haystack_dates")
    if not isinstance(raw, list):
        return []
    return [str(d).strip() for d in raw if str(d).strip()]


def has_structured_timestamps(sample: Any) -> bool:
    """Structured-metadata gate (G14/G21/G37): True iff ``question_date`` or ``haystack_dates`` is non-empty."""
    return bool(sample_question_date(sample)) or bool(sample_haystack_dates(sample))


def session_ranges_for_sample(sample: Any) -> list[tuple[int, int, str, str]]:
    """Return session char ranges for a metadata-timestamped sample (empty when gate is False)."""
    if not has_structured_timestamps(sample):
        return []
    ctx = sample.get("context_text", "") if isinstance(sample, dict) else getattr(sample, "context_text", "")
    ranges = session_char_ranges(ctx)
    if not ranges:
        return []
    h_dates = sample_haystack_dates(sample)
    if len(h_dates) == len(ranges):
        sorted_dates = sorted(h_dates)
        ranges = [
            (s_start, s_end, s_num, date or sorted_dates[idx])
            for idx, (s_start, s_end, s_num, date) in enumerate(ranges)
        ]
    return ranges


def date_for_span(
    c_start: int,
    ranges: Sequence[tuple[int, int, str, str]],
    c_end: int | None = None,
    starts: Sequence[int] | None = None,
) -> str:
    """Map a chunk/passage span ``(c_start, c_end)`` to its session date in ``O(log S)`` via ``bisect_right``."""
    if not ranges:
        return ""
    if starts is None:
        starts = [r[0] for r in ranges]
    idx = bisect.bisect_right(starts, c_start) - 1
    if idx >= 0:
        s_start, s_end, _, date = ranges[idx]
        if s_start <= c_start < s_end:
            return date
        return ""
    if c_end is None or c_end > ranges[0][0]:
        return ranges[0][3]
    return ""


def prefix_session_date(text: str, session_date: str) -> str:
    """Idempotently prepend ``Session Date: {session_date}\\n`` unless already prefixed or carrying a session header."""
    if not session_date:
        return text
    stripped = text.lstrip()
    if stripped.startswith("Session Date:") or _PREFIXED_SESSION_HEADER_RE.match(stripped):
        return text
    return f"Session Date: {session_date}\n{text}"


def chunk_session_dates(sample: Any, chunks_info: Sequence[tuple[int, int, str]]) -> dict[int, str]:
    """Map chunk index -> session date for ``ingester.chunk_text(sample.context_text)`` output."""
    ranges = session_ranges_for_sample(sample)
    if not ranges:
        return {}
    starts = [r[0] for r in ranges]
    if not chunks_info:
        d = date_for_span(0, ranges, c_end=None, starts=starts)
        return {0: d} if d else {}
    out: dict[int, str] = {}
    for idx, (c_start, c_end, _txt) in enumerate(chunks_info):
        d = date_for_span(int(c_start), ranges, c_end=int(c_end), starts=starts)
        if d:
            out[idx] = d
    return out


def format_question_line(query: str, question_date: str = "") -> str:
    """Format ``Question: {query}`` with optional ``Current Date: {question_date}\\n`` prefix (E-S1 (iii))."""
    if question_date:
        return f"Current Date: {question_date}\nQuestion: {query}"
    return f"Question: {query}"


_LEADING_DATE_RE = re.compile(r"^\s*(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})")
_EPOCH_ORDINAL = _date(1970, 1, 1).toordinal()


def metadata_date_to_epoch_days(s: str) -> int | None:
    """plan09 S.2: leading ``YYYY<sep>M<sep>D`` of a structured metadata date as days since 1970-01-01 (``None`` otherwise).

    Digits only: the weekday / time part, in any language, is ignored. An invalid calendar date gives ``None``."""
    m = _LEADING_DATE_RE.match(s or "")
    if not m:
        return None
    try:
        return _date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal() - _EPOCH_ORDINAL
    except ValueError:
        return None


def tx_days_by_edge(edges: Sequence[Any], provenance_by_id: Any, session_ranges: Sequence[Any] | None) -> dict[int, int]:
    """plan09 S.2: ``edge_id -> epoch day`` of the session holding the edge's provenance (absent when unmapped / unparsable)."""
    if not session_ranges:
        return {}
    starts = [r[0] for r in session_ranges]
    by_day: dict[tuple[int, int | None], int | None] = {}
    out: dict[int, int] = {}
    for e in edges:
        prov = provenance_by_id.get(e.provenance_id) if provenance_by_id is not None else None
        if prov is None:
            continue
        key = (int(prov.char_start), None if prov.char_end is None else int(prov.char_end))
        if key not in by_day:
            d = date_for_span(key[0], session_ranges, c_end=key[1], starts=starts)
            by_day[key] = metadata_date_to_epoch_days(d) if d else None
        day = by_day[key]
        if day is not None:
            out[e.edge_id] = day
    return out
