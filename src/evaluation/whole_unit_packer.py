"""Language-neutral discourse-unit boundary resolution for whole-unit packing (plan09 S.5).

Uses ONLY structural punctuation, newlines, and Unicode properties (G33: zero natural-language
word lists, zero script-specific character classes, zero benchmark vocabulary).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import re

# Structural blank-line-separated speaker/turn label prefix (never matches markdown "### " headers).
TURN_HEADER_RE = re.compile(r"(?:^|\n\n)(?!### )([^\n:]{1,40}:[ \t]+)")
# Markdown section header boundary that turns must never cross.
SECTION_HEADER_RE = re.compile(r"(?:^|\n)### [^\n]*(?:\n+|$)")
# Paragraph break for prose documents.
_PARAGRAPH_SEP_RE = re.compile(r"\n\n+")
# Language-neutral sentence boundary: Latin/generic terminal punctuation + horizontal whitespace,
# CJK terminal punctuation (with optional closing quote/bracket and optional whitespace), or newlines.
_SENT_BOUNDARY_RE = re.compile(
    r"(?:[.!?]+[\"')\]]*[ \t]+)|(?:[\u3002\uff01\uff1f]+[\u300d\u300f\uff09\u3011\"'\]]*[ \t]*)|(?:\n+[ \t]*)"
)


def _is_short_abbreviation(word: str) -> bool:
    """Initial or short title-cased abbreviation whose trailing '.' is not a sentence end."""
    return word.isalpha() and (len(word) == 1 or (len(word) <= 3 and word[0].isupper() and word[1:].islower()))


def _append_trimmed_span(text: str, start: int, end: int, out: list[tuple[int, int]], offset: int = 0) -> None:
    seg = text[start:end]
    lead = len(seg) - len(seg.lstrip())
    stripped = seg.strip()
    if stripped:
        a = offset + start + lead
        out.append((a, a + len(stripped)))


def split_sentence_spans_multilingual(text: str, *, base_offset: int = 0) -> list[tuple[int, int]]:
    """Return non-empty, whitespace-trimmed sentence spans ``(start, end)`` in ``text``.

    Extends ``coverage_packer.split_sentence_spans`` with CJK terminal punctuation
    (``\u3002``, ``\uff01``, ``\uff1f``) without any language-specific word lists.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)
    for m in _SENT_BOUNDARY_RE.finditer(text):
        end = m.end()
        if end >= n:
            continue
        sep = m.group(0)
        first_ch = text[m.start()]
        if "\n" not in sep and first_ch in ".!?":
            if text[end].islower():
                continue
            words = text[start : m.start() + 1].rstrip(".!?\"')]").split()
            if first_ch == "." and words and _is_short_abbreviation(words[-1]):
                continue
        _append_trimmed_span(text, start, end, spans, offset=base_offset)
        start = end
    _append_trimmed_span(text, start, n, spans, offset=base_offset)
    return spans


def is_dialogue_structured(text: str) -> bool:
    """True iff ``text`` contains at least 2 structural turn-header prefixes."""
    if not text:
        return False
    count = 0
    for sec_start, sec_end in _section_spans(text):
        for _ in TURN_HEADER_RE.finditer(text[sec_start:sec_end]):
            count += 1
            if count >= 2:
                return True
    return False


def _section_spans(text: str) -> list[tuple[int, int]]:
    """Partition ``text`` into body spans between ``### `` section headers."""
    n = len(text)
    if n == 0:
        return []
    out: list[tuple[int, int]] = []
    cursor = 0
    for m in SECTION_HEADER_RE.finditer(text):
        if m.start() > cursor:
            out.append((cursor, m.start()))
        cursor = m.end()
    if cursor < n:
        out.append((cursor, n))
    return out


def _extract_dialogue_turns(text: str) -> list[tuple[int, int, int]]:
    """Return ``(start, end, section_idx)`` for every dialogue turn in ``text``."""
    sections = _section_spans(text)
    turns: list[tuple[int, int, int]] = []
    for sec_idx, (sec_start, sec_end) in enumerate(sections):
        sec_text = text[sec_start:sec_end]
        starts = [sec_start + m.start(1) for m in TURN_HEADER_RE.finditer(sec_text)]
        if not starts:
            continue
        for i, t_start in enumerate(starts):
            raw_end = starts[i + 1] if i + 1 < len(starts) else sec_end
            t_end = raw_end
            while t_end > t_start and text[t_end - 1].isspace():
                t_end -= 1
            if t_end > t_start:
                turns.append((t_start, t_end, sec_idx))
    return turns


def _extract_prose_units(text: str) -> list[tuple[int, int, int]]:
    """Return ``(sent_start, sent_end, para_idx)`` for every sentence within each ``\\n\\n`` paragraph."""
    n = len(text)
    if n == 0:
        return []
    paras: list[tuple[int, int]] = []
    cursor = 0
    for m in _PARAGRAPH_SEP_RE.finditer(text):
        if m.start() > cursor:
            paras.append((cursor, m.start()))
        cursor = m.end()
    if cursor < n:
        paras.append((cursor, n))
    units: list[tuple[int, int, int]] = []
    for para_idx, (p_start, p_end) in enumerate(paras):
        for s_start, s_end in split_sentence_spans_multilingual(text[p_start:p_end], base_offset=p_start):
            units.append((s_start, s_end, para_idx))
    return units


@dataclass(slots=True)
class DiscourseUnitIndex:
    """Pre-indexed discourse units (dialogue turns or paragraph sentences) for O(log U) span resolution."""

    source_text: str
    is_dialogue: bool
    units: list[tuple[int, int, int]]  # sorted non-overlapping (start, end, group_id)
    starts: list[int]

    def resolve(
        self,
        frag_start: int | None,
        frag_end: int | None,
        fallback_text: str,
    ) -> tuple[tuple[int, int] | None, str]:
        """Expand ``[frag_start, frag_end)`` to its enclosing discourse unit(s).

        Returns ``(canonical_span, unit_text)``. When ``source_text`` is empty (corpus suites),
        returns ``(None, fallback_text)`` unchanged.
        """
        src = self.source_text
        if not src:
            return None, fallback_text
        n = len(src)
        if frag_start is None or frag_end is None:
            if fallback_text:
                pos = src.find(fallback_text)
                if pos >= 0:
                    frag_start = pos
                    frag_end = pos + len(fallback_text)
            if frag_start is None or frag_end is None:
                return None, fallback_text
        fs = max(0, min(int(frag_start), n))
        fe = max(fs, min(int(frag_end), n))
        if fs == fe or not self.units:
            return (fs, fe), (src[fs:fe].strip() or fallback_text)

        # Find first unit that could overlap [fs, fe) via bisect on starts.
        idx = bisect_right(self.starts, fs)
        if idx > 0 and self.units[idx - 1][1] > fs:
            idx -= 1

        overlapping: list[tuple[int, int, int]] = []
        u_len = len(self.units)
        while idx < u_len and self.units[idx][0] < fe:
            u = self.units[idx]
            if u[1] > fs:
                overlapping.append(u)
            idx += 1

        if not overlapping:
            return (fs, fe), (src[fs:fe].strip() or fallback_text)

        # Keep strictly within one section (dialogue) or one paragraph (prose);
        # if the fragment crosses a boundary, pick the group with the majority of fragment chars.
        first_group = overlapping[0][2]
        if any(u[2] != first_group for u in overlapping):
            chars_by_group: dict[int, int] = {}
            for us, ue, gid in overlapping:
                chars_by_group[gid] = chars_by_group.get(gid, 0) + max(0, min(ue, fe) - max(us, fs))
            best_group = max(chars_by_group, key=lambda g: (chars_by_group[g], -g))
            overlapping = [u for u in overlapping if u[2] == best_group]

        u_start = overlapping[0][0]
        u_end = overlapping[-1][1]
        unit_text = src[u_start:u_end]
        if not unit_text.strip():
            return (fs, fe), fallback_text
        return (u_start, u_end), unit_text


def build_discourse_index(source_text: str) -> DiscourseUnitIndex:
    """Build a :class:`DiscourseUnitIndex` once per document in O(|S|) time."""
    src = source_text or ""
    if not src:
        return DiscourseUnitIndex(source_text="", is_dialogue=False, units=[], starts=[])
    dialogue = is_dialogue_structured(src)
    units = _extract_dialogue_turns(src) if dialogue else _extract_prose_units(src)
    return DiscourseUnitIndex(
        source_text=src,
        is_dialogue=dialogue,
        units=units,
        starts=[u[0] for u in units],
    )


def expand_passage_span(passage_text: str, span_start: int, span_end: int) -> tuple[int, int]:
    """Expand a sentence-window span inside a single passage to its enclosing turn or paragraph."""
    if not passage_text:
        return span_start, span_end
    idx = build_discourse_index(passage_text)
    if idx.is_dialogue:
        span, _ = idx.resolve(span_start, span_end, passage_text[span_start:span_end])
        if span is not None:
            return span
    # Non-dialogue: expand to enclosing paragraph boundaries within passage_text.
    n = len(passage_text)
    fs = max(0, min(int(span_start), n))
    fe = max(fs, min(int(span_end), n))
    p_start = passage_text.rfind("\n\n", 0, fs)
    p_start = 0 if p_start < 0 else p_start + 2
    p_end = passage_text.find("\n\n", fe)
    p_end = n if p_end < 0 else p_end
    seg = passage_text[p_start:p_end]
    lead = len(seg) - len(seg.lstrip())
    stripped = seg.strip()
    if stripped:
        a = p_start + lead
        return a, a + len(stripped)
    return fs, fe
