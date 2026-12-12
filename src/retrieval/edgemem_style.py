"""Paper-faithful, LLM-free, three-channel hypergraph retrieval baseline (EdgeMem-style, plan09 S.9b).

G33-compliant: uses ``spacy.blank("xx")`` (or caller-injected pipeline) with no English word lists or
hard-coded ``en_core_web_sm``. ``dateparser`` is an optional lazy import with a deterministic numeric fallback.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Sequence

from rank_bm25 import BM25Okapi

from src.evaluation.lme_dates import metadata_date_to_epoch_days

EDGEMEM_K_TIME: int = 14
EDGEMEM_K_COOC: int = 4
EDGEMEM_K_EPISODE: int = 2
EDGEMEM_MAX_ITEMS: int = 18

_WORD_RE = re.compile(r"\w+")
_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{4})[/.\-](\d{1,2})(?:[/.\-](\d{1,2}))?(?!\d)")

_BLANK_NLP: Any = None


def _get_nlp(nlp: Any = None) -> Any:
    global _BLANK_NLP
    if nlp is not None:
        return nlp
    if _BLANK_NLP is None:
        import spacy

        _BLANK_NLP = spacy.blank("xx")
    return _BLANK_NLP


def _dateparser_module() -> Any | None:
    try:
        import dateparser  # type: ignore[import-not-found]

        return dateparser
    except ImportError:
        return None


@dataclass(frozen=True)
class EdgeMemStyleConfig:
    """Fixed channel quotas and item cap for EdgeMem-style retrieval (G16)."""

    k_time: int = EDGEMEM_K_TIME
    k_cooc: int = EDGEMEM_K_COOC
    k_episode: int = EDGEMEM_K_EPISODE
    max_items: int = EDGEMEM_MAX_ITEMS


@dataclass(frozen=True)
class EdgeMemStyleResult:
    """Result of three-channel EdgeMem-style retrieval."""

    ordered_indices: list[int]
    scores: list[float]
    channel_counts: dict[str, int]
    item_cap: int
    dateparser_available: bool


def _extract_time_anchors(text: str, structured_date: str = "") -> set[tuple[int, int]]:
    """Extract ``(year, month)`` pairs from structured S.1 dates and numeric ``YYYY-MM`` patterns."""
    anchors: set[tuple[int, int]] = set()
    if structured_date:
        day = metadata_date_to_epoch_days(structured_date)
        if day is not None:
            m = _NUMERIC_DATE_RE.search(structured_date)
            if m:
                y, mo = int(m.group(1)), int(m.group(2))
                if 1 <= mo <= 12:
                    anchors.add((y, mo))
        else:
            dp = _dateparser_module()
            if dp is not None:
                dt = dp.parse(structured_date)
                if dt is not None:
                    anchors.add((dt.year, dt.month))
    for m in _NUMERIC_DATE_RE.finditer(text or ""):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            anchors.add((y, mo))
    return anchors


def _extract_anchors(text: str, nlp: Any, has_ner: bool) -> tuple[list[str], set[str], set[str]]:
    """Return ``(lexical_tokens, keyword_anchors, entity_anchors)`` in a language-neutral way (G33)."""
    raw_tokens = _WORD_RE.findall(text or "")
    lexical_tokens = [t.lower() for t in raw_tokens]
    keyword_anchors = {t for t in lexical_tokens if len(t) >= 2}

    entity_anchors: set[str] = set()
    if has_ner and text:
        doc = nlp(text)
        for ent in getattr(doc, "ents", ()):
            e_txt = ent.text.strip().lower()
            if len(e_txt) >= 2:
                entity_anchors.add(e_txt)

    run: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 2 and tok[0].isupper():
            run.append(tok.lower())
        else:
            if run:
                entity_anchors.add(" ".join(run))
                if len(run) > 1:
                    entity_anchors.update(run)
                run = []
        if len(tok) >= 2 and any(ord(ch) > 127 for ch in tok):
            entity_anchors.add(tok.lower())
    if run:
        entity_anchors.add(" ".join(run))
        if len(run) > 1:
            entity_anchors.update(run)

    return lexical_tokens, keyword_anchors, entity_anchors


def _month_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs((a[0] * 12 + a[1]) - (b[0] * 12 + b[1]))


def edgemem_style_retrieve(
    query: str,
    chunks: Sequence[str],
    *,
    question_date: str = "",
    chunk_dates: Sequence[str] | None = None,
    config: EdgeMemStyleConfig | None = None,
    nlp: Any = None,
) -> EdgeMemStyleResult:
    """Run deterministic 3-channel (time, co-occurrence, episode) retrieval over ``chunks``."""
    cfg = config or EdgeMemStyleConfig()
    n_chunks = len(chunks)
    dp_avail = _dateparser_module() is not None
    if n_chunks == 0:
        return EdgeMemStyleResult(
            ordered_indices=[],
            scores=[],
            channel_counts=dict(time=0, cooc=0, episode=0, backfill=0),
            item_cap=cfg.max_items,
            dateparser_available=dp_avail,
        )

    nlp_pipe = _get_nlp(nlp)
    has_ner = bool(getattr(nlp_pipe, "has_pipe", lambda _p: False)("ner"))

    q_lex, q_kw, q_ent = _extract_anchors(query or "", nlp_pipe, has_ner)
    q_time = _extract_time_anchors(query or "", question_date)

    c_lex: list[list[str]] = []
    c_kw: list[set[str]] = []
    c_ent: list[set[str]] = []
    c_time: list[set[tuple[int, int]]] = []
    for i, chunk in enumerate(chunks):
        lex, kw, ent = _extract_anchors(chunk, nlp_pipe, has_ner)
        c_lex.append(lex)
        c_kw.append(kw)
        c_ent.append(ent)
        s_date = chunk_dates[i] if chunk_dates is not None and i < len(chunk_dates) else ""
        c_time.append(_extract_time_anchors(chunk, s_date))

    if n_chunks > 1 and q_lex and any(c_lex):
        bm25 = [float(s) for s in BM25Okapi(c_lex).get_scores(q_lex)]
    else:
        bm25 = [0.0] * n_chunks

    selected: list[int] = []
    selected_set: set[int] = set()
    n_time = 0
    n_cooc = 0
    n_episode = 0
    n_backfill = 0

    # 1. Time channel (k_time)
    if q_time:
        time_ranked: list[tuple[int, float, int]] = []
        for i in range(n_chunks):
            if not c_time[i]:
                continue
            min_dist = min(_month_distance(qt, ct) for qt in q_time for ct in c_time[i])
            time_ranked.append((min_dist, -bm25[i], i))
        time_ranked.sort()
        for _, _, idx in time_ranked[: cfg.k_time]:
            if len(selected) >= cfg.max_items:
                break
            selected.append(idx)
            selected_set.add(idx)
            n_time += 1

    # 2. Co-occurrence channel (k_cooc)
    if len(selected) < cfg.max_items and cfg.k_cooc > 0:
        anchor_to_chunks: dict[str, set[int]] = {}
        chunk_anchors: list[set[str]] = []
        for i in range(n_chunks):
            merged = c_kw[i] | c_ent[i]
            chunk_anchors.append(merged)
            for a in merged:
                anchor_to_chunks.setdefault(a, set()).add(i)

        seed_anchors: set[str] = set(q_kw) | set(q_ent)
        bm25_seeds = sorted(
            (i for i in range(n_chunks) if bm25[i] > 0.0),
            key=lambda i: (-bm25[i], i),
        )[:3]
        for s_idx in bm25_seeds:
            seed_anchors |= c_ent[s_idx]

        cooc_ranked: list[tuple[float, float, int]] = []
        for i in range(n_chunks):
            if i in selected_set:
                continue
            shared = chunk_anchors[i] & seed_anchors
            if not shared:
                continue
            cooc_score = sum(math.log((n_chunks + 1.0) / (len(anchor_to_chunks[a]) + 1.0)) + 1.0 for a in shared)
            if cooc_score > 0.0:
                cooc_ranked.append((-cooc_score, -bm25[i], i))
        cooc_ranked.sort()
        for _, _, idx in cooc_ranked[: cfg.k_cooc]:
            if len(selected) >= cfg.max_items:
                break
            selected.append(idx)
            selected_set.add(idx)
            n_cooc += 1

    # 3. Episode channel (k_episode)
    bm25_order = sorted((i for i in range(n_chunks) if i not in selected_set), key=lambda i: (-bm25[i], i))
    for idx in bm25_order[: cfg.k_episode]:
        if len(selected) >= cfg.max_items:
            break
        selected.append(idx)
        selected_set.add(idx)
        n_episode += 1

    # 4. Cap & Backfill
    target = min(cfg.max_items, n_chunks)
    if len(selected) < target:
        for idx in bm25_order:
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
            n_backfill += 1
            if len(selected) >= target:
                break

    selected = selected[: cfg.max_items]
    scores = [float(len(selected) - rank) for rank in range(len(selected))]
    return EdgeMemStyleResult(
        ordered_indices=selected,
        scores=scores,
        channel_counts=dict(time=n_time, cooc=n_cooc, episode=n_episode, backfill=n_backfill),
        item_cap=cfg.max_items,
        dateparser_available=dp_avail,
    )
