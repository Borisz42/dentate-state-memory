"""Budgeted-coverage sentence packer (plan07 S5, lever L2 / L2r): a packing mode of ``TokenBudgeter``.

Instead of whole chunks, the packer selects *sentences* (each with +-``context`` neighbouring sentences, windows that
overlap or touch merged) by greedy maximisation of relevance-weighted coverage minus redundancy under a token budget.

Theory: this is the classic budgeted submodular-coverage / MMR (Maximal Marginal Relevance, Carbonell & Goldstein
1998) selection. The objective ``F(S) = sum_{s in S} rel(s) * (1 + |new coverage units of s|) *
(1 - lambda * max_{t in S} sim(s, t))`` has a diminishing-returns (submodular-style) coverage term and a
redundancy penalty; the cost-benefit greedy (gain per marginal token) is the standard knapsack heuristic for
such objectives (Khuller et al. 1999; Lin & Bilmes 2011 for summarisation). It is not an Information-Bottleneck method.

Inputs are the engine's existing quantities (no new model, no LLM): passage ranking scores, the coverage units U(q)
(query constraint tokens + seed / bridge entity names) and, for variant L2r, an injected sentence scorer (a small
cross-encoder). Output text is always a verbatim span of the passage (offsets are returned), so verbatim
gold-fact recall can be measured. Sentence splitting is generic (terminal punctuation / newlines); there are no
suite rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Callable, Collection, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from src.evaluation.budget import TokenBudgeter

GAP_MARKER = " [...] "
GAP_MARKER_TOKENS = 4
_BOUNDARY = re.compile(r"(?:[.!?]+[\"')\]]*[ \t]+)|(?:\n+[ \t]*)")
_WORD = re.compile(r"\b\w{3,}\b")
REL_FLOOR = 0.1  # relevance of a sentence with no coverage unit inside a passage that has some


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Generic sentence spans ``(start, end)`` into ``text`` (whitespace-trimmed, non-empty, in order).

    A boundary is terminal punctuation followed by whitespace, or a newline; a punctuation boundary is ignored when
    the next sentence would start with a lower-case letter or the word before the full stop is an initial /
    short capitalised abbreviation.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)
    for m in _BOUNDARY.finditer(text):
        end = m.end()
        if end >= n:
            continue
        if "\n" not in m.group(0):
            if text[end].islower():
                continue
            words = text[start : m.start() + 1].rstrip(".!?\"')]").split()
            if text[m.start()] == "." and words and _is_abbreviation(words[-1]):
                continue
        _add_span(text, start, end, spans)
        start = end
    _add_span(text, start, n, spans)
    return spans


def _is_abbreviation(word: str) -> bool:
    """An initial ("A.") or a short capitalised word ("Dr.", "Mrs.", "St."): its full stop is not a sentence end."""
    return word.isalpha() and (len(word) == 1 or (len(word) <= 3 and word[0].isupper() and word[1:].islower()))


def _add_span(text: str, start: int, end: int, spans: list[tuple[int, int]]) -> None:
    seg = text[start:end]
    lead = len(seg) - len(seg.lstrip())
    seg = seg.strip()
    if seg:
        spans.append((start + lead, start + lead + len(seg)))


@dataclass(slots=True)
class CoveragePassage:
    """One candidate passage (``score`` = the engine's passage ranking score)."""

    pid: int
    text: str
    score: float


@dataclass(slots=True)
class PackedSpan:
    """A packed window: ``passage.text[start:end]`` (verbatim)."""

    pid: int
    start: int
    end: int
    sentence_first: int
    sentence_last: int


@dataclass(slots=True)
class CoveragePack:
    pids: list[int]  # first-pick order (priority; the last one is dropped first)
    texts: dict[int, str]  # per pid: its windows, verbatim, joined by GAP_MARKER
    spans: list[PackedSpan]  # sorted by (pid, start)
    estimated_tokens: int
    n_candidate_sentences: int
    n_picks: int
    covered_units: list[str] = field(default_factory=list)

    def trace(self) -> list[dict[str, int]]:
        return [
            {"pid": s.pid, "start": s.start, "end": s.end,
             "sent_first": s.sentence_first, "sent_last": s.sentence_last}
            for s in self.spans
        ]


def pack_coverage(
    budgeter: "TokenBudgeter",
    passages: Sequence[CoveragePassage],
    units: Collection[str],
    avail_tokens: int,
    *,
    context: int = 1,
    redundancy_weight: float = 0.5,
    sentence_scorer: Callable[[Sequence[str]], Sequence[float]] | None = None,
    overhead_tokens: int = 8,
    pack_whole_unit: bool = False,
) -> CoveragePack:
    """Greedy cost-benefit selection of sentence windows within ``avail_tokens`` (estimated; callers re-count exactly).

    ``sentence_scorer`` (L2r) maps all candidate sentence texts to relevance scores; after min-max normalisation it
    replaces the first-stage relevance. ``units`` are lower-case coverage units U(q).
    """
    count = budgeter.count_tokens
    unit_list = sorted(set(units))
    max_score = max((p.score for p in passages), default=0.0)
    spans_of: list[list[tuple[int, int]]] = []
    tok_of: list[list[int]] = []
    units_of: list[list[frozenset[str]]] = []
    ct_of: list[list[frozenset[str]]] = []
    flat_text: list[str] = []
    keys: list[tuple[int, int]] = []
    for pi, p in enumerate(passages):
        spans = split_sentence_spans(p.text)
        spans_of.append(spans)
        toks, us, cts = [], [], []
        for si, (a, b) in enumerate(spans):
            s = p.text[a:b]
            low = s.lower()
            toks.append(count(s) + 1)
            us.append(frozenset(u for u in unit_list if u in low))
            cts.append(frozenset(_WORD.findall(low)))
            flat_text.append(s)
            keys.append((pi, si))
        tok_of.append(toks)
        units_of.append(us)
        ct_of.append(cts)
    ext_rel: list[float] | None = None
    if sentence_scorer is not None and flat_text:
        raw = [float(x) for x in sentence_scorer(flat_text)]
        lo, hi = min(raw), max(raw)
        ext_rel = [(x - lo) / (hi - lo) if hi > lo else 1.0 for x in raw]
    rel: dict[tuple[int, int], float] = {}
    for k, (pi, si) in enumerate(keys):
        if ext_rel is not None:
            rel[(pi, si)] = ext_rel[k]
            continue
        pnorm = (passages[pi].score / max_score) if max_score > 0 else 1.0
        pass_units = frozenset().union(*units_of[pi])
        frac = len(units_of[pi][si]) / len(pass_units) if pass_units else 1.0
        rel[(pi, si)] = pnorm * (REL_FLOOR + (1.0 - REL_FLOOR) * frac)

    covered_sent: list[set[int]] = [set() for _ in passages]
    covered_units: set[str] = set()
    redundancy = dict.fromkeys(keys, 0.0)
    first_pick: list[int] = []
    used = 0
    picks = 0
    live = set(keys)

    while live:
        best: tuple[float, float, int, int] | None = None
        best_cost = 0
        for pi, si in live:
            lo_i, hi_i = max(0, si - context), min(len(spans_of[pi]), si + context + 1)
            cov = covered_sent[pi]
            cost = sum(tok_of[pi][j] for j in range(lo_i, hi_i) if j not in cov)
            if pi not in first_pick:
                cost += overhead_tokens
            elif not any(j in cov for j in range(lo_i - 1, hi_i + 1)):
                cost += GAP_MARKER_TOKENS
            if picks > 0 and used + cost > avail_tokens:
                continue
            win_units = frozenset().union(*units_of[pi][lo_i:hi_i])
            new_units = len(win_units - covered_units)
            r = rel[(pi, si)]
            gain = r * (1 + new_units) * (1.0 - redundancy_weight * redundancy[(pi, si)])
            if gain <= 0:
                continue
            cand = (gain / cost, r, -pi, -si)
            if best is None or cand > best:
                best, best_cost = cand, cost
        if best is None:
            break
        pi, si = -best[2], -best[3]
        lo_i, hi_i = max(0, si - context), min(len(spans_of[pi]), si + context + 1)
        if pack_whole_unit and spans_of[pi]:
            from src.evaluation.whole_unit_packer import expand_passage_span

            u_a, u_b = expand_passage_span(passages[pi].text, spans_of[pi][lo_i][0], spans_of[pi][hi_i - 1][1])
            exp_lo = lo_i
            while exp_lo > 0 and spans_of[pi][exp_lo - 1][1] > u_a:
                exp_lo -= 1
            exp_hi = hi_i
            while exp_hi < len(spans_of[pi]) and spans_of[pi][exp_hi][0] < u_b:
                exp_hi += 1
            if exp_lo < lo_i or exp_hi > hi_i:
                cov = covered_sent[pi]
                exp_cost = sum(tok_of[pi][j] for j in range(exp_lo, exp_hi) if j not in cov)
                if pi not in first_pick:
                    exp_cost += overhead_tokens
                elif not any(j in cov for j in range(exp_lo - 1, exp_hi + 1)):
                    exp_cost += GAP_MARKER_TOKENS
                if used + exp_cost <= avail_tokens:
                    lo_i, hi_i, best_cost = exp_lo, exp_hi, exp_cost
        if pi not in first_pick:
            first_pick.append(pi)
        for j in range(lo_i, hi_i):
            covered_sent[pi].add(j)
            live.discard((pi, j))
            covered_units |= units_of[pi][j]
        used += best_cost
        picks += 1
        ct = ct_of[pi][si]
        if ct:
            for key in live:
                other = ct_of[key[0]][key[1]]
                inter = len(ct & other) if other else 0
                if inter:
                    sim = inter / len(ct | other)
                    if sim > redundancy[key]:
                        redundancy[key] = sim

    spans_out: list[PackedSpan] = []
    texts: dict[int, str] = {}
    for pi in sorted(range(len(passages)), key=lambda i: passages[i].pid):
        idxs = sorted(covered_sent[pi])
        if not idxs:
            continue
        runs: list[list[int]] = []
        for j in idxs:
            if runs and j == runs[-1][-1] + 1:
                runs[-1].append(j)
            else:
                runs.append([j])
        p = passages[pi]
        parts = []
        for run in runs:
            a, b = spans_of[pi][run[0]][0], spans_of[pi][run[-1]][1]
            spans_out.append(PackedSpan(p.pid, a, b, run[0], run[-1]))
            parts.append(p.text[a:b])
        texts[p.pid] = GAP_MARKER.join(parts)
    return CoveragePack(
        pids=[passages[pi].pid for pi in first_pick], texts=texts, spans=spans_out, estimated_tokens=used,
        n_candidate_sentences=len(keys), n_picks=picks, covered_units=sorted(covered_units),
    )
