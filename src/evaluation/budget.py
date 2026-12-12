"""TokenBudgeter, ScoredPassage & PackedContext Hash Deduplication (EXP-28 / Task 5.1).

Guarantees:
1. Strict Token-Budget Parity Across Arms (Guardrail G3): All arms use the exact same
   TokenBudgeter token counter and prompt assembly boundaries for B in {4K, 8K, 16K, 32K, 64K}.
2. Exact BLAKE3 Content-Hash Deduplication: When total document/candidate passages fit
   within a budget tier (|D| <= B_prev), larger budgets B > |D| produce the exact same
   PackedContext content_hash, enabling instant 0 ms carry-forward without redundant LLM calls.
3. Sound is_exhausted Signaling: Accurately signals when 100% of candidate evidence or raw
   document has been packed into the budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
import re
from typing import Any, Callable, Sequence

try:
    import blake3
    HAS_BLAKE3 = True
except ImportError:
    HAS_BLAKE3 = False

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

logger = logging.getLogger("dentate.evaluation.budget")

# Official Equal-Token-Budget Sweep Tiers (Task 5.1)
BUDGET_TIERS_TOKENS: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536)

# Section 8 (EXP-31) binding budgets: Reader context tokens for evidence + Stream 1.
CONTEXT_EFFICIENCY_BUDGETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
# Per-passage rendering cost of the "[Passage N] " label plus the blank-line separator, used as a
# conservative estimate while packing; the final packed text is always re-counted exactly.
PASSAGE_OVERHEAD_TOKENS = 8


def compute_content_hash(text: str, stream1_text: str = "") -> str:
    """Computes a deterministic BLAKE3 (or sha256 fallback) hex digest of packed context."""
    raw = text.encode("utf-8")
    if stream1_text:
        raw += b"||STREAM1||" + stream1_text.encode("utf-8")

    if HAS_BLAKE3:
        return blake3.blake3(raw).hexdigest()
    return hashlib.sha256(raw).hexdigest()


@dataclass(slots=True)
class ScoredPassage:
    """A single candidate passage with passage identifier, raw text, and ranking score."""

    passage_id: int | str
    text: str
    score: float


@dataclass(slots=True)
class PackedContext:
    """Immutable result of packing passages or document window under an explicit token budget B."""

    text: str
    token_count: int
    budget_tokens: int
    passage_ids: list[int | str]
    is_exhausted: bool          # True if 100% of candidate passages/document fit inside budget_tokens
    content_hash: str           # BLAKE3 hex digest of packed text + stream1 derivations
    truncated_first: bool = False   # Section 8: a single over-long passage was cut to fit (exact packing only)
    passage_texts: list[str] = field(default_factory=list)  # Section 8: texts as packed (after any truncation)


class _DualMethod:
    """Descriptor passing instance when bound to an instance, or cls when accessed on class."""

    def __init__(self, func):
        self.func = func

    def __get__(self, instance, owner=None):
        target = instance if instance is not None else owner
        return lambda *args, **kwargs: self.func(target, *args, **kwargs)


class TokenBudgeter:
    """Deterministic token budget packer and tokenizer wrapper for equal-budget sweeps."""

    _cached_encoding = None
    tokenizer = None

    def __init__(self, budget_tokens: int, tokenizer: Any = None) -> None:
        if budget_tokens <= 0:
            raise ValueError(f"budget_tokens must be positive, got {budget_tokens}")
        self.budget_tokens = int(budget_tokens)
        if tokenizer is not None:
            from src.core.reader_tokenizer import coerce_reader_tokenizer

            self.tokenizer = coerce_reader_tokenizer(tokenizer)
        else:
            self.tokenizer = None

    @staticmethod
    def _resolve_reader_tokenizer(target: Any):
        tok = getattr(target, "tokenizer", None)
        if tok is not None:
            return tok
        from src.core.reader_tokenizer import active_reader_tokenizer

        return active_reader_tokenizer()

    @classmethod
    def get_encoding(cls):
        """Retrieve or initialize the standard tiktoken cl100k_base tokenizer."""
        if cls._cached_encoding is None and HAS_TIKTOKEN:
            try:
                cls._cached_encoding = tiktoken.get_encoding("cl100k_base")
            except Exception as e:
                logger.debug("Could not load tiktoken cl100k_base: %s", e)
                cls._cached_encoding = None
        return cls._cached_encoding

    @_DualMethod
    def count_tokens(target, text: str) -> int:
        """Count tokens via active Reader tokenizer when exact admission is on, else cl100k_base."""
        if not text:
            return 0
        rt = TokenBudgeter._resolve_reader_tokenizer(target)
        if rt is not None:
            return rt.count_tokens(text)
        enc = TokenBudgeter.get_encoding()
        if enc is not None:
            return len(enc.encode(text, disallowed_special=()))
        # Fast lexical fallback: whitespace words * 1.3
        words = text.split()
        return max(1, int(len(words) * 1.3))

    @_DualMethod
    def truncate_tokens(target, text: str, max_tokens: int) -> str:
        """Truncate text to at most max_tokens using active Reader tokenizer or cl100k_base."""
        if max_tokens <= 0:
            return ""
        rt = TokenBudgeter._resolve_reader_tokenizer(target)
        if rt is not None:
            return rt.truncate_tokens(text, max_tokens)
        enc = TokenBudgeter.get_encoding()
        if enc is not None:
            tokens = enc.encode(text, disallowed_special=())
            if len(tokens) <= max_tokens:
                return text
            truncated_tokens = tokens[:max_tokens]
            return enc.decode(truncated_tokens)

        # Fallback word-level truncation
        words = text.split()
        max_words = max(1, int(max_tokens / 1.3))
        return " ".join(words[:max_words])

    def pack_passages(
        self,
        ranked_passages: Sequence[ScoredPassage],
        stream1_text: str = "",
        reserved_generation_tokens: int = 0,
    ) -> PackedContext:
        """Pack top-ranked passages into budget B, reserving room for Stream 1 derivations.

        Behavior:
        1. Reserving Stream 1 tokens: If stream1_text is provided, its token count is subtracted
           from budget_tokens.
        2. Passages are added in candidate rank order.
        3. If 100% of candidate passages fit inside the budget, is_exhausted is True.
        4. When total text fits, the output text and content_hash remain identical across larger budgets.
        """
        s1_clean = stream1_text.strip()
        s1_tok = self.count_tokens(s1_clean) if s1_clean else 0
        avail = max(50, self.budget_tokens - s1_tok - reserved_generation_tokens)

        selected_passages: list[ScoredPassage] = []
        selected_ids: list[int | str] = []
        used_tok = 0
        all_fit = True

        for p in ranked_passages:
            p_clean = p.text.strip()
            if not p_clean:
                continue
            # Format passage snippet
            idx_num = len(selected_passages) + 1
            formatted = f"[Passage {idx_num}] {p_clean}"
            p_tok = self.count_tokens(formatted) + 2  # +2 tokens for separator

            if used_tok + p_tok <= avail or len(selected_passages) == 0:
                selected_passages.append(p)
                selected_ids.append(p.passage_id)
                used_tok += p_tok
            else:
                all_fit = False
                break

        if len(selected_passages) < len(ranked_passages):
            all_fit = False

        # Assemble final packed text
        passages_body = "\n\n".join(
            f"[Passage {i+1}] {p.text.strip()}" for i, p in enumerate(selected_passages)
        )
        if s1_clean and passages_body:
            full_text = f"{s1_clean}\n\n=== EVIDENCE PASSAGES ===\n\n{passages_body}"
        elif s1_clean:
            full_text = s1_clean
        else:
            full_text = passages_body

        total_tok = self.count_tokens(full_text)
        content_hash = compute_content_hash(full_text, s1_clean)

        return PackedContext(
            text=full_text,
            token_count=total_tok,
            budget_tokens=self.budget_tokens,
            passage_ids=selected_ids,
            is_exhausted=all_fit,
            content_hash=content_hash,
        )

    def pack_coverage(self, passages, units, avail_tokens: int | None = None, **kwargs):
        """Sentence-window packing mode (plan07 lever L2 / L2r): budgeted relevance-weighted coverage minus redundancy.

        Greedy MMR / submodular-coverage selection of sentences (+-1 sentence of context, adjacent windows merged) over
        ``passages`` (``coverage_packer.CoveragePassage``); returns a ``CoveragePack`` of verbatim spans. See
        :mod:`src.evaluation.coverage_packer` for the objective and theory. ``avail_tokens`` defaults to the budget.
        """
        from src.evaluation.coverage_packer import pack_coverage

        return pack_coverage(
            self, passages, units, self.budget_tokens if avail_tokens is None else int(avail_tokens), **kwargs
        )

    def pack_window(
        self,
        full_text: str,
        query: str = "",
        mode: str = "head_tail",
        reserved_generation_tokens: int = 0,
    ) -> PackedContext:
        """Truncate raw document full_text to budget B tokens using head_tail or head mode.

        When count_tokens(full_text) <= budget_tokens, full_text is preserved verbatim,
        is_exhausted is True, and content_hash matches across all higher budget tiers.
        """
        raw_clean = full_text.strip()
        avail = max(50, self.budget_tokens - reserved_generation_tokens)
        total_doc_tokens = self.count_tokens(raw_clean)

        if total_doc_tokens <= avail:
            # Entire document fits inside budget
            content_hash = compute_content_hash(raw_clean)
            return PackedContext(
                text=raw_clean,
                token_count=total_doc_tokens,
                budget_tokens=self.budget_tokens,
                passage_ids=["full_document"],
                is_exhausted=True,
                content_hash=content_hash,
            )

        # Document exceeds budget: truncate according to mode
        omission_sep = "\n\n[... middle omitted due to context budget ...] \n\n"
        sep_tokens = self.count_tokens(omission_sep)
        net_budget = max(20, avail - sep_tokens)

        rt = self._resolve_reader_tokenizer(self)
        enc = None if rt is not None else self.get_encoding()
        if mode == "head_tail" and rt is not None:
            all_tokens = rt.encode(raw_clean)
            head_count = int(net_budget * 0.72)
            tail_count = max(10, net_budget - head_count)

            head_tokens = all_tokens[:head_count]
            tail_tokens = all_tokens[-tail_count:] if tail_count > 0 else []

            head_text = rt.decode(head_tokens)
            tail_text = rt.decode(tail_tokens) if tail_tokens else ""
            packed_text = f"{head_text.rstrip()}{omission_sep}{tail_text.lstrip()}"
        elif mode == "head_tail" and enc is not None:
            all_tokens = enc.encode(raw_clean, disallowed_special=())
            head_count = int(net_budget * 0.72)
            tail_count = max(10, net_budget - head_count)

            head_tokens = all_tokens[:head_count]
            tail_tokens = all_tokens[-tail_count:] if tail_count > 0 else []

            head_text = enc.decode(head_tokens)
            tail_text = enc.decode(tail_tokens) if tail_tokens else ""
            packed_text = f"{head_text.rstrip()}{omission_sep}{tail_text.lstrip()}"
        elif mode == "head_tail":
            # Word-based fallback
            words = raw_clean.split()
            net_words = int(net_budget / 1.3)
            head_words = int(net_words * 0.72)
            tail_words = max(5, net_words - head_words)
            packed_text = " ".join(words[:head_words]) + omission_sep + " ".join(words[-tail_words:])
        else:
            # Pure head truncation
            packed_text = self.truncate_tokens(raw_clean, avail)

        actual_tok = self.count_tokens(packed_text)
        content_hash = compute_content_hash(packed_text)

        return PackedContext(
            text=packed_text,
            token_count=actual_tok,
            budget_tokens=self.budget_tokens,
            passage_ids=["head_tail_truncated" if mode == "head_tail" else "head_truncated"],
            is_exhausted=False,
            content_hash=content_hash,
        )

    def pack_for_arm(
        self,
        arm_id: str,
        full_text: str,
        ranked_passages: Sequence[ScoredPassage] = (),
        stream1_text: str = "",
        gold_passages: Sequence[ScoredPassage] = (),
        query: str = "",
    ) -> PackedContext:
        """Arm-specific context packing under budget B.

        Arms:
        1. 'base_llm_window': pack_window(full_text)
        2. 'dense_rag', 'hipporag2', 'decision_rag', 'llm_modulo_raw': pack_passages(ranked_passages)
        3. 'dentate': pack_passages(ranked_passages, stream1_text)
        4. 'oracle_evidence': pack_passages(gold_passages)
        """
        arm_clean = arm_id.lower().strip()
        if arm_clean in ("base_llm", "base_llm_window", "zero_rag"):
            return self.pack_window(full_text, query=query, mode="head_tail")
        elif arm_clean == "dentate":
            return self.pack_passages(ranked_passages, stream1_text=stream1_text)
        elif arm_clean == "oracle_evidence":
            candidates = gold_passages if gold_passages else ranked_passages
            return self.pack_passages(candidates, stream1_text="")
        else:
            # dense_rag, hipporag2, decision_rag, llm_modulo_raw
            return self.pack_passages(ranked_passages, stream1_text="")


# =============================================================================
# Section 8 (EXP-31): exact, budget-binding packing (G3)
# =============================================================================

def render_numbered_passages(texts: Sequence[str]) -> str:
    """The shared evidence rendering of every passage-packing arm: ``[Passage i] text`` blocks."""
    return "\n\n".join(f"[Passage {i + 1}] {t.strip()}" for i, t in enumerate(texts))


def _truncate_to_fit(budgeter: "TokenBudgeter", render: Callable[[list[ScoredPassage]], str], passage: ScoredPassage) -> ScoredPassage:
    """Cut one over-long passage so that ``render([passage])`` fits the budget (binary search on tokens)."""
    lo, hi = 1, max(1, budgeter.count_tokens(passage.text))
    best = ScoredPassage(passage.passage_id, budgeter.truncate_tokens(passage.text, 1), passage.score)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = ScoredPassage(passage.passage_id, budgeter.truncate_tokens(passage.text, mid), passage.score)
        if budgeter.count_tokens(render([cand])) <= budgeter.budget_tokens:
            best, lo = cand, mid + 1
        else:
            hi = mid - 1
    return best


def pack_first_fit_exact(
    budgeter: "TokenBudgeter",
    ranked: Sequence[ScoredPassage],
    render: Callable[[list[ScoredPassage]], str] | None = None,
    stream1_text: str = "",
) -> PackedContext:
    """Rank-order first-fit packing whose result is *guaranteed* to be ``<= budget_tokens`` (G3).

    Walks the full ranking best-first and adds every passage that still fits (a passage that does not fit is
    skipped and lower-ranked, smaller passages may fill the gap, so ``B`` is actually filled). The selected
    passages are rendered in document order (``passage_id`` ascending, the Section 7 protocol). The final text
    is re-counted with the shared :meth:`TokenBudgeter.count_tokens`; if it exceeds ``B`` the lowest-ranked
    passages are dropped. If even a single passage is longer than ``B`` it is truncated to fit.
    """
    render = render or (lambda ps: render_numbered_passages([p.text for p in ps]))

    def ordered(sel: list[ScoredPassage]) -> list[ScoredPassage]:
        return sorted(sel, key=lambda p: (p.passage_id if isinstance(p.passage_id, int) else 0))

    cands = [p for p in ranked if p.text.strip()]
    B = budgeter.budget_tokens
    fixed = budgeter.count_tokens(render([]))
    selected: list[ScoredPassage] = []
    est = fixed
    skipped = False
    truncated_first = False
    for p in cands:
        cost = budgeter.count_tokens(p.text.strip()) + PASSAGE_OVERHEAD_TOKENS
        if est + cost <= B:
            selected.append(p)
            est += cost
        else:
            skipped = True
    if not selected and cands:
        selected = [_truncate_to_fit(budgeter, render, cands[0])]
        truncated_first = True
    text = render(ordered(selected))
    tok = budgeter.count_tokens(text)
    while tok > B and len(selected) > 1:
        selected.pop()  # lowest rank among those kept (selection preserves rank order)
        skipped = True
        text = render(ordered(selected))
        tok = budgeter.count_tokens(text)
    if tok > B and selected:
        selected = [_truncate_to_fit(budgeter, render, selected[0])]
        truncated_first = True
        text = render(selected)
        tok = budgeter.count_tokens(text)
    exhausted = (not skipped) and (not truncated_first) and len(selected) == len(cands)
    return PackedContext(
        text=text,
        token_count=tok,
        budget_tokens=B,
        passage_ids=[p.passage_id for p in ordered(selected)],
        is_exhausted=exhausted,
        content_hash=compute_content_hash(text, stream1_text.strip()),
        truncated_first=truncated_first,
        passage_texts=[p.text for p in ordered(selected)],
    )


def pack_window_exact(budgeter: "TokenBudgeter", full_text: str) -> PackedContext:
    """``pack_window(mode="head_tail")`` with a guarantee that the re-counted packed text is ``<= B`` (G3)."""
    B = budgeter.budget_tokens
    reserve = 0
    packed = budgeter.pack_window(full_text, mode="head_tail")
    for _ in range(64):
        if packed.token_count <= B:
            return packed
        reserve += max(1, packed.token_count - B)
        packed = budgeter.pack_window(full_text, mode="head_tail", reserved_generation_tokens=reserve)
    raise RuntimeError(f"pack_window could not fit the document into {B} tokens (got {packed.token_count})")
