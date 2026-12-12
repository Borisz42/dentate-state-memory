"""plan07 S4 task 3: the tuned (chunk size, k) of Dense RAG and Hybrid RAG per budget, and the file that carries it.

Light on purpose (no arm / client imports): ``literature_baselines`` (the arms read it), ``run_config`` (cell hash,
test-split refusal) and ``exp36_tuning`` (the tuner writes it) all import this module.

The file is ``output/v7_runs/EXP-36/dense_hybrid_tuning.json``; the arms read its ``tuned_config`` block::

    {"schema": 1, "split_hash": "...", "arms": {"dense_rag": {"4096": {"chunk_tokens": 256, "k": 7}, ...},
                                                "hybrid_rag": {...}}}

Absence of the file is the pre-tuning state (the arms keep their defaults and log it). A file that exists but has
no entry for the requested ``(arm, budget)`` is an error, never a silent default.

Chunk size is a token count in the plan (128 / 256 / 512) while the shared chunker (``NeuralSpanRelationIngester``)
packs sentences into word windows. ``chunk_words_for_document`` converts per document with that document's own
words-per-cl100k-token ratio (a fixed 0.75 would make UUID-heavy RULER haystacks, about 0.2 words per token, four times
too large); ``WORDS_PER_TOKEN`` (0.75) is only the fallback for empty text. The overlap keeps the ingester's 20% (30 of
150 words). The measured mean cl100k tokens per chunk is written with the tuning result.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.evaluation.budget import PASSAGE_OVERHEAD_TOKENS, TokenBudgeter, render_numbered_passages

logger = logging.getLogger("dentate.evaluation.tuned_retrieval")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TUNED_PATH = REPO_ROOT / "output" / "v7_runs" / "EXP-36" / "dense_hybrid_tuning.json"
TUNED_SCHEMA = 1
TUNED_ARMS: tuple[str, ...] = ("dense_rag", "hybrid_rag")
# arm id -> the tuned entry it reads (llm_modulo_tools uses the hybrid arm's retrieval, plan07 S4 task 5)
TUNED_KEY_OF_ARM: dict[str, str] = {
    "dense_rag": "dense_rag",
    "hybrid_rag": "hybrid_rag",
    "dense_rag_tm": "dense_rag",
    "hybrid_rag_tm": "hybrid_rag",
    "llm_modulo_tools": "hybrid_rag",
    "dentate_hybrid_r": "hybrid_rag",  # plan08 S6 R-SWAP: Dentate's memory behind the Hybrid first stage
    "supersession_filter": "hybrid_rag",
    "date_recency_hybrid": "hybrid_rag",
}
CHUNK_TOKENS_GRID: tuple[int, ...] = (128, 256, 512)
TUNING_BUDGETS: tuple[int, ...] = (1024, 4096, 16384)
WORDS_PER_TOKEN = 0.75
OVERLAP_FRACTION = 0.2


class TunedConfigError(ValueError):
    """The tuned file is unreadable, has a wrong schema, or lacks the requested ``(arm, budget)``."""


def chunk_words_for_tokens(chunk_tokens: int) -> int:
    return max(1, int(round(int(chunk_tokens) * WORDS_PER_TOKEN)))


def overlap_words_for(chunk_words: int) -> int:
    return max(0, int(round(int(chunk_words) * OVERLAP_FRACTION)))


MIN_CHUNK_WORDS = 8


def chunk_words_for_document(chunk_tokens: int, text: str, tokenizer: Any = None) -> int:
    """Chunker window in words for a ``chunk_tokens`` target on this document (Reader or cl100k tokens)."""
    n_words = len(text.split())
    if not n_words:
        n_tok = 0
    elif tokenizer is not None:
        from src.core.reader_tokenizer import coerce_reader_tokenizer

        rt = coerce_reader_tokenizer(tokenizer)
        n_tok = rt.count_tokens(text) if rt is not None else TokenBudgeter.count_tokens(text)
    else:
        n_tok = TokenBudgeter.count_tokens(text)
    ratio = n_words / n_tok if n_words and n_tok else WORDS_PER_TOKEN
    return max(MIN_CHUNK_WORDS, int(round(int(chunk_tokens) * ratio)))


def chunker_for(base: Any, chunk_tokens: int, text: str) -> Any:
    """A copy of the ingester ``base`` with a ``chunk_tokens`` window on ``text`` (``base`` is never mutated)."""
    ing = copy.copy(base)
    ing.chunk_size_words = chunk_words_for_document(chunk_tokens, text)
    ing.chunk_overlap_words = overlap_words_for(ing.chunk_size_words)
    return ing


def k_max(budget: int, chunk_tokens: int) -> int:
    """Largest k with ``k * chunk_tokens`` (plus the packer's per-passage label cost) inside ``budget``.

    Uses the packer's own constants: ``PASSAGE_OVERHEAD_TOKENS`` per passage and the rendered cost of an empty
    evidence block (``pack_first_fit_exact``'s ``fixed``). At least 1 (a single over-long passage is truncated)."""
    fixed = TokenBudgeter.count_tokens(render_numbered_passages([]))
    return max(1, (int(budget) - fixed) // (int(chunk_tokens) + PASSAGE_OVERHEAD_TOKENS))


def k_candidates(budget: int, chunk_tokens: int) -> list[int]:
    """Every k in ``1..k_max`` (the grid is exhaustive, not a hand-picked list)."""
    return list(range(1, k_max(budget, chunk_tokens) + 1))


@dataclass(frozen=True, slots=True)
class TunedSetting:
    chunk_tokens: int
    k: int


@dataclass(frozen=True)
class TunedConfig:
    path: str
    sha256: str
    split_hash: str
    arms: Mapping[str, Mapping[int, TunedSetting]]

    def setting(self, arm_key: str, budget: int) -> TunedSetting:
        try:
            return self.arms[arm_key][int(budget)]
        except KeyError:
            have = {a: sorted(b) for a, b in self.arms.items()}
            raise TunedConfigError(
                f"{self.path} has no tuned setting for arm {arm_key!r} at budget {budget} (has {have}); "
                "re-run scripts/exp36_tune_dense_hybrid.py with this budget"
            ) from None


def file_sha256(path: Path | str | None = None) -> str | None:
    """sha256 of the tuned file (line endings normalised), or None when it does not exist."""
    p = Path(path) if path is not None else DEFAULT_TUNED_PATH
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def parse_tuned_config(data: Mapping[str, Any], path: str = "<memory>", sha256: str = "") -> TunedConfig:
    block = data.get("tuned_config")
    if not isinstance(block, Mapping) or int(block.get("schema", -1)) != TUNED_SCHEMA:
        raise TunedConfigError(f"{path}: missing 'tuned_config' block with schema {TUNED_SCHEMA}")
    arms: dict[str, dict[int, TunedSetting]] = {}
    for arm, by_budget in dict(block.get("arms") or {}).items():
        arms[str(arm)] = {int(b): TunedSetting(int(v["chunk_tokens"]), int(v["k"])) for b, v in dict(by_budget).items()}
    for arm in TUNED_ARMS:
        if not arms.get(arm):
            raise TunedConfigError(f"{path}: tuned_config has no entries for arm {arm!r}")
    return TunedConfig(path=path, sha256=sha256, split_hash=str(block.get("split_hash", "")), arms=arms)


def load_tuned_config(src: Path | str | TunedConfig | None) -> TunedConfig | None:
    """``None`` -> None (not used). A path: None when the file does not exist (pre-tuning state, logged), else the
    parsed config (``TunedConfigError`` on a malformed file). A ``TunedConfig`` passes through."""
    if src is None or isinstance(src, TunedConfig):
        return src
    p = Path(src)
    sha = file_sha256(p)
    if sha is None:
        logger.info("tuned retrieval config %s absent: Dense/Hybrid RAG keep their default chunk size and k", p)
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TunedConfigError(f"{p}: unreadable ({exc})") from exc
    cfg = parse_tuned_config(data, str(p), sha)
    logger.info("tuned retrieval config %s (sha256 %s) in use", p, sha[:12])
    return cfg
