"""Faithful Hardware-Scaled Literature Baselines for Dentate v7.0 (Section 5).

Provides faithful implementations of all 6 evaluation arms scaled to consumer 8 GB VRAM:
- Arm 1 (base_llm): Zero-RAG Long-Context Baseline (Qwen3.5-4B direct)
- Arm 2 (dense_rag): Standard Top-k Chunk Dense RAG (150-word chunks + Qwen3-Embedding-0.6B)
- Arm 3 (hipporag2): Faithful OSU-NLP-Group/HippoRAG Baseline (append-only triples, bipartite graph, forward-only PPR)
- Arm 4 (decision_rag): Hardware-Scaled Faithful DecisionRAG Baseline (prior-debiased choice scoring over candidate chunks)
- Arm 5 (llm_modulo_raw): Faithful karthikv792/LLMs-Planning Un-Grounded LLM-Modulo Baseline (text chunks + generate-test-critique K<=2)
- Arm 6 (dentate): Proposed Neuro-Symbolic Engine (Stateful HyperPath Memory + Wavefront PPR + Modulo Critics)

All arms adhere to a common EvaluationArm protocol and share the exact same Reader LLM,
EmbeddingCache, temperature 0.0, and answer normalization.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
import inspect
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Mapping, Protocol, Sequence, TYPE_CHECKING

import numpy as np

from src.core.paths import data_rel
from src.core.graph_store import SQLiteHyperGraphStore
from src.core.lmstudio_client import (
    AsyncLMStudioClient,
    CompletionResult,
    calibrated_reader_tokens,
    extract_concise_final_answer,
    packed_prompt_admission,
    reader_ratio_upper_for,
)
from src.core.truncation_monitor import TruncationMonitor
from src.core.types import (
    ACTIVE_INFINITY,
    ArmFallbackError,
    CacheMissError,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    RoleType,
    UnaryAttributeRecord,
    blake3_cid,
)
from src.evaluation.arm_fidelity import (
    SECTION8_TOP_K,
    chunk_id,
    no_retrieval_trace_fields,
    require_nonempty_ranking,
    retrieval_trace_fields,
)
from src.evaluation.benchmarks import BenchmarkSample
from src.evaluation.metrics import compute_golden_recall_at_b, evaluate_plan_validity, normalize_answer
from src.evaluation.token_match import TOKEN_MATCH_PROMPT_RESERVE, TokenMatchRef, lookup_token_match_target
from src.evaluation.lme_dates import (
    chunk_session_dates,
    format_question_line,
    has_structured_timestamps,
    prefix_session_date,
    sample_question_date,
    session_ranges_for_sample,
)
from src.ingestion.neural_ingester import NeuralSpanRelationIngester
from src.ingestion.ontology import UpdatePolicy
from src.retrieval.hipporag2_faithful import (
    CorpusHippoRAG2Retriever,
    FaithfulHippoRAG2Retriever,
    HippoRAGOpenIECache,
)
from src.evaluation.store_naming import store_filename
from src.evaluation.corpus_store import (
    PLAN06_EXTRACTOR_ID,
    CorpusStore,
    corpus_passage_matrix,
    corpus_ref_of,
)
from src.evaluation.embedding_matrix_cache import embed_query_and_texts
from src.retrieval.decision_rag import navigate_hierarchical_tree
from src.core.embedding_query import format_embedding_query
from src.retrieval.levers import lever_value
from src.evaluation.tuned_retrieval import (
    TUNED_KEY_OF_ARM,
    TunedConfig,
    TunedSetting,
    chunker_for,
    load_tuned_config,
)
from src.core.prompts import BASE_READER_SYSTEM_PROMPT, build_reader_system_prompt
from src.verification import strips_domain
from src.verification.time_scope import TimeScope
from src.verification.strips_domain import (
    PLANNER_SOLVER_GENERAL,
    PLANNING_PROMPT_RE,
    is_strips_spec,
    plan_spec_for_prompt,
    validate_planner_solver,
)
from src.core.reader_call import _reader_model_of, reader_turn
from src.core.reasoning_schemas import resolve_reasoning_schema
from src.evaluation.budget import (
    ScoredPassage,
    TokenBudgeter,
    compute_content_hash,
    pack_first_fit_exact,
    pack_window_exact,
    render_numbered_passages,
)
from src.core.reasoning_schemas import _TELEMETRY_KEYS as _READER_TELEMETRY_KEYS, telemetry_from_completions

if TYPE_CHECKING:
    from src.pipeline.dentate_engine import DentateQueryResponse, DentateV7Engine

logger = logging.getLogger("dentate.evaluation.literature_baselines")


@dataclass(slots=True)
class ArmSampleResult:
    """Standardized output telemetry from any evaluation arm on a single benchmark sample."""

    arm_id: str
    sample_id: str
    predicted_answer: str
    raw_response: str
    latency_ms: float
    num_rounds: int = 0
    retrieved_chunk_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class EvaluationArm(Protocol):
    """Protocol for all 6 IJCAI 2027 evaluation arms."""

    arm_id: str
    display_name: str

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        ...


# =============================================================================
# Helper: Simple Cosine Similarity & Chunking
# =============================================================================

def _compute_chunk_similarities(
    query_emb: np.ndarray,
    chunk_embs: np.ndarray,
) -> np.ndarray:
    """Compute dot product / cosine similarity between query vector and matrix of int8/float vectors."""
    if chunk_embs.ndim == 1:
        chunk_embs = chunk_embs[np.newaxis, :]

    q_f = query_emb.astype(np.float32)
    c_f = chunk_embs.astype(np.float32)

    q_norm = np.linalg.norm(q_f) or 1.0
    c_norm = np.linalg.norm(c_f, axis=1, keepdims=True)
    c_norm[c_norm < 1e-9] = 1.0

    scores = np.dot(c_f, q_f) / (c_norm.ravel() * q_norm)
    return scores


def _fidelity_fields(
    source: str,
    all_chunks: Sequence[str],
    ranked_indices: Sequence[int],
    top_k: int,
) -> dict[str, Any]:
    """G10 per-trace fields for a retrieval over ``all_chunks`` (indices are best-first)."""
    idx = [int(i) for i in ranked_indices]
    return retrieval_trace_fields(source, [all_chunks[i] for i in idx], idx, len(all_chunks), top_k)


def _require_live_reader(arm_id: str, client: Any, require_cache: bool) -> None:
    """Under --require-cache a missing / unhealthy Reader must fail loudly, never score 'unknown'."""
    if require_cache and (client is None or not getattr(client, "is_healthy", False)):
        raise ArmFallbackError(f"[{arm_id}] Reader unavailable under require_cache=True; refusing offline 'unknown' answer")


# =============================================================================
# Section 8 (EXP-31): budget-aware interface shared by the arms
# =============================================================================

@dataclass(slots=True)
class RankedCandidates:
    """The *full* ranking of one arm over all chunks of a sample (no ``top_k`` cut), computed once per sample.

    ``passages[i].passage_id`` is the chunk's document position; ``passages`` is best-first. ``trace`` holds the
    G10 fidelity fields of the full ranking (``retrieval_source``, ``ranking_hash``, ``ranking_chunk_ids``,
    ``ranking_positions``, ``kendall_tau_vs_doc_order``, ``n_chunks_total``, ``top_k``, ``fallback_events``).
    ``stream1_text`` is Dentate's Stream 1 (rendered without passage references); ``extras`` carries arm
    telemetry such as the HippoRAG 2 recognition-memory flags.
    """

    sample_id: str
    passages: list[ScoredPassage]
    retrieval_source: str
    n_chunks_total: int
    trace: dict[str, Any]
    stream1_text: str = ""
    extras: dict[str, Any] = field(default_factory=dict)
    internal: Any = None
    ingestion_ms: float = 0.0
    ranking_ms: float = 0.0

    def __len__(self) -> int:
        return len(self.passages)


@dataclass(slots=True)
class BudgetedContext:
    """What the Reader sees for one ``(sample, arm, B)``: the packed evidence block and its exact token count."""

    budget: int
    text: str
    token_count: int
    stream1_tokens: int
    passage_ids: list[Any]
    passage_texts: list[str]
    exhausted: bool
    content_hash: str


class _RankCache:
    """In-memory per-sample cache with a lock per key: rankings are computed once and shared by all budgets."""

    def __init__(self) -> None:
        self._items: dict[Any, Any] = {}
        self._locks: dict[Any, asyncio.Lock] = {}

    async def get_or_compute(self, key: Any, compute: Any) -> Any:
        if key in self._items:
            return self._items[key]
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key not in self._items:
                self._items[key] = await compute()
        return self._items[key]

    def clear(self, sample_id: str | None = None) -> None:
        if sample_id is None:
            self._items.clear()
            self._locks.clear()
            return
        for k in [k for k in self._items if k[0] == sample_id]:
            self._items.pop(k, None)
            self._locks.pop(k, None)


def _rank_key(sample: BenchmarkSample) -> tuple[str, str, bool]:
    """sample_id stays first (`_RankCache.clear` matches on it); the corpus flag separates a natural suite from its
    `*_corpus` twin, which share sample ids and queries (G14: no benchmark-sample suite field in arm code)."""
    return (sample.sample_id, sample.query, corpus_ref_of(sample) is not None)


async def _budgeted_reader_call(arm: Any, prompt: str, arm_kind: str, task_type: str) -> dict[str, Any]:
    """One Reader turn for a budgeted cell (same contract as the Section 7 path, G9)."""
    t_read0 = time.perf_counter()
    comps: list[Any] = []
    out: dict[str, Any] = {
        "pred": "unknown", "raw": "FINAL_ANSWER: unknown", "thinking_text": "", "prompt_tokens": 0,
        "completion_tokens": 0, "thinking_tokens": 0, "thinking_truncated": False, "comps": comps,
    }
    if arm.client is not None and arm.client.is_healthy:
        eff_max_tokens = arm.max_tokens if arm.max_tokens is not None else (1792 + max(0, arm.thinking_budget))
        comp, pred, _schema = await reader_turn(
            arm.client, prompt, arm_kind, arm.prompt_style, task_type,
            arm.thinking_budget, arm.reasoning_directive, eff_max_tokens, arm.reasoning_config,
        )
        comps.append(comp)
        out.update(
            pred=pred, raw=comp.content, thinking_text=comp.thinking_text or "", prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens, thinking_tokens=comp.thinking_tokens,
            thinking_truncated=comp.thinking_truncated,
        )
    else:
        # Honest offline behavior: never leak sample.ground_truth (HARN #1)
        _require_live_reader(arm.arm_id, arm.client, getattr(arm, "require_cache", False))
    out["reader_ms"] = max(0.001, (time.perf_counter() - t_read0) * 1000.0)
    return out


def _exact_or_approx_thinking_tokens(thinking_text: str, client: Any = None) -> int:
    if not thinking_text:
        return 0
    from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

    if exact_admission_enabled(client):
        rt = active_reader_tokenizer(client)
        if rt is not None:
            return max(0, rt.count_tokens(thinking_text))
    return max(0, int(len(thinking_text.split()) * 1.3))


def _admission_trace_fields(comps: Sequence[Any], client: Any = None) -> dict[str, Any]:
    from src.core.reader_tokenizer import reader_admission_mode

    last = comps[-1] if comps else None
    mode = getattr(last, "admission_mode", None) or reader_admission_mode(client, _reader_model_of(client))
    fields: dict[str, Any] = {"admission_mode": mode}
    if mode == "overflow_retry" or any(getattr(c, "admission_cuts", None) for c in comps):
        fields["admission_retries"] = sum(int(getattr(c, "admission_retries", 0) or 0) for c in comps)
        fields["admission_cuts"] = [cut for c in comps for cut in (getattr(c, "admission_cuts", None) or [])]
        fields["prompt_tokens_server"] = int(getattr(last, "prompt_tokens", 0) or 0)
    exact_pt = getattr(last, "prompt_tokens_exact", None)
    if exact_pt is not None:
        fields["prompt_tokens_exact"] = exact_pt
    tmpl_src = getattr(last, "chat_template_source", "")
    if tmpl_src:
        fields["chat_template_source"] = tmpl_src
    return fields


def _budgeted_arm_result(
    arm: Any,
    sample: BenchmarkSample,
    ctx: BudgetedContext,
    rc_trace: dict[str, Any],
    call: dict[str, Any],
    *,
    t0: float,
    ingestion_ms: float,
    retrieval_ms: float,
    extra_meta: dict[str, Any] | None = None,
    critic_ms: float = 0.0,
    num_rounds: int = 0,
    cache_hit: bool = False,
) -> ArmSampleResult:
    """Common ``ArmSampleResult`` assembly for a budgeted cell (packed-context + fidelity telemetry, G3 / G10)."""
    thinking_tokens = call["thinking_tokens"]
    arm_client = getattr(arm, "client", None)
    if not thinking_tokens and call["thinking_text"]:
        thinking_tokens = _exact_or_approx_thinking_tokens(call["thinking_text"], arm_client)
    packed_chunk_ids = [chunk_id(t) for t in ctx.passage_texts]
    meta: dict[str, Any] = {
        "retrieved_chunks": list(ctx.passage_texts),
        "golden_recall_at_b": compute_golden_recall_at_b(
            ctx.passage_texts if ctx.passage_texts else ctx.text, sample.supporting_facts, sample.gold_triples
        ),
        "thinking_text": call["thinking_text"],
        "thinking_tokens": thinking_tokens,
        "thinking_truncated": call["thinking_truncated"],
        "ingestion_ms": ingestion_ms,
        "retrieval_ms": retrieval_ms,
        "critic_ms": critic_ms,
        "reader_ms": call["reader_ms"],
        "cache_hit": cache_hit,
        "prompt_tokens": call["prompt_tokens"],
        "completion_tokens": call["completion_tokens"],
        **_admission_trace_fields(call["comps"], arm_client),
        **telemetry_from_completions(call["comps"]),
        **rc_trace,
        "token_budget": ctx.budget,
        "packed_token_count": ctx.token_count,
        "stream1_tokens": ctx.stream1_tokens,
        "packed_chunk_ids": packed_chunk_ids,
        "packed_positions": [p for p in ctx.passage_ids if isinstance(p, int)],
        "packed_exhausted": bool(ctx.exhausted),
        "packed_content_hash": ctx.content_hash,
        "budget_utilization": (ctx.token_count / ctx.budget) if ctx.budget else 0.0,
        **(extra_meta or {}),
    }
    if extra_meta and "levers" in extra_meta:  # plan08 P8-K: lever_trace["P8K"] next to the retrieval levers' trace
        meta["levers"] = {**(rc_trace.get("levers") or {}), **extra_meta["levers"]}
    trunc_err = TruncationMonitor.get_sample_error(arm.arm_id, sample.sample_id)
    if trunc_err:
        meta["truncation_error"] = trunc_err
    return ArmSampleResult(
        arm_id=arm.arm_id,
        sample_id=sample.sample_id,
        predicted_answer=call["pred"],
        raw_response=call["raw"],
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        num_rounds=num_rounds,
        retrieved_chunk_count=len(ctx.passage_texts),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# plan08 §2d: sufficiency gate + one retry (levers G2D / G2D_RANDOM; every budgeted arm; off = never called)
# ---------------------------------------------------------------------------


def _g2d_levers(arm: Any) -> Any:
    """The lever dict of an arm (a Dentate arm's engine carries the same dict)."""
    return getattr(arm, "levers", None) or getattr(getattr(arm, "engine", None), "levers", None)


def _g2d_mode(arm: Any) -> str | None:
    """``"gate"`` / ``"random"`` (control) / ``None`` (both levers off: the arm's path is untouched)."""
    from src.verification.g2d import mode_of

    return mode_of(_g2d_levers(arm))


def _g2d_rerank(cands: Sequence[ScoredPassage], plan: dict[str, Any]) -> list[ScoredPassage]:
    """The arm's ranking re-ranked by the question's entities plus the new entities of the first answer."""
    from src.verification import g2d

    order = g2d.seeded_order([p.text for p in cands], plan["q_seeds"], plan["new_seeds"])
    n = len(order)
    return [ScoredPassage(cands[i].passage_id, cands[i].text, float(n - r)) for r, i in enumerate(order)]


def _g2d_room(B: int, plan: dict[str, Any]) -> int:
    """Budget left for the packed evidence once the current-value line (if any) is inside ``B``."""
    line = plan.get("current_line") or ""
    return max(1, int(B) - TokenBudgeter.count_tokens(line) - 2) if line else int(B)


def _g2d_out(call: dict[str, Any], evidence: str, content_hash: str = "") -> dict[str, Any]:
    return {
        "pred": call["pred"], "raw": call["raw"], "evidence": evidence, "prompt_tokens": int(call["prompt_tokens"]),
        "completion_tokens": int(call["completion_tokens"]), "thinking_tokens": int(call["thinking_tokens"]),
        "reader_ms": float(call["reader_ms"]), "content_hash": content_hash,
    }


async def _g2d_finish(
    arm: Any,
    sample: BenchmarkSample,
    result: ArmSampleResult,
    *,
    evidence: str,
    retry: Callable[[dict[str, Any]], Any],
    edges: Sequence[Any] | None = None,
    nodes_by_cid: dict[bytes, Any] | None = None,
    bank: Any = None,
    time_scope: Any = None,
    retry_kind: str = "reranked",
) -> ArmSampleResult:
    """Gate on the arm's FINAL answer, at most ONE retry (a new Reader call through ``retry``), grounded acceptance.

    The result carries the final answer as its prediction and the first answer in ``metadata["g2d_first_answer"]``; the
    trace is ``metadata["g2d"]``. Reader tokens of the retry are added to the row's totals. The ``CriticVerdict`` of the
    arm is untouched and never carries an answer (Guardrail 7): the retry is its own Reader call."""
    from src.verification import g2d

    levers = _g2d_levers(arm)
    mode = g2d.mode_of(levers)
    if mode is None:
        return result
    meta = result.metadata
    first = result.predicted_answer
    trace = g2d.new_trace(mode)
    trace["first_answer"] = first
    trace["retry_kind"] = retry_kind
    meta["g2d"] = trace
    meta["g2d_first_answer"] = first
    checks, sup_meta = g2d.gate_checks(
        question=sample.query, answer=first, evidence=evidence, bank=bank, edges=edges, nodes_by_cid=nodes_by_cid,
        time_scope=time_scope,
    )
    trace["checks"] = checks
    trace["gate_would_fire"] = g2d.fires(checks)
    fired = g2d.random_draw(sample.sample_id, g2d.random_rate(levers)) if mode == "random" else g2d.fires(checks)
    trace["fired"] = fired
    if not fired:
        return result
    q_seeds, new_seeds = g2d.seed_tokens(sample.query, first)
    line = g2d.current_value_line(sup_meta) if checks.get("superseded") else ""
    plan = {"q_seeds": q_seeds, "new_seeds": new_seeds, "current_line": line, "checks": checks}
    trace["seeds"] = [*q_seeds[:16], *new_seeds[:16]]
    trace["current_line"] = line
    out = await retry(plan)
    if out is None:
        trace["reason"] = "no_retry_path"
        return result
    ok, grounded = g2d.accept(first, checks, out["pred"], out["evidence"])
    trace.update(
        retried=True, accepted=ok, retry_answer=out["pred"], retry_grounded=grounded,
        retry_prompt_tokens=out["prompt_tokens"], retry_completion_tokens=out["completion_tokens"],
        retry_content_hash=out.get("content_hash", ""),
        reason="abstention_replaced" if ok and checks.get("abstention") else ("grounded_retry" if ok else "retry_rejected"),
    )
    if ok:
        result.predicted_answer = out["pred"]
        result.raw_response = out["raw"]
    meta["prompt_tokens"] = int(meta.get("prompt_tokens") or 0) + out["prompt_tokens"]
    meta["completion_tokens"] = int(meta.get("completion_tokens") or 0) + out["completion_tokens"]
    meta["thinking_tokens"] = int(meta.get("thinking_tokens") or 0) + out["thinking_tokens"]
    meta["reader_ms"] = float(meta.get("reader_ms") or 0.0) + out["reader_ms"]
    return result


def _g2d_focus_line(plan: dict[str, Any]) -> str:
    """No-retrieval arms (the whole window is already in the prompt): the targeted evidence is a line naming the
    question's entities and the first answer's new ones, plus the current-value line when the check fired."""
    parts: list[str] = []
    seeds = [*plan["q_seeds"], *plan["new_seeds"]]
    if seeds:
        parts.append("Re-read the document for: " + ", ".join(seeds[:24]) + ".")
    if plan.get("current_line"):
        parts.append(plan["current_line"])
    return " ".join(parts)


def _corpus_extras(sample: BenchmarkSample) -> dict[str, Any]:
    """Telemetry of a corpus-suite ranking (empty for an ordinary sample)."""
    ref = corpus_ref_of(sample)
    if ref is None:
        return {}
    return {"corpus_id": ref.corpus_id, "corpus_n_passages": ref.n_passages}


def _arm_question_date(arm: Any, sample: BenchmarkSample) -> str:
    """Structured question date when ``arm.lme_dates`` is enabled and the sample carries metadata timestamps (G37)."""
    if not getattr(arm, "lme_dates", False) or not has_structured_timestamps(sample):
        return ""
    return sample_question_date(sample)


def _arm_question_line(arm: Any, sample: BenchmarkSample, *, strip: bool = True) -> str:
    """``Question: ...`` with optional ``Current Date: ...\\n`` prefix when ``arm.lme_dates`` is enabled."""
    q = sample.query.strip() if strip else sample.query
    return format_question_line(q, _arm_question_date(arm, sample))


def _arm_full_prompt_text(arm: Any, sample: BenchmarkSample) -> str:
    """``sample.full_prompt_text()``, inserting ``Current Date: ...`` before ``Question:`` only when enabled."""
    q_date = _arm_question_date(arm, sample)
    if not q_date:
        return sample.full_prompt_text()
    if sample.context_text:
        return f"Context:\n{sample.context_text}\n\n{format_question_line(sample.query, q_date)}\nAnswer:"
    return sample.query


def _arm_chunker_for(arm: Any, sample: BenchmarkSample, token_budget: int | None) -> Any:
    """The chunker that produced ``rc.passages`` for ``arm`` at ``token_budget`` (respecting dev-tuned chunk size)."""
    tuned = getattr(arm, "tuned_setting", None)
    st = tuned(token_budget) if callable(tuned) else None
    ing = getattr(arm, "ingester", None)
    if st is not None and ing is not None:
        return chunker_for(ing, st.chunk_tokens, sample.context_text)
    return ing


def _dated_scored_passages(
    arm: Any,
    sample: BenchmarkSample,
    passages: Sequence[ScoredPassage],
    chunker: Any = None,
) -> list[ScoredPassage]:
    """Prefix each passage with ``Session Date: <date>\\n`` at packing time when ``arm.lme_dates`` is enabled (G37)."""
    if not getattr(arm, "lme_dates", False) or not has_structured_timestamps(sample) or corpus_ref_of(sample) is not None:
        return list(passages)
    ing = chunker or getattr(arm, "ingester", None)
    chunks_info = ing.chunk_text(sample.context_text) if ing is not None else []
    date_map = chunk_session_dates(sample, chunks_info)
    if not date_map:
        return list(passages)
    return [
        ScoredPassage(p.passage_id, prefix_session_date(p.text, date_map.get(int(p.passage_id), "")), p.score)
        for p in passages
    ]


async def _evaluate_ranked_top_k(arm: Any, sample: BenchmarkSample) -> ArmSampleResult:
    """No budget: the ``top_k`` best passages of the arm's full ranking, shown in document order (hybrid RAG and the
    corpus suites; the Section 7 chunk-by-chunk paths of the other arms are unchanged)."""
    t0 = time.perf_counter()
    ctx_tokens = TruncationMonitor.set_context(arm.arm_id, sample.sample_id)
    try:
        rc = await arm.ranked_candidates(sample)
        chosen = sorted(rc.passages[: arm.top_k], key=lambda p: p.passage_id)
        chosen = _dated_scored_passages(arm, sample, chosen, _arm_chunker_for(arm, sample, None))
        text = render_numbered_passages([p.text for p in chosen])
        ctx = BudgetedContext(
            budget=0, text=text, token_count=TokenBudgeter.count_tokens(text), stream1_tokens=0,
            passage_ids=[p.passage_id for p in chosen], passage_texts=[p.text for p in chosen],
            exhausted=len(chosen) == len(rc.passages), content_hash=compute_content_hash(text),
        )  # fmt: skip
        prompt = f"{arm.budget_prompt_header}\n{ctx.text}\n\n{_arm_question_line(arm, sample)}\nAnswer:"
        call = await _budgeted_reader_call(arm, prompt, arm.budget_reader_kind, _task_type_for(sample))
        return _budgeted_arm_result(
            arm, sample, ctx, rc.trace, call, t0=t0, ingestion_ms=rc.ingestion_ms, retrieval_ms=rc.ranking_ms,
            extra_meta={**rc.extras, "token_budget": None},
        )
    finally:
        TruncationMonitor.reset_context(ctx_tokens)


class _BudgetedPassageMixin:
    """``pack_for_budget`` / budgeted ``evaluate_sample`` shared by the passage-packing arms (G3).

    The packed evidence is the arm's full ranking, packed rank-order first-fit under ``TokenBudgeter(B)``
    (exact count, never above ``B``) and shown to the Reader in document order, with one shared prompt wrapper.
    """

    budget_prompt_header = "Context Passages:"
    budget_reader_kind = "rag"

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:  # pragma: no cover - interface
        raise NotImplementedError

    async def _ranked_for_budget(self, sample: BenchmarkSample, token_budget: int | None) -> RankedCandidates:
        """The ranking at budget ``token_budget`` (Dense / Hybrid RAG: the tuned chunk size, if a file is in use)."""
        return await self.ranked_candidates(sample)

    def _budget_candidates(self, rc: RankedCandidates, token_budget: int | None) -> list[ScoredPassage]:
        """What the packer may choose from: the full ranking, or its tuned top-k (Dense / Hybrid RAG)."""
        return list(rc.passages)

    def _tuned_meta(self, token_budget: int | None) -> dict[str, Any]:
        return {}

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        rc = await self._ranked_for_budget(sample, token_budget)
        cands = _dated_scored_passages(
            self, sample, self._budget_candidates(rc, token_budget), _arm_chunker_for(self, sample, token_budget)
        )
        packed = pack_first_fit_exact(TokenBudgeter(int(token_budget)), cands)
        return BudgetedContext(
            budget=int(token_budget), text=packed.text, token_count=packed.token_count, stream1_tokens=0,
            passage_ids=list(packed.passage_ids), passage_texts=list(packed.passage_texts),
            exhausted=packed.is_exhausted, content_hash=packed.content_hash,
        )

    async def _evaluate_budgeted(self, sample: BenchmarkSample, token_budget: int) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            rc = await self._ranked_for_budget(sample, token_budget)
            ctx = await self.pack_for_budget(sample, token_budget)
            prompt = f"{self.budget_prompt_header}\n{ctx.text}\n\n{_arm_question_line(self, sample)}\nAnswer:"
            call = await _budgeted_reader_call(self, prompt, self.budget_reader_kind, task_type)
            result = _budgeted_arm_result(
                self, sample, ctx, rc.trace, call, t0=t0, ingestion_ms=rc.ingestion_ms, retrieval_ms=rc.ranking_ms,
                extra_meta={**rc.extras, **self._tuned_meta(token_budget)},
                cache_hit=bool(rc.extras.get("cache_hit", False)),
            )
            if _g2d_mode(self) is not None:  # plan08 §2d (off = untouched): gate + one retry, no graph on these arms
                async def retry(plan: dict[str, Any]) -> dict[str, Any]:
                    cands = _dated_scored_passages(
                        self, sample, self._budget_candidates(rc, token_budget), _arm_chunker_for(self, sample, token_budget)
                    )
                    packed = pack_first_fit_exact(
                        TokenBudgeter(_g2d_room(token_budget, plan)),
                        _g2d_rerank(cands, plan),
                    )
                    line = f"\n{plan['current_line']}" if plan["current_line"] else ""
                    p2 = f"{self.budget_prompt_header}\n{packed.text}{line}\n\n{_arm_question_line(self, sample)}\nAnswer:"
                    c2 = await _budgeted_reader_call(self, p2, self.budget_reader_kind, task_type)
                    return _g2d_out(c2, packed.text + line, packed.content_hash)

                result = await _g2d_finish(self, sample, result, evidence=ctx.text, retry=retry)
            return result
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


def _consecutive_chunk_span(fact_norm: str, chunks_norm: Sequence[str], max_span: int = 6) -> list[int]:
    """Smallest run of 2..max_span consecutive (normalised) chunks whose joined text contains the fact."""
    n = len(chunks_norm)
    for width in range(2, min(max_span, n) + 1):
        for start in range(0, n - width + 1):
            if fact_norm in " ".join(chunks_norm[start:start + width]):
                return list(range(start, start + width))
    return []


def _shingle_member_chunks(fact_norm: str, chunks_norm: Sequence[str], n: int = 8, min_share: float = 0.5) -> list[int]:
    """Chunks whose n-word shingles come mostly (>= min_share) from the fact."""
    fw = fact_norm.split()
    if len(fw) < n:
        return []
    fact_sh = {tuple(fw[i:i + n]) for i in range(len(fw) - n + 1)}
    out: list[int] = []
    for idx, c in enumerate(chunks_norm):
        cw = c.split()
        if len(cw) < n:
            continue
        sh = [tuple(cw[i:i + n]) for i in range(len(cw) - n + 1)]
        if sum(1 for s in sh if s in fact_sh) / len(sh) >= min_share:
            out.append(idx)
    return out


def gold_passage_positions(sample: BenchmarkSample, chunks: Sequence[str]) -> list[int]:
    """Document positions of the chunks that contain the sample's gold evidence (oracle upper bound).

    A supporting fact (optionally prefixed ``[Title]``) selects the chunks that contain it verbatim
    (whitespace/case-normalised); if none does, the chunk with the highest share of the fact's words
    (>= 50%, the ``compute_golden_recall_at_b`` criterion) is used. Without supporting facts, gold triples
    select chunks that mention both subject and object. Returns ``[]`` when nothing is found.
    """
    def norm(t: str) -> str:
        return re.sub(r"\s+", " ", str(t)).strip().lower()

    nch = [norm(c) for c in chunks]
    found: set[int] = set()
    for fact in sample.supporting_facts or []:
        f = norm(re.sub(r"^\s*\[[^\]]+\]\s*", "", str(fact)))
        if not f:
            continue
        hits = [i for i, c in enumerate(nch) if f in c]
        if hits:
            found.update(hits)
            continue
        # A supporting paragraph split across a chunk boundary: take the smallest run of
        # consecutive chunks that contains it verbatim (all of its chunks are gold evidence).
        span = _consecutive_chunk_span(f, nch)
        if span:
            found.update(span)
            continue
        # The shared chunker can re-order pieces of long paragraphs (e.g. tables), so a fact may
        # not appear verbatim even across adjacent chunks: take every chunk most of whose 8-word
        # shingles come from the fact.
        pieces = _shingle_member_chunks(f, nch)
        if pieces:
            found.update(pieces)
            continue
        words = [w for w in re.findall(r"\w+", f) if len(w) > 3]
        if words and nch:
            shares = [sum(1 for w in words if w in c) / len(words) for c in nch]
            best = max(range(len(nch)), key=lambda i: shares[i])
            if shares[best] >= 0.5:
                found.add(best)
    if not found and sample.gold_triples:
        for gt in sample.gold_triples:
            s_tok, o_tok = norm(gt.get("subject", "")), norm(gt.get("object", ""))
            for i, c in enumerate(nch):
                if (not s_tok or s_tok in c) and (not o_tok or o_tok in c) and (s_tok or o_tok):
                    found.add(i)
    return sorted(found)


@dataclass(slots=True)
class ArmArchitectureConfig:
    """Hardware and resource allocation specification for an evaluation arm."""

    arm_id: str
    display_name: str
    context_tokens: int
    requires_dense_embedder: bool
    requires_ie_extractor: bool
    embedder_device: str  # "lmstudio_gpu" (LM Studio embedder resident on the GPU) or "none"
    ie_device: str        # "cuda", "cpu", or "none"
    description: str
    parallel_slots: int = 6
    concurrency: int = 6


ARM_ARCHITECTURE_CONFIGS: dict[str, ArmArchitectureConfig] = {
    "base_llm": ArmArchitectureConfig(
        arm_id="base_llm",
        display_name="Base LLM (Zero-RAG)",
        context_tokens=262144,
        requires_dense_embedder=False,
        requires_ie_extractor=False,
        embedder_device="none",
        ie_device="none",
        description="256K direct long-context inference on LFM3-1.7B (16K on Qwen3.5-4B); zero retriever/extractor VRAM",
        parallel_slots=6,
        concurrency=6,
    ),
    "dense_rag": ArmArchitectureConfig(
        arm_id="dense_rag",
        display_name="Dense RAG (Top-5)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="150-word chunk cosine retrieval; Qwen3-Embedding-0.6B in CPU RAM (639 MB), 16K per-slot context on GPU LLM",
        parallel_slots=6,
        concurrency=6,
    ),
    "hipporag2": ArmArchitectureConfig(
        arm_id="hipporag2",
        display_name="HippoRAG 2",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Append-only bipartite passage-entity graph with forward-only PPR; CPU RAM embeddings + 16K per-slot GPU LLM",
        parallel_slots=6,
        concurrency=6,
    ),
    "decision_rag": ArmArchitectureConfig(
        arm_id="decision_rag",
        display_name="DecisionRAG",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Prior-debiased choice scoring over candidate retrieved branches; CPU RAM embeddings + 16K per-slot GPU LLM",
        parallel_slots=6,
        concurrency=6,
    ),
    "llm_modulo_raw": ArmArchitectureConfig(
        arm_id="llm_modulo_raw",
        display_name="LLM-Modulo (no tools)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Raw text chunks + generate-test-critique self-correction loop (K<=2) without persistent hyperpath state",
        parallel_slots=6,
        concurrency=6,
    ),
    "hybrid_rag": ArmArchitectureConfig(
        arm_id="hybrid_rag",
        display_name="Hybrid RAG (BM25 + dense, RRF)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="BM25 (rank-bm25) + dense chunk ranking fused with Reciprocal Rank Fusion (k=60); same chunking and packing as Dense RAG",
        parallel_slots=6,
        concurrency=6,
    ),
    "dense_rag_tm": ArmArchitectureConfig(
        arm_id="dense_rag_tm",
        display_name="Dense (token-matched to Dentate)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Dense RAG packed per sample up to Dentate's packed_token_count from reference run(s)",
        parallel_slots=6,
        concurrency=6,
    ),
    "hybrid_rag_tm": ArmArchitectureConfig(
        arm_id="hybrid_rag_tm",
        display_name="Hybrid BM25+dense (token-matched to Dentate)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Hybrid RAG packed per sample up to Dentate's packed_token_count from reference run(s)",
        parallel_slots=6,
        concurrency=6,
    ),
    "llm_modulo_tools": ArmArchitectureConfig(
        arm_id="llm_modulo_tools",
        display_name="LLM-Modulo (with tools)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="Hybrid RAG context + the shared critic bank (Stream-1 derivations, verify_candidate back-prompts K<=2) on the cached document graph",
        parallel_slots=6,
        concurrency=6,
    ),
    "base_llm_critics": ArmArchitectureConfig(
        arm_id="base_llm_critics",
        display_name="Base LLM + critics",
        context_tokens=262144,
        requires_dense_embedder=False,
        requires_ie_extractor=False,
        embedder_device="none",
        ie_device="none",
        description="Full-document Base LLM context + the shared critic bank (Stream-1 derivations, back-prompts K<=2); no retrieval",
        parallel_slots=6,
        concurrency=6,
    ),
    "base_llm_critics_window": ArmArchitectureConfig(
        arm_id="base_llm_critics_window",
        display_name="Base LLM (window) + critics",
        context_tokens=16384,
        requires_dense_embedder=False,
        requires_ie_extractor=False,
        embedder_device="none",
        ie_device="none",
        description="Window-truncated Base LLM context at budget B + the shared critic bank; no retrieval",
        parallel_slots=6,
        concurrency=6,
    ),
    "oracle_critics": ArmArchitectureConfig(
        arm_id="oracle_critics",
        display_name="Oracle Evidence + critics",
        context_tokens=16384,
        requires_dense_embedder=False,
        requires_ie_extractor=False,
        embedder_device="none",
        ie_device="none",
        description="Gold passages packed under B + the shared critic bank (upper bound for the critic loop)",
        parallel_slots=6,
        concurrency=6,
    ),
    "dentate": ArmArchitectureConfig(
        arm_id="dentate",
        display_name="Dentate v7.3 (Proposed)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=True,
        embedder_device="lmstudio_gpu",
        ie_device="cuda",
        description="Full neuro-symbolic pipeline: batch CUDA GLiNER ingestion -> interval-closed HyperPath memory -> wavefront PPR -> in-loop modulo critics",
        parallel_slots=6,
        concurrency=6,
    ),
    "dentate_minus_s1": ArmArchitectureConfig(
        arm_id="dentate_minus_s1",
        display_name="Dentate -S1 (no Stream 1)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=True,
        embedder_device="lmstudio_gpu",
        ie_device="cuda",
        description="plan08 RA1-C: Dentate with Stream 1 ablated (no derivation block, no token reserve, no banner); memory, retrieval, L2 packer and critics unchanged",
        parallel_slots=6,
        concurrency=6,
    ),
    "dentate_hybrid_r": ArmArchitectureConfig(
        arm_id="dentate_hybrid_r",
        display_name="Dentate (Hybrid retrieval swap)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=True,
        embedder_device="lmstudio_gpu",
        ie_device="cuda",
        description="plan08 R-SWAP: Dentate memory, Stream 1, critics and packing budget with the tuned Hybrid BM25 + dense first stage (same tuned_config) in place of the wavefront/PPR router",
        parallel_slots=6,
        concurrency=6,
    ),
    "graphiti_llm": ArmArchitectureConfig(
        arm_id="graphiti_llm",
        display_name="Graphiti (LLM extraction)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="plan08 RA1: Graphiti (isolated venv, FalkorDB) with the local Reader as extractor and invalidation LLM, RRF search (no cross-encoder), facts + episodes packed at B with the Reader tokenizer; no Stream 1, no critics",
        parallel_slots=6,
        concurrency=3,  # plan08 S6: samples ingested concurrently (GraphitiArm ingest_concurrency), LM Studio has 6 slots
    ),
    "graphiti_gliner": ArmArchitectureConfig(
        arm_id="graphiti_gliner",
        display_name="Graphiti (GLiNER triples)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="plan08 RA1b (primary Graphiti comparison): Graphiti add_triplet over Dentate's cached GLiNER-Relex triples (one edge per triple, valid_at = the store's t_start mapped to a datetime), LLM entity merge and invalidation, RRF search, same packing as RA1",
        parallel_slots=6,
        concurrency=3,  # plan08 S6: samples ingested concurrently (GraphitiArm ingest_concurrency), LM Studio has 6 slots
    ),
    "esr_render_matched": ArmArchitectureConfig(
        arm_id="esr_render_matched",
        display_name="Render-matched control (supersession off)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=True,
        embedder_device="lmstudio_gpu",
        ie_device="cuda",
        description="plan09 S.8a: Dentate Stream 1 layout, markers and token reserve with supersession off",
        parallel_slots=6,
        concurrency=6,
    ),
    "binary_flag": ArmArchitectureConfig(
        arm_id="binary_flag",
        display_name="Binary-flag control (live/dead per edge)",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=True,
        embedder_device="lmstudio_gpu",
        ie_device="cuda",
        description="plan09 S.8b: Dentate store with binary live/dead flag per edge, no intervals, no functional-slot collapse",
        parallel_slots=6,
        concurrency=6,
    ),
    "supersession_filter": ArmArchitectureConfig(
        arm_id="supersession_filter",
        display_name="Supersession-filter Hybrid",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="plan09 S.9a: Hybrid RAG minus chunks whose store edges are all superseded at t_q; no Stream 1",
        parallel_slots=6,
        concurrency=6,
    ),
    "edgemem_style": ArmArchitectureConfig(
        arm_id="edgemem_style",
        display_name="EdgeMem-style (3-channel hypergraph)",
        context_tokens=16384,
        requires_dense_embedder=False,
        requires_ie_extractor=False,
        embedder_device="none",
        ie_device="none",
        description="plan09 S.9b: LLM-free 3-channel (time, co-occurrence, episode) retrieval with 18-item cap",
        parallel_slots=6,
        concurrency=6,
    ),
    "date_recency_hybrid": ArmArchitectureConfig(
        arm_id="date_recency_hybrid",
        display_name="Date-recency Hybrid",
        context_tokens=16384,
        requires_dense_embedder=True,
        requires_ie_extractor=False,
        embedder_device="lmstudio_gpu",
        ie_device="none",
        description="plan09 S.9c: Hybrid RAG with S.1 timestamps, near-duplicate dedup keeping latest, chronological packing",
        parallel_slots=6,
        concurrency=6,
    ),
}


@dataclass
class FullContextWindowFit:
    """Shared head+tail window and exact-tokenizer fit check result for full-context arms."""

    doc_text: str
    prompt: str
    was_cut: bool
    capacity_tokens: int
    doc_budget_tokens: int | None
    prompt_tokens_exact: int
    chat_template_source: str
    packed: PackedContext | None = None


def _full_context_capacity(arm: "BaseLLMArm", sample: BenchmarkSample) -> int:
    is_corpus = corpus_ref_of(sample) is not None
    explicit_win = arm.context_window_tokens or (arm.corpus_window_tokens if is_corpus else None)
    client_cap = getattr(getattr(arm.client, "admission", None), "capacity_tokens", None)
    if explicit_win:
        if isinstance(client_cap, int) and client_cap > 0:
            return min(int(explicit_win), int(client_cap))
        return int(explicit_win)
    if isinstance(client_cap, int) and client_cap > 0:
        return int(client_cap)
    return int(arm.corpus_window_tokens or (262144 if arm.max_context_words >= 100000 else 16384))


def _full_context_system_prompt(arm: "BaseLLMArm", task_type: str) -> str:
    from src.core.prompts import build_reader_system_prompt

    schema = resolve_reasoning_schema(arm.reasoning_config, _reader_model_of(arm.client))
    if schema is None:
        return build_reader_system_prompt(
            "base",
            arm.prompt_style,
            task_type=task_type,
            thinking_budget=arm.thinking_budget,
            reasoning_directive=arm.reasoning_directive,
        )
    if schema.json_schema is None:
        return build_reader_system_prompt(
            "base",
            arm.prompt_style,
            task_type=task_type,
            thinking_budget=schema.thinking_budget,
        )
    return build_reader_system_prompt(
        "base",
        arm.prompt_style,
        task_type=task_type,
        reasoning_schema=schema,
    )


# P8-E fix round (D7): one reserve for every full-context arm, so base_llm and base_llm_critics cut the same sample
# to the same head+tail window. It covers Stream 1 (when the arm has none yet), one critic repair turn (previous draft
# <= out_tokens + critique and cue) and a safety margin for template/rendering differences.
REPAIR_CRITIQUE_ALLOWANCE_TOKENS = 512
FULL_CONTEXT_MARGIN_FRACTION = 0.01
FULL_CONTEXT_MARGIN_MIN_TOKENS = 64


def full_context_reserves(capacity: int, out_tokens: int) -> tuple[int, int, int]:
    """``(s1_reserve, stream1_part, tail_part)`` of the shared full-context reserve.

    ``stream1_part`` = Stream 1 cap + 48 join/separator tokens (reserved only while the prompt has no Stream 1 block);
    ``tail_part`` = repair draft (``out_tokens``) + critique allowance + margin (always reserved). The answer's own
    ``out_tokens`` are added by the fit check itself."""
    s1_reserve = min(600, max(64, int(capacity) // 4))
    margin = max(FULL_CONTEXT_MARGIN_MIN_TOKENS, int(math.ceil(FULL_CONTEXT_MARGIN_FRACTION * int(capacity))))
    return s1_reserve, s1_reserve + 48, int(out_tokens) + REPAIR_CRITIQUE_ALLOWANCE_TOKENS + margin


def fit_full_context_window(
    arm: "BaseLLMArm",
    sample: BenchmarkSample,
    task_type: str,
    out_tokens: int,
    *,
    s1_block: str = "",
    extra_reserve_tokens: int = 0,
    fixed_doc_text: str | None = None,
    fixed_doc_budget: int | None = None,
) -> FullContextWindowFit:
    """Shared head+tail window and exact fit check for full-context arms:
    ``exact_prompt + out_tokens + shared reserve (+ extra_reserve_tokens) <= capacity`` (``full_context_reserves``).

    With ``fixed_doc_text`` (the second fit of a critics arm, after its critic graph was built on that window) the
    window must fit as given; it is never repacked smaller (the graph would then hold facts the Reader cannot see):
    ``ContextOverflowError`` instead."""
    from src.core.lmstudio_client import ContextOverflowError
    from src.core.reader_tokenizer import exact_admission_context

    model_id = _reader_model_of(arm.client)
    capacity = _full_context_capacity(arm, sample)
    system_prompt = _full_context_system_prompt(arm, task_type)
    rt = arm._reader_tokenizer()
    _s1_cap, s1_part, tail_part = full_context_reserves(capacity, out_tokens)
    reserve = tail_part + (0 if s1_block else s1_part) + int(extra_reserve_tokens)

    def _build_user_prompt(doc_txt: str, is_full_doc: bool) -> str:
        if is_full_doc and not s1_block:
            return _arm_full_prompt_text(arm, sample)
        body = _join_stream1(s1_block, doc_txt)
        return f"Context:\n{body}\n\n{_arm_question_line(arm, sample, strip=False)}\nAnswer:"

    def _count_prompt(user_prompt: str) -> tuple[int, str]:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        if rt is not None:
            return rt.count_messages_tokens(msgs, model_name=model_id)
        sys_tok = TokenBudgeter.count_tokens(system_prompt) if system_prompt else 0
        usr_tok = TokenBudgeter.count_tokens(user_prompt)
        return sys_tok + usr_tok + 32, "cl100k_fallback"

    with exact_admission_context(True, rt):
        if fixed_doc_text is not None:
            user_prompt = _build_user_prompt(fixed_doc_text, is_full_doc=False)
            prompt_tok, tmpl_src = _count_prompt(user_prompt)
            if prompt_tok + int(out_tokens) + reserve > capacity:
                raise ContextOverflowError(
                    f"[{arm.arm_id}] fixed window + Stream 1 does not fit: {prompt_tok} + {out_tokens} + {reserve} > "
                    f"{capacity} (Stream 1 exceeded its reserve)"
                )
            return FullContextWindowFit(
                doc_text=fixed_doc_text,
                prompt=user_prompt,
                was_cut=fixed_doc_text != sample.context_text,
                capacity_tokens=capacity,
                doc_budget_tokens=fixed_doc_budget,
                prompt_tokens_exact=prompt_tok,
                chat_template_source=tmpl_src,
                packed=None,
            )

        full_user_prompt = _build_user_prompt(sample.context_text, is_full_doc=True)
        prompt_tok, tmpl_src = _count_prompt(full_user_prompt)
        if prompt_tok + int(out_tokens) + reserve <= capacity:
            return FullContextWindowFit(
                doc_text=sample.context_text,
                prompt=full_user_prompt,
                was_cut=False,
                capacity_tokens=capacity,
                doc_budget_tokens=None,
                prompt_tokens_exact=prompt_tok,
                chat_template_source=tmpl_src,
                packed=None,
            )

        raw_doc_tok = TokenBudgeter.count_tokens(sample.context_text)
        overhead = max(0, prompt_tok - raw_doc_tok)
        doc_budget = max(32, capacity - int(out_tokens) - reserve - overhead)
        if fixed_doc_budget is not None:
            doc_budget = min(doc_budget, max(32, int(fixed_doc_budget)))

        packed: PackedContext | None = None
        user_prompt = full_user_prompt
        new_tok = prompt_tok
        for _ in range(12):
            budgeter = TokenBudgeter(max(1, doc_budget), tokenizer=rt)
            packed = pack_window_exact(budgeter, sample.context_text)
            user_prompt = _build_user_prompt(packed.text, is_full_doc=False)
            new_tok, tmpl_src = _count_prompt(user_prompt)
            need = new_tok + int(out_tokens) + reserve
            if need <= capacity or doc_budget <= 32:
                break
            overshoot = need - capacity
            doc_budget = max(32, doc_budget - max(16, overshoot))
        if new_tok + int(out_tokens) + reserve > capacity:
            raise ContextOverflowError(
                f"[{arm.arm_id}] head+tail fit did not converge: {new_tok} + {out_tokens} + {reserve} > {capacity}"
            )

        return FullContextWindowFit(
            doc_text=packed.text if packed is not None else sample.context_text,
            prompt=user_prompt,
            was_cut=(not packed.is_exhausted) if packed is not None else False,
            capacity_tokens=capacity,
            doc_budget_tokens=doc_budget,
            prompt_tokens_exact=new_tok,
            chat_template_source=tmpl_src,
            packed=packed,
        )


@dataclass
class _CalibratedWindowFit:
    """Result of the ratio-mode head+tail cut + G1 calibrated Reader-token admission loop."""

    doc_text: str
    prompt: str
    packed: PackedContext
    was_cut: bool
    doc_budget_tokens: int
    initial_doc_budget_tokens: int
    window_tokens: int
    out_tokens: int
    capacity_tokens: int | None


def _fit_calibrated_head_tail_window(
    arm: "BaseLLMArm",
    sample: BenchmarkSample,
    window_tokens: int,
    *,
    initial_doc_budget: int | None = None,
    s1_block: str = "",
    prompt_extra_tokens: int = 0,
    tail_reserve_tokens: int = 0,
    max_doc_budget: int | None = None,
    cut_even_if_exhausted: bool = False,
) -> _CalibratedWindowFit:
    """Shared ratio-mode head+tail window and G1 calibrated Reader-token admission loop."""
    schema = resolve_reasoning_schema(arm.reasoning_config, _reader_model_of(arm.client))
    out_tokens = schema.max_tokens if schema is not None else int(arm.max_tokens or 1792)
    base_doc_budget = (
        int(initial_doc_budget)
        if initial_doc_budget is not None
        else (int(window_tokens) - int(out_tokens) - 2048)
    )
    s1_cost = TokenBudgeter.count_tokens(f"{s1_block}\n\n") if s1_block else 0
    if s1_block or max_doc_budget is not None:
        cap_budget = base_doc_budget if max_doc_budget is None else min(base_doc_budget, int(max_doc_budget))
        doc_budget = max(1, cap_budget - s1_cost)
    else:
        doc_budget = base_doc_budget
    packed = TokenBudgeter(doc_budget).pack_window(sample.context_text, mode="head_tail")
    capacity = getattr(getattr(arm.client, "admission", None), "capacity_tokens", None)
    cap_int = int(capacity) if isinstance(capacity, int) and capacity > 0 else None

    def _build_prompt(doc_txt: str, is_exhausted: bool) -> str:
        if is_exhausted and not s1_block:
            return _arm_full_prompt_text(arm, sample)
        body = _join_stream1(s1_block, doc_txt)
        return f"Context:\n{body}\n\n{_arm_question_line(arm, sample, strip=False)}\nAnswer:"

    prompt = _build_prompt(packed.text, packed.is_exhausted)
    if cap_int is not None and (not packed.is_exhausted or cut_even_if_exhausted):
        # G1: the packed request must pass admission on its calibrated Reader-token count (plus any D7 repair tail
        # reserve). If the window / 1.03 margin was not enough for this text, cut further HERE and record it.
        model_id = _reader_model_of(arm.client)
        beta = reader_ratio_upper_for(model_id)
        for _ in range(8):
            need = (
                calibrated_reader_tokens(TokenBudgeter.count_tokens(prompt) + int(prompt_extra_tokens), model_id)
                + int(out_tokens)
                + int(tail_reserve_tokens)
            )
            if need <= cap_int:
                break
            if packed.is_exhausted:
                doc_budget = min(doc_budget, max(1, TokenBudgeter.count_tokens(packed.text)))
            doc_budget = max(1, doc_budget - (int((need - cap_int) / beta) + 16))
            packed = TokenBudgeter(doc_budget).pack_window(sample.context_text, mode="head_tail")
            prompt = _build_prompt(packed.text, packed.is_exhausted)

    return _CalibratedWindowFit(
        doc_text=packed.text,
        prompt=prompt,
        packed=packed,
        was_cut=not packed.is_exhausted,
        doc_budget_tokens=doc_budget,
        initial_doc_budget_tokens=base_doc_budget,
        window_tokens=int(window_tokens),
        out_tokens=int(out_tokens),
        capacity_tokens=cap_int,
    )


def _record_ratio_window_cap_reached(
    arm_id: str,
    sample_id: str,
    prompt_words: int,
    fit: _CalibratedWindowFit,
) -> None:
    """Log ratio-mode head+tail window capping with BaseLLMArm's TruncationMonitor schema."""
    TruncationMonitor.record_window_cap_reached(
        arm_id=arm_id,
        sample_id=sample_id,
        details={
            "prompt_words": prompt_words,
            "doc_budget_tokens": fit.doc_budget_tokens,
            "initial_doc_budget_tokens": fit.initial_doc_budget_tokens,
            "extra_admission_cut_tokens": fit.initial_doc_budget_tokens - fit.doc_budget_tokens,
            "context_window_tokens": fit.window_tokens,
            "truncated_by_design": True,
        },
    )


# =============================================================================
# Arm 1: Base LLM (Zero-RAG Long Context Baseline)
# =============================================================================

class BaseLLMArm:
    """Arm 1: Zero-RAG Long-Context Baseline.

    Directly inputs the full context and query into the Reader LLM without retrieval.
    Configured with a 256K token context window on LFM3-1.7B (zero truncation) or 16K on Qwen3.5-4B.
    """

    arm_id: str = "base_llm"
    display_name: str = "Base LLM (Zero-RAG)"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        max_context_words: int = 200000,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        context_window_tokens: int | None = None,
        corpus_window_tokens: int | None = None,
        exact_admission: bool | None = None,
        lme_dates: bool = False,
        **kwargs: Any,
    ) -> None:
        self.reasoning_config = reasoning_config
        self.require_cache = require_cache
        self.lme_dates = bool(lme_dates)
        # Corpus suites (R3): the corpus is ~10^6 tokens, so the Base LLM gets it under the existing over-length
        # convention (head_tail packing; window = loaded context / 1.03, set by the runner). Required for a corpus sample.  # noqa: E501
        self.corpus_window_tokens = corpus_window_tokens
        self.stores_dir = Path(kwargs.get("stores_dir", data_rel("cache", "stores")))
        self.extractor_id = kwargs.get("extractor_id", PLAN06_EXTRACTOR_ID)
        # Token-based window (Qwen secondary, EXP-30): the document is head_tail-truncated by design to
        # context_window_tokens - max_tokens - 2,048 and the sample is flagged `truncated_by_design`.
        self.context_window_tokens = context_window_tokens
        self.exact_admission = bool(exact_admission) if exact_admission is not None else None
        self.client = client
        self.max_context_words = max_context_words
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens

    def _exact_admission_flag(self) -> bool:
        from src.core.reader_tokenizer import exact_admission_enabled

        return bool(self.exact_admission) if self.exact_admission is not None else exact_admission_enabled(self.client)

    def _reader_tokenizer(self) -> Any:
        """The Reader's tokenizer when this arm's exact-admission flag is on (the arm flag alone suffices: an arm
        built with ``exact_admission=True`` loads the tokenizer itself instead of silently taking the ratio path)."""
        from src.core.reader_tokenizer import active_reader_tokenizer, load_reader_tokenizer

        if not self._exact_admission_flag():
            return None
        model_id = _reader_model_of(self.client)
        rt = active_reader_tokenizer(self.client, model_id)
        if rt is None and self.exact_admission:
            rt = load_reader_tokenizer(model_id).tokenizer
        if self.exact_admission and self.client is not None and getattr(self.client, "exact_admission", None) is False:
            logger.warning(
                "[ADMISSION] %s: arm exact_admission=True but the client flag is off; the client admits with the "
                "ratio estimate (start the run with --exact-admission)", self.arm_id,
            )
        return rt

    def _exact_admission_on(self) -> bool:
        """True only in ``exact_tokenizer`` mode: flag on AND the Reader's GGUF tokenizer loaded. With the flag on but
        no tokenizer (``overflow_retry``) the arm keeps the calibrated ratio window and the client cuts on overflow."""
        return self._reader_tokenizer() is not None

    def _doc_sample(self, sample: BenchmarkSample) -> BenchmarkSample:
        """Corpus suites: the sample with the corpus as its document (passages in file order, joined). Other samples
        are returned unchanged."""
        ref = corpus_ref_of(sample)
        if ref is None or (sample.context_text or "").strip():
            return sample
        cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id)
        return dataclasses.replace(sample, context_text=cstore.joined_text())

    def _corpus_doc_tokens(self) -> int:
        """Document tokens a Base LLM may read from a corpus: ``window - max_tokens - 2048`` (the BaseLLMArm window rule)."""  # noqa: E501
        if not self.corpus_window_tokens:
            raise ArmFallbackError(
                f"[{self.arm_id}] a corpus suite needs corpus_window_tokens (loaded context / 1.03); "
                "refusing to send a ~10^6 token corpus to the Reader"
            )
        schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
        out_tokens = schema.max_tokens if schema is not None else int(self.max_tokens or 1792)
        return int(self.corpus_window_tokens) - int(out_tokens) - 2048

    async def evaluate_sample(self, sample: BenchmarkSample) -> ArmSampleResult:
        from src.core.lmstudio_client import allow_document_cut

        with allow_document_cut(True):  # full-context arm: a server overflow cuts the document (logged), P8-E
            return await self._evaluate_sample_full(sample)

    async def _evaluate_sample_full(self, sample: BenchmarkSample) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)

            is_corpus = corpus_ref_of(sample) is not None
            window_tokens = self.context_window_tokens or (self.corpus_window_tokens if is_corpus else None)
            if is_corpus and not window_tokens:
                self._corpus_doc_tokens()  # raises ArmFallbackError: no silent full-corpus prompt
            sample = self._doc_sample(sample)
            words = sample.context_text.split()
            was_window_capped = False
            packed_to_budget = False
            doc_budget = 0
            exact_fit: FullContextWindowFit | None = None
            exact_on = self._exact_admission_on()
            if exact_on:
                schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
                out_tokens = schema.max_tokens if schema is not None else int(self.max_tokens or 1792)
                exact_fit = fit_full_context_window(self, sample, task_type, out_tokens)
                prompt = exact_fit.prompt
                window_tokens = exact_fit.capacity_tokens
                if exact_fit.was_cut:
                    was_window_capped = True
                    packed_to_budget = True
                    doc_budget = int(exact_fit.doc_budget_tokens or 0)
                    TruncationMonitor.record_window_cap_reached(
                        arm_id=self.arm_id,
                        sample_id=sample.sample_id,
                        details={
                            "prompt_words": len(words),
                            "doc_budget_tokens": doc_budget,
                            "context_window_tokens": exact_fit.capacity_tokens,
                            "prompt_tokens_exact": exact_fit.prompt_tokens_exact,
                            "chat_template_source": exact_fit.chat_template_source,
                            "admission_mode": "exact_tokenizer",
                            "truncated_by_design": True,
                        },
                    )
            elif window_tokens:
                cal_fit = _fit_calibrated_head_tail_window(self, sample, int(window_tokens))
                prompt = cal_fit.prompt
                if cal_fit.was_cut:
                    was_window_capped = True
                    packed_to_budget = True
                    doc_budget = cal_fit.doc_budget_tokens
                    _record_ratio_window_cap_reached(self.arm_id, sample.sample_id, len(words), cal_fit)
            elif len(words) > self.max_context_words:
                if self.max_context_words < 100000:
                    # Secondary 16K model architectural window cap on >16K scaling sample (Guardrail 11)
                    was_window_capped = True
                    TruncationMonitor.record_window_cap_reached(
                        arm_id=self.arm_id,
                        sample_id=sample.sample_id,
                        details={"prompt_words": len(words), "max_context_words": self.max_context_words},
                    )
                    head_w = int(self.max_context_words * 0.72)
                    tail_w = self.max_context_words - head_w
                    truncated_ctx = (
                        " ".join(words[:head_w])
                        + f"\n\n[... context capped at {self.max_context_words} words for 16K secondary backbone ...]\n\n"
                        + " ".join(words[-tail_w:])
                    )
                    prompt = f"Context:\n{truncated_ctx}\n\n{_arm_question_line(self, sample, strip=False)}\nAnswer:"
                else:
                    # Unexpected truncation on primary 256K backbone (Guardrail 11 violation)
                    TruncationMonitor.record_error(
                        TruncationMonitor.INPUT_CONTEXT_TRUNCATED,
                        arm_id=self.arm_id,
                        sample_id=sample.sample_id,
                        details={"prompt_words": len(words), "max_context_words": self.max_context_words},
                    )
                    prompt = _arm_full_prompt_text(self, sample)
            else:
                prompt = _arm_full_prompt_text(self, sample)

            raw_res = ""
            pred_ans = ""
            thinking_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            thinking_tokens = 0
            thinking_truncated = False
            reader_ms = 0.0

            reader_comps: list[Any] = []
            t_read0 = time.perf_counter()
            if self.client is not None and self.client.is_healthy:
                base_max_tok = 1792
                eff_max_tokens = self.max_tokens if self.max_tokens is not None else (base_max_tok + max(0, self.thinking_budget))
                with (packed_prompt_admission() if packed_to_budget else contextlib.nullcontext()):
                    comp, pred_ans, _schema = await reader_turn(
                        self.client, prompt, "base", self.prompt_style, task_type,
                        self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                    )
                reader_comps.append(comp)
                raw_res = comp.content
                thinking_text = comp.thinking_text or ""
                prompt_tokens = comp.prompt_tokens
                completion_tokens = comp.completion_tokens
                thinking_tokens = comp.thinking_tokens
                thinking_truncated = comp.thinking_truncated
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)
            else:
                # Honest offline behavior: never leak sample.ground_truth (HARN #1)
                _require_live_reader(self.arm_id, self.client, getattr(self, "require_cache", False))
                pred_ans = "unknown"
                raw_res = f"FINAL_ANSWER: {pred_ans}"
                thinking_text = ""
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            ingestion_ms = max(0.001, lat_ms - reader_ms)
            if not thinking_tokens and thinking_text:
                thinking_tokens = _exact_or_approx_thinking_tokens(thinking_text, self.client)

            adm_fields = _admission_trace_fields(reader_comps, self.client)
            if exact_fit is not None:
                adm_fields.setdefault("prompt_tokens_exact", exact_fit.prompt_tokens_exact)
                if exact_fit.chat_template_source:
                    adm_fields.setdefault("chat_template_source", exact_fit.chat_template_source)

            meta: dict[str, Any] = {
                "prompt_words": len(words),
                "truncated": was_window_capped,
                "context_window_tokens": window_tokens or (262144 if self.max_context_words >= 100000 else 16384),
                **({"doc_budget_tokens": doc_budget} if packed_to_budget else {}),
                **_corpus_extras(sample),
                "golden_recall_at_b": compute_golden_recall_at_b(prompt, sample.supporting_facts, sample.gold_triples),
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": 0.0,
                "critic_ms": 0.0,
                "reader_ms": reader_ms,
                "cache_hit": False,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **adm_fields,
                **telemetry_from_completions(reader_comps),
                **no_retrieval_trace_fields("full_context"),
                "truncated_by_design": was_window_capped,
            }
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err

            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=raw_res,
                latency_ms=lat_ms,
                num_rounds=0,
                retrieved_chunk_count=0,
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Arm 2: Dense RAG (Standard Top-k Chunk Embedding Retrieval)
# =============================================================================

class DenseRAGArm(_BudgetedPassageMixin):
    """Arm 2: Standard Top-k Chunk Dense RAG.

    Discourse chunking (150-word windows) + Qwen3-Embedding-0.6B (MRL 256-D float32)
    + Cosine retrieval top-5 (chronological) -> Reader LLM.
    """

    arm_id: str = "dense_rag"
    display_name: str = "Dense RAG (Top-5)"
    tuned_key: str = "dense_rag"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        top_k: int = 5,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        stores_dir: Path | str = data_rel("cache", "stores"),
        extractor_id: str = PLAN06_EXTRACTOR_ID,
        tuned_config: TunedConfig | Path | str | None = None,
        lme_dates: bool = False,
        **kwargs: Any,
    ) -> None:
        self.tuned = load_tuned_config(tuned_config)  # plan07 S4.3: dev-tuned (chunk, k) per budget; None = defaults
        self.reasoning_config = reasoning_config
        self.require_cache = require_cache
        self.lme_dates = bool(lme_dates)
        self.stores_dir = Path(stores_dir)  # corpus suites: <stores_dir>/<extractor_id>/corpus/<corpus_id>
        self.extractor_id = extractor_id
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.top_k = top_k
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:
        """Full dense ranking over *all* chunks (no ``top_k`` cut), computed once per sample and cached."""
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        return await cache.get_or_compute(_rank_key(sample), lambda: self._compute_ranking(sample))

    def _corpus_store(self, sample: BenchmarkSample) -> CorpusStore | None:
        """The shared corpus store of a corpus-suite sample (None for an ordinary per-question sample)."""
        ref = corpus_ref_of(sample)
        if ref is None:
            return None
        return CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=self.require_cache)

    # -- plan07 S4.3: dev-tuned chunk size and k per budget (output/v7_runs/EXP-36/dense_hybrid_tuning.json)
    def tuned_setting(self, token_budget: int | None) -> TunedSetting | None:
        """The tuned ``(chunk_tokens, k)`` for budget B, or None (no file in use, or no budget: defaults)."""
        if self.tuned is None or token_budget is None:
            return None
        return self.tuned.setting(self.tuned_key, int(token_budget))

    def _tuned_meta(self, token_budget: int | None) -> dict[str, Any]:
        st = self.tuned_setting(token_budget)
        return {
            "tuned_source": "file" if st is not None else "default",
            "tuned_config_sha256": self.tuned.sha256 if self.tuned is not None else None,
            "tuned_chunk_tokens": st.chunk_tokens if st is not None else None,
            "tuned_k": st.k if st is not None else None,
        }

    def _ingester_for_tokens(self, chunk_tokens: int, text: str) -> NeuralSpanRelationIngester:
        """The arm's chunker with a ``chunk_tokens`` window on this document (a copy of the shared ingester)."""
        return chunker_for(self.ingester, chunk_tokens, text)

    async def ranked_candidates_at(self, sample: BenchmarkSample, chunk_tokens: int | None) -> RankedCandidates:
        """Full ranking with the chunker set to ``chunk_tokens`` (None: the arm's own ingester). Corpus suites: the
        passage is the unit, so the chunk size is irrelevant and one ranking serves every chunk size."""
        if chunk_tokens is None:
            return await self.ranked_candidates(sample)
        corpus = corpus_ref_of(sample) is not None
        ing = None if corpus else self._ingester_for_tokens(int(chunk_tokens), sample.context_text)
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        key = (*_rank_key(sample), None if corpus else int(chunk_tokens))
        return await cache.get_or_compute(key, lambda: self._compute_ranking(sample, ing))

    async def _ranked_for_budget(self, sample: BenchmarkSample, token_budget: int | None) -> RankedCandidates:
        st = self.tuned_setting(token_budget)
        return await self.ranked_candidates_at(sample, st.chunk_tokens if st is not None else None)

    def _budget_candidates(self, rc: RankedCandidates, token_budget: int | None) -> list[ScoredPassage]:
        st = self.tuned_setting(token_budget)
        return list(rc.passages[: st.k]) if st is not None else list(rc.passages)

    def _chunks_of(self, sample: BenchmarkSample, ingester: NeuralSpanRelationIngester | None = None) -> list[str]:
        """The arm's chunking of the document (shared by Dense and Hybrid RAG). Corpus suites: passage = unit."""
        cstore = self._corpus_store(sample)
        if cstore is not None:
            return cstore.passage_texts()
        chunks_info = (ingester or self.ingester).chunk_text(sample.context_text)
        return [c[2] for c in chunks_info] if chunks_info else [sample.context_text]

    ann: Any = None  # plan07 S5 scale track: an ann_index.AnnConfig for the dense scores (None = brute force)
    mmap_embeddings: bool = False  # scale track: corpus passage matrix as a read-only np.memmap (same values)

    def _cosine_scores(self, query: np.ndarray, mat: np.ndarray, cache_key: Any = None) -> np.ndarray:
        """Cosine of the query to every row: brute force (default) or, with ``self.ann``, from a vector index (the first
        ``ann.depth`` rows get their exact cosine, the rest the floor score; see ``ann_index.ann_dense_scores``)."""
        ann = self.ann
        n_rows = 1 if np.ndim(mat) == 1 else len(mat)
        if ann is None or n_rows < int(getattr(ann, "min_rows", 0)):
            return _compute_chunk_similarities(query, mat)
        from src.retrieval.ann_index import ann_dense_scores

        cache = self.__dict__.setdefault("_ann_index_cache", {})
        return ann_dense_scores(mat, query, ann, index_cache=cache, cache_key=cache_key)

    async def _dense_scores(self, sample: BenchmarkSample, chunks: Sequence[str]) -> tuple[np.ndarray, str]:
        """Dense (or, offline and not under require_cache, lexical-fallback) similarity of every chunk to the query.

        Returns ``(scores, retrieval_source)``; a single chunk scores 1.0. Shared by Dense and Hybrid RAG.
        """
        if len(chunks) == 1:
            return np.ones(1, dtype=np.float32), "dense"
        cstore = self._corpus_store(sample)
        if cstore is not None:
            # R3: passages are embedded ONCE per (corpus, embedder) and cached; a question embeds only its query
            try:
                mat = await corpus_passage_matrix(
                    cstore, self.client, require_cache=self.require_cache, mmap=self.mmap_embeddings
                )
                if mat is not None:
                    q = await self.client.embed_texts(
                        [format_embedding_query(sample.query)], matryoshka_dim=256, quantize_int8=False
                    )
                    key = ("corpus", id(mat))  # the corpus matrix is cached per store, so its id is stable
                    if self.ann is None:  # brute force is a pure numpy function: off the event loop (same values)
                        return await asyncio.to_thread(_compute_chunk_similarities, np.asarray(q)[0], mat), "dense"
                    return self._cosine_scores(np.asarray(q)[0], mat, cache_key=key), "dense"
            except CacheMissError:
                raise
            except Exception as exc:
                raise ArmFallbackError(f"[{self.arm_id}] dense retrieval failed on {sample.sample_id}: {exc}") from exc
        elif self.client is not None and self.client.is_healthy:
            try:
                q_embs, c_embs = await embed_query_and_texts(
                    self.client,
                    format_embedding_query(sample.query),
                    list(chunks),
                    kind="dense_chunks",
                    matryoshka_dim=256,
                    quantize_int8=False,
                )
                return self._cosine_scores(q_embs[0], c_embs), "dense"
            except CacheMissError:
                raise
            except Exception as exc:
                raise ArmFallbackError(f"[{self.arm_id}] dense retrieval failed on {sample.sample_id}: {exc}") from exc
        if self.require_cache:
            raise ArmFallbackError(f"[{self.arm_id}] embedder unavailable under require_cache=True; no lexical substitution")
        # Offline lexical overlap ranking (unit tests only; flagged as a fallback source)
        q_words = set(re.findall(r"\w{3,}", sample.query.lower()))
        scores = np.array([len(q_words & set(re.findall(r"\w{3,}", c.lower()))) for c in chunks], dtype=np.float32)
        return scores, "lexical_fallback"

    async def _compute_ranking(
        self, sample: BenchmarkSample, ingester: NeuralSpanRelationIngester | None = None
    ) -> RankedCandidates:
        t_ing0 = time.perf_counter()
        chunks = self._chunks_of(sample, ingester)
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

        t_ret0 = time.perf_counter()
        scores, source = await self._dense_scores(sample, chunks)
        if len(chunks) == 1:
            order = [0]
        elif source == "dense":
            order = [int(i) for i in np.argsort(scores)[::-1]]
        else:
            order = [int(i) for i in np.argsort(-scores, kind="stable")]
        require_nonempty_ranking(self.arm_id, sample.sample_id, order, self.require_cache)
        passages = [ScoredPassage(i, chunks[i], float(scores[i])) for i in order]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=passages,
            retrieval_source=source,
            n_chunks_total=len(chunks),
            trace=_fidelity_fields(source, chunks, order, SECTION8_TOP_K),
            extras=_corpus_extras(sample),
            ingestion_ms=ingestion_ms,
            ranking_ms=max(0.001, (time.perf_counter() - t_ret0) * 1000.0),
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        """``token_budget=None``: the Section 7 top-k path, unchanged. ``token_budget=B``: Section 8 budgeted packing."""
        if token_budget is None:
            if corpus_ref_of(sample) is not None:
                return await _evaluate_ranked_top_k(self, sample)  # corpus: the top_k passages of the full ranking
            return await self._evaluate_sample_top_k(sample)
        return await self._evaluate_budgeted(sample, int(token_budget))

    async def _evaluate_sample_top_k(self, sample: BenchmarkSample) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)

            # 1. Chunk document (timed: ingestion_ms)
            t_ing0 = time.perf_counter()
            chunks_info = self.ingester.chunk_text(sample.context_text)
            chunks = [c[2] for c in chunks_info] if chunks_info else [sample.context_text]
            ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

            # 2. Embedding Retrieval (full float32, chronological) (timed: retrieval_ms)
            t_ret0 = time.perf_counter()
            retrieved_chunks: list[str] = []
            ranking_idx: list[int]
            retrieval_source = "dense"
            if len(chunks) <= self.top_k:
                retrieved_chunks = chunks
                ranking_idx = list(range(len(chunks)))
            elif self.client is not None and self.client.is_healthy:
                # Fetch embeddings in full float32 (quantize_int8=False)
                try:
                    q_embs, c_embs = await embed_query_and_texts(
                        self.client,
                        format_embedding_query(sample.query),
                        chunks,
                        kind="dense_chunks",
                        matryoshka_dim=256,
                        quantize_int8=False,
                    )
                    scores = _compute_chunk_similarities(q_embs[0], c_embs)
                except CacheMissError:
                    raise
                except Exception as exc:
                    raise ArmFallbackError(f"[dense_rag] dense retrieval failed on {sample.sample_id}: {exc}") from exc
                ranking_idx = [int(i) for i in np.argsort(scores)[::-1][: self.top_k]]
                retrieved_chunks = [chunks[i] for i in sorted(ranking_idx)]
            else:
                if self.require_cache:
                    raise ArmFallbackError("[dense_rag] embedder unavailable under require_cache=True; no lexical substitution")
                # Offline lexical/ngram overlap ranking (unit tests only; flagged as a fallback source)
                retrieval_source = "lexical_fallback"
                q_words = set(re.findall(r"\w{3,}", sample.query.lower()))
                scored = []
                for idx, c in enumerate(chunks):
                    c_words = set(re.findall(r"\w{3,}", c.lower()))
                    overlap = len(q_words & c_words)
                    scored.append((overlap, idx, c))
                scored.sort(key=lambda x: x[0], reverse=True)
                ranking_idx = [idx for _, idx, _ in scored[: self.top_k]]
                retrieved_chunks = [chunks[i] for i in sorted(ranking_idx)]
            require_nonempty_ranking(self.arm_id, sample.sample_id, retrieved_chunks, self.require_cache)

            # 3. Prompt Assembly & Generation
            if self.lme_dates and has_structured_timestamps(sample):
                date_map = chunk_session_dates(sample, chunks_info)
                sel_indices = sorted(ranking_idx)
                if date_map and len(sel_indices) == len(retrieved_chunks):
                    retrieved_chunks = [
                        prefix_session_date(p, date_map.get(idx, ""))
                        for idx, p in zip(sel_indices, retrieved_chunks)
                    ]
            passages_text = "\n\n".join(f"[Passage {i+1}] {p.strip()}" for i, p in enumerate(retrieved_chunks))
            prompt = (
                f"Context Passages:\n{passages_text}\n\n"
                f"{_arm_question_line(self, sample)}\n"
                f"Answer:"
            )
            retrieval_ms = max(0.001, (time.perf_counter() - t_ret0) * 1000.0)

            raw_res = ""
            pred_ans = ""
            thinking_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            thinking_tokens = 0
            thinking_truncated = False
            reader_ms = 0.0

            reader_comps: list[Any] = []
            t_read0 = time.perf_counter()
            if self.client is not None and self.client.is_healthy:
                base_max_tok = 1792
                eff_max_tokens = self.max_tokens if self.max_tokens is not None else (base_max_tok + max(0, self.thinking_budget))
                comp, pred_ans, _schema = await reader_turn(
                    self.client, prompt, "rag", self.prompt_style, task_type,
                    self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                )
                reader_comps.append(comp)
                raw_res = comp.content
                thinking_text = comp.thinking_text or ""
                prompt_tokens = comp.prompt_tokens
                completion_tokens = comp.completion_tokens
                thinking_tokens = comp.thinking_tokens
                thinking_truncated = comp.thinking_truncated
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)
            else:
                # Honest offline behavior: never leak sample.ground_truth (HARN #1)
                _require_live_reader(self.arm_id, self.client, getattr(self, "require_cache", False))
                pred_ans = "unknown"
                raw_res = f"FINAL_ANSWER: {pred_ans}"
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            if not thinking_tokens and thinking_text:
                thinking_tokens = _exact_or_approx_thinking_tokens(thinking_text, self.client)

            meta: dict[str, Any] = {
                "retrieved_chunks": retrieved_chunks,
                "golden_recall_at_b": compute_golden_recall_at_b(retrieved_chunks, sample.supporting_facts, sample.gold_triples),
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": retrieval_ms,
                "critic_ms": 0.0,
                "reader_ms": reader_ms,
                "cache_hit": False,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **_admission_trace_fields(reader_comps, self.client),
                **telemetry_from_completions(reader_comps),
                **_fidelity_fields(retrieval_source, chunks, ranking_idx, self.top_k),
            }
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err
            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=raw_res,
                latency_ms=lat_ms,
                num_rounds=0,
                retrieved_chunk_count=len(retrieved_chunks),
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Arm 3: HippoRAG 2 (Faithful OSU-NLP-Group/HippoRAG Baseline)
# =============================================================================

class HippoRAG2Arm(_BudgetedPassageMixin):
    """Arm 3: Faithful OSU-NLP-Group/HippoRAG 2 Baseline.

    Faithfully reproduces the official HippoRAG 2 architecture (Bernal et al. / OSU-NLP-Group):
    1. Zero-truncation 100% document chunking into passages (150-word windows).
    2. Official LLM OpenIE (NER + Triple extraction) with persistent SQLite caching.
    3. Bipartite Phrase + Passage Graph with dense float32 Synonymy Edges (cos >= 0.80, top-20 neighbors).
    4. Query-to-fact dense scoring + Recognition Memory (DSPyFilter LLM filter with top-5 fallback).
    5. Hybrid Phrase + Passage Personalized PageRank (damping = 0.50, passage_node_weight = 0.05).
    6. Prompt Reader LLM with chronologically ordered top-k retrieved passages.
    """

    arm_id: str = "hipporag2"
    display_name: str = "HippoRAG 2 (Faithful LLM OpenIE + Hybrid PPR)"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        damping: float = 0.5,
        max_iter: int = 15,
        top_k: int = 5,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        require_cache: bool = False,
        lme_dates: bool = False,
        **kwargs: Any,
    ) -> None:
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.damping = damping
        self.max_iter = max_iter
        self.top_k = top_k
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.require_cache = require_cache
        self.lme_dates = bool(lme_dates)
        self.reasoning_directive = kwargs.get("reasoning_directive", None)
        self.max_tokens = kwargs.get("max_tokens", None)
        self.reasoning_config = kwargs.get("reasoning_config", "__default__")
        self.cache = HippoRAGOpenIECache.get_instance()
        self.stores_dir = Path(kwargs.get("stores_dir", data_rel("cache", "stores")))
        self.extractor_id = kwargs.get("extractor_id", PLAN06_EXTRACTOR_ID)
        self.retriever = CorpusHippoRAG2Retriever(
            client=client,
            damping=damping,
            passage_node_weight=0.05,
            synonymy_edge_sim_threshold=0.80,
            max_concurrency=4,
            require_cache=require_cache,
        )

    async def _extract_triples_for_passage(self, passage: str) -> list[tuple[str, str, str]]:
        """Extract (Subject, Predicate, Object) triples using official HippoRAG LLM OpenIE."""
        triples, _ = await self.retriever._extract_openie_for_passage(passage)
        return triples

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:
        """Full HippoRAG 2 PPR ranking over *all* passages (no ``top_k`` cut), computed once per sample and cached."""
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        return await cache.get_or_compute(_rank_key(sample), lambda: self._compute_ranking(sample))

    async def _compute_corpus_ranking(self, sample: BenchmarkSample, ref: Any) -> RankedCandidates:
        """R3: rank EVERY passage of the shared corpus on the corpus graph built once from the cached triples."""
        t_ing0 = time.perf_counter()
        cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=self.require_cache, need_graph=True)  # noqa: E501
        passages = cstore.passage_texts()
        try:
            index = await self.retriever.corpus_index(cstore, require_cache=self.require_cache)
        except (ArmFallbackError, CacheMissError):
            raise
        except Exception as exc:
            raise ArmFallbackError(f"[hipporag2] corpus graph unavailable for {ref.corpus_id}: {exc}") from exc
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)
        t_ret0 = time.perf_counter()
        stats: dict[str, Any] = {}
        try:
            order = await self.retriever.retrieve_corpus(sample.query, index, passages, stats=stats)
        except (ArmFallbackError, CacheMissError):
            raise
        except Exception as exc:
            raise ArmFallbackError(f"[hipporag2] corpus retrieval failed on {sample.sample_id}: {exc}") from exc
        require_nonempty_ranking(self.arm_id, sample.sample_id, order, self.require_cache)
        if sorted(order) != list(range(len(passages))):
            raise ArmFallbackError(f"[hipporag2] corpus retriever returned an incomplete ranking for {sample.sample_id}")  # noqa: E501
        n = len(order)
        ranked = [ScoredPassage(i, passages[i], float(n - r)) for r, i in enumerate(order)]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=ranked,
            retrieval_source="hipporag2_ppr",
            n_chunks_total=n,
            trace=_fidelity_fields("hipporag2_ppr", passages, order, SECTION8_TOP_K),
            extras={
                "hipporag2_filter_ran": bool(stats.get("hipporag2_filter_ran", False)),
                "hipporag2_filter_empty": bool(stats.get("hipporag2_filter_empty", False)),
                "hipporag2_filter_error": bool(stats.get("hipporag2_filter_error", False)),
                "hipporag2_dense_fallback": bool(stats.get("hipporag2_dense_fallback", False)),
                "cache_hit": True,
                **_corpus_extras(sample),
            },
            ingestion_ms=ingestion_ms,
            ranking_ms=max(0.001, (time.perf_counter() - t_ret0) * 1000.0),
        )

    def _passages_of(self, sample: BenchmarkSample) -> list[str]:
        chunks_info = self.ingester.chunk_text(sample.context_text)
        return [c[2] for c in chunks_info] if chunks_info else ([sample.context_text] if sample.context_text else [])

    async def _compute_ranking(self, sample: BenchmarkSample) -> RankedCandidates:
        ref = corpus_ref_of(sample)
        if ref is not None:
            return await self._compute_corpus_ranking(sample, ref)
        t_ing0 = time.perf_counter()
        passages = self._passages_of(sample)
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

        t_ret0 = time.perf_counter()
        stats: dict[str, Any] = {}
        if len(passages) == 1:
            order = [0]
        else:
            try:
                await self.retriever.retrieve(
                    query=sample.query, passages=passages, top_k=len(passages), stats=stats, full_ranking=True,
                )
            except (ArmFallbackError, CacheMissError):
                raise
            except Exception as exc:
                raise ArmFallbackError(f"[hipporag2] retrieval failed on {sample.sample_id}: {exc}") from exc
            order = list(stats.get("ranking_indices") or [])
        # G10: an empty / partial ranking is an error; never substitute document order.
        require_nonempty_ranking(self.arm_id, sample.sample_id, order, self.require_cache)
        if len(order) != len(passages) or sorted(order) != list(range(len(passages))):
            raise ArmFallbackError(f"[hipporag2] retriever returned an incomplete ranking for {sample.sample_id}")
        n = len(order)
        ranked = [ScoredPassage(i, passages[i], float(n - r)) for r, i in enumerate(order)]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=ranked,
            retrieval_source="hipporag2_ppr",
            n_chunks_total=n,
            trace=_fidelity_fields("hipporag2_ppr", passages, order, SECTION8_TOP_K),
            extras={
                "hipporag2_filter_ran": bool(stats.get("hipporag2_filter_ran", False)),
                "hipporag2_filter_empty": bool(stats.get("hipporag2_filter_empty", False)),
                "hipporag2_filter_error": bool(stats.get("hipporag2_filter_error", False)),
                "cache_hit": bool(getattr(self.retriever, "last_cache_hit", False)),
            },
            ingestion_ms=ingestion_ms,
            ranking_ms=max(0.001, (time.perf_counter() - t_ret0) * 1000.0),
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        """``token_budget=None``: the Section 7 top-k path, unchanged. ``token_budget=B``: Section 8 budgeted packing."""
        if token_budget is None:
            if corpus_ref_of(sample) is not None:
                return await _evaluate_ranked_top_k(self, sample)
            return await self._evaluate_sample_top_k(sample)
        return await self._evaluate_budgeted(sample, int(token_budget))

    async def _evaluate_sample_top_k(self, sample: BenchmarkSample) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)

            # 1. Chunk document into passages (150-word windows) - 100% indexed (timed: ingestion_ms)
            t_ing0 = time.perf_counter()
            passages = self._passages_of(sample)
            ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

            # 2. Faithful HippoRAG 2 Retrieval over 100% of chunks (timed: retrieval_ms)
            t_ret0 = time.perf_counter()
            retrieved_passages: list[str] = []
            ranking_stats: dict[str, Any] = {}

            if len(passages) <= self.top_k:
                retrieved_passages = passages
                ranking_idx = list(range(len(passages)))
            else:
                try:
                    retrieved_passages = await self.retriever.retrieve(
                        query=sample.query,
                        passages=passages,
                        top_k=self.top_k,
                        stats=ranking_stats,
                    )
                except (ArmFallbackError, CacheMissError):
                    raise
                except Exception as exc:
                    raise ArmFallbackError(f"[hipporag2] retrieval failed on {sample.sample_id}: {exc}") from exc
                ranking_idx = list(ranking_stats.get("ranking_indices") or [])
            # G10: an empty ranking is an error; never substitute document order (passages[:top_k]).
            require_nonempty_ranking(self.arm_id, sample.sample_id, retrieved_passages, self.require_cache)
            if not ranking_idx:
                raise ArmFallbackError(f"[hipporag2] retriever returned no score ranking for {sample.sample_id}")

            # Prompt Reader LLM
            if self.lme_dates and has_structured_timestamps(sample):
                chunks_info = self.ingester.chunk_text(sample.context_text)
                date_map = chunk_session_dates(sample, chunks_info)
                sel_indices = sorted(ranking_idx[: len(retrieved_passages)])
                if date_map and len(sel_indices) == len(retrieved_passages):
                    retrieved_passages = [
                        prefix_session_date(p, date_map.get(idx, ""))
                        for idx, p in zip(sel_indices, retrieved_passages)
                    ]
            passages_text = "\n\n".join(f"[Passage {i+1}] {p.strip()}" for i, p in enumerate(retrieved_passages))
            prompt = (
                f"HippoRAG Retrieved Passages:\n{passages_text}\n\n"
                f"{_arm_question_line(self, sample)}\n"
                f"Answer:"
            )
            retrieval_ms = max(0.001, (time.perf_counter() - t_ret0) * 1000.0)

            raw_res = ""
            pred_ans = ""
            thinking_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            thinking_tokens = 0
            thinking_truncated = False
            reader_ms = 0.0

            reader_comps: list[Any] = []
            t_read0 = time.perf_counter()
            if self.client is not None and self.client.is_healthy:
                base_max_tok = 1792
                eff_max_tokens = self.max_tokens if self.max_tokens is not None else (base_max_tok + max(0, self.thinking_budget))
                comp, pred_ans, _schema = await reader_turn(
                    self.client, prompt, "rag", self.prompt_style, task_type,
                    self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                )
                reader_comps.append(comp)
                raw_res = comp.content
                thinking_text = comp.thinking_text or ""
                prompt_tokens = comp.prompt_tokens
                completion_tokens = comp.completion_tokens
                thinking_tokens = comp.thinking_tokens
                thinking_truncated = comp.thinking_truncated
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)
            else:
                # Honest offline behavior: never leak sample.ground_truth (HARN #1)
                _require_live_reader(self.arm_id, self.client, getattr(self, "require_cache", False))
                pred_ans = "unknown"
                raw_res = f"FINAL_ANSWER: {pred_ans}"
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            if not thinking_tokens and thinking_text:
                thinking_tokens = _exact_or_approx_thinking_tokens(thinking_text, self.client)

            meta: dict[str, Any] = {
                "retrieved_chunks": retrieved_passages,
                "golden_recall_at_b": compute_golden_recall_at_b(retrieved_passages, sample.supporting_facts, sample.gold_triples),
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": retrieval_ms,
                "critic_ms": 0.0,
                "reader_ms": reader_ms,
                "cache_hit": getattr(self.retriever, "last_cache_hit", False),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **_admission_trace_fields(reader_comps, self.client),
                **telemetry_from_completions(reader_comps),
                **_fidelity_fields("hipporag2_ppr", passages, ranking_idx, self.top_k),
            }
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err
            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=raw_res,
                latency_ms=lat_ms,
                num_rounds=0,
                retrieved_chunk_count=len(retrieved_passages),
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Arm 4: DecisionRAG (Hardware-Scaled Faithful DecisionRAG Baseline)
# =============================================================================

class DecisionRAGArm:
    """Arm 4: Hardware-Scaled Faithful DecisionRAG Baseline.

    Implements hierarchical coarse-to-fine tree search over 100% of document chunks
    (Wan et al., 2026 / jaredpalmer/kev):
    1. Partitions all chunks into contiguous super-nodes.
    2. Level 1: Coarse super-node scoring via single-pass choice logprobs + max dense similarity.
    3. Level 2: Fine leaf chunk scoring via prior-debiased choice logprobs + dense cosine fusion.
    4. Reader LLM inference over chronologically ordered top-k selected chunks.
    """

    arm_id: str = "decision_rag"
    display_name: str = "DecisionRAG (Hierarchical Tree Search)"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        top_k: int = 5,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        lme_dates: bool = False,
        **kwargs: Any,
    ) -> None:
        self.reasoning_config = reasoning_config
        self.require_cache = require_cache
        self.lme_dates = bool(lme_dates)
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.top_k = top_k
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens

    async def evaluate_sample(self, sample: BenchmarkSample) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)

            t_ing0 = time.perf_counter()
            chunks_info = self.ingester.chunk_text(sample.context_text)
            chunks = [c[2] for c in chunks_info] if chunks_info else [sample.context_text]
            ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

            t_ret0 = time.perf_counter()
            retrieved_chunks: list[str] = []
            tree_stats: dict[str, Any] = {}
            if len(chunks) <= self.top_k:
                retrieved_chunks = chunks
                ranking_idx = list(range(len(chunks)))
            else:
                chunk_embeddings = None
                query_embedding = None
                if self.client is not None and self.client.is_healthy:
                    all_texts = [format_embedding_query(sample.query)] + chunks
                    try:
                        embs = await self.client.embed_texts(all_texts, matryoshka_dim=256, quantize_int8=False)
                    except Exception as exc:
                        raise ArmFallbackError(f"[decision_rag] embedding failed on {sample.sample_id}: {exc}") from exc
                    query_embedding = embs[0]
                    chunk_embeddings = embs[1:]

                try:
                    retrieved_chunks = await navigate_hierarchical_tree(
                        query=sample.query,
                        chunks=chunks,
                        chunk_embeddings=chunk_embeddings,
                        query_embedding=query_embedding,
                        client=self.client,
                        top_k=self.top_k,
                        stats=tree_stats,
                        strict=self.require_cache,
                    )
                except ArmFallbackError:
                    raise
                except Exception as exc:
                    raise ArmFallbackError(f"[decision_rag] tree search failed on {sample.sample_id}: {exc}") from exc
                ranking_idx = list(tree_stats.get("ranking_indices") or [])
            require_nonempty_ranking(self.arm_id, sample.sample_id, retrieved_chunks, self.require_cache)
            if not ranking_idx:
                raise ArmFallbackError(f"[decision_rag] tree search returned no score ranking for {sample.sample_id}")
            retrieval_source = "decision_rag_tree" if (self.client is not None and self.client.is_healthy) else "lexical_fallback"

            # Feed selected chunks to Reader LLM
            if self.lme_dates and has_structured_timestamps(sample):
                date_map = chunk_session_dates(sample, chunks_info)
                sel_indices = sorted(ranking_idx[: len(retrieved_chunks)])
                if date_map and len(sel_indices) == len(retrieved_chunks):
                    retrieved_chunks = [
                        prefix_session_date(p, date_map.get(idx, ""))
                        for idx, p in zip(sel_indices, retrieved_chunks)
                    ]
            passages_text = "\n\n".join(f"[Passage {i+1}] {p.strip()}" for i, p in enumerate(retrieved_chunks))
            prompt = (
                f"DecisionRAG Selected Evidence:\n{passages_text}\n\n"
                f"{_arm_question_line(self, sample)}\n"
                f"Answer:"
            )
            retrieval_ms = max(0.001, (time.perf_counter() - t_ret0) * 1000.0)

            raw_res = ""
            pred_ans = ""
            thinking_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            thinking_tokens = 0
            thinking_truncated = False
            reader_ms = 0.0

            reader_comps: list[Any] = []
            t_read0 = time.perf_counter()
            if self.client is not None and self.client.is_healthy:
                base_max_tok = 1792
                eff_max_tokens = self.max_tokens if self.max_tokens is not None else (base_max_tok + max(0, self.thinking_budget))
                comp, pred_ans, _schema = await reader_turn(
                    self.client, prompt, "rag", self.prompt_style, task_type,
                    self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                )
                reader_comps.append(comp)
                raw_res = comp.content
                thinking_text = comp.thinking_text or ""
                prompt_tokens = comp.prompt_tokens
                completion_tokens = comp.completion_tokens
                thinking_tokens = comp.thinking_tokens
                thinking_truncated = comp.thinking_truncated
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)
            else:
                # Honest offline behavior: never leak sample.ground_truth (HARN #1)
                _require_live_reader(self.arm_id, self.client, getattr(self, "require_cache", False))
                pred_ans = "unknown"
                raw_res = f"FINAL_ANSWER: {pred_ans}"
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            if not thinking_tokens and thinking_text:
                thinking_tokens = _exact_or_approx_thinking_tokens(thinking_text, self.client)

            meta: dict[str, Any] = {
                "retrieved_chunks": retrieved_chunks,
                "golden_recall_at_b": compute_golden_recall_at_b(retrieved_chunks, sample.supporting_facts, sample.gold_triples),
                "router_prompt_chars": tree_stats.get("router_prompt_chars", 0),
                **_fidelity_fields(retrieval_source, chunks, ranking_idx, self.top_k),
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": retrieval_ms,
                "critic_ms": 0.0,
                "reader_ms": reader_ms,
                "cache_hit": False,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **_admission_trace_fields(reader_comps, self.client),
                **telemetry_from_completions(reader_comps),
            }
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err
            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=raw_res,
                latency_ms=lat_ms,
                num_rounds=0,
                retrieved_chunk_count=len(retrieved_chunks),
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Arm 5: LLM-Modulo Raw (Faithful karthikv792/LLMs-Planning Baseline)
# =============================================================================

def _answer_set_of(sample: BenchmarkSample) -> frozenset[str] | None:
    """The closed answer set the question declares: ``choices`` / ``answer_set`` metadata, else true/false/unknown in the query."""
    md = sample.metadata or {}
    for key in ("choices", "answer_set"):
        vals = md.get(key)
        if isinstance(vals, (list, tuple, set, frozenset)) and len(vals) > 0:
            return frozenset(str(v).strip().lower() for v in vals)
    q = sample.query.lower()
    if all(re.search(rf"\b{w}\b", q) for w in ("true", "false", "unknown")):
        return frozenset({"true", "false", "unknown"})
    return None


class LLMModuloRawArm:
    """Arm 5: Faithful karthikv792/LLMs-Planning Un-Grounded LLM-Modulo Baseline.

    Iterative generate-test-critique loop (K <= 2 rounds) operating over raw text chunks
    WITHOUT Dentate's compiled stateful hypergraph memory (interval_close) or Wavefront PPR.
    Indexes 100% of chunks with full-float32 dense retrieval (chronologically sorted)
    and verifies candidate responses with deterministic critics across all 9 suites.
    """

    arm_id: str = "llm_modulo_raw"
    display_name: str = "LLM-Modulo (no tools)"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        max_repair_rounds: int = 2,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        planner_solver: str = PLANNER_SOLVER_GENERAL,
        lme_dates: bool = False,
        sweep_repair_rounds: int | None = None,
        **kwargs: Any,
    ) -> None:
        """``sweep_repair_rounds``: EXP-62 K-sweep override (outside the main-table path; honoured only when given)."""
        if sweep_repair_rounds is not None and int(sweep_repair_rounds) < 0:
            raise ValueError(f"sweep_repair_rounds must be >= 0, got {sweep_repair_rounds}")
        self.planner_solver = validate_planner_solver(planner_solver)
        self.reasoning_config = reasoning_config
        self.require_cache = require_cache
        self.lme_dates = bool(lme_dates)
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.max_repair_rounds = int(sweep_repair_rounds) if sweep_repair_rounds is not None else max_repair_rounds
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens

    def _critique_candidate(
        self,
        sample: BenchmarkSample,
        candidate_answer: str,
        retrieved_chunks: list[str],
        plan_spec: dict[str, Any] | None = None,
    ) -> str | None:
        """Deterministic raw-text critique for LLM-Modulo generate-test-critique loop.
        Returns a constructive critique string if candidate fails verification, or None if valid.
        """
        cand = candidate_answer.strip()

        # 1. Plan check, driven by the input: a prompt-extracted plan specification is available (G14)
        if plan_spec:
            return _plan_critique(cand, plan_spec)

        # 2. Closed answer set {true, false, unknown}, declared by the question / choices metadata (G14)
        if _answer_set_of(sample) == frozenset({"true", "false", "unknown"}):
            norm_cand = cand.lower().strip(" \t\n\r.\"';:")
            if norm_cand not in ("true", "false", "unknown"):
                return (
                    f"The question requires the answer to be strictly 'true', 'false', or 'unknown'. "
                    f"Your answer '{cand}' is not one of these three valid options. "
                    f"Please output only 'true', 'false', or 'unknown'."
                )
            return None

        # 3. Data-driven choices (only if choices metadata is explicitly provided, BL #1)
        choices = sample.metadata.get("choices") if sample.metadata else None
        if choices and isinstance(choices, (list, tuple, set)) and len(choices) > 0:
            norm_choices = {str(c).strip().lower() for c in choices}
            if cand.lower() not in norm_choices and cand.strip("() \t\n\r.\"';:").lower() not in norm_choices:
                return (
                    f"The question requires selecting one of the valid choices: {list(choices)}. "
                    f"Your output '{cand}' is not among them. Please output one of the valid choices."
                )

        # 4. Check for empty candidate
        if not cand:
            return (
                "The answer cannot be empty. "
                "Please extract or synthesize the specific answer directly from the passages."
            )

        # 5. Abstention / 'unknown' critique: relax blanket unknown rejection (BL #2).
        # Reject 'unknown' only when the retrieved passages contain query-entity overlap >= 2 content tokens.
        passages_blob = " ".join(retrieved_chunks).lower()
        if cand.lower() == "unknown":
            q_tokens = [
                t for t in re.findall(r"\b[A-Za-z0-9_-]{3,}\b", sample.query.lower())
                if t not in {
                    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
                    "did", "was", "were", "are", "is", "the", "and", "that", "this", "from",
                    "with", "have", "has", "had", "for", "does", "not", "been"
                }
            ]
            overlap_count = sum(1 for t in set(q_tokens) if t in passages_blob)
            if overlap_count >= 2:
                return (
                    "Evidence relevant to the question was found in the retrieved passages. "
                    "Please extract or synthesize the specific answer directly from the passages rather than answering 'unknown'."
                )
            return None

        # 6. Grounding check: ensure answer has token overlap with the retrieved passages (unless yes/no question)
        if cand.lower() not in ("yes", "no"):
            cand_tokens = set(re.findall(r"\w{3,}", cand.lower()))
            if cand_tokens and not any(t in passages_blob for t in cand_tokens):
                return (
                    f"Your answer '{cand}' is not grounded in the provided passages. "
                    f"Please answer strictly using information supported by the passages."
                )

        # Chronological recency / update check, driven by the evidence (update markers in the last passage), not the suite
        if len(retrieved_chunks) > 1:
            first_chunk = retrieved_chunks[0].lower()
            last_chunk = retrieved_chunks[-1].lower()
            cand_lower = cand.lower()
            if cand_lower in first_chunk and cand_lower not in last_chunk:
                update_markers = ("moved to", "transferred", "deposited", "withdrew", "assigned", "now located", "points to")
                if any(m in last_chunk for m in update_markers):
                    return (
                        f"Warning: Passage evidence indicates a state transition or variable update in later passages. "
                        f"Verify whether '{cand}' represents an outdated historical state rather than the latest active state."
                    )

        return None

    def _chunks_of(self, sample: BenchmarkSample) -> list[str]:
        chunks_info = self.ingester.chunk_text(sample.context_text)
        return [c[2] for c in chunks_info] if chunks_info else [sample.context_text]

    async def evaluate_sample(self, sample: BenchmarkSample) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            plan_spec = await _plan_spec_for(sample, None, self.client, self.planner_solver)

            # 1. Chunk document (timed: ingestion_ms)
            t_ing0 = time.perf_counter()
            chunks = self._chunks_of(sample)
            ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

            # 2. Dense retrieval of top chunks in full float32 (sorted chronologically) (timed: retrieval_ms)
            t_ret0 = time.perf_counter()
            retrieved_chunks: list[str] = []
            ranking_idx: list[int]
            retrieval_source = "dense"
            if task_type == "planning":
                # plan07 C2: a planning prompt is one ~1K-token unit (worked example + [STATEMENT]); chunk-retrieval
                # dropped the instance, so the raw arm reads the whole prompt like every other PlanBench arm.
                retrieved_chunks = [sample.context_text]
                ranking_idx = [0]
                chunks = retrieved_chunks
                retrieval_source = "full_prompt"
            elif len(chunks) <= 5:
                retrieved_chunks = chunks
                ranking_idx = list(range(len(chunks)))
            elif self.client is not None and self.client.is_healthy:
                try:
                    q_embs, c_embs = await embed_query_and_texts(
                        self.client,
                        format_embedding_query(sample.query),
                        chunks,
                        kind="dense_chunks",
                        matryoshka_dim=256,
                        quantize_int8=False,
                    )
                    scores = _compute_chunk_similarities(q_embs[0], c_embs)
                except CacheMissError:
                    raise
                except Exception as exc:
                    raise ArmFallbackError(f"[llm_modulo_raw] dense retrieval failed on {sample.sample_id}: {exc}") from exc
                ranking_idx = [int(i) for i in np.argsort(scores)[::-1][:5]]
                retrieved_chunks = [chunks[i] for i in sorted(ranking_idx)]
            else:
                if self.require_cache:
                    raise ArmFallbackError("[llm_modulo_raw] embedder unavailable under require_cache=True; no lexical substitution")
                retrieval_source = "lexical_fallback"
                q_words = set(re.findall(r"\w{3,}", sample.query.lower()))
                scored = []
                for idx, c in enumerate(chunks):
                    c_words = set(re.findall(r"\w{3,}", c.lower()))
                    overlap = len(q_words & c_words)
                    scored.append((overlap, idx, c))
                scored.sort(key=lambda x: x[0], reverse=True)
                ranking_idx = [idx for _, idx, _ in scored[:5]]
                retrieved_chunks = [chunks[i] for i in sorted(ranking_idx)]
            require_nonempty_ranking(self.arm_id, sample.sample_id, retrieved_chunks, self.require_cache)
            retrieval_ms = max(0.001, (time.perf_counter() - t_ret0) * 1000.0)

            if self.lme_dates and has_structured_timestamps(sample) and task_type != "planning":
                chunks_info = self.ingester.chunk_text(sample.context_text)
                date_map = chunk_session_dates(sample, chunks_info)
                sel_indices = sorted(ranking_idx)
                if date_map and len(sel_indices) == len(retrieved_chunks):
                    retrieved_chunks = [
                        prefix_session_date(p, date_map.get(idx, ""))
                        for idx, p in zip(sel_indices, retrieved_chunks)
                    ]
            passages_text = "\n\n".join(f"[Passage {i+1}] {p.strip()}" for i, p in enumerate(retrieved_chunks))
            prompt = (
                f"Context Passages:\n{passages_text}\n\n"
                f"{_arm_question_line(self, sample)}\n"
                f"Answer:"
            )

            round_count = 0
            raw_res = ""
            pred_ans = ""
            thinking_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            thinking_tokens = 0
            thinking_truncated = False
            reader_ms = 0.0
            critic_ms = 0.0
            critique_history: list[str] = []

            reader_comps: list[Any] = []
            t_read0 = time.perf_counter()
            if self.client is not None and self.client.is_healthy:
                base_max_tok = 1792
                eff_max_tokens = self.max_tokens if self.max_tokens is not None else (base_max_tok + max(0, self.thinking_budget))
                comp, pred_ans, _schema = await reader_turn(
                    self.client, prompt, "rag", self.prompt_style, task_type,
                    self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                )
                reader_comps.append(comp)
                reader_ms += max(0.001, (time.perf_counter() - t_read0) * 1000.0)
                raw_res = comp.content
                thinking_text = comp.thinking_text or ""
                prompt_tokens += comp.prompt_tokens
                completion_tokens += comp.completion_tokens
                thinking_tokens += comp.thinking_tokens
                if comp.thinking_truncated:
                    thinking_truncated = True

                # In-Loop Modulo Critique across all 9 suites
                t_crit0 = time.perf_counter()
                critique = self._critique_candidate(sample, pred_ans, retrieved_chunks, plan_spec)
                critic_ms += max(0.001, (time.perf_counter() - t_crit0) * 1000.0)
                while critique is not None and round_count < self.max_repair_rounds:
                    round_count += 1
                    critique_history.append(critique)
                    repair_prompt = (
                        f"{prompt}\n\n"
                        f"Previous Draft Answer:\n{raw_res}\n\n"
                        f"Verification Critique: {critique}\n"
                        f"Please address the critique and provide the corrected final answer:"
                    )
                    t_rep_read = time.perf_counter()
                    repair_comp, pred_ans, _schema = await reader_turn(
                        self.client, repair_prompt, "rag", self.prompt_style, task_type,
                        self.thinking_budget, None, eff_max_tokens, self.reasoning_config,
                        include_thinking_rules=False,
                    )
                    reader_comps.append(repair_comp)
                    reader_ms += (time.perf_counter() - t_rep_read) * 1000.0
                    raw_res = repair_comp.content
                    completion_tokens += repair_comp.completion_tokens
                    if repair_comp.thinking_tokens > 0:
                        thinking_tokens += repair_comp.thinking_tokens
                    if repair_comp.thinking_truncated:
                        thinking_truncated = True
                    t_rep_crit = time.perf_counter()
                    critique = self._critique_candidate(sample, pred_ans, retrieved_chunks, plan_spec)
                    critic_ms += (time.perf_counter() - t_rep_crit) * 1000.0

            else:
                # Honest offline behavior: never leak sample.ground_truth (HARN #1)
                _require_live_reader(self.arm_id, self.client, getattr(self, "require_cache", False))
                pred_ans = "unknown"
                raw_res = f"FINAL_ANSWER: {pred_ans}"
                reader_ms = max(0.001, (time.perf_counter() - t_read0) * 1000.0)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            if not thinking_tokens and thinking_text:
                thinking_tokens = _exact_or_approx_thinking_tokens(thinking_text, self.client)

            meta: dict[str, Any] = {
                "num_rounds": round_count,
                "critiques": critique_history,
                "critic_scope": "packed",
                "retrieved_chunks": retrieved_chunks,
                "golden_recall_at_b": compute_golden_recall_at_b(retrieved_chunks, sample.supporting_facts, sample.gold_triples),
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": retrieval_ms,
                "critic_ms": critic_ms,
                "reader_ms": reader_ms,
                "cache_hit": False,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **_admission_trace_fields(reader_comps, self.client),
                **telemetry_from_completions(reader_comps),
                **_fidelity_fields(retrieval_source, chunks, ranking_idx, 5),
            }
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err
            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=raw_res,
                latency_ms=lat_ms,
                num_rounds=round_count,
                retrieved_chunk_count=len(retrieved_chunks),
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Arm 6: Dentate v7.0 (Full Proposed Architecture)
# =============================================================================

class DentateV7Arm:
    """Arm 6: Dentate v7.0 Full Proposed Architecture.

    Stateful HyperPath Memory (interval_close) + Forward-Backward Wavefront PPR
    + Entropy Branch Router + Memory-Grounded Modulo Bank (0 post-hoc overwrites).
    """

    arm_id: str = "dentate"
    display_name: str = "Dentate v7.1 (Full Architecture)"

    def __init__(
        self,
        engine: Any | None = None,
        client: AsyncLMStudioClient | None = None,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        require_cache: bool = False,
        extractor_id: str = PLAN06_EXTRACTOR_ID,
        stores_dir: Path | str = data_rel("cache", "stores"),
        routing_mode: str | None = None,
        lme_dates: bool = False,
        stream2_mode: str = "wavefront_ppr",
        pack_whole_unit: bool = False,
        critic_loop: bool = True,
        tuned_config: TunedConfig | Path | str | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        **kwargs: Any,
    ) -> None:
        from src.pipeline.dentate_engine import DEFAULT_STREAM2_MODE, STREAM2_MODES, DentateV7Engine

        if isinstance(stream2_mode, str):
            if stream2_mode not in STREAM2_MODES:
                raise ValueError(f"unknown stream2_mode {stream2_mode!r}; expected one of {list(STREAM2_MODES)}")
        else:
            stream2_mode = DEFAULT_STREAM2_MODE
        if engine is None:
            engine = DentateV7Engine(
                client=client,
                ingester=ingester,
                thinking_budget=thinking_budget,
                prompt_style=prompt_style,
                render_mode=render_mode,
                lme_dates=bool(lme_dates),
                stream2_mode=stream2_mode,
                pack_whole_unit=bool(pack_whole_unit),
                critic_loop=bool(critic_loop),
                **kwargs,
            )
        self.engine = engine
        eng_stream2 = getattr(engine, "stream2_mode", DEFAULT_STREAM2_MODE)
        if not isinstance(eng_stream2, str):
            eng_stream2 = DEFAULT_STREAM2_MODE
        elif eng_stream2 not in STREAM2_MODES:
            raise ValueError(f"unknown stream2_mode {eng_stream2!r}; expected one of {list(STREAM2_MODES)}")
        eff_stream2 = stream2_mode if stream2_mode != DEFAULT_STREAM2_MODE else eng_stream2
        self.stream2_mode = eff_stream2
        eng_pwu = getattr(engine, "pack_whole_unit", False)
        self.pack_whole_unit = bool(pack_whole_unit) or (eng_pwu is True)
        eng_cl = getattr(engine, "critic_loop", True)
        self.critic_loop = bool(critic_loop) and (eng_cl is not False)
        if hasattr(self.engine, "stream2_mode"):
            self.engine.stream2_mode = self.stream2_mode
        if hasattr(self.engine, "pack_whole_unit"):
            self.engine.pack_whole_unit = self.pack_whole_unit
        if hasattr(self.engine, "critic_loop"):
            self.engine.critic_loop = self.critic_loop
        eng_lme = getattr(engine, "lme_dates", False)
        self.lme_dates = bool(lme_dates) or (eng_lme is True)
        if hasattr(self.engine, "lme_dates"):
            self.engine.lme_dates = self.lme_dates
        self.set_routing_mode(routing_mode)
        self.planner_solver = getattr(engine, "planner_solver", PLANNER_SOLVER_GENERAL)
        self.thinking_budget = getattr(engine, "thinking_budget", thinking_budget)
        self.prompt_style = getattr(engine, "prompt_style", prompt_style)
        self.render_mode = getattr(engine, "render_mode", render_mode)
        self.token_budget = kwargs.get("token_budget", getattr(engine, "token_budget", 4096))
        self.reasoning_directive = kwargs.get("reasoning_directive", getattr(engine, "reasoning_directive", None))
        self.max_tokens = kwargs.get("max_tokens", getattr(engine, "max_tokens", None))
        self.disable_thinking = kwargs.get("disable_thinking", getattr(engine, "disable_thinking", None))
        self.adaptive_thinking = kwargs.get("adaptive_thinking", getattr(engine, "adaptive_thinking", False))
        self.require_cache = require_cache
        self.extractor_id = extractor_id
        self.stores_dir = Path(stores_dir)
        if require_cache:
            if hasattr(self.engine, "strict_retrieval"):
                self.engine.strict_retrieval = True  # G10: no document-order fallback inside the engine
            if hasattr(self.engine, "require_cache"):
                self.engine.require_cache = True
        if self.stream2_mode == "hybrid":
            self.hybrid: HybridRAGArm | None = HybridRAGArm(
                client=client if client is not None else getattr(self.engine, "client", None),
                ingester=ingester if ingester is not None else getattr(self.engine, "ingester", None),
                require_cache=require_cache,
                stores_dir=stores_dir,
                extractor_id=extractor_id,
                tuned_config=tuned_config,
                lme_dates=self.lme_dates,
            )
        else:
            self.hybrid = None

    def set_routing_mode(self, routing_mode: str | None) -> None:
        """Run-level router mode (``None`` = the engine default). Set on the engine, which applies it to every router
        call: retrieval (``prepare_retrieval``) and the Section 7 answer path (``query``)."""
        if routing_mode is not None:
            from src.evaluation.run_config import ROUTING_MODES

            if routing_mode not in ROUTING_MODES:
                raise ValueError(f"unknown routing mode {routing_mode!r}; known: {list(ROUTING_MODES)}")
        self.routing_mode = routing_mode
        if routing_mode is not None:
            self.engine.routing_mode_override = routing_mode

    def _response_meta(self, res: Any, sample: BenchmarkSample) -> dict[str, Any]:
        """Per-trace metadata of one Dentate query response (shared by the Section 7 and Section 8 paths)."""
        all_nodes = getattr(res, "nodes_by_cid", {})
        retrieved_paths_str = [
            p.to_readable_string(all_nodes) if hasattr(p, "to_readable_string") else str(p)
            for p in res.retrieved_paths
        ]
        critic_name = getattr(res.modulo_verdict, "critic_name", None) if res.modulo_verdict is not None else None
        critic_passed = getattr(res.modulo_verdict, "passed", True) if res.modulo_verdict is not None else True
        critique = getattr(res.modulo_verdict, "constructive_backprompt", "") if res.modulo_verdict is not None else ""

        round_verdicts = (res.metadata or {}).get("critic_round_verdicts")
        if round_verdicts:
            critic_verdicts = [
                {
                    "critic": v.get("critic"),
                    "passed": bool(v.get("passed", True)),
                    "critique": v.get("critique", ""),
                }
                for v in round_verdicts
            ]
        elif res.modulo_verdict is not None and hasattr(res.modulo_verdict, "passed"):
            critic_verdicts = [
                {
                    "critic": critic_name,
                    "passed": critic_passed,
                    "critique": critique,
                }
            ]
        else:
            critic_verdicts = []

        thinking_text = res.metadata.get("thinking_text", "")
        thinking_toks = res.metadata.get("thinking_tokens", 0)
        if not thinking_toks and thinking_text:
            thinking_toks = _exact_or_approx_thinking_tokens(thinking_text, self.client)

        # plan09 A.1 (b): under ``ablate_stream1`` the derivation is computed (critics use it) but never put in the prompt,
        # so the trace reports Stream 1 as absent.
        sent_derivation = "" if getattr(self.engine, "ablate_stream1", False) is True else res.symbolic_derivation
        meta: dict[str, Any] = {
            "critic_name": critic_name,
            "critic_passed": critic_passed,
            "normalized_entropy": res.entropy_decision.normalized_entropy,
            "symbolic_derivation_present": bool(sent_derivation),
            "golden_recall_at_b": res.metadata.get("golden_recall_at_b", compute_golden_recall_at_b(res.retrieved_passages, sample.supporting_facts, sample.gold_triples)),
            "retrieved_chunks": res.retrieved_passages,
            "retrieved_paths": retrieved_paths_str,
            "derivation_injected": sent_derivation,
            "critic_verdicts": critic_verdicts,
            "thinking_text": thinking_text,
            "thinking_tokens": thinking_toks,
            "thinking_truncated": res.metadata.get("thinking_truncated", False),
            "ingestion_ms": res.metadata.get("ingestion_ms", 0.0),
            "retrieval_ms": res.metadata.get("retrieval_ms", 0.0),
            "critic_ms": res.metadata.get("critic_ms", 0.0),
            "reader_ms": res.metadata.get("reader_ms", res.latency_ms),
            "cache_hit": res.metadata.get("cache_hit", False),
            "prompt_tokens": res.metadata.get("prompt_tokens", 0),
            "completion_tokens": res.metadata.get("completion_tokens", 0),
            "thinking_budget": res.metadata.get("thinking_budget", self.thinking_budget),
            "max_tokens": res.metadata.get("max_tokens", self.max_tokens),
            "reasoning_directive": res.metadata.get("reasoning_directive", self.reasoning_directive),
            **{
                k: res.metadata[k]
                for k in (
                    "admission_mode",
                    "prompt_tokens_exact",
                    "chat_template_source",
                    "critic_loop_skipped",
                    "pack_whole_unit",
                    "whole_units_expanded",
                    "whole_units_deduped",
                )
                if k in res.metadata
            },
            **{k: v for k, v in res.metadata.items() if k.startswith("arv_")},
            **{k: v for k, v in res.metadata.items() if k in _READER_TELEMETRY_KEYS},
        }
        return meta

    def _load_store(self, sample: BenchmarkSample) -> SQLiteHyperGraphStore | None:
        """Pre-materialized SQLite hypergraph store for the sample (``CacheMissError`` under require_cache).

        Corpus suites: the ONE shared corpus graph (loaded once per process), never a per-question store."""
        ref = corpus_ref_of(sample)
        if ref is not None:
            cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=self.require_cache, need_graph=True)  # noqa: E501
            cstore.require_complete()  # the engine would otherwise ingest an empty context_text into an empty graph
            return cstore.graph_view()  # type: ignore[return-value]
        return load_cached_store(self.stores_dir, self.extractor_id, sample, self.require_cache)

    async def _candidate_retrieval(
        self, sample: BenchmarkSample, rc: RankedCandidates, budget: int
    ) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        """plan08 S6 candidate stage: ``(retrieval, extra meta, trace override)``. Dentate: its own wavefront / PPR ranking
        (``rc.internal``, untouched). ``candidate_injection`` (tests, and the R-SWAP identity check) replaces the
        first-stage candidates by a given ``CandidatePassage`` list; ``stream2_mode='hybrid'`` (plan09 A.13) uses
        ``self.hybrid``; ``DentateHybridRArm`` overrides this method."""
        inj = getattr(self, "candidate_injection", None)
        if inj is not None:
            cands = inj(sample, rc, int(budget))
            if inspect.isawaitable(cands):
                cands = await cands
            return self.engine.with_candidates(rc.internal, cands), {}, None
        if getattr(self, "stream2_mode", "wavefront_ppr") == "hybrid" and getattr(self, "hybrid", None) is not None:
            from src.pipeline.dentate_engine import CandidatePassage

            rc_h = await self.hybrid._ranked_for_budget(sample, int(budget))
            top = self.hybrid._budget_candidates(rc_h, int(budget))
            base = max(rc.internal.all_prov, default=-1) + 1
            is_corpus = corpus_ref_of(sample) is not None
            chunks_info: list[tuple[int, int, str]] = []
            if not is_corpus:
                ing_h = _arm_chunker_for(self.hybrid, sample, int(budget))
                chunks_info = ing_h.chunk_text(sample.context_text) if ing_h is not None else []
            cands = []
            for p in top:
                cs: int | None = None
                ce: int | None = None
                if chunks_info and isinstance(p.passage_id, int) and 0 <= p.passage_id < len(chunks_info):
                    cs, ce = int(chunks_info[p.passage_id][0]), int(chunks_info[p.passage_id][1])
                cands.append(CandidatePassage(base + p.passage_id, p.text, p.score, p.passage_id, cs, ce))
            p_dates: dict[int, str] | None = None
            if self.lme_dates and has_structured_timestamps(sample) and not is_corpus:
                date_map = chunk_session_dates(sample, chunks_info)
                if date_map:
                    p_dates = {
                        c.pid: date_map[int(c.source_idx)]
                        for c in cands
                        if c.source_idx is not None and int(c.source_idx) in date_map
                    } or None
            meta = {
                "stream2_mode": "hybrid",
                "swap_candidates": len(cands),
                **rc_h.extras,
                **self.hybrid._tuned_meta(int(budget)),
            }
            retr_h = self.engine.with_candidates(rc.internal, cands, passage_dates=p_dates)
            hybrid_ms = float(getattr(rc_h, "ranking_ms", 0.0) or 0.0)
            if hybrid_ms > 0.0:
                base_ms = float(getattr(retr_h, "retrieval_ms", 0.0) or 0.0)
                retr_h = dataclasses.replace(retr_h, retrieval_ms=base_ms + hybrid_ms)
            return retr_h, meta, rc_h.trace
        return rc.internal, {}, None

    @staticmethod
    def _positions(retr: Any) -> dict[int, int]:
        """Passage id -> position in the arm's own passage order (injected candidates: their ``source_idx``)."""
        return {pid: info.get("source_idx", i) for i, (pid, info) in enumerate(sorted(retr.passage_info.items()))}

    def _scoped_retrieval(self, sample: BenchmarkSample, rc: RankedCandidates, budget: int, retr: Any = None) -> Any:
        """Corpus suites: the critics see the extracted graph of the passages the arm retrieved, NOT the whole corpus
        graph. The passages are those the budgeted evidence packs (first pass); Stream 1 is re-derived on their graph.
        ``retr`` is the retrieval after the candidate stage (default ``rc.internal``)."""  # noqa: E501
        retr = rc.internal if retr is None else retr
        ref = corpus_ref_of(sample)
        if ref is None:
            return retr
        cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=self.require_cache, need_graph=True)  # noqa: E501
        info = self.engine._budgeted_evidence(retr, int(budget))
        idx = set()
        for pid in info["pids"]:
            src = retr.passage_info.get(pid, {}).get("source_idx")
            if src is not None:  # injected candidates (R-SWAP): already corpus passage positions
                idx.add(int(src))
            elif pid in retr.all_prov:
                idx.add(cstore.passage_index(retr.all_prov[pid].doc_id))
        sub = cstore.subgraph(idx)
        derivation = ""
        qp_tr: dict[str, Any] = {}
        p8c_tr: dict[str, Any] = {}
        p8m4_tr: dict[str, Any] = {}
        s1h_tr: dict[str, Any] = {}
        if getattr(self.engine, "enable_modulo", False):
            derivation = self.engine.modulo_bank.pre_decode_derivation(
                query_text=sample.query, edges=sub.edges, nodes_by_cid=sub.nodes, unary_attributes=sub.attrs,
                plan_spec=retr.plan_spec, active_critic_types=retr.entropy_dec.active_critic_types,
                **_qp_kwargs(getattr(self.engine, "levers", None), getattr(retr, "all_prov", None), qp_tr,
                         getattr(retr, "qp_scope", None)),
                **_p8c_kwargs(getattr(self.engine, "levers", None), p8c_tr, getattr(retr, "all_prov", None)),
                **_p8m4_kwargs(getattr(self.engine, "levers", None), getattr(retr, "all_prov", None), p8m4_tr),
                **_s1h_kwargs(getattr(self.engine, "levers", None), s1h_tr),
            )  # fmt: skip
            _qp_tally(self, qp_tr)
            _p8c_tally(self, p8c_tr)
            _p8m4_tally(self, p8m4_tr)
            _s1h_tally(self, s1h_tr, getattr(sample, "sample_id", None))
        return dataclasses.replace(retr, all_edges=sub.edges, all_attrs=sub.attrs, symbolic_derivation=derivation)

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:
        """Dentate's full ranking over *all* provenance passages (wavefront + coverage order), cached per sample.

        The ranking is the order the coverage-greedy selection would take with an unbounded budget: coverage
        gain first, then wavefront passage score. The budget only decides where packing stops.
        """
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        return await cache.get_or_compute(_rank_key(sample), lambda: self._compute_ranking(sample))

    async def _compute_ranking(self, sample: BenchmarkSample) -> RankedCandidates:
        task_type = _task_type_for(sample)
        store = self._load_store(sample)
        q_date = _arm_question_date(self, sample)
        s_ranges = (
            session_ranges_for_sample(sample)
            if (self.lme_dates and has_structured_timestamps(sample) and corpus_ref_of(sample) is None)
            else None
        )
        try:
            retr = await self.engine.prepare_retrieval(
                query_text=sample.query,
                context_text=sample.context_text,
                store=store,
                plan_spec=None,  # the engine extracts the spec from the prompt (G14)
                task_type=task_type,
                question_date=q_date,
                session_ranges=s_ranges,
            )
        except (ArmFallbackError, CacheMissError):
            raise
        except Exception as exc:
            raise ArmFallbackError(f"[dentate] retrieval failed on {sample.sample_id}: {exc!r}") from exc
        finally:
            if store is not None and store.db_path != ":memory:":
                store.close()
        if getattr(self, "stream2_mode", "wavefront_ppr") == "hybrid":
            order = list(retr.passage_info)
        else:
            order = self.engine.full_ranking_pids(retr)
            if not order:
                raise ArmFallbackError(f"[dentate] empty passage ranking on {sample.sample_id}")
        position = {pid: i for i, pid in enumerate(sorted(retr.passage_info))}
        passages = [
            ScoredPassage(position[pid], retr.passage_info[pid]["text"], float(retr.passage_info[pid]["score"]))
            for pid in order
        ]
        tt_state = self.engine._tt_state(retr) if hasattr(self.engine, "_tt_state") else None  # plan09 S.2 (None = TT off)
        ctrl_mode = getattr(self.engine, "stream1_control_mode", "none")
        stream1_text = self.engine.renderer.render_stream1(
            selected_branches=retr.entropy_dec.selected_branches,
            symbolic_derivation="" if ctrl_mode != "none" else retr.symbolic_derivation,
            nodes_by_cid=retr.all_nodes,
            chunk_id_to_passage_idx={},
            **({"s1h": {"query": sample.query}} if lever_value(getattr(self.engine, "levers", None), "S1H") is not None else {}),
            **({"tt": tt_state, "time_scope": TimeScope(t_now=getattr(getattr(retr, "time_scope", None), "t_now", None))}
               if tt_state is not None else {}),
            **({"control_mode": ctrl_mode, "all_edges": retr.all_edges, "query": sample.query}
               if ctrl_mode != "none" else {}),
        )
        if tt_state is not None:
            self.engine._tt_record(retr, tt_state)
        trace = retrieval_trace_fields(
            "dentate_wavefront_yen",
            [p.text for p in passages],
            [int(p.passage_id) for p in passages],
            len(retr.passage_info),
            SECTION8_TOP_K,
        )
        if retr.lever_trace:  # plan07 S5: active levers (absent when none, so lever-off traces are unchanged)
            trace = {**trace, "levers": retr.lever_trace}
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=passages,
            retrieval_source="dentate_wavefront_yen",
            n_chunks_total=len(retr.passage_info),
            trace=trace,
            stream1_text=stream1_text,
            extras={"routing_mode_used": retr.entropy_dec.routing_mode, "cache_hit": retr.cache_hit, **_corpus_extras(sample)},  # noqa: E501
            internal=retr,
            ingestion_ms=retr.ingestion_ms,
            ranking_ms=retr.retrieval_ms,
        )

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        rc = await self.ranked_candidates(sample)
        retr0, _, _ = await self._candidate_retrieval(sample, rc, int(token_budget))
        info = self.engine._budgeted_evidence(retr0, int(token_budget))
        position = self._positions(retr0)
        return BudgetedContext(
            budget=int(token_budget), text=info["evidence"], token_count=info["packed_token_count"],
            stream1_tokens=info["stream1_tokens"], passage_ids=[position[pid] for pid in info["pids"]],
            passage_texts=list(info["texts"]), exhausted=bool(info["exhausted"]), content_hash=info["content_hash"],
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        """``token_budget=None``: Section 7 behaviour, unchanged. ``token_budget=B``: Section 8 budgeted packing
        (coverage-greedy selection, Stream 1 inside ``B`` with reservation ``min(600, B // 4)``)."""
        if token_budget is None:
            if getattr(self, "stream2_mode", "wavefront_ppr") == "hybrid":
                raise ValueError("dentate with stream2_mode='hybrid' is only defined under a numeric token budget (--budget B)")
            if corpus_ref_of(sample) is not None:
                raise ValueError("dentate on a corpus suite is only defined under a numeric token budget (--budget B)")
            return await self._evaluate_sample_top_k(sample)
        B = int(token_budget)
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            rc = await self.ranked_candidates(sample)
            _require_live_reader(self.arm_id, getattr(self.engine, "client", None), self.require_cache)
            retr0, cand_meta, cand_trace = await self._candidate_retrieval(sample, rc, B)
            retr_s = self._scoped_retrieval(sample, rc, B, retr0)
            res = await self.engine.answer_from_retrieval(
                retr_s,
                token_budget=B,
                budgeted=True,
                supporting_facts=sample.supporting_facts,
                gold_triples=sample.gold_triples,
                reasoning_directive=self.reasoning_directive,
                max_tokens=self.max_tokens,
                thinking_budget=self.thinking_budget,
                disable_thinking=self.disable_thinking,
                adaptive_thinking=self.adaptive_thinking,
            )
            pred_ans = res.answer
            if (self.engine.client is None or not self.engine.client.is_healthy) and not pred_ans:
                pred_ans = "unknown"
            meta = self._response_meta(res, sample)
            position = self._positions(retr0)
            packed_texts = list(res.metadata["packed_texts"])
            meta.update(rc.trace if cand_trace is None else cand_trace)
            if res.metadata.get("p8k_trace") is not None:  # plan08 P8-K: lever_trace["P8K"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "P8K": res.metadata["p8k_trace"]}
            if res.metadata.get("s1h_trace") is not None:  # plan08 S1-H: lever_trace["S1H"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "S1H": res.metadata["s1h_trace"]}
            if res.metadata.get("s3_trace") is not None:  # plan09 S.3: lever_trace["S3"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "S3": res.metadata["s3_trace"]}
            if res.metadata.get("p8ja_trace") is not None:  # plan08 P8-J(a): lever_trace["P8JA"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "P8JA": res.metadata["p8ja_trace"]}
            meta.update({
                "token_budget": B,
                "packed_token_count": res.metadata["packed_token_count"],
                "stream1_tokens": res.metadata["stream1_tokens"],
                "packed_chunk_ids": [chunk_id(t) for t in packed_texts],
                "packed_positions": [position[pid] for pid in res.metadata["packed_pids"]],
                "packed_exhausted": bool(res.metadata["packed_exhausted"]),
                "packed_content_hash": res.metadata["packed_content_hash"],
                "budget_utilization": res.metadata["packed_token_count"] / B,
                "routing_mode_used": res.metadata.get("routing_mode_used", ""),
                **rc.extras,
                **cand_meta,
            })
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err
            result = ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=res.raw_draft,
                latency_ms=res.latency_ms,
                num_rounds=res.num_modulo_rounds,
                retrieved_chunk_count=len(packed_texts),
                metadata=meta,
            )
            if _g2d_mode(self) is not None:  # plan08 §2d (off = untouched): gate + one retry
                result = await self._g2d_retry_dentate(sample, result, res, retr_s, B)
            return result
        finally:
            TruncationMonitor.reset_context(ctx_tokens)

    async def _g2d_retry_dentate(
        self, sample: BenchmarkSample, result: ArmSampleResult, res: Any, retr_s: Any, B: int
    ) -> ArmSampleResult:
        """plan08 §2d on the Dentate family: the gate reads the memory graph and the evidence block the Reader saw; the
        retry re-ranks the arm's full ranking by the question's and the first answer's entities, packs it with Dentate's
        own packer (Stream 1 inside ``B``) and makes ONE Reader call through ``answer_from_retrieval`` (no repair rounds)."""
        from src.pipeline.dentate_engine import CandidatePassage
        from src.verification import g2d

        async def retry(plan: dict[str, Any]) -> dict[str, Any]:
            info = retr_s.passage_info
            pids = list(self.engine.full_ranking_pids(retr_s))
            order = g2d.seeded_order([info[p]["text"] for p in pids], plan["q_seeds"], plan["new_seeds"])
            n = len(order)
            cands = [
                CandidatePassage(pids[i], info[pids[i]]["text"], float(n - r), info[pids[i]].get("source_idx"))
                for r, i in enumerate(order)
            ]
            res2 = await self.engine.answer_from_retrieval(
                self.engine.with_candidates(retr_s, cands),
                token_budget=B,
                budgeted=True,
                reasoning_directive=self.reasoning_directive,
                max_tokens=self.max_tokens,
                thinking_budget=self.thinking_budget,
                disable_thinking=self.disable_thinking,
                adaptive_thinking=self.adaptive_thinking,
                g2d_retry={"prefix": plan["current_line"]},
            )
            md = res2.metadata
            ev = md.get("g2d_evidence", "") + (f"\n{plan['current_line']}" if plan["current_line"] else "")
            return {
                "pred": res2.answer, "raw": res2.raw_draft, "evidence": ev,
                "prompt_tokens": int(md.get("prompt_tokens") or 0), "completion_tokens": int(md.get("completion_tokens") or 0),
                "thinking_tokens": int(md.get("thinking_tokens") or 0), "reader_ms": float(md.get("reader_ms") or 0.0),
                "content_hash": md.get("packed_content_hash", ""),
            }

        return await _g2d_finish(
            self, sample, result, evidence=str(res.metadata.get("g2d_evidence") or "\n\n".join(res.metadata.get("packed_texts") or [])), retry=retry,
            edges=retr_s.all_edges, nodes_by_cid=retr_s.all_nodes, bank=getattr(self.engine, "modulo_bank", None),
            time_scope=getattr(retr_s, "time_scope", None),
        )

    async def _evaluate_sample_top_k(self, sample: BenchmarkSample) -> ArmSampleResult:
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            plan_spec = None  # the engine extracts the spec from the prompt (G14)

            # Check for pre-materialized SQLite hypergraph store
            store = self._load_store(sample)

            try:
                _require_live_reader(self.arm_id, getattr(self.engine, "client", None), self.require_cache)
                q_date = _arm_question_date(self, sample)
                s_ranges = (
                    session_ranges_for_sample(sample)
                    if (self.lme_dates and has_structured_timestamps(sample) and corpus_ref_of(sample) is None)
                    else None
                )
                res: DentateQueryResponse = await self.engine.query(
                    query_text=sample.query,
                    context_text=sample.context_text,
                    store=store,
                    plan_spec=plan_spec,
                    task_type=task_type,
                    token_budget=getattr(self, "token_budget", 4096),
                    supporting_facts=sample.supporting_facts,
                    gold_triples=sample.gold_triples,
                    reasoning_directive=self.reasoning_directive,
                    max_tokens=self.max_tokens,
                    thinking_budget=self.thinking_budget,
                    disable_thinking=self.disable_thinking,
                    adaptive_thinking=self.adaptive_thinking,
                    question_date=q_date,
                    session_ranges=s_ranges,
                )
            finally:
                if store is not None and store.db_path != ":memory:":
                    store.close()

            pred_ans = res.answer
            if (self.engine.client is None or not self.engine.client.is_healthy):
                if not pred_ans:
                    pred_ans = "unknown"

            meta = self._response_meta(res, sample)
            ranked_texts = list(res.metadata.get("ranking_texts") or [])
            if not ranked_texts and not self.require_cache:
                ranked_texts = list(res.retrieved_passages)  # engines without score-order telemetry (tests / legacy)
            if not ranked_texts:
                raise ArmFallbackError(f"[dentate] empty passage ranking on {sample.sample_id}")
            meta.update(retrieval_trace_fields(
                "dentate_wavefront_yen",
                ranked_texts,
                list(res.metadata.get("ranking_positions") or range(len(ranked_texts))),
                int(res.metadata.get("n_chunks_total") or len(ranked_texts)),
                len(ranked_texts),
            ))
            if res.metadata.get("p8k_trace") is not None:  # plan08 P8-K: lever_trace["P8K"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "P8K": res.metadata["p8k_trace"]}
            if res.metadata.get("s1h_trace") is not None:  # plan08 S1-H: lever_trace["S1H"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "S1H": res.metadata["s1h_trace"]}
            if res.metadata.get("s3_trace") is not None:  # plan09 S.3: lever_trace["S3"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "S3": res.metadata["s3_trace"]}
            if res.metadata.get("p8ja_trace") is not None:  # plan08 P8-J(a): lever_trace["P8JA"] (absent with the lever off)
                meta["levers"] = {**(meta.get("levers") or {}), "P8JA": res.metadata["p8ja_trace"]}
            trunc_err = TruncationMonitor.get_sample_error(self.arm_id, sample.sample_id)
            if trunc_err:
                meta["truncation_error"] = trunc_err

            return ArmSampleResult(
                arm_id=self.arm_id,
                sample_id=sample.sample_id,
                predicted_answer=pred_ans,
                raw_response=res.raw_draft,
                latency_ms=res.latency_ms,
                num_rounds=res.num_modulo_rounds,
                retrieved_chunk_count=len(res.retrieved_passages),
                metadata=meta,
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


class DentateHybridRArm(DentateV7Arm):
    """plan08 S6 R-SWAP control ``dentate_hybrid_r``: Dentate's memory (store v9), Stream 1, critics, critic scope rule
    and packing budget, with the first-stage candidates and their ranks taken from the tuned Hybrid BM25 + dense arm
    (same ``tuned_config``) instead of the wavefront / PPR router. Answers "why is your retrieval there".

    Candidate mapping: Dentate's packer consumes ``passage_info`` (passage id -> text, rank score, coverage units). The
    Hybrid arm's chunks at the tuned chunk size, cut to its tuned top-k and in its RRF order, become that dict (rank =
    list position, no coverage units, so the pack order is the Hybrid rank order). Hybrid chunks are not Dentate
    provenance passages, so their ids start above every provenance id (no accidental ``(see Passage n)`` pointer from
    Stream 1 branches); ``source_idx`` keeps the chunk position (corpus suites: the corpus passage index, which is what
    the critic scope rule reads to build the graph of the packed passages). Stream 1 is rendered from Dentate's own
    memory (``ranked_candidates`` still runs Dentate's retrieval for it), never from Hybrid chunks."""

    arm_id: str = "dentate_hybrid_r"
    display_name: str = "Dentate (Hybrid retrieval swap)"
    requires_budget = True

    def __init__(
        self,
        engine: Any | None = None,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        tuned_config: TunedConfig | Path | str | None = None,
        require_cache: bool = False,
        extractor_id: str = PLAN06_EXTRACTOR_ID,
        stores_dir: Path | str = data_rel("cache", "stores"),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            engine=engine, client=client, require_cache=require_cache, extractor_id=extractor_id,
            stores_dir=stores_dir, **kwargs,
        )
        self.hybrid = HybridRAGArm(
            client=client if client is not None else getattr(self.engine, "client", None), ingester=ingester,
            require_cache=require_cache, stores_dir=stores_dir, extractor_id=extractor_id, tuned_config=tuned_config,
            lme_dates=self.lme_dates,
        )
        self.tuned = self.hybrid.tuned
        self.tuned_key = self.hybrid.tuned_key

    def tuned_setting(self, token_budget: int | None) -> TunedSetting | None:
        return self.hybrid.tuned_setting(token_budget)

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        if token_budget is None:
            raise ValueError("dentate_hybrid_r is only defined under a numeric token budget (--budget B)")
        return await super().evaluate_sample(sample, token_budget)

    async def _hybrid_candidates(
        self, sample: BenchmarkSample, rc: RankedCandidates, budget: int
    ) -> tuple[list[Any], RankedCandidates]:
        """The Hybrid arm's candidates at budget B (its tuned chunk size, best-first, cut to its tuned k) as
        ``CandidatePassage`` ids above Dentate's provenance ids, plus the full Hybrid ranking (its trace)."""
        from src.pipeline.dentate_engine import CandidatePassage

        rc_h = await self.hybrid._ranked_for_budget(sample, int(budget))
        top = self.hybrid._budget_candidates(rc_h, int(budget))
        base = max(rc.internal.all_prov, default=-1) + 1
        return [CandidatePassage(base + p.passage_id, p.text, p.score, p.passage_id) for p in top], rc_h

    async def _candidate_retrieval(
        self, sample: BenchmarkSample, rc: RankedCandidates, budget: int
    ) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        inj = getattr(self, "candidate_injection", None)
        if inj is not None:  # tests: a given list instead of the Hybrid first stage
            return await super()._candidate_retrieval(sample, rc, budget)
        cands, rc_h = await self._hybrid_candidates(sample, rc, budget)
        meta = {
            "retrieval_swap": self.hybrid.arm_id, "swap_candidates": len(cands), **rc_h.extras,
            **self.hybrid._tuned_meta(int(budget)),
        }
        p_dates: dict[int, str] | None = None
        if self.lme_dates and has_structured_timestamps(sample) and corpus_ref_of(sample) is None:
            ing_h = _arm_chunker_for(self.hybrid, sample, int(budget))
            chunks_info = ing_h.chunk_text(sample.context_text) if ing_h is not None else []
            date_map = chunk_session_dates(sample, chunks_info)
            if date_map:
                p_dates = {
                    c.pid: date_map[int(c.source_idx)]
                    for c in cands
                    if c.source_idx is not None and int(c.source_idx) in date_map
                } or None
        return self.engine.with_candidates(rc.internal, cands, passage_dates=p_dates), meta, rc_h.trace


class ESRRenderMatchedArm(DentateV7Arm):
    """plan09 S.8a: Dentate Stream 1 layout, markers and token reserve with supersession off."""

    arm_id: str = "esr_render_matched"
    display_name: str = "Render-matched control (supersession off)"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from src.pipeline.dentate_engine import STREAM1_CONTROL_RENDER_MATCHED

        kwargs["stream1_control_mode"] = STREAM1_CONTROL_RENDER_MATCHED
        kwargs["ablate_interval_closure"] = True
        super().__init__(*args, **kwargs)
        self.engine.stream1_control_mode = STREAM1_CONTROL_RENDER_MATCHED
        self.engine.ablate_interval_closure = True


class BinaryFlagArm(DentateV7Arm):
    """plan09 S.8b: Dentate store with binary live/dead flag per edge, no intervals, no functional-slot collapse."""

    arm_id: str = "binary_flag"
    display_name: str = "Binary-flag control (live/dead per edge)"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from src.pipeline.dentate_engine import STREAM1_CONTROL_BINARY_FLAG

        kwargs["stream1_control_mode"] = STREAM1_CONTROL_BINARY_FLAG
        kwargs["ablate_interval_closure"] = False
        super().__init__(*args, **kwargs)
        self.engine.stream1_control_mode = STREAM1_CONTROL_BINARY_FLAG
        self.engine.ablate_interval_closure = False


# =============================================================================
# Section 8 (EXP-31) reference arms: oracle evidence and the window-truncated Base LLM
# =============================================================================

class OracleEvidenceArm(_BudgetedPassageMixin):
    """Upper bound: only the gold passages (chunks holding the supporting facts), packed under ``B``.

    Not a competitor: it checks that the Reader and scorer can answer when given exactly the evidence.
    """

    arm_id: str = "oracle_evidence"
    display_name: str = "Oracle Evidence (gold passages only)"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens
        self.reasoning_config = reasoning_config
        self.require_cache = require_cache
        self.lme_dates = bool(kwargs.get("lme_dates", False))
        self.stores_dir = Path(kwargs.get("stores_dir", data_rel("cache", "stores")))
        self.extractor_id = kwargs.get("extractor_id", PLAN06_EXTRACTOR_ID)

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        return await cache.get_or_compute(_rank_key(sample), lambda: self._compute_ranking(sample))

    def _corpus_gold(self, sample: BenchmarkSample, ref: Any) -> RankedCandidates:
        """Corpus suites: the question's gold supporting passages (``metadata.gold_passage_ids``) of the shared corpus."""  # noqa: E501
        cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id)
        texts = cstore.passage_texts()
        gold = sorted({cstore.passage_index(g) for g in (sample.metadata or {}).get("gold_passage_ids", []) if g})
        if not gold:
            raise ArmFallbackError(f"[oracle_evidence] no gold passage id in {sample.sample_id}; oracle undefined")
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=[ScoredPassage(i, texts[i], 1.0) for i in gold],
            retrieval_source="oracle_gold",
            n_chunks_total=len(texts),
            trace=_fidelity_fields("oracle_gold", texts, gold, len(gold)),
            extras=_corpus_extras(sample),
            ingestion_ms=0.001,
            ranking_ms=0.0,
        )

    async def _compute_ranking(self, sample: BenchmarkSample) -> RankedCandidates:
        ref = corpus_ref_of(sample)
        if ref is not None:
            return self._corpus_gold(sample, ref)
        t_ing0 = time.perf_counter()
        chunks_info = self.ingester.chunk_text(sample.context_text)
        chunks = [c[2] for c in chunks_info] if chunks_info else [sample.context_text]
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)
        gold = gold_passage_positions(sample, chunks)
        if not gold:
            raise ArmFallbackError(f"[oracle_evidence] no gold passage located in {sample.sample_id}; oracle undefined")
        passages = [ScoredPassage(i, chunks[i], 1.0) for i in gold]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=passages,
            retrieval_source="oracle_gold",
            n_chunks_total=len(chunks),
            trace=_fidelity_fields("oracle_gold", chunks, gold, len(gold)),
            ingestion_ms=ingestion_ms,
            ranking_ms=0.0,
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        if token_budget is None:
            raise ValueError("oracle_evidence is only defined under a token budget")
        return await self._evaluate_budgeted(sample, int(token_budget))


class BaseLLMWindowArm(BaseLLMArm):
    """Base LLM whose document is truncated to ``B`` tokens with ``pack_window(mode="head_tail")`` (Section 8)."""

    arm_id: str = "base_llm_window"
    display_name: str = "Base LLM (window-truncated to B)"

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        sample = self._doc_sample(sample)
        packed = pack_window_exact(TokenBudgeter(int(token_budget)), sample.context_text)
        return BudgetedContext(
            budget=int(token_budget), text=packed.text, token_count=packed.token_count, stream1_tokens=0,
            passage_ids=list(packed.passage_ids), passage_texts=[], exhausted=packed.is_exhausted,
            content_hash=packed.content_hash,
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        if token_budget is None:
            raise ValueError("base_llm_window is only defined under a token budget (use base_llm for full context)")
        sample = self._doc_sample(sample)
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            t_pack0 = time.perf_counter()
            ctx = await self.pack_for_budget(sample, token_budget)
            pack_ms = max(0.001, (time.perf_counter() - t_pack0) * 1000.0)
            prompt = f"Context:\n{ctx.text}\n\n{_arm_question_line(self, sample, strip=False)}\nAnswer:"
            call = await _budgeted_reader_call(self, prompt, "base", task_type)
            result = _budgeted_arm_result(
                self, sample, ctx, no_retrieval_trace_fields("window_head_tail"), call,
                t0=t0, ingestion_ms=pack_ms, retrieval_ms=0.0,
                extra_meta={"truncated_by_design": not ctx.exhausted, **_corpus_extras(sample)},
            )
            if _g2d_mode(self) is not None:  # plan08 §2d (off = untouched): no retrieval, so the retry re-reads the window

                async def retry(plan: dict[str, Any]) -> dict[str, Any]:
                    focus = _g2d_focus_line(plan)  # inside B: the window is re-cut by the room the line takes
                    packed = pack_window_exact(
                        TokenBudgeter(max(1, int(token_budget) - TokenBudgeter.count_tokens(focus) - 2)), sample.context_text
                    )
                    p2 = f"Context:\n{packed.text}\n{focus}\n\n{_arm_question_line(self, sample, strip=False)}\nAnswer:"
                    c2 = await _budgeted_reader_call(self, p2, "base", task_type)
                    return _g2d_out(c2, packed.text, packed.content_hash)

                result = await _g2d_finish(self, sample, result, evidence=ctx.text, retry=retry, retry_kind="focus_line")
            return result
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


# =============================================================================
# Plan 07 S4: shared critic bank, hybrid RAG and the critic-using arms
# =============================================================================

RRF_K = 60  # Cormack, Clarke & Buettcher (2009): score(d) = sum_r 1 / (k + rank_r(d)), k = 60
MAX_CRITIC_ROUNDS = 2  # G2: K <= 2 back-prompt rounds in every critic arm


def bm25_tokenize(text: str) -> list[str]:
    """The single tokenizer of the hybrid arm: lowercase word tokens, used for the BM25 index and the query."""
    return re.findall(r"\w+", text.lower())


def rrf_fuse(rankings: Sequence[Sequence[int]], k_rrf: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion over best-first index rankings: ``sum_r 1 / (k_rrf + rank_r)`` with 1-based ranks."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k_rrf + rank)
    return fused


def _prompt_of(sample: BenchmarkSample) -> str:
    """The full one-shot prompt a Reader would see for ``sample`` (document + question), arm-independent."""
    return f"{sample.context_text}\n{sample.query}"


async def _plan_spec_for(
    sample: BenchmarkSample, store: Any = None, client: Any = None, planner_solver: str = PLANNER_SOLVER_GENERAL,
) -> dict[str, Any] | None:
    """The plan specification the critics use for ``sample``: extracted from the prompt, never from gold metadata (G14).

    SWAP POINT for every critic arm and for ``LLMModuloRawArm``'s plan check. Returns ``None`` without a client
    (offline), for a non-planning prompt, or when the extraction itself fails (the critic then stays off).
    """
    offline = client is None and planner_solver == PLANNER_SOLVER_GENERAL
    if offline or not PLANNING_PROMPT_RE.search(_prompt_of(sample)):
        return None
    try:
        return await plan_spec_for_prompt(_prompt_of(sample), client, planner_solver)
    except Exception as exc:  # extraction must never break answering; the plan critic simply stays off
        logger.warning("plan_spec_from_prompt failed on %s (%s); plan critic off", sample.sample_id, exc)
        return None


def _task_type_for(sample: BenchmarkSample) -> str:
    """Reader task type from the input: "planning" iff the prompt is a one-shot planning prompt (no suite names)."""
    return "planning" if PLANNING_PROMPT_RE.search(_prompt_of(sample)) else "short_qa"


def _plan_critique(candidate: str, plan_spec: dict[str, Any]) -> str | None:
    """Simulate ``candidate`` on the prompt-extracted STRIPS domain; a constructive critique, or ``None`` when valid/abstain."""
    if plan_spec.get("kind") != strips_domain.SPEC_KIND:
        return None
    dom = strips_domain.spec_domain(plan_spec)
    steps, bad_line = strips_domain.parse_plan_text(candidate, dom)
    if bad_line is not None or not steps:
        return (
            f"The proposed plan could not be read as a sequence of actions (line: '{bad_line or candidate[:60]}'). "
            f"Please output a corrected action sequence in the same format as the example plan."
        )
    init = [tuple(f) for f in plan_spec["init"]]
    goal = [tuple(f) for f in plan_spec["goal"]]
    res = strips_domain.simulate(dom, init, goal, steps)
    if res.ok and res.goal_met:
        return None
    return f"The proposed plan failed simulation: {res.message}. Please output a corrected valid action sequence."


def _qp_tally(owner: Any, trace: dict[str, Any] | None) -> None:
    """plan08 QP on the arm paths: count parsed / answered / fallback reasons on the arm (``qp_counters``)."""
    if not trace:
        return
    c = owner.__dict__.setdefault("qp_counters", {})
    keys = ["calls"] + (["parsed"] if trace.get("parsed") else []) + (["answered"] if trace.get("answered") else [])
    if trace.get("fallback"):
        keys.append(f"fallback:{trace['fallback']}")
    for k in keys:
        c[k] = c.get(k, 0) + 1


def _p8c_tally(owner: Any, trace: dict[str, Any] | None) -> None:
    """plan08 P8-C on the arm paths: count fired / bound / fallback reasons on the arm (``p8c_counters``)."""
    if not trace:
        return
    c = owner.__dict__.setdefault("p8c_counters", {})
    keys = ["calls"] + (["fired"] if trace.get("fired") else []) + (["bound"] if trace.get("bound") else [])
    if trace.get("fallback"):
        keys.append(f"fallback:{trace['fallback']}")
    for k in keys:
        c[k] = c.get(k, 0) + 1


def _p8c_kwargs(levers: Any, trace: dict[str, Any] | None = None, provenance: Any = None) -> dict[str, Any]:
    """plan08 P8-C: the shared critic bank's wh-question deduction, the same for every critic arm (G15). ``{}`` = lever off
    (the bank is then called exactly as before)."""
    if lever_value(levers, "P8C") is None:
        return {}
    return {"p8c": True, "p8c_trace": trace, "p8c_provenance": provenance}


def _p8m4_tally(owner: Any, trace: dict[str, Any] | None) -> None:
    """plan08 P8-M4 on the arm paths: count fired / fallback reasons on the arm (``p8m4_counters``)."""
    if not trace:
        return
    c = owner.__dict__.setdefault("p8m4_counters", {})
    keys = ["calls"] + (["fired"] if trace.get("fired") else [])
    if trace.get("fallback"):
        keys.append("fallback:" + str(trace["fallback"]))
    for k in keys:
        c[k] = c.get(k, 0) + 1


def _p8m4_kwargs(levers: Any, provenance: Any = None, trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """plan08 P8-M4: the shared critic bank's list-answer enumeration, the same for every critic arm (G15). ``{}`` = off."""
    if lever_value(levers, "P8M4") is None:
        return {}
    kw: dict[str, Any] = {"p8m4": True, "p8m4_trace": trace}
    if provenance:
        kw["p8m4_provenance"] = provenance
    return kw


def _s1h_tally(owner: Any, trace: dict[str, Any] | None, key: Any = None) -> None:
    """plan08 S1-H on the arm paths: the derivation-side counters per sample (``s1h_counters`` = their sum). A sample's
    entry is REPLACED by its last derivation, so the critic fixed-point passes count once per sample."""
    if not trace:
        return
    by = owner.__dict__.setdefault("s1h_by_sample", {})
    by[key] = {k: int(v) for k, v in trace.items()}
    tot: dict[str, int] = {}
    for d in by.values():
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    owner.__dict__["s1h_counters"] = tot


def _s1h_kwargs(levers: Any, trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """plan08 S1-H: the shared critic bank's timeline hygiene (merged duplicate lines, contradictory slots), the same for
    every critic arm (G15). ``{}`` = lever off (the bank is then called exactly as before). The junk-chain filter is
    renderer-side (Dentate's Stream 1 only): no critic arm renders fact chains."""
    if lever_value(levers, "S1H") is None:
        return {}
    return {"s1h": True, "s1h_trace": trace}


def _qp_kwargs(levers: Any, provenance: Any = None, trace: dict[str, Any] | None = None,
               qp_scope: Any = None) -> dict[str, Any]:
    """plan08 QP: the shared critic bank's typed-question routing, the same for every critic arm (G15). ``{}`` = lever off
    (the bank is then called exactly as before)."""
    if lever_value(levers, "QP") is None:
        return {}
    out: dict[str, Any] = {"qp": True, "provenance": provenance}
    if trace is not None:
        out["qp_trace"] = trace
    if qp_scope is not None:
        out["qp_scope"] = qp_scope
    return out


def make_critic_bank(planner_solver: str = PLANNER_SOLVER_GENERAL) -> Any:
    """The ONE factory of the critic bank used by every critic-using baseline arm.

    Same class and same critic classes that ``DentateV7Engine`` builds by default
    (``MemoryGroundedModuloBank()``): ledger, ASP/Horn, state-transition BFS and superseded-answer critics (G15).
    """
    from src.verification.modulo_critics import (
        ASPHornLogicCritic,
        MemoryGroundedModuloBank,
        QuantitativeLedgerCritic,
        StateTransitionBFSCritic,
        SupersededAnswerCritic,
    )

    bank = MemoryGroundedModuloBank(
        ledger_critic=QuantitativeLedgerCritic(),
        horn_critic=ASPHornLogicCritic(),
        bfs_critic=StateTransitionBFSCritic(),
        superseded_critic=SupersededAnswerCritic(),
    )
    # Run-level option (rule D3 / G15): where the planner critic's spec comes from, the same for every critic arm.
    # "domain_specific" = the separately labelled hard-coded tool (src/tools/domain_specific_solver.py).
    bank.planner_solver = validate_planner_solver(planner_solver)
    return bank


def load_cached_store(
    stores_dir: Path | str, extractor_id: str, sample: BenchmarkSample, require_cache: bool
) -> SQLiteHyperGraphStore | None:
    """Pre-materialized per-sample SQLite hypergraph store (``CacheMissError`` under require_cache).

    The one loader of ``data/cache/stores``: Dentate's arm and the critic baselines all use it.
    """
    store_path = Path(stores_dir) / extractor_id / sample.suite / store_filename(sample.sample_id)
    if store_path.exists():
        return SQLiteHyperGraphStore(store_path)
    if require_cache:
        raise CacheMissError(
            f"Dentate cached store not found for suite={sample.suite}, sample_id={sample.sample_id} at {store_path} under require_cache=True"  # noqa: E501
        )
    return None


@dataclass(slots=True)
class CriticGraph:
    """The extracted graph a baseline critic arm's bank sees (scope in ``scope``, see ``_critic_graph``)."""

    edges: list[Any]
    nodes: dict[bytes, Any]
    attrs: list[Any]
    plan_spec: dict[str, Any] | None
    source: str  # "cached_store", "corpus_subgraph" or "none" (no cached store, not under require_cache: unit tests only)
    # "packed": only facts of the text the arm put into its Reader context (per-sample suites, plan07 C1);
    # "corpus_subgraph": the retrieved / visible passages of a corpus suite; "whole_document": the Reader sees the
    # whole document anyway (base_llm_critics) or no packed-text mapping was given.
    scope: str = "whole_document"
    n_prov_selected: int | None = None
    n_prov_total: int | None = None
    prov: dict[int, Any] | None = None  # plan08 P8-C: the provenance (verbatim text) the same scope as the graph


def _prov_in_spans(prov: dict[int, Any], spans: Sequence[tuple[int, int]]) -> dict[int, Any]:
    """The provenance records that overlap a visible span (the packed scope of a per-sample suite)."""
    return {
        pid: p for pid, p in prov.items()
        if any(int(p.char_start) < b and int(p.char_end) > a for a, b in spans)
    }


def _merge_spans(raw: str, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted, merged character spans; two spans separated only by whitespace of ``raw`` are one visible run."""
    out: list[list[int]] = []
    for a, b in sorted((int(a), int(b)) for a, b in spans if int(b) > int(a)):
        if out and (a <= out[-1][1] or not raw[out[-1][1]:a].strip()):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def window_visible_spans(context_text: str, packed_text: str, whole_document: bool) -> list[tuple[int, int]]:
    """Character spans (in ``context_text.strip()`` coordinates, the ingester's) a ``head_tail`` window shows.

    ``packed_text`` is ``pack_window``'s output. The head is the longest common prefix with the document and the tail
    the longest common suffix (a decode glitch at a token boundary can only shrink the span, never widen it)."""
    raw = context_text.strip()
    if whole_document:
        return [(0, len(raw))]
    sep = "\n\n[... middle omitted due to context budget ...] \n\n"
    head, _, tail = packed_text.partition(sep)
    n_head = 0
    for x, y in zip(head, raw):
        if x != y:
            break
        n_head += 1
    n_tail = 0
    for x, y in zip(reversed(tail), reversed(raw)):
        if x != y:
            break
        n_tail += 1
    spans = [(0, n_head)]
    if n_tail:
        spans.append((len(raw) - n_tail, len(raw)))
    return spans


def packed_store_subgraph(
    store: Any, context_text: str, spans: Sequence[tuple[int, int]]
) -> tuple[list[Any], dict[bytes, Any], list[Any], int, int]:
    """Edges / unary attributes / nodes of the store's chunks FULLY inside the visible character ``spans``.

    The per-sample store keeps, per edge, ``provenance_id`` -> (``chunk_index``, ``char_start``, ``char_end``) of the
    ingester chunk the fact was extracted from (offsets into ``context_text.strip()``). A chunk only partly visible
    is dropped, so the critics never see a fact the Reader could not read. Returns
    ``(edges, nodes, attrs, n_chunks_selected, n_chunks_total)``."""
    raw = context_text.strip()
    merged = _merge_spans(raw, spans)
    prov = store.get_all_provenance()
    sel = {
        int(pid) for pid, p in prov.items()
        if any(a <= int(p.char_start) and int(p.char_end) <= b for a, b in merged)
    }
    edges = [e for e in store.get_all_edges() if int(e.provenance_id) in sel]
    attrs = [a for a in store.get_all_unary_attributes() if int(a.provenance_id) in sel]
    cids: set[bytes] = set()
    for e in edges:
        cids.update(e.all_entity_cids())
    for a in attrs:
        cids.add(a.entity_cid)
    nodes = {c: n for c, n in store.get_all_nodes().items() if c in cids}
    return edges, nodes, attrs, len(sel), len(prov)


def _stream1_block(derivation: str, reserve_tokens: int | None) -> str:
    """Stream 1 of a critic arm: the bank's verified derivations, cut to ``reserve_tokens`` when a budget is active."""
    d = derivation.strip()
    if not d:
        return ""
    block = f"Verified symbolic derivations:\n{d}"
    return TokenBudgeter.truncate_tokens(block, reserve_tokens) if reserve_tokens is not None else block


def _join_stream1(s1_block: str, body: str) -> str:
    return f"{s1_block}\n\n{body}" if s1_block else body


class _CriticLoopMixin:
    """Stream-1 derivations + ``verify_candidate`` back-prompts (K <= 2) shared by the four critic arms.

    The bank is fed the same cached per-sample store Dentate loads; ``active_critic_types=None`` means all
    critics (Dentate's entropy router chooses the critic types per query; the baselines have no router).
    """

    requires_budget = False

    def _init_critics(
        self,
        stores_dir: Path | str = data_rel("cache", "stores"),
        extractor_id: str = "gliner_relex_v8_0",
        max_repair_rounds: int = MAX_CRITIC_ROUNDS,
        bank: Any | None = None,
        planner_solver: str = PLANNER_SOLVER_GENERAL,
        levers: dict[str, Any] | None = None,
        sweep_repair_rounds: int | None = None,
    ) -> None:
        if not 0 <= int(max_repair_rounds) <= MAX_CRITIC_ROUNDS:
            raise ValueError(f"max_repair_rounds must be in [0, {MAX_CRITIC_ROUNDS}] (G2), got {max_repair_rounds}")
        if sweep_repair_rounds is not None and int(sweep_repair_rounds) < 0:
            raise ValueError(f"sweep_repair_rounds must be >= 0, got {sweep_repair_rounds}")
        self.stores_dir = Path(stores_dir)
        self.extractor_id = extractor_id
        self.max_repair_rounds = int(sweep_repair_rounds) if sweep_repair_rounds is not None else int(max_repair_rounds)
        self.planner_solver = validate_planner_solver(planner_solver)
        self.bank = bank if bank is not None else make_critic_bank(self.planner_solver)
        self.bank.planner_solver = self.planner_solver
        if levers is not None:
            self.levers = dict(levers)
        elif not hasattr(self, "levers"):
            self.levers = {}

    def _p8k_reserve(self) -> int:
        """plan08 P8-K: tokens the precedence sentence may add, reserved unconditionally while the lever is on (0 off)."""
        if lever_value(getattr(self, "levers", None), "P8K") is None:
            return 0
        from src.verification.p8k import precedence_cost

        return precedence_cost()

    def _critic_scope_packed(self) -> bool:
        return lever_value(getattr(self, "levers", None), "critic_scope_packed") is not None

    async def _critic_graph(
        self,
        sample: BenchmarkSample,
        passage_ids: Sequence[int] | None = None,
        visible_spans: Sequence[tuple[int, int]] | None = None,
        plan_spec: Any = ...,
    ) -> CriticGraph:
        """The graph the critics of a BASELINE arm see.

        Corpus suites: the subgraph of ``passage_ids`` (``corpus_subgraph``). Per-sample suites: with
        ``visible_spans`` (character spans of ``context_text.strip()`` the arm packed into its Reader context) only the
        facts extracted from those spans (``packed``, plan07 C1); without them the whole-document graph
        (``whole_document``: only for ``base_llm_critics`` when ``critic_scope_packed`` is off; when
        ``critic_scope_packed`` is on, full-context arms fall back to ``[(0, len(raw))]`` via
        ``packed_store_subgraph`` and retrieval/budgeted arms refuse ``visible_spans=None``)."""
        ref = corpus_ref_of(sample)
        if ref is not None:
            # R3: the critics get the extracted graph of the passages the arm retrieved, never the whole corpus graph
            if passage_ids is None:
                raise ArmFallbackError(
                    f"[{self.arm_id}] corpus suite {ref.corpus_id}: the critic graph needs the retrieved passage ids; "
                    "refusing to hand the critics the whole corpus graph"
                )
            cstore = CorpusStore.open(
                ref, self.stores_dir, self.extractor_id, require_cache=getattr(self, "require_cache", False), need_graph=True  # noqa: E501
            )
            cstore.require_complete()
            sub = cstore.subgraph(passage_ids)
            plan_spec = await _plan_spec_for(sample, None, self.client, self.planner_solver)
            p8c_prov = None
            if any(lever_value(getattr(self, "levers", None), k) is not None for k in ("P8C", "P8M4", "P8JA")):  # provenance text
                doc_ids = {cstore.passages[int(i)].passage_id for i in passage_ids}
                p8c_prov = {
                    pid: pv for pid, pv in cstore.graph_view().get_all_provenance().items() if pv.doc_id in doc_ids
                }
            return CriticGraph(
                sub.edges, sub.nodes, sub.attrs, plan_spec, "corpus_subgraph", "corpus_subgraph", prov=p8c_prov
            )
        if visible_spans is None and self._critic_scope_packed():
            if getattr(self, "requires_budget", False) or hasattr(self, "ranked_candidates"):
                raise ArmFallbackError(
                    f"[{self.arm_id}] per-sample suite {sample.sample_id}: critic_scope_packed requires "
                    "visible_spans; refusing whole-document critic graph"
                )
            raw = (sample.context_text or "").strip()
            visible_spans = [(0, len(raw))] if raw else []
        store = load_cached_store(self.stores_dir, self.extractor_id, sample, getattr(self, "require_cache", False))
        plan_spec = (
            await _plan_spec_for(sample, store, self.client, self.planner_solver) if plan_spec is ... else plan_spec
        )
        if store is None:
            return CriticGraph([], {}, [], plan_spec, "none", "packed" if visible_spans is not None else "whole_document")
        try:
            if visible_spans is not None:
                edges, nodes, attrs, n_sel, n_tot = packed_store_subgraph(store, sample.context_text, visible_spans)
                p8c_prov = (
                    _prov_in_spans(store.get_all_provenance(), visible_spans)
                    if any(lever_value(getattr(self, "levers", None), k) is not None for k in ("P8C", "P8M4", "P8JA")) else None
                )
                return CriticGraph(edges, nodes, attrs, plan_spec, "cached_store", "packed", n_sel, n_tot, p8c_prov)
            return CriticGraph(
                store.get_all_edges(), store.get_all_nodes(), store.get_all_unary_attributes(),
                plan_spec, "cached_store", "whole_document",
                prov=store.get_all_provenance()
                if any(lever_value(getattr(self, "levers", None), k) is not None for k in ("P8C", "P8M4", "P8JA")) else None,
            )
        finally:
            if store.db_path != ":memory:":
                store.close()

    def _derive(self, sample: BenchmarkSample, graph: CriticGraph) -> str:
        qp_tr: dict[str, Any] = {}
        p8c_tr: dict[str, Any] = {}
        p8m4_tr: dict[str, Any] = {}
        s1h_tr: dict[str, Any] = {}
        out = self.bank.pre_decode_derivation(
            query_text=sample.query,
            edges=graph.edges,
            nodes_by_cid=graph.nodes,
            unary_attributes=graph.attrs,
            plan_spec=graph.plan_spec,
            active_critic_types=None,
            **_qp_kwargs(getattr(self, "levers", None), None, qp_tr),
            **_p8c_kwargs(getattr(self, "levers", None), p8c_tr, getattr(graph, "prov", None)),
            **_p8m4_kwargs(getattr(self, "levers", None), getattr(graph, "prov", None), p8m4_tr),
            **_s1h_kwargs(getattr(self, "levers", None), s1h_tr),
        )
        _qp_tally(self, qp_tr)
        _p8c_tally(self, p8c_tr)
        _p8m4_tally(self, p8m4_tr)
        _s1h_tally(self, s1h_tr, getattr(sample, "sample_id", None))
        return out

    async def _answer_with_critics(
        self, sample: BenchmarkSample, prompt: str, arm_kind: str, task_type: str, graph: CriticGraph, derivation: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reader call + critic verification + at most ``max_repair_rounds`` back-prompts (G2, G9).

        Returns ``(call, critic_info)``; ``call`` is the aggregate of all Reader turns in the
        ``_budgeted_reader_call`` format, ``critic_info`` the critic telemetry.
        """
        # plan08 P8-K (lever P8K, off = untouched): the same precedence sentence and consistency critic as Dentate (G15)
        p8k_on = lever_value(getattr(self, "levers", None), "P8K") is not None
        p8k: dict[str, Any] | None = None
        p8k_done = False
        p8k_prev: str | None = None
        if p8k_on:
            from src.verification.p8k import p8k_trace, with_precedence

            prompt, _added = with_precedence(prompt, derivation)
            p8k = p8k_trace(_added)
        p8ja: dict[str, Any] | None = None  # plan08 P8-J(a) (lever P8JA, off = untouched): same trace as the Dentate engine
        if lever_value(getattr(self, "levers", None), "P8JA") is not None:
            from src.verification.p8ja import p8ja_new_trace

            p8ja = p8ja_new_trace()
        p8ja_kw = {"p8ja_trace": p8ja, "p8ja_prov": getattr(graph, "prov", None)} if p8ja is not None else {}
        call = await _budgeted_reader_call(self, prompt, arm_kind, task_type)
        healthy = self.client is not None and self.client.is_healthy
        critic_ms = 0.0
        verdicts: list[dict[str, Any]] = []
        critiques: list[str] = []
        rounds = 0

        def verify(answer: str) -> Any:
            nonlocal critic_ms
            t = time.perf_counter()
            v = self.bank.verify_candidate(
                query_text=sample.query,
                candidate_answer=answer,
                edges=graph.edges,
                nodes_by_cid=graph.nodes,
                unary_attributes=graph.attrs,
                plan_spec=graph.plan_spec,
                active_critic_types=None,
                **p8ja_kw,
            )
            nonlocal p8k_done
            if (p8k_on and v.passed and not p8k_done and rounds < self.max_repair_rounds
                    and self.client is not None and self.client.is_healthy):  # only when a repair round is left
                cv = self.bank.verify_consistency(answer, derivation, sample.query)
                if not cv.passed:
                    p8k_done = True
                    v = cv
            critic_ms += (time.perf_counter() - t) * 1000.0
            verdicts.append({"critic": v.critic_name, "passed": v.passed, "critique": v.constructive_backprompt})
            return v

        verdict = verify(call["pred"])
        repairs_skipped = 0
        eff_max_tokens = self.max_tokens if self.max_tokens is not None else (1792 + max(0, self.thinking_budget))
        from src.core.reader_tokenizer import exact_admission_enabled

        exact_flag = (
            self._exact_admission_flag() if hasattr(self, "_exact_admission_flag") else exact_admission_enabled(self.client)
        )
        while healthy and not verdict.passed and rounds < self.max_repair_rounds:
            rounds += 1
            _p8k_round = p8k is not None and verdict.critic_name == "p8k_consistency"
            if _p8k_round:
                p8k_prev = call["pred"]
            schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
            if schema is not None and schema.json_schema is not None:
                cue = (
                    "Please resolve this critique, correct any arithmetic, logical, or temporal errors, "
                    "and respond with the required JSON object again, with your revised answer in `final_answer`."
                )
            else:
                cue = (
                    "Please resolve this critique, correct any arithmetic, logical, or temporal errors, "
                    "and output your revised final answer:\nFINAL_ANSWER:"
                )
            repair_prompt = (
                f"{prompt}\n\nPrevious Candidate Draft:\n{call['raw']}\n\n"
                f"Deterministic Verification Critique:\n{verdict.constructive_backprompt}\n\n{cue}"
            )
            t_rep = time.perf_counter()
            from src.core.lmstudio_client import allow_document_cut

            with allow_document_cut(False):  # P8-E: a repair turn never cuts the document the critic graph covers
                comp, pred, _schema = await reader_turn(
                    self.client, repair_prompt, arm_kind, self.prompt_style, task_type,
                    self.thinking_budget, self.reasoning_directive, eff_max_tokens, self.reasoning_config,
                )
            if exact_flag and getattr(comp, "finish_reason", "") == "prompt_truncated":
                # P8-E (flag on only): the repair turn does not fit the context; keep the previous answer, record it.
                repairs_skipped += 1
                rounds -= 1
                break
            if _p8k_round:
                p8k["critic_fired"] += 1
            critiques.append(verdict.constructive_backprompt)
            call["comps"].append(comp)
            call["reader_ms"] += (time.perf_counter() - t_rep) * 1000.0
            call["pred"], call["raw"] = pred, comp.content
            call["prompt_tokens"] += comp.prompt_tokens
            call["completion_tokens"] += comp.completion_tokens
            call["thinking_tokens"] += comp.thinking_tokens
            call["thinking_truncated"] = call["thinking_truncated"] or comp.thinking_truncated
            if comp.thinking_text:
                call["thinking_text"] = comp.thinking_text
            verdict = verify(pred)
        if p8k is not None and p8k_prev is not None:  # the final answer against the one before the P8-K round
            p8k["answer_changed"] = int(normalize_answer(call["pred"]) != normalize_answer(p8k_prev))
        info = {
            "critic_ms": critic_ms,
            "num_rounds": rounds,
            "extra_meta": {
                **({"repair_skipped_context": repairs_skipped} if repairs_skipped else {}),
                "critiques": critiques,
                "critic_verdicts": verdicts,
                "critic_name": verdict.critic_name,
                "critic_passed": verdict.passed,
                "symbolic_derivation_present": bool(derivation.strip()),
                "derivation_injected": derivation,
                "critic_graph_source": graph.source,
                "critic_graph_scope": graph.scope,
                "critic_scope": "whole_document" if graph.scope == "whole_document" else "packed",
                "critic_graph_n_edges": len(graph.edges),
                "critic_graph_n_chunks": graph.n_prov_selected,
                "critic_graph_n_chunks_total": graph.n_prov_total,
                "critic_active_types": "all",
                **({"levers": {**({"P8K": p8k} if p8k is not None else {}), **({"P8JA": p8ja} if p8ja is not None else {})}}
                   if (p8k is not None or p8ja is not None) else {}),
            },
        }
        return call, info


class _CriticsOnPassagesMixin(_CriticLoopMixin):
    """Critic loop over a passage-packing arm (``ranked_candidates``): hybrid RAG or oracle passages + the bank."""

    async def _critic_context(
        self, sample: BenchmarkSample, token_budget: int | None
    ) -> tuple[BudgetedContext, RankedCandidates, CriticGraph, str]:
        if token_budget is None and self.requires_budget:
            raise ValueError(f"{self.arm_id} is only defined under a token budget")
        rc = await self._ranked_for_budget(sample, token_budget)
        full_budget = token_budget
        if token_budget is not None and lever_value(getattr(self, "levers", None), "P8K") is not None:
            from src.verification.p8k import precedence_cost

            token_budget = max(1, int(token_budget) - precedence_cost())  # plan08 P8-K: room for the precedence sentence
        cands = rc.passages if token_budget is None else self._budget_candidates(rc, token_budget)
        cands = _dated_scored_passages(self, sample, cands, _arm_chunker_for(self, sample, token_budget))
        corpus = corpus_ref_of(sample) is not None
        retrieved_ids = None
        if corpus:  # the graph of what the arm retrieved (first-fit without Stream 1)
            if token_budget is None:
                retrieved_ids = [p.passage_id for p in rc.passages[: self.top_k]]
            else:
                retrieved_ids = list(pack_first_fit_exact(TokenBudgeter(int(token_budget)), cands).passage_ids)
        spans_of = None if corpus else self._chunk_spans(sample, token_budget)

        def build(graph: CriticGraph) -> tuple[BudgetedContext, str]:
            derivation = self._derive(sample, graph)
            if token_budget is None:
                s1 = _stream1_block(derivation, None)
                chosen = sorted(cands[: self.top_k], key=lambda p: p.passage_id)
                text = _join_stream1(s1, render_numbered_passages([p.text for p in chosen]))
                return BudgetedContext(
                    budget=0, text=text, token_count=TokenBudgeter.count_tokens(text),
                    stream1_tokens=TokenBudgeter.count_tokens(s1) if s1 else 0,
                    passage_ids=[p.passage_id for p in chosen], passage_texts=[p.text for p in chosen],
                    exhausted=len(chosen) == len(rc.passages),
                    content_hash=compute_content_hash(text, derivation.strip()),
                ), derivation
            B = int(token_budget)
            s1 = _stream1_block(derivation, min(600, B // 4))

            def render(ps: list[ScoredPassage]) -> str:
                return _join_stream1(s1, render_numbered_passages([p.text for p in ps]))

            packed = pack_first_fit_exact(TokenBudgeter(B), cands, render=render, stream1_text=derivation)
            return BudgetedContext(
                budget=int(full_budget), text=packed.text, token_count=packed.token_count,
                stream1_tokens=TokenBudgeter.count_tokens(s1) if s1 else 0,
                passage_ids=list(packed.passage_ids), passage_texts=list(packed.passage_texts),
                exhausted=packed.is_exhausted, content_hash=packed.content_hash,
            ), derivation

        if corpus or spans_of is None:
            graph = await self._critic_graph(sample, retrieved_ids)
            ctx, derivation = build(graph)
            return ctx, rc, graph, derivation
        # Per-sample suite (plan07 C1): the critics see only the facts of the chunks the Reader gets. Stream 1 itself
        # takes part of B, so the packed ids and the derivation are iterated to a fixed point (<= 3 passes); the
        # verification graph is always the one of the FINAL packed ids.
        ids = (
            [p.passage_id for p in rc.passages[: self.top_k]] if token_budget is None
            else list(pack_first_fit_exact(TokenBudgeter(int(token_budget)), cands).passage_ids)
        )
        graph = await self._critic_graph(sample, None, spans_of(ids))
        ctx, derivation = build(graph)
        converged = set(ctx.passage_ids) == set(ids)
        for _ in range(2):
            if converged:
                break
            graph = await self._critic_graph(sample, None, spans_of(ctx.passage_ids), plan_spec=graph.plan_spec)
            ids = list(ctx.passage_ids)
            ctx, derivation = build(graph)
            converged = set(ctx.passage_ids) == set(ids)
        if not converged:
            graph =await self._critic_graph(sample, None, spans_of(ctx.passage_ids), plan_spec=graph.plan_spec)
        graph.scope = "packed" if converged else "packed_final_ids"
        return ctx, rc, graph, derivation

    def _chunk_spans(self, sample: BenchmarkSample, token_budget: int | None) -> Callable[[Sequence[Any]], list[tuple[int, int]]]:
        """``ids -> character spans`` of the chunker the arm ranked with (tuned chunk size for Hybrid RAG), in the
        coordinates of ``context_text.strip()`` (the per-sample store's provenance offsets)."""
        raw = sample.context_text.strip()
        tuned = getattr(self, "tuned_setting", None)
        st = tuned(token_budget) if callable(tuned) else None
        chunker = chunker_for(self.ingester, st.chunk_tokens, sample.context_text) if st is not None else self.ingester
        info = chunker.chunk_text(sample.context_text)

        def spans(ids: Sequence[Any]) -> list[tuple[int, int]]:
            if not info:  # the arm's single fallback passage is the whole document
                return [(0, len(raw))] if ids else []
            return [(int(info[int(i)][0]), int(info[int(i)][1])) for i in ids if int(i) < len(info)]

        return spans

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        return (await self._critic_context(sample, int(token_budget)))[0]

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            ctx, rc, graph, derivation = await self._critic_context(sample, token_budget)
            prompt = f"{self.budget_prompt_header}\n{ctx.text}\n\n{_arm_question_line(self, sample)}\nAnswer:"
            call, info = await self._answer_with_critics(
                sample, prompt, self.budget_reader_kind, task_type, graph, derivation
            )
            extra = {**rc.extras, **info["extra_meta"], **self._tuned_meta(token_budget)}
            if token_budget is None:
                extra["token_budget"] = None
            result = _budgeted_arm_result(
                self, sample, ctx, rc.trace, call, t0=t0, ingestion_ms=rc.ingestion_ms, retrieval_ms=rc.ranking_ms,
                extra_meta=extra, critic_ms=info["critic_ms"], num_rounds=info["num_rounds"],
                cache_hit=bool(rc.extras.get("cache_hit", False)),
            )
            if token_budget is not None and _g2d_mode(self) is not None:  # plan08 §2d (off = untouched)

                async def retry(plan: dict[str, Any]) -> dict[str, Any]:
                    B = int(token_budget)
                    if lever_value(getattr(self, "levers", None), "P8K") is not None:
                        from src.verification.p8k import precedence_cost

                        B = max(1, B - precedence_cost())  # the same room for the precedence sentence as the first pass
                    room = _g2d_room(B, plan)
                    s1 = _stream1_block(derivation, min(600, room // 4))

                    def render(ps: list[ScoredPassage]) -> str:
                        return _join_stream1(s1, render_numbered_passages([p.text for p in ps]))

                    retry_cands = _dated_scored_passages(
                        self, sample, self._budget_candidates(rc, B), _arm_chunker_for(self, sample, B)
                    )
                    packed = pack_first_fit_exact(
                        TokenBudgeter(room), _g2d_rerank(retry_cands, plan), render=render,
                        stream1_text=derivation,
                    )
                    line = f"\n{plan['current_line']}" if plan["current_line"] else ""
                    p2 = f"{self.budget_prompt_header}\n{packed.text}{line}\n\n{_arm_question_line(self, sample)}\nAnswer:"
                    if lever_value(getattr(self, "levers", None), "P8K") is not None:
                        from src.verification.p8k import with_precedence

                        p2, _ = with_precedence(p2, derivation)
                    c2 = await _budgeted_reader_call(self, p2, self.budget_reader_kind, task_type)
                    return _g2d_out(c2, packed.text + line, packed.content_hash)

                result = await _g2d_finish(
                    self, sample, result, evidence=ctx.text, retry=retry, edges=graph.edges, nodes_by_cid=graph.nodes,
                    bank=self.bank,
                )
            return result
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


class HybridRAGArm(DenseRAGArm):
    """Hybrid RAG: BM25 (rank-bm25) + the Dense RAG ranking, fused with Reciprocal Rank Fusion (k = 60).

    Chunking and embedding are DenseRAGArm's (``_chunks_of`` / ``_dense_scores``). ``chunk_size`` (words,
    default: the ingester's, i.e. Dense RAG's) and ``top_k`` are tuned on the dev split.
    """

    arm_id: str = "hybrid_rag"
    display_name: str = "Hybrid RAG (BM25 + dense, RRF)"
    tuned_key: str = TUNED_KEY_OF_ARM["hybrid_rag"]
    retrieval_source_name = "hybrid_bm25_dense_rrf"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        top_k: int = 5,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        ing = ingester or NeuralSpanRelationIngester()
        if chunk_size is not None and int(chunk_size) != ing.chunk_size_words:
            ing = copy.copy(ing)  # never mutate an ingester shared with other arms
            ing.chunk_size_words = int(chunk_size)
        super().__init__(client=client, ingester=ing, top_k=top_k, **kwargs)
        self.chunk_size = int(ing.chunk_size_words)

    async def _compute_ranking(
        self, sample: BenchmarkSample, ingester: NeuralSpanRelationIngester | None = None
    ) -> RankedCandidates:
        t_ing0 = time.perf_counter()
        chunks = self._chunks_of(sample, ingester)
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

        t_ret0 = time.perf_counter()
        dense_scores, dense_source = await self._dense_scores(sample, chunks)
        dense_order = [int(i) for i in np.argsort(-dense_scores, kind="stable")]
        rankings = [dense_order]
        n_bm25 = 0
        cstore = self._corpus_store(sample)
        corpus = [] if cstore is not None else [bm25_tokenize(c) for c in chunks]
        if len(chunks) > 1 and (cstore is not None or any(corpus)):
            if cstore is not None:
                bm = cstore.bm25_scores(sample.query, bm25_tokenize)  # BM25 index built once per corpus
            else:
                from rank_bm25 import BM25Okapi

                bm = np.asarray(BM25Okapi(corpus).get_scores(bm25_tokenize(sample.query)), dtype=np.float64)
            # only chunks the lexical retriever matched (score > 0) take part in the fusion
            bm_order = [int(i) for i in np.argsort(-bm, kind="stable") if bm[i] > 0]
            n_bm25 = len(bm_order)
            if bm_order:
                rankings.append(bm_order)
        fused = rrf_fuse(rankings)
        order = sorted(range(len(chunks)), key=lambda i: (-fused.get(i, 0.0), i))
        require_nonempty_ranking(self.arm_id, sample.sample_id, order, self.require_cache)
        source = self.retrieval_source_name if dense_source == "dense" else dense_source
        passages = [ScoredPassage(i, chunks[i], float(fused.get(i, 0.0))) for i in order]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=passages,
            retrieval_source=source,
            n_chunks_total=len(chunks),
            trace=_fidelity_fields(source, chunks, order, self.top_k),
            extras={"rrf_k": RRF_K, "dense_source": dense_source, "bm25_matched_chunks": n_bm25, "chunk_size": int((ingester or self.ingester).chunk_size_words), **_corpus_extras(sample)},  # noqa: E501
            ingestion_ms=ingestion_ms,
            ranking_ms=max(0.001, (time.perf_counter() - t_ret0) * 1000.0),
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        """``token_budget=B``: shared TokenBudgeter packing. ``None``: the ``top_k`` best chunks in document order."""
        if token_budget is not None:
            return await self._evaluate_budgeted(sample, int(token_budget))
        return await _evaluate_ranked_top_k(self, sample)


class _TokenMatchedPackingMixin:
    """plan09 A.6: pack Dense / Hybrid up to Dentate's per-row ``packed_token_count`` from reference run(s)."""

    def __init__(
        self,
        *args: Any,
        token_match_ref: TokenMatchRef | Mapping[tuple[str, str], int] | None = None,
        max_context_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.token_match_ref = token_match_ref
        self.max_context_tokens = int(max_context_tokens) if max_context_tokens is not None else None
        super().__init__(*args, **kwargs)

    def _resolve_effective_budget(self, sample: BenchmarkSample, token_budget: int) -> tuple[int, dict[str, Any]]:
        ref_tok = lookup_token_match_target(self.token_match_ref, sample)

        if self.max_context_tokens is not None and int(self.max_context_tokens) > 0:
            cap = int(self.max_context_tokens)
        else:
            client_cap = getattr(getattr(self.client, "admission", None), "capacity_tokens", None)
            if client_cap is not None and int(client_cap) > 0:
                cap = int(client_cap)
            else:
                cap = int(ARM_ARCHITECTURE_CONFIGS[self.arm_id].context_tokens)

        ceiling = max(1, cap - TOKEN_MATCH_PROMPT_RESERVE) if cap > TOKEN_MATCH_PROMPT_RESERVE else max(1, cap // 2)
        if ref_tok is None or int(ref_tok) <= 0:
            eff_budget = min(int(token_budget), ceiling)
            fallback = True
            clamped = int(token_budget) > ceiling
            ref_tok_out: int | None = None
        else:
            ref_tok_out = int(ref_tok)
            clamped = ref_tok_out > ceiling
            eff_budget = min(ref_tok_out, ceiling)
            fallback = False

        tm_meta: dict[str, Any] = {
            "token_match_ref_tokens": ref_tok_out,
            "token_match_target_tokens": eff_budget,
            "token_match_fallback": fallback,
            "token_match_clamped": clamped,
            "token_match_ceiling_tokens": ceiling,
        }
        return eff_budget, tm_meta

    def _budget_candidates(self, rc: RankedCandidates, token_budget: int | None) -> list[ScoredPassage]:
        return list(rc.passages)

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        eff_budget, _ = self._resolve_effective_budget(sample, token_budget)
        rc = await self._ranked_for_budget(sample, token_budget)
        cands = _dated_scored_passages(
            self, sample, self._budget_candidates(rc, token_budget), _arm_chunker_for(self, sample, token_budget)
        )
        packed = pack_first_fit_exact(TokenBudgeter(eff_budget), cands)
        return BudgetedContext(
            budget=int(eff_budget), text=packed.text, token_count=packed.token_count, stream1_tokens=0,
            passage_ids=list(packed.passage_ids), passage_texts=list(packed.passage_texts),
            exhausted=packed.is_exhausted, content_hash=packed.content_hash,
        )

    async def _evaluate_budgeted(self, sample: BenchmarkSample, token_budget: int) -> ArmSampleResult:
        result = await super()._evaluate_budgeted(sample, token_budget)
        _, tm_meta = self._resolve_effective_budget(sample, token_budget)
        result.metadata.update(tm_meta)
        return result

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        if token_budget is None:
            raise ValueError(f"{self.arm_id} is only defined under a numeric token_budget")
        return await self._evaluate_budgeted(sample, int(token_budget))


class DenseRAGTokenMatchedArm(_TokenMatchedPackingMixin, DenseRAGArm):
    """plan09 A.6: Dense RAG packed up to Dentate's per-row ``packed_token_count``."""

    arm_id: str = "dense_rag_tm"
    display_name: str = "Dense (token-matched to Dentate)"
    tuned_key: str = "dense_rag"


class HybridRAGTokenMatchedArm(_TokenMatchedPackingMixin, HybridRAGArm):
    """plan09 A.6: Hybrid RAG packed up to Dentate's per-row ``packed_token_count``."""

    arm_id: str = "hybrid_rag_tm"
    display_name: str = "Hybrid BM25+dense (token-matched to Dentate)"
    tuned_key: str = "hybrid_rag"


class SupersessionFilterArm(HybridRAGArm):
    """plan09 S.9a: Hybrid RAG minus chunks whose store edges are all superseded at ``t_q``; no Stream 1."""

    arm_id: str = "supersession_filter"
    display_name: str = "Supersession-filter Hybrid"
    tuned_key: str = TUNED_KEY_OF_ARM["hybrid_rag"]
    retrieval_source_name = "hybrid_supersession_filter"

    async def _compute_ranking(
        self, sample: BenchmarkSample, ingester: NeuralSpanRelationIngester | None = None
    ) -> RankedCandidates:
        from src.ingestion.policy_algebra_v10 import edge_tier
        from src.verification.time_scope import parse_time_scope, resolve_time_scope

        rc = await super()._compute_ranking(sample, ingester)
        ref = corpus_ref_of(sample)
        edges_by_chunk: dict[int, list[Any]] = {}
        all_edges: list[Any] = []
        all_nodes: dict[bytes, Any] = {}
        store_loaded = False

        if ref is not None:
            cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=self.require_cache, need_graph=True)
            doc_to_idx = {p.passage_id: p.index for p in cstore.passages}
            g = cstore.open_graph()
            try:
                all_edges = g.get_all_edges()
                all_nodes = g.get_all_nodes()
                provs = g.get_all_provenance()
            finally:
                g.close()
            store_loaded = True
            for e in all_edges:
                if edge_tier(e) == 2:
                    continue
                prov = provs.get(e.provenance_id)
                if prov is None:
                    continue
                idx = doc_to_idx.get(prov.doc_id)
                if idx is not None:
                    edges_by_chunk.setdefault(idx, []).append(e)
        else:
            store = load_cached_store(self.stores_dir, self.extractor_id, sample, self.require_cache)
            if store is not None:
                try:
                    all_edges = store.get_all_edges()
                    all_nodes = store.get_all_nodes()
                    provs = store.get_all_provenance()
                finally:
                    if store.db_path != ":memory:":
                        store.close()
                store_loaded = True
                ing = ingester or self.ingester
                chunks_info = ing.chunk_text(sample.context_text)
                spans = [(int(c[0]), int(c[1])) for c in chunks_info] if chunks_info else [(0, len(sample.context_text.strip()))]
                t1_provs = []
                for e in all_edges:
                    if edge_tier(e) == 2:
                        continue
                    prov = provs.get(e.provenance_id)
                    if prov is not None:
                        t1_provs.append((e, int(prov.char_start), int(prov.char_end)))
                for idx, (c_start, c_end) in enumerate(spans):
                    matched = [e for e, ps, pe in t1_provs if ps < c_end and pe > c_start]
                    if matched:
                        edges_by_chunk[idx] = matched

        if not store_loaded:
            rc.extras.update({
                "supersession_filter_dropped": 0,
                "supersession_filter_kept": len(rc.passages),
                "supersession_filter_t_q": None,
                "supersession_filter_all_dropped": False,
            })
            return rc

        parsed_scope = parse_time_scope(sample.query)
        scope = resolve_time_scope(parsed_scope, {}, all_edges, all_nodes) if parsed_scope.anchored else parsed_scope
        t_q = scope.t_q if scope.active else None

        def _is_superseded(e: Any) -> bool:
            if t_q is None:
                return e.t_end != ACTIVE_INFINITY
            return e.t_end != ACTIVE_INFINITY and e.t_end <= t_q

        kept: list[ScoredPassage] = []
        dropped = 0
        for p in rc.passages:
            c_edges = edges_by_chunk.get(int(p.passage_id), [])
            if c_edges and all(_is_superseded(e) for e in c_edges):
                dropped += 1
            else:
                kept.append(p)

        all_dropped = False
        if not kept and rc.passages:
            kept = [rc.passages[0]]
            dropped = max(0, len(rc.passages) - 1)
            all_dropped = True

        chunks = self._chunks_of(sample, ingester)
        order = [int(p.passage_id) for p in kept]
        rc.passages = kept
        rc.trace = _fidelity_fields(rc.retrieval_source, chunks, order, self.top_k)
        rc.extras.update({
            "supersession_filter_dropped": dropped,
            "supersession_filter_kept": len(kept),
            "supersession_filter_t_q": t_q,
            "supersession_filter_all_dropped": all_dropped,
        })
        return rc


class EdgeMemStyleArm(DenseRAGArm):
    """plan09 S.9b: LLM-free 3-channel (time, co-occurrence, episode) hypergraph baseline."""

    arm_id: str = "edgemem_style"
    display_name: str = "EdgeMem-style (3-channel hypergraph)"
    tuned_key: str = "edgemem_style"
    retrieval_source_name = "edgemem_style_3ch"

    async def _compute_ranking(
        self, sample: BenchmarkSample, ingester: NeuralSpanRelationIngester | None = None
    ) -> RankedCandidates:
        from src.retrieval.edgemem_style import edgemem_style_retrieve

        t_ing0 = time.perf_counter()
        chunks = self._chunks_of(sample, ingester)
        ingestion_ms = max(0.001, (time.perf_counter() - t_ing0) * 1000.0)

        t_ret0 = time.perf_counter()
        q_date = _arm_question_date(self, sample)
        chunk_dates: list[str] | None = None
        if self.lme_dates and has_structured_timestamps(sample) and corpus_ref_of(sample) is None:
            ing = ingester or self.ingester
            chunks_info = ing.chunk_text(sample.context_text)
            date_map = chunk_session_dates(sample, chunks_info)
            chunk_dates = [date_map.get(i, "") for i in range(len(chunks))]

        res = edgemem_style_retrieve(
            sample.query,
            chunks,
            question_date=q_date,
            chunk_dates=chunk_dates,
        )
        order = list(res.ordered_indices)
        require_nonempty_ranking(self.arm_id, sample.sample_id, order, self.require_cache)
        passages = [ScoredPassage(idx, chunks[idx], score) for idx, score in zip(order, res.scores)]
        return RankedCandidates(
            sample_id=sample.sample_id,
            passages=passages,
            retrieval_source=self.retrieval_source_name,
            n_chunks_total=len(chunks),
            trace=_fidelity_fields(self.retrieval_source_name, chunks, order, self.top_k),
            extras={
                "edgemem_channel_counts": dict(res.channel_counts),
                "edgemem_item_cap": res.item_cap,
                "edgemem_dateparser_available": res.dateparser_available,
                **_corpus_extras(sample),
            },
            ingestion_ms=ingestion_ms,
            ranking_ms=max(0.001, (time.perf_counter() - t_ret0) * 1000.0),
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        if token_budget is not None:
            return await self._evaluate_budgeted(sample, int(token_budget))
        return await _evaluate_ranked_top_k(self, sample)


class DateRecencyHybridArm(HybridRAGArm):
    """plan09 S.9c: Hybrid RAG with S.1 timestamps, near-dup dedup keeping latest, chronological packing."""

    arm_id: str = "date_recency_hybrid"
    display_name: str = "Date-recency Hybrid"
    tuned_key: str = TUNED_KEY_OF_ARM["hybrid_rag"]
    retrieval_source_name = "hybrid_date_recency"

    async def _dense_scores(self, sample: BenchmarkSample, chunks: Sequence[str]) -> tuple[np.ndarray, str]:
        mat_cache = self.__dict__.setdefault("_chunk_mat_cache", {})
        c_key = (sample.sample_id, len(chunks))
        if len(chunks) == 1:
            mat_cache[c_key] = None
            return np.ones(1, dtype=np.float32), "dense"
        cstore = self._corpus_store(sample)
        if cstore is not None:
            try:
                mat = await corpus_passage_matrix(
                    cstore, self.client, require_cache=self.require_cache, mmap=self.mmap_embeddings
                )
                if mat is not None:
                    mat_cache[c_key] = mat
                    q = await self.client.embed_texts(
                        [format_embedding_query(sample.query)], matryoshka_dim=256, quantize_int8=False
                    )
                    key = ("corpus", id(mat))
                    if self.ann is None:
                        return await asyncio.to_thread(_compute_chunk_similarities, np.asarray(q)[0], mat), "dense"
                    return self._cosine_scores(np.asarray(q)[0], mat, cache_key=key), "dense"
            except CacheMissError:
                raise
            except Exception as exc:
                raise ArmFallbackError(f"[{self.arm_id}] dense retrieval failed on {sample.sample_id}: {exc}") from exc
        elif self.client is not None and self.client.is_healthy:
            try:
                q_embs, c_embs = await embed_query_and_texts(
                    self.client,
                    format_embedding_query(sample.query),
                    list(chunks),
                    kind="dense_chunks",
                    matryoshka_dim=256,
                    quantize_int8=False,
                )
                mat_cache[c_key] = c_embs
                return self._cosine_scores(q_embs[0], c_embs), "dense"
            except Exception as exc:
                if self.require_cache:
                    raise ArmFallbackError(f"[{self.arm_id}] dense retrieval failed on {sample.sample_id}: {exc}") from exc
                logger.warning(f"[{self.arm_id}] dense retrieval failed ({exc}); using lexical fallback")
        elif self.require_cache:
            raise ArmFallbackError(f"[{self.arm_id}] dense embedder unavailable under --require-cache")
        mat_cache[c_key] = None
        return _lexical_fallback_scores(sample.query, chunks), "lexical_fallback"

    async def _pack_with_meta(
        self, sample: BenchmarkSample, token_budget: int, rc: RankedCandidates | None = None
    ) -> tuple[BudgetedContext, dict[str, Any]]:
        from src.evaluation.lme_dates import metadata_date_to_epoch_days
        from src.retrieval.date_recency import chronological_order_key, dedup_near_duplicates_keep_latest

        if rc is None:
            rc = await self._ranked_for_budget(sample, token_budget)
        cands = self._budget_candidates(rc, token_budget)
        chunker = _arm_chunker_for(self, sample, token_budget)
        date_map: dict[int, str] = {}
        epoch_day: dict[int, int | None] = {}
        if self.lme_dates and has_structured_timestamps(sample) and corpus_ref_of(sample) is None:
            ing = chunker or self.ingester
            chunks_info = ing.chunk_text(sample.context_text) if ing is not None else []
            date_map = chunk_session_dates(sample, chunks_info)
            for idx_str, d_str in date_map.items():
                epoch_day[int(idx_str)] = metadata_date_to_epoch_days(d_str)

        mat_cache = self.__dict__.setdefault("_chunk_mat_cache", {})
        mat = mat_cache.get((sample.sample_id, rc.n_chunks_total))
        dedup_skipped = False
        if mat is not None and len(cands) > 1:
            surviving, dropped = dedup_near_duplicates_keep_latest(cands, mat, epoch_day)
        else:
            surviving, dropped = list(cands), 0
            if mat is None:
                dedup_skipped = True

        dated_cands = _dated_scored_passages(self, sample, surviving, chunker)

        def chrono_render(ps: list[ScoredPassage]) -> str:
            ordered = sorted(ps, key=lambda p: chronological_order_key(int(p.passage_id), epoch_day.get(int(p.passage_id))))
            return render_numbered_passages([p.text for p in ordered])

        packed = pack_first_fit_exact(TokenBudgeter(int(token_budget)), dated_cands, render=chrono_render)
        paired = list(zip(packed.passage_ids, packed.passage_texts))
        paired_chrono = sorted(
            paired,
            key=lambda pair: chronological_order_key(int(pair[0]), epoch_day.get(int(pair[0]))),
        )
        chrono_pids = [p[0] for p in paired_chrono]
        chrono_texts = [p[1] for p in paired_chrono]
        doc_pids = sorted(chrono_pids, key=int)
        packed_dates = [date_map.get(int(pid), "") for pid in chrono_pids]
        ctx = BudgetedContext(
            budget=int(token_budget),
            text=packed.text,
            token_count=packed.token_count,
            stream1_tokens=0,
            passage_ids=chrono_pids,
            passage_texts=chrono_texts,
            exhausted=packed.is_exhausted,
            content_hash=packed.content_hash,
        )
        meta: dict[str, Any] = {
            "date_recency_dedup_dropped": dropped,
            "date_recency_order_equals_doc_order": chrono_pids == doc_pids,
            "date_recency_packed_dates": packed_dates,
        }
        if dedup_skipped:
            meta["date_recency_dedup_skipped"] = True
        return ctx, meta

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int) -> BudgetedContext:
        ctx, _ = await self._pack_with_meta(sample, int(token_budget))
        return ctx

    async def _evaluate_budgeted(self, sample: BenchmarkSample, token_budget: int) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            rc = await self._ranked_for_budget(sample, token_budget)
            ctx, dr_meta = await self._pack_with_meta(sample, token_budget, rc=rc)
            prompt = f"{self.budget_prompt_header}\n{ctx.text}\n\n{_arm_question_line(self, sample)}\nAnswer:"
            call = await _budgeted_reader_call(self, prompt, self.budget_reader_kind, task_type)
            return _budgeted_arm_result(
                self,
                sample,
                ctx,
                rc.trace,
                call,
                t0=t0,
                ingestion_ms=rc.ingestion_ms,
                retrieval_ms=rc.ranking_ms,
                extra_meta={**rc.extras, **self._tuned_meta(token_budget), **dr_meta},
                cache_hit=bool(rc.extras.get("cache_hit", False)),
            )
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


class LLMModuloToolsArm(_CriticsOnPassagesMixin, HybridRAGArm):
    """LLM-Modulo with tools: hybrid_rag's retrieval and packing + the shared critic bank (Stream 1, back-prompts)."""

    arm_id: str = "llm_modulo_tools"
    display_name: str = "LLM-Modulo (with tools)"

    def __init__(
        self, *args: Any, stores_dir: Path | str = data_rel("cache", "stores"), extractor_id: str = "gliner_relex_v8_0",
        max_repair_rounds: int = MAX_CRITIC_ROUNDS, bank: Any | None = None,
        planner_solver: str = PLANNER_SOLVER_GENERAL,
        sweep_repair_rounds: int | None = None, **kwargs: Any,
    ) -> None:
        """``sweep_repair_rounds``: EXP-62 K-sweep override (outside the main-table path; honoured only when given)."""
        HybridRAGArm.__init__(self, *args, **kwargs)
        self._init_critics(
            stores_dir, extractor_id, max_repair_rounds, bank, planner_solver,
            levers=kwargs.get("levers"), sweep_repair_rounds=sweep_repair_rounds,
        )


class OracleCriticsArm(_CriticsOnPassagesMixin, OracleEvidenceArm):
    """Oracle gold passages + the shared critic bank (upper bound for the critic loop)."""

    arm_id: str = "oracle_critics"
    display_name: str = "Oracle Evidence + critics"
    requires_budget = True
    top_k = 0  # unused: the oracle is only defined under a token budget

    def __init__(
        self, *args: Any, stores_dir: Path | str = data_rel("cache", "stores"), extractor_id: str = "gliner_relex_v8_0",
        max_repair_rounds: int = MAX_CRITIC_ROUNDS, bank: Any | None = None,
        planner_solver: str = PLANNER_SOLVER_GENERAL, **kwargs: Any,
    ) -> None:
        OracleEvidenceArm.__init__(self, *args, **kwargs)
        self._init_critics(stores_dir, extractor_id, max_repair_rounds, bank, planner_solver, levers=kwargs.get("levers"))


class BaseLLMCriticsArm(_CriticLoopMixin, BaseLLMArm):
    """Base LLM (full-document context, no retrieval, no Dentate rendering) + the shared critic bank."""

    arm_id: str = "base_llm_critics"
    display_name: str = "Base LLM + critics"
    trace_source = "full_context"

    def __init__(
        self, *args: Any, stores_dir: Path | str = data_rel("cache", "stores"), extractor_id: str = "gliner_relex_v8_0",
        max_repair_rounds: int = MAX_CRITIC_ROUNDS, bank: Any | None = None,
        planner_solver: str = PLANNER_SOLVER_GENERAL, **kwargs: Any,
    ) -> None:
        BaseLLMArm.__init__(self, *args, **kwargs)
        if self.context_window_tokens:
            raise ValueError(f"{self.arm_id} has no token-window cap; use base_llm_critics_window")
        self._init_critics(stores_dir, extractor_id, max_repair_rounds, bank, planner_solver, levers=kwargs.get("levers"))

    def _s1_reserve(self, token_budget: int | None) -> int | None:
        return None

    def _corpus_s1_reserve(self, capacity: int | None, out_tokens: int, token_budget: int | None) -> int | None:
        if self.requires_budget or capacity is None:
            return self._s1_reserve(token_budget)
        return full_context_reserves(capacity, out_tokens)[0]

    def _corpus_window_fit(
        self,
        sample: BenchmarkSample,
        s1_block: str = "",
        *,
        max_doc_budget: int | None = None,
    ) -> _CalibratedWindowFit:
        initial_doc_budget = int(self._corpus_doc_tokens())
        cap = getattr(getattr(self.client, "admission", None), "capacity_tokens", None)
        schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
        out_tokens = schema.max_tokens if schema is not None else int(self.max_tokens or 1792)
        window_tokens = (
            int(self.corpus_window_tokens)
            if self.corpus_window_tokens
            else (initial_doc_budget + int(out_tokens) + 2048)
        )
        tail_part = full_context_reserves(int(cap), out_tokens)[2] if isinstance(cap, int) and cap > 0 else 0
        return _fit_calibrated_head_tail_window(
            self,
            sample,
            window_tokens,
            initial_doc_budget=initial_doc_budget,
            s1_block=s1_block,
            prompt_extra_tokens=self._p8k_reserve(),
            tail_reserve_tokens=tail_part,
            max_doc_budget=max_doc_budget,
            cut_even_if_exhausted=True,
        )

    def _visible_ids(self, sample: BenchmarkSample, token_budget: int | None) -> list[int] | None:
        """Corpus suites: the passages visible in the head_tail window the Reader gets (graph scope of the critics).
        Computed without Stream 1, so the final window may lose a few edge passages (the graph is a superset)."""
        ref = corpus_ref_of(sample)
        if ref is None:
            return None
        cstore = CorpusStore.open(ref, self.stores_dir, self.extractor_id)
        if self.requires_budget:
            packed = pack_window_exact(TokenBudgeter(int(token_budget)), sample.context_text)
            return cstore.visible_passage_indices(packed.text)
        return cstore.visible_passage_indices(self._corpus_window_fit(sample).doc_text)

    def _visible_spans(self, sample: BenchmarkSample, token_budget: int | None) -> list[tuple[int, int]] | None:
        """Per-sample WINDOW arm (plan07 C1): the character spans of the head_tail window the Reader gets, so the critic
        graph holds only the facts extracted from visible chunks. The window is computed for the SMALLEST document budget
        any final prompt can have (``B`` minus the largest Stream-1 reserve and a tokenizer margin); head and tail of a
        smaller window lie inside those of a larger one, so the graph never holds a fact the Reader cannot read.
        ``None`` for the full-document arm (it reads the whole document) and for corpus suites (``_visible_ids``)."""
        if corpus_ref_of(sample) is not None or not self.requires_budget or token_budget is None:
            return None
        B = int(token_budget)
        doc_budget = max(1, B - int(self._s1_reserve(B) or 0) - 16 - self._p8k_reserve())
        packed = pack_window_exact(TokenBudgeter(doc_budget), sample.context_text)
        return window_visible_spans(sample.context_text, packed.text, packed.is_exhausted)

    @staticmethod
    def _budgeted_context_from_corpus_fit(fit: _CalibratedWindowFit, s1_block: str) -> BudgetedContext:
        text = _join_stream1(s1_block, fit.doc_text)
        return BudgetedContext(
            budget=fit.doc_budget_tokens, text=text, token_count=TokenBudgeter.count_tokens(text),
            stream1_tokens=TokenBudgeter.count_tokens(s1_block) if s1_block else 0,
            passage_ids=list(fit.packed.passage_ids), passage_texts=[], exhausted=not fit.was_cut,
            content_hash=compute_content_hash(text, s1_block),
        )

    def _document_context(self, sample: BenchmarkSample, s1_block: str, token_budget: int | None) -> BudgetedContext:
        if corpus_ref_of(sample) is not None:  # over-length convention: head_tail window of the corpus
            if s1_block:
                vis_budget = self._corpus_window_fit(sample).doc_budget_tokens
                fit = self._corpus_window_fit(sample, s1_block=s1_block, max_doc_budget=vis_budget)
            else:
                fit = self._corpus_window_fit(sample)
            return self._budgeted_context_from_corpus_fit(fit, s1_block)
        text = _join_stream1(s1_block, sample.context_text)
        return BudgetedContext(
            budget=0, text=text, token_count=TokenBudgeter.count_tokens(text),
            stream1_tokens=TokenBudgeter.count_tokens(s1_block) if s1_block else 0,
            passage_ids=["full_document"], passage_texts=[], exhausted=True, content_hash=compute_content_hash(text),
        )

    async def pack_for_budget(self, sample: BenchmarkSample, token_budget: int | None = None) -> BudgetedContext:
        sample = self._doc_sample(sample)
        graph = await self._critic_graph(
            sample, self._visible_ids(sample, token_budget), self._visible_spans(sample, token_budget)
        )
        derivation = self._derive(sample, graph)
        s1_cap = self._s1_reserve(token_budget)
        if not self.requires_budget and corpus_ref_of(sample) is not None:
            cap = getattr(getattr(self.client, "admission", None), "capacity_tokens", None)
            if isinstance(cap, int) and cap > 0:
                schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
                out_tokens = schema.max_tokens if schema is not None else int(self.max_tokens or 1792)
                s1_cap = self._corpus_s1_reserve(int(cap), out_tokens, token_budget)
        return self._document_context(sample, _stream1_block(derivation, s1_cap), token_budget)

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> ArmSampleResult:
        t0 = time.perf_counter()
        ctx_tokens = TruncationMonitor.set_context(self.arm_id, sample.sample_id)
        try:
            task_type = _task_type_for(sample)
            sample = self._doc_sample(sample)
            exact_on = self._exact_admission_on()
            if exact_on and not self.requires_budget:
                from src.core.lmstudio_client import allow_document_cut
                from src.core.reader_tokenizer import exact_admission_context

                rt = self._reader_tokenizer()
                with exact_admission_context(True, rt):
                    schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
                    out_tokens = schema.max_tokens if schema is not None else int(self.max_tokens or 1792)
                    cap = _full_context_capacity(self, sample)
                    s1_reserve, _s1_part, _tail = full_context_reserves(cap, out_tokens)
                    fit = fit_full_context_window(
                        self, sample, task_type, out_tokens, extra_reserve_tokens=self._p8k_reserve()
                    )
                    if corpus_ref_of(sample) is not None:
                        cstore = CorpusStore.open(corpus_ref_of(sample), self.stores_dir, self.extractor_id)
                        vis_ids: list[int] | None = cstore.visible_passage_indices(fit.doc_text)
                        vis_spans: list[tuple[int, int]] | None = None
                    else:
                        vis_ids = None
                        vis_spans = (
                            window_visible_spans(sample.context_text, fit.doc_text, not fit.was_cut)
                            if fit.was_cut
                            else None
                        )
                    graph = await self._critic_graph(sample, vis_ids, vis_spans)
                    derivation = self._derive(sample, graph)
                    s1 = _stream1_block(derivation, s1_reserve)
                    fit2 = fit_full_context_window(
                        self,
                        sample,
                        task_type,
                        out_tokens,
                        s1_block=s1,
                        extra_reserve_tokens=self._p8k_reserve(),
                        fixed_doc_text=fit.doc_text,  # never repacked smaller than the critic graph
                        fixed_doc_budget=fit.doc_budget_tokens,
                    )
                    joined_text = _join_stream1(s1, fit2.doc_text)
                    ctx = BudgetedContext(
                        budget=fit2.doc_budget_tokens or 0,
                        text=joined_text,
                        token_count=TokenBudgeter.count_tokens(joined_text),
                        stream1_tokens=TokenBudgeter.count_tokens(s1) if s1 else 0,
                        passage_ids=(
                            list(fit2.packed.passage_ids)
                            if fit2.packed is not None
                            else (["head_tail_truncated"] if fit2.was_cut else ["full_document"])
                        ),
                        passage_texts=[],
                        exhausted=not fit2.was_cut,
                        content_hash=compute_content_hash(joined_text, s1),
                    )
                    prompt = fit2.prompt
                    if fit2.was_cut:
                        TruncationMonitor.record_window_cap_reached(
                            arm_id=self.arm_id,
                            sample_id=sample.sample_id,
                            details={
                                "prompt_words": len(sample.context_text.split()),
                                "doc_budget_tokens": fit2.doc_budget_tokens,
                                "context_window_tokens": fit2.capacity_tokens,
                                "prompt_tokens_exact": fit2.prompt_tokens_exact,
                                "chat_template_source": fit2.chat_template_source,
                                "admission_mode": "exact_tokenizer",
                                "truncated_by_design": True,
                            },
                        )
                    pack_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
                    with allow_document_cut(True):  # first answer only; repair turns run with cuts off
                        call, info = await self._answer_with_critics(
                            sample, prompt, "base", task_type, graph, derivation
                        )
                    extra = {
                        **info["extra_meta"],
                        "truncated_by_design": fit2.was_cut,
                        "context_window_tokens": fit2.capacity_tokens,
                        **({"doc_budget_tokens": fit2.doc_budget_tokens} if fit2.doc_budget_tokens else {}),
                        "token_budget": None,
                        "prompt_words": len(sample.context_text.split()),
                        "prompt_tokens_exact": fit2.prompt_tokens_exact,
                        **({"chat_template_source": fit2.chat_template_source} if fit2.chat_template_source else {}),
                        **_corpus_extras(sample),
                    }
                    if token_budget is not None:
                        extra["token_budget_ignored"] = int(token_budget)
                    return _budgeted_arm_result(
                        self, sample, ctx, no_retrieval_trace_fields(self.trace_source), call,
                        t0=t0, ingestion_ms=pack_ms, retrieval_ms=0.0, extra_meta=extra,
                        critic_ms=info["critic_ms"], num_rounds=info["num_rounds"],
                    )

            from contextlib import nullcontext
            from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_context

            ctx_mgr = (
                exact_admission_context(True, active_reader_tokenizer(self.client, _reader_model_of(self.client)))
                if exact_on
                else nullcontext()
            )
            with ctx_mgr:
                is_corpus = not self.requires_budget and corpus_ref_of(sample) is not None
                corpus_fit_vis = self._corpus_window_fit(sample) if is_corpus else None
                if corpus_fit_vis is not None:
                    cstore = CorpusStore.open(corpus_ref_of(sample), self.stores_dir, self.extractor_id)
                    vis_ids: list[int] | None = cstore.visible_passage_indices(corpus_fit_vis.doc_text)
                    vis_spans: list[tuple[int, int]] | None = None
                else:
                    vis_ids = self._visible_ids(sample, token_budget)
                    vis_spans = self._visible_spans(sample, token_budget)
                graph = await self._critic_graph(sample, vis_ids, vis_spans)
                derivation = self._derive(sample, graph)
                s1_cap = (
                    self._corpus_s1_reserve(corpus_fit_vis.capacity_tokens, corpus_fit_vis.out_tokens, token_budget)
                    if corpus_fit_vis is not None
                    else self._s1_reserve(token_budget)
                )
                s1 = _stream1_block(derivation, s1_cap)
                corpus_fit = (
                    (
                        self._corpus_window_fit(sample, s1_block=s1, max_doc_budget=corpus_fit_vis.doc_budget_tokens)
                        if s1
                        else corpus_fit_vis
                    )
                    if corpus_fit_vis is not None
                    else None
                )
                ctx = (
                    self._budgeted_context_from_corpus_fit(corpus_fit, s1)
                    if corpus_fit is not None
                    else self._document_context(sample, s1, token_budget)
                )
                prompt = (
                    corpus_fit.prompt
                    if corpus_fit is not None
                    else f"Context:\n{ctx.text}\n\n{_arm_question_line(self, sample, strip=False)}\nAnswer:"
                )
                packed_to_budget = corpus_fit is not None and corpus_fit.was_cut
                if packed_to_budget and corpus_fit is not None:
                    _record_ratio_window_cap_reached(
                        self.arm_id, sample.sample_id, len(sample.context_text.split()), corpus_fit
                    )
                pack_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
                with (packed_prompt_admission() if packed_to_budget else nullcontext()):
                    call, info = await self._answer_with_critics(sample, prompt, "base", task_type, graph, derivation)
                extra = {
                    **info["extra_meta"],
                    "truncated_by_design": not ctx.exhausted,
                    **({"context_window_tokens": corpus_fit.window_tokens} if corpus_fit is not None else {}),
                    **({"doc_budget_tokens": corpus_fit.doc_budget_tokens} if packed_to_budget and corpus_fit is not None else {}),  # noqa: E501
                    "token_budget": token_budget if self.requires_budget else None,
                    "prompt_words": len(sample.context_text.split()),
                    **_corpus_extras(sample),
                }
                if token_budget is not None and not self.requires_budget:
                    extra["token_budget_ignored"] = int(token_budget)  # full-document arm: B does not apply
                result = _budgeted_arm_result(
                    self, sample, ctx, no_retrieval_trace_fields(self.trace_source), call,
                    t0=t0, ingestion_ms=pack_ms, retrieval_ms=0.0, extra_meta=extra,
                    critic_ms=info["critic_ms"], num_rounds=info["num_rounds"],
                )
                if self.requires_budget and token_budget is not None and _g2d_mode(self) is not None:  # plan08 §2d

                    async def retry(plan: dict[str, Any]) -> dict[str, Any]:
                        focus = _g2d_focus_line(plan)  # no retrieval: the window is re-cut by the room the line takes
                        ctx2 = self._document_context(
                            sample, s1, max(1, int(token_budget) - TokenBudgeter.count_tokens(focus) - 2)
                        )
                        p2 = f"Context:\n{ctx2.text}\n{focus}\n\n{_arm_question_line(self, sample, strip=False)}\nAnswer:"
                        if lever_value(getattr(self, "levers", None), "P8K") is not None:
                            from src.verification.p8k import with_precedence

                            p2, _ = with_precedence(p2, derivation)
                        c2 = await _budgeted_reader_call(self, p2, "base", task_type)
                        return _g2d_out(c2, ctx2.text, ctx2.content_hash)

                    result = await _g2d_finish(
                        self, sample, result, evidence=ctx.text, retry=retry, edges=graph.edges, nodes_by_cid=graph.nodes,
                        bank=self.bank, retry_kind="focus_line",
                    )
                return result
        finally:
            TruncationMonitor.reset_context(ctx_tokens)


class BaseLLMCriticsWindowArm(BaseLLMCriticsArm):
    """``base_llm_critics`` with the document head/tail-cut so Stream 1 + document fit ``B`` (like BaseLLMWindowArm)."""

    arm_id: str = "base_llm_critics_window"
    display_name: str = "Base LLM (window) + critics"
    trace_source = "window_head_tail"
    requires_budget = True

    def _s1_reserve(self, token_budget: int | None) -> int | None:
        if token_budget is None:
            raise ValueError("base_llm_critics_window is only defined under a token budget (use base_llm_critics)")
        return min(600, int(token_budget) // 4)

    def _document_context(self, sample: BenchmarkSample, s1_block: str, token_budget: int | None) -> BudgetedContext:
        B = int(token_budget)  # type: ignore[arg-type]
        s1_cost = TokenBudgeter.count_tokens(f"{s1_block}\n\n") if s1_block else 0
        p8k_res = self._p8k_reserve()  # plan08 P8-K (0 with the lever off)
        doc_budget = max(1, B - s1_cost - p8k_res)
        for _ in range(8):  # the joined text is re-counted: shave off any tokenizer boundary effect
            packed = pack_window_exact(TokenBudgeter(doc_budget), sample.context_text)
            text = _join_stream1(s1_block, packed.text)
            tok = TokenBudgeter.count_tokens(text)
            if tok <= B - p8k_res or doc_budget <= 1:
                break
            doc_budget = max(1, doc_budget - (tok - (B - p8k_res)))
        return BudgetedContext(
            budget=B, text=text, token_count=tok,
            stream1_tokens=TokenBudgeter.count_tokens(s1_block) if s1_block else 0,
            passage_ids=list(packed.passage_ids), passage_texts=[], exhausted=packed.is_exhausted,
            content_hash=compute_content_hash(text, s1_block),
        )


# =============================================================================
# Factory Function
# =============================================================================

ALL_ARMS: list[str] = [
    "base_llm",
    "dense_rag",
    "hybrid_rag",
    "hipporag2",
    "llm_modulo_raw",
    "llm_modulo_tools",
    "dentate",
    "base_llm_critics",
]
# Budget-only arms (need a token budget B): constructible via create_evaluation_arm, but not part of ALL_ARMS.
BUDGET_ONLY_CRITIC_ARMS: list[str] = ["base_llm_critics_window", "oracle_critics"]
ALL_6_ARMS = ALL_ARMS  # deprecated alias (the list used to hold six arms)
# DecisionRAG left ALL_ARMS (plan07 S4 task 4); the class and factory entry stay so old traces and runs still load.


def create_evaluation_arm(
    arm_id: str,
    client: AsyncLMStudioClient | None = None,
    ingester: NeuralSpanRelationIngester | None = None,
    require_cache: bool = False,
    **kwargs: Any,
) -> EvaluationArm:
    """Factory to instantiate any evaluation arm in ``ALL_ARMS`` (plus the budget-only critic arms)."""
    if arm_id == "base_llm":
        max_context_words = kwargs.pop("max_context_words", 200000)
        return BaseLLMArm(client=client, max_context_words=max_context_words, require_cache=require_cache, **kwargs)
    elif arm_id == "dense_rag":
        return DenseRAGArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "hipporag2":
        return HippoRAG2Arm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "decision_rag":
        return DecisionRAGArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "hybrid_rag":
        return HybridRAGArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "dense_rag_tm":
        return DenseRAGTokenMatchedArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "hybrid_rag_tm":
        return HybridRAGTokenMatchedArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "llm_modulo_raw":
        return LLMModuloRawArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "llm_modulo_tools":
        return LLMModuloToolsArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "base_llm_critics":
        max_context_words = kwargs.pop("max_context_words", 200000)
        return BaseLLMCriticsArm(client=client, max_context_words=max_context_words, require_cache=require_cache, **kwargs)  # noqa: E501
    elif arm_id == "base_llm_critics_window":
        return BaseLLMCriticsWindowArm(client=client, require_cache=require_cache, **kwargs)
    elif arm_id == "oracle_critics":
        return OracleCriticsArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "dentate":
        from src.pipeline.dentate_engine import DentateV7Engine
        tuned = kwargs.pop("tuned_config", None)
        engine = kwargs.pop("engine", None) or DentateV7Engine(client=client, ingester=ingester, **kwargs)
        return DentateV7Arm(
            engine=engine, client=client, ingester=ingester, require_cache=require_cache, tuned_config=tuned, **kwargs
        )
    elif arm_id == "dentate_hybrid_r":
        from src.pipeline.dentate_engine import DentateV7Engine
        tuned = kwargs.pop("tuned_config", None)
        engine = kwargs.pop("engine", None) or DentateV7Engine(client=client, ingester=ingester, **kwargs)
        return DentateHybridRArm(
            engine=engine, client=client, ingester=ingester, require_cache=require_cache, tuned_config=tuned, **kwargs
        )
    elif arm_id == "esr_render_matched":
        from src.pipeline.dentate_engine import STREAM1_CONTROL_RENDER_MATCHED, DentateV7Engine
        tuned = kwargs.pop("tuned_config", None)
        kwargs["stream1_control_mode"] = STREAM1_CONTROL_RENDER_MATCHED
        kwargs["ablate_interval_closure"] = True
        engine = kwargs.pop("engine", None) or DentateV7Engine(client=client, ingester=ingester, **kwargs)
        return ESRRenderMatchedArm(
            engine=engine, client=client, ingester=ingester, require_cache=require_cache, tuned_config=tuned, **kwargs
        )
    elif arm_id == "binary_flag":
        from src.pipeline.dentate_engine import STREAM1_CONTROL_BINARY_FLAG, DentateV7Engine
        tuned = kwargs.pop("tuned_config", None)
        kwargs["stream1_control_mode"] = STREAM1_CONTROL_BINARY_FLAG
        kwargs["ablate_interval_closure"] = False
        engine = kwargs.pop("engine", None) or DentateV7Engine(client=client, ingester=ingester, **kwargs)
        return BinaryFlagArm(
            engine=engine, client=client, ingester=ingester, require_cache=require_cache, tuned_config=tuned, **kwargs
        )
    elif arm_id == "supersession_filter":
        return SupersessionFilterArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "edgemem_style":
        return EdgeMemStyleArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id == "date_recency_hybrid":
        return DateRecencyHybridArm(client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    elif arm_id in ("graphiti_llm", "graphiti_gliner"):
        from src.evaluation.graphiti_arm import GRAPHITI_ARMS

        kwargs.setdefault("ingest_concurrency", ARM_ARCHITECTURE_CONFIGS[arm_id].concurrency)
        return GRAPHITI_ARMS[arm_id](client=client, ingester=ingester, require_cache=require_cache, **kwargs)
    else:
        raise ValueError(f"Unknown evaluation arm '{arm_id}'. Choose from {ALL_ARMS + BUDGET_ONLY_CRITIC_ARMS}")
