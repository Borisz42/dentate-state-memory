"""Dentate v7.0 Main Pipeline Engine (Section 5).

Unites:
1. Ingestion (NeuralSpanRelationIngester with CAS caching)
2. Reconsolidation (MemoryReconsolidationEngine for Event Calculus interval closure)
3. Forward-Backward Steiner Wavefront PPR (sparse 1D CSR graph traversal)
4. Hardware-Scaled Entropy Branch Router (Shannon entropy H_hat(P) and prior-debiased choice scoring)
5. Pre-Decoded Symbolic Proof Injection + In-Loop Modulo Verification (K <= 2 repair rounds, 0 post-hoc overwrites)
"""

from __future__ import annotations

import asyncio
import atexit
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import contextvars
from dataclasses import dataclass, field, replace as dc_replace
import logging
import multiprocessing
import os
from pathlib import Path
import re
import threading
import time
import weakref
from typing import Any, Sequence

from src.core.graph_store import SQLiteHyperGraphStore
from src.core.lmstudio_client import (
    AsyncLMStudioClient,
    CompletionResult,
    extract_concise_final_answer,
)
from src.core.types import (
    ACTIVE_INFINITY,
    ArmFallbackError,
    EdgeProvenance,
    HyperEdgeRecord,
    HyperPath,
    NodeRecord,
    RoleType,
    UnaryAttributeRecord,
    format_hyperedge_readable,
    format_unary_attribute_readable,
)
from src.ingestion.neural_ingester import NeuralSpanRelationIngester
from src.ingestion.reconsolidate import MemoryReconsolidationEngine
from src.retrieval.entropy_router import (
    CandidateHyperPathBranch,
    EntropyBranchRouter,
    EntropyRoutingDecision,
)
from src.retrieval.levers import active_levers, lever_value
from src.verification.time_scope import TimeScope, parse_time_scope, resolve_time_scope
from src.retrieval.wavefront_ppr import (
    ForwardBackwardWavefrontPPR,
    ForwardOnlyWavefrontPPR,
    QUERY_STOPWORDS,
    WavefrontPPRResult,
    prepared_graph_cache_size,
)
from src.verification.strips_domain import (
    PLANNER_SOLVER_GENERAL,
    is_strips_spec,
    plan_spec_for_prompt,
    validate_planner_solver,
)
from src.verification.modulo_critics import (
    CriticVerdict,
    MemoryGroundedModuloBank,
    _TEMPORAL_PRONOUN_STOPWORDS,
)
from src.core.prompts import (
    DENTATE_READER_SYSTEM_PROMPT,
    build_reader_system_prompt,
)
from src.core.truncation_monitor import TruncationMonitor
from src.pipeline.complexity import select_thinking_budget_tier
from src.core.reader_call import reader_turn
from src.core.reader_call import _reader_model_of
from src.core.reasoning_schemas import resolve_reasoning_schema, telemetry_from_completions
from src.pipeline.memory_renderer import MemoryRenderer
from src.evaluation.budget import PASSAGE_OVERHEAD_TOKENS, TokenBudgeter, compute_content_hash
from src.evaluation.coverage_packer import CoveragePassage
from src.evaluation.metrics import normalize_answer
from src.evaluation.lme_dates import (
    date_for_span,
    format_question_line,
    metadata_date_to_epoch_days,
    prefix_session_date,
    tx_days_by_edge,
)

logger = logging.getLogger("dentate.pipeline.dentate_engine")

# Plan09 A.13 Stream 2 modes (G33: named constants avoid inline word literals in comparisons/containers).
DEFAULT_STREAM2_MODE = "wavefront_ppr"
STREAM2_MODE_HYBRID = "hybrid"
STREAM2_MODES: tuple[str, ...] = (DEFAULT_STREAM2_MODE, STREAM2_MODE_HYBRID)

STREAM1_CONTROL_NONE = "none"
STREAM1_CONTROL_RENDER_MATCHED = "render_matched"
STREAM1_CONTROL_BINARY_FLAG = "binary_flag"
STREAM1_CONTROL_MODES: tuple[str, ...] = (
    STREAM1_CONTROL_NONE,
    STREAM1_CONTROL_RENDER_MATCHED,
    STREAM1_CONTROL_BINARY_FLAG,
)

_CRITIC_LEDGER = "ledger"
_CRITIC_TEMPORAL = "temporal"
_CRITIC_HORN = "horn"
_CRITIC_BFS = "bfs"
_HYBRID_ACTIVE_CRITIC_TYPES: tuple[str, ...] = (
    _CRITIC_LEDGER,
    _CRITIC_TEMPORAL,
    _CRITIC_HORN,
    _CRITIC_BFS,
)

# One lock for loading a shared corpus graph's lists: samples running in worker threads load them once, not once each.
_GRAPH_LOAD_LOCK = threading.RLock()

# Max concurrent Dentate retrieval worker threads, shared by every dentate-family engine/arm on one event loop.
# Retrieval is GIL-bound (~2.2 s CPU/sample), so extra threads only queue and convoy on the GIL: at pool 6 the loop lag
# peaked at 5.6-7.1 s and per-sample retrieval_ms averaged 9.6 s (max 15 s); with 2 threads lag max 0.34-0.72 s and
# retrieval_ms max 7.5 s (output/v7_runs/EXP-39/dentate_loop_stall_diagnosis.md). 1 starves the slowest-tier samples.
RETRIEVAL_THREAD_CAP = 2
_RETRIEVAL_SEMS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
# Serialises verify_candidate across samples (the shared critic bank was only ever called from the loop thread).
_VERIFY_LOCK = threading.Lock()
_S3_CALL_CTX: contextvars.ContextVar[tuple[dict[str, Any] | None, bool | None]] = contextvars.ContextVar(
    "_s3_call_ctx", default=(None, None)
)


def _retrieval_sem() -> asyncio.Semaphore:
    """The one retrieval-thread semaphore of the running loop (created lazily, shared by all engines)."""
    loop = asyncio.get_running_loop()
    sem = _RETRIEVAL_SEMS.get(loop)
    if sem is None:
        sem = _RETRIEVAL_SEMS[loop] = asyncio.Semaphore(RETRIEVAL_THREAD_CAP)
    return sem


async def _capped_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` in a worker thread under the shared retrieval-thread cap."""
    async with _retrieval_sem():
        return await asyncio.to_thread(fn, *args, **kwargs)


_INGEST_LOCK = threading.Lock()  # ingestion runs off the loop but one document at a time, as before P8-D
RETRIEVAL_PROCS_ENV = "DENTATE_RETRIEVAL_PROCS"
_PROC_POOL_LOCK = threading.Lock()
_PROC_POOL: tuple[int, ProcessPoolExecutor] | None = None
_WORKER_PPRS: dict[tuple[Any, ...], ForwardBackwardWavefrontPPR] = {}
_WORKER_RB5: dict[str, Any] = {}  # plan08 RB5 co-occurrence memo of the worker process
_WORKER_L4: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_WORKER_ROUTER = EntropyBranchRouter()


def retrieval_procs_count() -> int:
    """Number of worker processes for Dentate CPU retrieval (``DENTATE_RETRIEVAL_PROCS``, default 0 = in-process)."""
    try:
        return max(0, int(os.environ.get(RETRIEVAL_PROCS_ENV, "0")))
    except ValueError:
        return 0


def _shutdown_proc_pool() -> None:
    global _PROC_POOL
    with _PROC_POOL_LOCK:
        pair = _PROC_POOL
        _PROC_POOL = None
    if pair is not None:
        pair[1].shutdown(wait=True, cancel_futures=True)


atexit.register(_shutdown_proc_pool)


def _get_proc_pool(n_procs: int) -> ProcessPoolExecutor:
    global _PROC_POOL
    old_pool: ProcessPoolExecutor | None = None
    with _PROC_POOL_LOCK:
        if _PROC_POOL is not None and _PROC_POOL[0] == n_procs:
            return _PROC_POOL[1]
        if _PROC_POOL is not None:
            old_pool = _PROC_POOL[1]
            _PROC_POOL = None
        ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=n_procs, mp_context=ctx)
        _PROC_POOL = (n_procs, pool)
    if old_pool is not None:
        old_pool.shutdown(wait=True, cancel_futures=True)
    return pool


def _worker_search_graph(
    store_spec: tuple[Any, ...],
    query_text: str,
    ppr_cfg: dict[str, Any],
    ablate_interval_closure: bool,
    l4_tau: float | None,
    l1_active: bool,
    time_scope: Any = None,
) -> tuple[WavefrontPPRResult, list[CandidateHyperPathBranch], dict[str, Any] | None, tuple[Any, ...] | None, Any, float, float]:  # noqa: E501
    """Execute graph load + wavefront PPR + branch construction in a spawned worker process.

    Workers open the store/graph themselves by path and maintain per-process caches (``CorpusStore``,
    ``CorpusGraphView``, ``PreparedGraph``), returning compact rankings instead of pickling the full graph.
    """
    from src.evaluation.corpus_store import CorpusStore, corpus_cache_max

    corpus_cache_env = ppr_cfg["corpus_cache_env"]
    if corpus_cache_env is None:
        os.environ.pop("DENTATE_CORPUS_CACHE_MAX", None)
    else:
        os.environ["DENTATE_CORPUS_CACHE_MAX"] = corpus_cache_env

    if store_spec[0] == "corpus":
        _, ref, stores_dir, extractor_id = store_spec
        cstore = CorpusStore.open(ref, stores_dir, extractor_id)
        graph_store = cstore.graph_view()
        all_nodes = graph_store.get_all_nodes()
        all_edges = graph_store.get_all_edges()
        all_attrs = graph_store.get_all_unary_attributes()
        all_prov = graph_store.get_all_provenance()
        graph_key = graph_store.cache_key
    else:
        _, db_path = store_spec
        g = SQLiteHyperGraphStore(db_path, delta_cache_path=None)
        try:
            all_nodes = g.get_all_nodes()
            all_edges = g.get_all_edges()
            all_attrs = g.get_all_unary_attributes()
            all_prov = g.get_all_provenance()
        finally:
            g.close()
        graph_key = None

    t_ing0 = time.perf_counter()
    if ablate_interval_closure:
        all_edges = [dc_replace(e, t_end=ACTIVE_INFINITY) if e.t_end != ACTIVE_INFINITY else e for e in all_edges]
    l4_trace: dict[str, Any] | None = None
    l4_sig: tuple[Any, ...] | None = None
    if l4_tau is not None:
        from src.retrieval.entity_canonicalisation import canonicalise

        if graph_key is not None:
            l4_key = (graph_key, float(l4_tau), bool(ablate_interval_closure))
            canon = _WORKER_L4.get(l4_key)
            if canon is None:
                canon = canonicalise(all_nodes, all_edges, all_attrs, float(l4_tau))
                _WORKER_L4[l4_key] = canon
                cap = corpus_cache_max()
                while len(_WORKER_L4) > cap:
                    _WORKER_L4.popitem(last=False)
            else:
                _WORKER_L4.move_to_end(l4_key)
        else:
            canon = canonicalise(all_nodes, all_edges, all_attrs, float(l4_tau))
        all_nodes, all_edges, all_attrs, l4_sig = canon.nodes, canon.edges, canon.attrs, canon.signature
        l4_trace = canon.trace()
    ing_s = time.perf_counter() - t_ing0

    eng_key = (
        bool(ppr_cfg["forward_only"]),
        ppr_cfg["params"],
        tuple(sorted((ppr_cfg["levers"] or {}).items())),
        repr(ppr_cfg["ann"]),
    )
    ppr = _WORKER_PPRS.get(eng_key)
    if ppr is None:
        cls = ForwardOnlyWavefrontPPR if ppr_cfg["forward_only"] else ForwardBackwardWavefrontPPR
        ppr = cls(**dict(ppr_cfg["params"]))
        if ppr_cfg["levers"] is not None:
            ppr.levers = ppr_cfg["levers"]
        if ppr_cfg["ann"] is not None:
            ppr.ann = ppr_cfg["ann"]
        _WORKER_PPRS[eng_key] = ppr
    ppr.prepared_cache_size = int(ppr_cfg["prepared_cache_size"])

    t_ret0 = time.perf_counter()
    search_key = (graph_key, l4_sig) if (graph_key is not None and l4_sig is not None) else graph_key
    w_extra: dict[str, Any] = {"graph_key": search_key} if search_key is not None else {}
    if time_scope is not None:  # plan08 RB2: the parent's one resolved scope
        w_extra["time_scope"] = time_scope
    if lever_value(ppr_cfg["levers"], "rb5_cooc") is not None:  # plan08 S5 RB5 (in-process memo only, no sidecar)
        from src.retrieval.cooc_edges import cooc_edges_for

        w_extra["cooc_pairs"] = cooc_edges_for(
            None, all_nodes, all_prov, memo_owner=_WORKER_RB5, memo_key=search_key, use_sidecar=False
        ).pairs
    ppr_res = ppr.search(
        query_text=query_text,
        nodes_by_cid=all_nodes,
        provenance_by_id=all_prov,
        edges=all_edges,
        unary_attributes=all_attrs,
        **w_extra,
    )
    branches = _WORKER_ROUTER.build_candidate_branches(
        paths=ppr_res.paths,
        nodes_by_cid=all_nodes,
        provenance_by_id=all_prov,
        unary_attributes=all_attrs,
        max_branches=8,
    )
    ret_s = time.perf_counter() - t_ret0

    if l1_active:
        from src.retrieval.proposition_index import GRAPH_TOP_EDGES

        kept_edges = list(ppr_res.ranked_edges[:GRAPH_TOP_EDGES])
    else:
        kept_edges = []

    compact_res = WavefrontPPRResult(
        fwd_node_scores={},
        bwd_node_scores={},
        wave_node_scores={},
        fwd_passage_scores={},
        bwd_passage_scores={},
        wave_passage_scores=ppr_res.wave_passage_scores,
        ranked_paths=ppr_res.ranked_paths,
        ranked_passages=ppr_res.ranked_passages,
        ranked_edges=kept_edges,
        bridge_cids=ppr_res.bridge_cids,
        latency_ms=ppr_res.latency_ms,
        seed_cids=ppr_res.seed_cids,
        target_cids=ppr_res.target_cids,
        target_entity_label=ppr_res.target_entity_label,
        is_forward_only=ppr_res.is_forward_only,
        seed_passage_ids=ppr_res.seed_passage_ids,
        lever_trace=ppr_res.lever_trace,
    )
    return compact_res, branches, l4_trace, l4_sig, search_key, ing_s, ret_s


@dataclass(slots=True)
class DentateQueryResponse:
    """Full execution response from DentateV7Engine."""

    answer: str
    raw_draft: str
    num_modulo_rounds: int
    modulo_verdict: CriticVerdict
    retrieved_paths: list[HyperPath]
    retrieved_passages: list[str]
    entropy_decision: EntropyRoutingDecision
    symbolic_derivation: str
    latency_ms: float
    nodes_by_cid: dict[bytes, NodeRecord] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DentateRetrieval:
    """Budget-independent retrieval state of one query (Section 8: computed once, re-used for every ``B``)."""

    query_text: str
    plan_spec: dict[str, Any] | None = None
    task_type: str = "short_qa"
    all_nodes: dict[bytes, NodeRecord] = field(default_factory=dict)
    all_edges: list[HyperEdgeRecord] = field(default_factory=list)
    all_attrs: list[UnaryAttributeRecord] = field(default_factory=list)
    all_prov: dict[int, EdgeProvenance] = field(default_factory=dict)
    ppr_res: WavefrontPPRResult | None = None
    entropy_dec: EntropyRoutingDecision | None = None
    symbolic_derivation: str = ""
    coverage_units: set[str] = field(default_factory=set)
    passage_info: dict[int, dict[str, Any]] = field(default_factory=dict)
    cache_hit: bool = False
    ingestion_ms: float = 0.0
    retrieval_ms: float = 0.0
    critic_ms: float = 0.0
    prep_ms: float = 0.0
    full_order: list[int] | None = None
    graph_key: Any = None  # shared-graph identity (plan07 R3 corpus); enables the process-wide passage token cache
    lever_trace: dict[str, Any] = field(default_factory=dict)  # plan07 S5: active levers and what they did ({} = none)
    time_scope: Any = None  # plan08 RB2: the shared parsed time scope with its resolved t_q (None = lever off)
    qp_scope: Any = None  # plan08 QP: RB2's parsed scope even when unresolved (None: RB2 off); never a second parse
    question_date: str = ""  # plan09 S.1 (G37): structured question date (empty = omitted)
    passage_dates: dict[int, str] | None = None  # plan09 S.1 (G37): pid -> session date (None = omitted)
    ledger_provenance_ids: frozenset[int] = field(default_factory=frozenset)  # plan09 U.2: active v10 LEDGER provenance IDs
    source_text: str = ""  # plan09 S.5: stripped document text for whole-unit packing (empty on corpus suites)
    _discourse_index: Any = None  # plan09 S.5: cached DiscourseUnitIndex for source_text
    tx_days: dict[int, int] | None = None  # plan09 S.2 TT: edge_id -> epoch day of its source session (None = TT off / no dates)


def _v10_ledger_predicates() -> frozenset[str]:
    try:
        from src.ingestion.policy_algebra_v10 import PolicyClass, V10_RELATIONS

        return frozenset(r.relation_id for r in V10_RELATIONS.values() if r.policy_class == PolicyClass.LEDGER)
    except ImportError:
        return frozenset({"ledger_init", "ledger_credit", "ledger_debit", "ledger_transfer"})


def _collect_ledger_provenance_ids(retr: Any) -> set[int]:
    """Collect active v10 LEDGER provenance IDs from ``retr`` (empty for legacy v8/v9 stores)."""
    prov_ids: set[int] = set()
    attached = getattr(retr, "ledger_provenance_ids", None)
    if attached:
        for pid in attached:
            if pid is not None:
                prov_ids.add(int(pid))

    ledger_preds = _v10_ledger_predicates()
    edges_to_check: list[HyperEdgeRecord] = []
    all_edges = getattr(retr, "all_edges", None)
    if all_edges:
        edges_to_check.extend(all_edges)
    ent_dec = getattr(retr, "entropy_dec", None)
    if ent_dec is not None:
        for br in getattr(ent_dec, "selected_branches", None) or ():
            path = getattr(br, "path", None)
            if path is not None and getattr(path, "edges", None):
                edges_to_check.extend(path.edges)
    for e in edges_to_check:
        if (
            getattr(e, "is_active", False)
            and int((getattr(e, "qualifiers", None) or {}).get("tier", 1)) == 1
            and getattr(e, "predicate", None) in ledger_preds
            and getattr(e, "provenance_id", None) is not None
        ):
            prov_ids.add(int(e.provenance_id))
    return prov_ids


def _ledger_incomplete_scope(retr: Any, kept_pids: set[int]) -> tuple[bool, list[int]]:
    """Return ``(incomplete_scope, dropped_ledger_provenance_ids)`` for v10 LEDGER packing checks."""
    ledger_prov_ids = _collect_ledger_provenance_ids(retr)
    if not ledger_prov_ids:
        return False, []
    dropped = sorted(ledger_prov_ids - kept_pids)
    return bool(dropped), dropped


@dataclass(frozen=True, slots=True)
class CandidatePassage:
    """One first-stage candidate handed to the packer: ``pid`` (ids order the passages in the prompt, ascending), its
    text, a rank score (only the list order matters) and, optionally, ``source_idx`` (the passage's position in its
    own corpus/chunking; the critic-scope rule reads it)."""

    pid: int
    text: str
    score: float = 0.0
    source_idx: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class ReaderBypassError(ArmFallbackError):
    """Raised when a benchmark run (require_cache=True) would fall back to offline answering."""


class DentateV7Engine:
    """Dentate v7.0 Complete Neuro-Symbolic Engine."""

    # Run-level router mode (plan08): when set it replaces the ``routing_mode`` argument of every ``prepare_retrieval`` /
    # ``query`` call; ``None`` keeps the per-call argument (default ``wavefront_prior_debiased``), i.e. unchanged behaviour.
    routing_mode_override: str | None = None

    # plan09 ARV (lever ARV, off = untouched): injected verifier components; ``None`` = ARV reports UNVERIFIABLE.
    # Wired by ``exp37_retrieval.apply_levers`` -> ``src.verification.arv_wiring.attach_arv_components`` (only with lever
    # ARV on: CPU ``IngesterExtractor`` over a twin of ``self.ingester`` + lazy CPU embedder; the NLI scorer only via E-V1b).
    arv_extractor: Any = None
    arv_embedder: Any = None
    arv_nli_scorer: Any = None

    def _arv_trace(
        self, retr: Any, answer: str, raw_draft: str, *, incomplete_scope: bool = False
    ) -> dict[str, Any]:
        """plan09 ARV: verifier-only trace keys of the final answer (never changes an answer, prompt or round count)."""
        try:
            from src.verification import arv

            reasoning, evidence = arv.reasoning_from_raw(raw_draft)
            ts = getattr(retr, "time_scope", None)
            t_q = ts.t_q if ts is not None and ts.active else None
            ledger_comp = getattr(retr, "ledger_computation", None)
            if incomplete_scope and ledger_comp is not None:
                ledger_comp = dc_replace(
                    ledger_comp,
                    flags=frozenset(ledger_comp.flags) | {arv.INCOMPLETE_SCOPE},
                )
            case = arv.ArvCase(
                question=retr.query_text,
                answer=answer,
                reasoning=reasoning,
                t_q=t_q,
                evidence_text=evidence,
                **({"ledger": ledger_comp} if ledger_comp is not None else {}),
            )
            store = arv.ArvStore(retr.all_nodes, retr.all_edges, retr.all_prov)
            with _INGEST_LOCK:  # the extractor shares the GLiNER model with ingestion: one user at a time
                return arv.verify(
                    case, store, extractor=self.arv_extractor, embedder=self.arv_embedder,
                    nli_scorer=self.arv_nli_scorer,
                ).to_trace()
        except Exception as exc:  # the answer is never affected by a verifier failure
            return {
                "arv_verdict": "UNVERIFIABLE", "arv_certificate": None, "arv_claims": [],
                "arv_reason": f"error:{type(exc).__name__}", "arv_citation": "NONE",
            }

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: NeuralSpanRelationIngester | None = None,
        ppr_engine: ForwardBackwardWavefrontPPR | None = None,
        router: EntropyBranchRouter | None = None,
        modulo_bank: MemoryGroundedModuloBank | None = None,
        reconsolidator: MemoryReconsolidationEngine | None = None,
        max_modulo_rounds: int = 2,
        enable_modulo: bool = True,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "hybrid_grounded",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool | None = None,
        adaptive_thinking: bool = False,
        token_budget: int = 4096,
        reasoning_config: str | None = "__default__",
        strict_retrieval: bool = False,
        ablate_interval_closure: bool = False,
        planner_solver: str = PLANNER_SOLVER_GENERAL,
        ablate_stream1: bool = False,
        lme_dates: bool = False,
        stream2_mode: str = DEFAULT_STREAM2_MODE,
        pack_whole_unit: bool = False,
        critic_loop: bool = True,
        stream1_control_mode: str = STREAM1_CONTROL_NONE,
        **kwargs: Any,
    ) -> None:
        if stream1_control_mode not in STREAM1_CONTROL_MODES:
            raise ValueError(
                f"unknown stream1_control_mode {stream1_control_mode!r}; expected one of {list(STREAM1_CONTROL_MODES)}"
            )
        self.stream1_control_mode = stream1_control_mode
        if isinstance(stream2_mode, str):
            if stream2_mode not in STREAM2_MODES:
                raise ValueError(f"unknown stream2_mode {stream2_mode!r}; expected one of {list(STREAM2_MODES)}")
            self.stream2_mode = stream2_mode
        else:
            self.stream2_mode = DEFAULT_STREAM2_MODE
        self.pack_whole_unit = bool(pack_whole_unit)
        self.critic_loop = bool(critic_loop)
        # run-level option (G15): where the planner critic's STRIPS spec comes from (same switch for every critic arm)
        self.planner_solver = validate_planner_solver(planner_solver)
        self.lme_dates = bool(lme_dates)
        self.reasoning_config = reasoning_config
        # G10: under --require-cache an empty selection raises ArmFallbackError instead of taking the first passages.
        self.strict_retrieval = strict_retrieval
        self.require_cache = bool(kwargs.get("require_cache", False))
        # Module M ablation on a cached store: superseded intervals are re-opened in memory (append-only memory).
        self.ablate_interval_closure = ablate_interval_closure
        # plan08 S6 RA1-C "Dentate -S1": Stream 1 is neither generated, nor reserved from B, nor bannered in the prompt.
        self.ablate_stream1 = bool(ablate_stream1)
        self.client = client
        self.ingester = ingester or NeuralSpanRelationIngester()
        self.ppr_engine = ppr_engine or ForwardBackwardWavefrontPPR()
        self.router = router or EntropyBranchRouter(client=client)
        self.modulo_bank = modulo_bank or MemoryGroundedModuloBank()
        self.reconsolidator = reconsolidator or MemoryReconsolidationEngine()
        self.max_modulo_rounds = max_modulo_rounds
        self.enable_modulo = enable_modulo
        self.thinking_budget = thinking_budget
        self.prompt_style = prompt_style
        self.render_mode = render_mode
        self.renderer = MemoryRenderer(render_mode=self.render_mode)
        self.reasoning_directive = reasoning_directive
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.adaptive_thinking = adaptive_thinking
        self.token_budget = token_budget

    def _ingest_document_sync(
        self,
        context_text: str,
        doc_id: str,
        target_store: SQLiteHyperGraphStore | None,
    ) -> SQLiteHyperGraphStore:
        with _INGEST_LOCK:
            return self._ingest_document_locked(context_text, doc_id, target_store)

    def _ingest_document_locked(
        self,
        context_text: str,
        doc_id: str,
        target_store: SQLiteHyperGraphStore | None,
    ) -> SQLiteHyperGraphStore:
        if target_store is None:
            target_store = SQLiteHyperGraphStore()
        if context_text and context_text.strip():
            self.ingester.ingest_document(
                doc_id=doc_id,
                context_text=context_text,
                store=target_store,
                reconsolidator=self.reconsolidator,
            )
            self.reconsolidator.reconsolidate_graph_store(target_store)
        if hasattr(target_store, "allow_cross_thread"):
            target_store.allow_cross_thread()
        return target_store

    async def ingest_document(
        self,
        context_text: str,
        doc_id: str = "doc_main",
        store: SQLiteHyperGraphStore | None = None,
    ) -> SQLiteHyperGraphStore:
        """Ingest text into an SQLiteHyperGraphStore and run temporal reconsolidation."""
        if store is not None and hasattr(store, "allow_cross_thread"):
            store.allow_cross_thread()
        return await _capped_thread(self._ingest_document_sync, context_text, doc_id, store)

    async def _plan_spec_from_inputs(
        self, query_text: str, context_text: str, supplied: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if is_strips_spec(supplied):
            return supplied
        if not self.enable_modulo or (self.client is None and self.planner_solver == PLANNER_SOLVER_GENERAL):
            return None
        try:
            return await plan_spec_for_prompt(f"{context_text}\n{query_text}", self.client, self.planner_solver)
        except Exception as exc:  # extraction must never break answering; the critic simply stays off
            logger.warning("plan_spec_from_prompt failed (%s); planning critic disabled for this query", exc)
            return None

    def _resolve_time_scope(self, query_text: str, edges: Any, nodes_by_cid: Any) -> TimeScope:
        """plan08 RB2: parse the question's time scope and resolve ``t_q`` ONCE, before retrieval ("before / after Y": the
        latest occurrence of Y in the timeline of the asked entity; the edge-level lookup only when that entity has no
        timeline). The result goes to the wavefront boost, the router, Stream 1 and every critic. An unresolved scope is
        not ``active`` and every consumer then behaves exactly as with the lever off."""
        scope = parse_time_scope(query_text)
        if not scope.anchored:
            return scope
        horn = getattr(getattr(self, "modulo_bank", None), "horn_critic", None)
        timelines = horn._timelines(edges, nodes_by_cid, True) if horn is not None else {}
        return resolve_time_scope(scope, timelines, edges, nodes_by_cid, _TEMPORAL_PRONOUN_STOPWORDS)

    async def prepare_retrieval(
        self,
        query_text: str,
        context_text: str = "",
        store: SQLiteHyperGraphStore | None = None,
        plan_spec: dict[str, Any] | None = None,
        task_type: str = "short_qa",
        routing_mode: str = "wavefront_prior_debiased",
        question_date: str = "",
        session_ranges: Sequence[tuple[int, int, str, str]] | None = None,
    ) -> DentateRetrieval:
        """Steps 1-5A of :meth:`query`: everything that does not depend on the context budget ``B``.

        Section 8 computes this once per sample and re-uses it for every budget; only passage selection,
        prompt assembly and the Reader call repeat (``answer_from_retrieval``).
        """
        t_prep0 = time.perf_counter()

        # G14/G2: the planning spec is derived from the prompt itself (cached constrained-LLM extraction of the
        # domain description, self-checked on the prompt's solved example). A caller-supplied spec (e.g. gold
        # benchmark metadata) is never used by the critic.
        plan_spec = await self._plan_spec_from_inputs(query_text, context_text, plan_spec)

        # Step 1: Ingestion & Deserialization (timed: ingestion_ms > 0.0)
        t_ing0 = time.perf_counter()
        graph_store = store
        cache_hit = False
        if graph_store is None:
            graph_store = await self.ingest_document(context_text=context_text)
        else:
            cache_hit = True

        # Everything below up to the entropy router is synchronous CPU work (seconds on a corpus graph). It runs in a
        # worker thread so the event loop keeps serving the other in-flight samples; the router's LLM call and the
        # L3 embedding call stay on the loop. A shared corpus graph also loads its lists in the worker (its connections
        # are opened per load); a per-sample SQLite store is read on the loop thread (its connection is thread-bound).
        shared_graph = getattr(graph_store, "cache_key", None) is not None
        if not shared_graph and hasattr(graph_store, "allow_cross_thread"):
            graph_store.allow_cross_thread()  # a per-sample store is read in a worker thread, one thread at a time
        procs = retrieval_procs_count()
        is_hybrid_s2 = getattr(self, "stream2_mode", DEFAULT_STREAM2_MODE) == STREAM2_MODE_HYBRID
        store_spec = self._worker_store_spec(graph_store) if (procs > 0 and not is_hybrid_s2) else None
        rb2_on = lever_value(getattr(self, "levers", None), "RB2") is not None
        time_scope: TimeScope | None = None  # plan08 RB2: the ONE shared scope of this query (None: lever off)
        if is_hybrid_s2:
            l4_tau = lever_value(getattr(self, "levers", None), "L4")
            t_load0 = time.perf_counter()
            all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, graph_key = await _capped_thread(
                self._load_parent_graph, graph_store, l4_tau
            )
            load_s = time.perf_counter() - t_load0
            if rb2_on:
                time_scope = await _capped_thread(self._resolve_time_scope, query_text, all_edges, all_nodes)
            ppr_res = WavefrontPPRResult(
                fwd_node_scores={},
                bwd_node_scores={},
                wave_node_scores={},
                fwd_passage_scores={},
                bwd_passage_scores={},
                wave_passage_scores={},
                ranked_paths=[],
                ranked_passages=[],
                ranked_edges=[],
                bridge_cids=[],
                latency_ms=0.0,
                seed_cids=[],
                target_cids=[],
                target_entity_label="",
                is_forward_only=False,
            )
            branches = []
            ing_s = 0.0
            ret_s = 0.0
        elif store_spec is not None:
            l4_tau = lever_value(getattr(self, "levers", None), "L4")
            l1_active = lever_value(getattr(self, "levers", None), "L1") is not None
            t_load0 = time.perf_counter()
            all_nodes, all_edges, all_attrs, all_prov, l4_trace_p, l4_sig_p, graph_key_p = await _capped_thread(
                self._load_parent_graph, graph_store, l4_tau
            )
            load_s = time.perf_counter() - t_load0
            if rb2_on:
                time_scope = await _capped_thread(self._resolve_time_scope, query_text, all_edges, all_nodes)
            (ppr_res, branches, l4_trace, l4_sig, graph_key, ing_s, ret_s) = await self._run_in_retrieval_pool(
                procs, store_spec, query_text, l4_tau, l1_active, time_scope if time_scope is not None and time_scope.active else None
            )
            if l4_trace is None:
                l4_trace, l4_sig = l4_trace_p, l4_sig_p
            if graph_key is None:
                graph_key = graph_key_p
        else:
            t_load0 = time.perf_counter()
            loaded = await _capped_thread(self._load_graph, graph_store)
            load_s = time.perf_counter() - t_load0
            # RB2: the scope is resolved INSIDE _search_graph on the post-ablation, post-L4 graph (the same graph the
            # process-pool path resolves on after ``_load_parent_graph``) and handed on from there
            if rb2_on:
                (all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, graph_key, ppr_res, branches, ing_s,
                 ret_s, time_scope) = await _capped_thread(self._search_graph, graph_store, query_text, loaded, True)
            else:
                (all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, graph_key, ppr_res, branches, ing_s,
                 ret_s) = await _capped_thread(self._search_graph, graph_store, query_text, loaded)
        ingestion_ms = max(0.001, (load_s + ing_s) * 1000.0)
        t_ret0 = time.perf_counter() - ret_s  # retrieval_ms = graph search + routing (the LLM wait included)
        if self.routing_mode_override is not None:
            routing_mode = self.routing_mode_override

        rb2_trace = (
            {"kind": time_scope.kind, "anchor": time_scope.anchor, "t_q": time_scope.t_q, "subject": time_scope.subject,
             "points": list(time_scope.points)}
            if time_scope is not None else None
        )
        qp_scope = time_scope  # plan08 QP: RB2's one parsed scope (active or not), reused instead of a second parse
        if time_scope is not None and not time_scope.active:
            time_scope = None  # unresolved: every consumer below behaves exactly as with the lever off
        if is_hybrid_s2:
            entropy_dec = EntropyRoutingDecision(
                selected_branches=[],
                normalized_entropy=0.0,
                raw_entropy_bits=0.0,
                trigger_modulo_verification=bool(all_edges or all_attrs or plan_spec),
                active_critic_types=list(_HYBRID_ACTIVE_CRITIC_TYPES),
                routing_reason="stream2_mode=hybrid (wavefront_ppr skipped)",
                routing_mode=STREAM2_MODE_HYBRID,
                eval_latency_ms=0.0,
            )
        else:
            r_kw = {"time_scope": time_scope} if time_scope is not None else {}
            entropy_dec = await self.router.evaluate_and_route(
                query_text=query_text,
                branches=branches,
                mode=routing_mode,
                client=self.client,
                strict=self.strict_retrieval,
                **r_kw,
            )

        (symbolic_derivation, critic_ms, coverage_units, passage_info, lever_trace) = await _capped_thread(
            self._derive_and_index, query_text, plan_spec, entropy_dec, ppr_res, graph_store, graph_key,
            all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, time_scope, qp_scope,
        )
        if rb2_trace is not None:
            lever_trace["RB2"] = rb2_trace
        l3 = lever_value(getattr(self, "levers", None), "L3")
        if not is_hybrid_s2 and l3 is not None and passage_info:  # plan07 S5 L3: BM25 + dense + graph, RRF at the passage ranking
            lever_trace["L3"] = await self._hybrid_first_stage(query_text, passage_info, graph_key, float(l3))
        u2_tau = lever_value(getattr(self, "levers", None), "u2_sparsity_tau")
        if not is_hybrid_s2 and u2_tau is not None and u2_tau > 0.0 and passage_info:  # plan08 S5 U2: hybrid scores for sparse segments only
            from src.retrieval.sparsity_fallback import u2_sparsity_fallback

            lever_trace["u2_sparsity_tau"] = await u2_sparsity_fallback(
                self, query_text, passage_info, all_edges, all_attrs, graph_key, float(u2_tau)
            )
        active = active_levers(getattr(self, "levers", None))
        if active:
            lever_trace["active"] = active
        p_dates: dict[int, str] | None = None
        if session_ranges:
            r_starts = [r[0] for r in session_ranges]
            mapped = {
                pid: date_for_span(int(pv.char_start), session_ranges, c_end=int(pv.char_end), starts=r_starts)
                for pid, pv in all_prov.items()
            }
            p_dates = {pid: d for pid, d in mapped.items() if d} or None
        ledger_preds = _v10_ledger_predicates()
        ledger_prov_ids = frozenset(
            int(e.provenance_id)
            for e in all_edges
            if e.is_active
            and int((e.qualifiers or {}).get("tier", 1)) == 1
            and e.predicate in ledger_preds
            and e.provenance_id is not None
        )
        tx_days: dict[int, int] | None = None
        if lever_value(getattr(self, "levers", None), "TT") is not None:  # plan09 S.2: transaction-time anchoring
            tx_days = tx_days_by_edge(all_edges, all_prov, session_ranges) or None
            t_now_day = metadata_date_to_epoch_days(question_date)
            tt_scope = time_scope if time_scope is not None else qp_scope  # an unresolved scope is carried inactive (RB2 on)
            if tt_scope is not None and t_now_day is not None:
                time_scope = dc_replace(tt_scope, t_now=t_now_day)
        now = time.perf_counter()
        retrieval = DentateRetrieval(
            query_text=query_text,
            plan_spec=plan_spec,
            task_type=task_type,
            all_nodes=all_nodes,
            all_edges=all_edges,
            all_attrs=all_attrs,
            all_prov=all_prov,
            ppr_res=ppr_res,
            entropy_dec=entropy_dec,
            symbolic_derivation=symbolic_derivation,
            coverage_units=coverage_units,
            passage_info=passage_info,
            cache_hit=cache_hit,
            ingestion_ms=ingestion_ms,
            retrieval_ms=max(0.0, (now - t_ret0) * 1000.0),
            critic_ms=critic_ms,
            prep_ms=(now - t_prep0) * 1000.0,
            graph_key=graph_key,
            lever_trace=lever_trace,
            time_scope=time_scope,
            qp_scope=qp_scope,
            question_date=question_date,
            passage_dates=p_dates,
            ledger_provenance_ids=ledger_prov_ids,
            source_text=(context_text or "").strip(),
            tx_days=tx_days,
        )
        if not is_hybrid_s2 and shared_graph and passage_info:
            # The full ranking (coverage-greedy pass over every passage, ~0.1 s on a corpus) is computed here in a worker
            # thread instead of on the loop by the caller's ``full_ranking_pids``; it is cached on ``retrieval`` and
            # equals what that call computes. A refusal (strict mode) is left to the caller to raise.
            try:
                await _capped_thread(self.full_ranking_pids, retrieval)
            except ArmFallbackError:
                retrieval.full_order = None
        return retrieval

    def _worker_store_spec(self, graph_store: Any) -> tuple[Any, ...] | None:
        """Return a lightweight, picklable store path spec for process-pool workers, or None for in-process."""
        if type(self.ppr_engine) not in (ForwardBackwardWavefrontPPR, ForwardOnlyWavefrontPPR):
            return None
        if type(self.router) is not EntropyBranchRouter:
            return None
        if getattr(self.ppr_engine, "ann", None) is not None:  # ANN index objects are not shipped to workers
            return None
        cstore = getattr(graph_store, "_store", None)
        if cstore is not None and hasattr(cstore, "ref") and hasattr(cstore, "stores_dir") and hasattr(cstore, "extractor_id"):  # noqa: E501
            if Path(cstore.graph_path).exists():
                return ("corpus", cstore.ref, str(cstore.stores_dir), str(cstore.extractor_id))
        db_path = getattr(graph_store, "db_path", None)
        if db_path and str(db_path) != ":memory:" and Path(str(db_path)).exists():
            conn = getattr(graph_store, "conn", None)
            if conn is not None:
                conn.commit()  # the worker reads the store by path: it must see every row the parent sees
            return ("sqlite", str(Path(str(db_path)).resolve()))
        return None

    def _ppr_worker_config(self) -> dict[str, Any]:
        ppr = self.ppr_engine
        params = (
            ("damping_alpha", ppr.damping_alpha),
            ("hub_penalty_weight", ppr.hub_penalty_weight),
            ("max_iter", ppr.max_iter),
            ("tol", ppr.tol),
            ("alpha_fwd", ppr.alpha_fwd),
            ("alpha_bwd", ppr.alpha_bwd),
            ("gamma_bridge", ppr.gamma_bridge),
            ("passage_coupling", ppr.passage_coupling),
            ("max_path_hops", ppr.max_path_hops),
            ("max_paths", ppr.max_paths),
        )
        return {
            "forward_only": isinstance(ppr, ForwardOnlyWavefrontPPR),
            "params": params,
            "levers": getattr(ppr, "levers", None),
            "ann": getattr(ppr, "ann", None),
            "prepared_cache_size": prepared_graph_cache_size(),
            "corpus_cache_env": os.environ.get("DENTATE_CORPUS_CACHE_MAX"),
        }

    def _load_parent_graph(
        self, graph_store: Any, l4_tau: float | None
    ) -> tuple[Any, Any, Any, Any, dict[str, Any] | None, tuple[Any, ...] | None, Any]:
        all_nodes, all_edges, all_attrs, all_prov = self._load_graph(graph_store)
        if self.ablate_interval_closure:
            all_edges = [dc_replace(e, t_end=ACTIVE_INFINITY) if e.t_end != ACTIVE_INFINITY else e for e in all_edges]
        l4_trace: dict[str, Any] | None = None
        l4_sig: tuple[Any, ...] | None = None
        graph_key = getattr(graph_store, "cache_key", None)
        if l4_tau is not None:
            canon = self._canonicalised(graph_key, all_nodes, all_edges, all_attrs, float(l4_tau))
            all_nodes, all_edges, all_attrs, l4_sig = canon.nodes, canon.edges, canon.attrs, canon.signature
            l4_trace = canon.trace()
            if graph_key is not None and l4_sig is not None:
                graph_key = (graph_key, l4_sig)
        return all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, graph_key

    async def _run_in_retrieval_pool(
        self,
        n_procs: int,
        store_spec: tuple[Any, ...],
        query_text: str,
        l4_tau: float | None,
        l1_active: bool,
        time_scope: TimeScope | None = None,
    ) -> tuple[Any, ...]:
        from concurrent.futures.process import BrokenProcessPool

        loop = asyncio.get_running_loop()
        pool = _get_proc_pool(n_procs)
        ppr_cfg = self._ppr_worker_config()
        try:
            return await loop.run_in_executor(
                pool,
                _worker_search_graph,
                store_spec,
                query_text,
                ppr_cfg,
                bool(self.ablate_interval_closure),
                float(l4_tau) if l4_tau is not None else None,
                l1_active,
                time_scope,
            )
        except BrokenProcessPool:
            logger.warning("[P8-D] retrieval process pool broke; dropping it (next query starts a new pool)")
            _shutdown_proc_pool()
            raise

    def _load_graph(self, graph_store: Any) -> tuple[Any, Any, Any, Any]:
        """Read the graph's node / edge / attribute / provenance lists (a shared corpus view caches them per process)."""
        with _GRAPH_LOAD_LOCK:
            return (
                graph_store.get_all_nodes(), graph_store.get_all_edges(),
                graph_store.get_all_unary_attributes(), graph_store.get_all_provenance(),
            )

    def _search_graph(
        self, graph_store: Any, query_text: str, loaded: tuple[Any, Any, Any, Any], resolve_scope: bool = False
    ) -> tuple[Any, ...]:
        """Step 1 (rest) - Step 3 (candidate branches): synchronous and CPU-bound, run in a worker thread."""
        t_ing0 = time.perf_counter()
        all_nodes, all_edges, all_attrs, all_prov = loaded
        if self.ablate_interval_closure:
            all_edges = [dc_replace(e, t_end=ACTIVE_INFINITY) if e.t_end != ACTIVE_INFINITY else e for e in all_edges]
        l4_trace: dict[str, Any] | None = None
        l4_sig: tuple[Any, ...] | None = None
        l4_tau = lever_value(getattr(self, "levers", None), "L4")
        if l4_tau is not None:  # plan07 S5 L4: alias clusters merged into one node, in memory (store untouched)
            canon = self._canonicalised(getattr(graph_store, "cache_key", None), all_nodes, all_edges, all_attrs, float(l4_tau))  # noqa: E501
            all_nodes, all_edges, all_attrs, l4_sig = canon.nodes, canon.edges, canon.attrs, canon.signature
            l4_trace = canon.trace()
        ing_s = time.perf_counter() - t_ing0

        # Step 2: Forward-Backward Wavefront PPR
        t_ret0 = time.perf_counter()
        # A shared graph (plan07 R3 corpus view) names itself with ``cache_key``: the wavefront engine then builds
        # its query-independent structures once per process and reuses them for every question (same results).
        graph_key = getattr(graph_store, "cache_key", None)
        if graph_key is not None and l4_sig is not None:  # the merge map is part of the prepared-graph cache key
            graph_key = (graph_key, l4_sig)
        extra: dict[str, Any] = {}
        if graph_key is not None:
            extra["graph_key"] = graph_key
        time_scope: TimeScope | None = None
        if resolve_scope:  # plan08 RB2: ONE resolution per query, on this (post-ablation, post-L4) graph
            time_scope = self._resolve_time_scope(query_text, all_edges, all_nodes)
            if time_scope.active:  # the wavefront boost and C1 read the same object the derivation and critics get
                extra["time_scope"] = time_scope
        if lever_value(getattr(self, "levers", None), "rb5_cooc") is not None:  # plan08 S5 RB5: scoring-only links
            from src.retrieval.cooc_edges import cooc_edges_for

            assert lever_value(getattr(self.ppr_engine, "levers", None), "rb5_cooc") is not None, (
                "rb5_cooc is set on the engine but not on its PPR engine: the prepared-graph key would lack the signature"
            )
            cooc = cooc_edges_for(graph_store, all_nodes, all_prov, memo_owner=self.__dict__, memo_key=graph_key)
            extra["cooc_pairs"] = cooc.pairs
        ppr_res = self.ppr_engine.search(
            query_text=query_text,
            nodes_by_cid=all_nodes,
            provenance_by_id=all_prov,
            edges=all_edges,
            unary_attributes=all_attrs,
            **extra,
        )
        if extra.get("cooc_pairs") is not None:
            ppr_res.lever_trace.setdefault("rb5_cooc", {}).update(
                {k: v for k, v in cooc.stats().items() if k != "params"}
            )

        # Step 3: candidate branches (the entropy routing itself, which may call the LLM, runs on the event loop)
        branches = self.router.build_candidate_branches(
            paths=ppr_res.paths,
            nodes_by_cid=all_nodes,
            provenance_by_id=all_prov,
            unary_attributes=all_attrs,
            max_branches=8,
        )
        out = (all_nodes, all_edges, all_attrs, all_prov, l4_trace, l4_sig, graph_key, ppr_res, branches, ing_s,
               time.perf_counter() - t_ret0)
        return (*out, time_scope) if resolve_scope else out

    def _approx_or_exact_tokens(self, text: str, *, min_one: bool = True) -> int:
        from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

        client = getattr(self, "client", None)
        tok = active_reader_tokenizer(client) if exact_admission_enabled(client) else None
        if tok is not None:
            n = tok.count_tokens(text)
            return max(1, n) if min_one else max(0, n)
        n = int(len(text.split()) * 1.3)
        return max(1, n) if min_one else max(0, n)

    def _passage_texts(self, graph_key: Any, all_prov: Any) -> dict[int, tuple[str, str, int]]:
        """``{pid: (stripped text, lowercased text, approx or exact tokens)}`` of a shared graph, computed once per graph
        (query-independent; the same expressions as the per-query loop it replaces)."""
        from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

        client = getattr(self, "client", None)
        rt = active_reader_tokenizer(client) if exact_admission_enabled(client) else None
        exact_on = rt is not None
        cache_tag = (graph_key, exact_on, id(rt) if rt is not None else None)
        with _GRAPH_LOAD_LOCK:
            cached = self.__dict__.get("_ptext_cache")
            if cached is not None and cached[0] == cache_tag and cached[1] is all_prov:
                return cached[2]
            table: dict[int, tuple[str, str, int]] = {}
            for pid, prov_obj in all_prov.items():
                txt = prov_obj.verbatim_text.strip()
                if txt:
                    n_tok = max(1, rt.count_tokens(txt)) if rt is not None else max(1, int(len(txt.split()) * 1.3))
                    table[pid] = (txt, txt.lower(), n_tok)
            self.__dict__["_ptext_cache"] = (cache_tag, all_prov, table)
            return table

    def _derive_and_index(
        self, query_text: str, plan_spec: Any, entropy_dec: Any, ppr_res: Any, graph_store: Any, graph_key: Any,
        all_nodes: Any, all_edges: Any, all_attrs: Any, all_prov: Any, l4_trace: Any, l4_sig: Any,
        time_scope: TimeScope | None = None,
        qp_scope: TimeScope | None = None,
    ) -> tuple[str, float, set[str], dict[int, dict[str, Any]], dict[str, Any]]:
        """Step 4 (symbolic derivation) and Step 5A (coverage units, per-passage metadata, L1): synchronous CPU work,
        run in a worker thread."""
        # Step 4: Pre-Decoding Symbolic Derivation Injection (Stage 5A)
        # Note: Provide complete graph visibility (all_edges) to symbolic critics
        # so branch pruning in wavefront PPR never drops ledger or Horn facts.
        t_crit0 = time.perf_counter()
        symbolic_derivation = ""
        qp_trace: dict[str, Any] | None = None
        p8c_trace: dict[str, Any] | None = None
        p8m4_trace: dict[str, Any] | None = None
        s1h_trace: dict[str, Any] | None = None
        if self.enable_modulo:
            qp_kw: dict[str, Any] = {}
            p8c_kw: dict[str, Any] = {}
            if lever_value(getattr(self, "levers", None), "P8C") is not None:  # plan08 P8-C: wh-question deduction
                p8c_trace = {}
                p8c_kw = {"p8c": True, "p8c_trace": p8c_trace, "p8c_provenance": all_prov}
            if lever_value(getattr(self, "levers", None), "P8M4") is not None:  # plan08 P8-M4: list-answer enumeration
                p8m4_trace = {}
                p8c_kw.update({"p8m4": True, "p8m4_provenance": all_prov, "p8m4_trace": p8m4_trace})
            if lever_value(getattr(self, "levers", None), "S1H") is not None:  # plan08 S1-H: timeline hygiene
                s1h_trace = {}
                p8c_kw.update({"s1h": True, "s1h_trace": s1h_trace})
            if lever_value(getattr(self, "levers", None), "QP") is not None:  # plan08 QP: typed question parse
                qp_trace = {}
                qp_kw = {"qp": True, "provenance": all_prov, "qp_trace": qp_trace}
                if qp_scope is not None:
                    qp_kw["qp_scope"] = qp_scope
            symbolic_derivation = self.modulo_bank.pre_decode_derivation(
                query_text=query_text,
                edges=all_edges,
                nodes_by_cid=all_nodes,
                unary_attributes=all_attrs,
                plan_spec=plan_spec,
                active_critic_types=entropy_dec.active_critic_types,
                **({"time_scope": time_scope} if time_scope is not None else {}),
                **qp_kw,
                **p8c_kw,
            )
        critic_ms = (time.perf_counter() - t_crit0) * 1000.0

        # Step 5A: Universe of Query & Bridge Coverage Units U(q)
        q_clean = query_text.lower()
        q_constraint_tokens = {
            t for t in re.findall(r"\b\w{3,}\b", q_clean)
            if t not in QUERY_STOPWORDS and not t.isdigit()
        }

        seed_unit_names: set[str] = set()
        for cid in ppr_res.seed_cids:
            if cid in all_nodes:
                n_l = all_nodes[cid].name.strip().lower()
                if len(n_l) >= 2 and n_l not in QUERY_STOPWORDS:
                    seed_unit_names.add(n_l)

        bridge_unit_names: set[str] = set()
        for b_cid in ppr_res.bridge_cids:
            if b_cid in all_nodes:
                n_l = all_nodes[b_cid].name.strip().lower()
                if len(n_l) >= 2 and n_l not in QUERY_STOPWORDS:
                    bridge_unit_names.add(n_l)
        for branch in entropy_dec.selected_branches:
            if branch.path:
                for b_cid in branch.path.bridge_entity_cids:
                    if b_cid in all_nodes:
                        n_l = all_nodes[b_cid].name.strip().lower()
                        if len(n_l) >= 2 and n_l not in QUERY_STOPWORDS:
                            bridge_unit_names.add(n_l)

        coverage_units = q_constraint_tokens | seed_unit_names | bridge_unit_names

        # Precompute candidate passage metadata
        passage_info: dict[int, dict[str, Any]] = {}
        if graph_key is not None:
            texts = self._passage_texts(graph_key, all_prov)
            items = ((pid, t[0], t[1], t[2]) for pid, t in texts.items())
        else:
            def _fresh() -> Any:
                for pid, prov_obj in all_prov.items():
                    txt = prov_obj.verbatim_text.strip()
                    if txt:
                        yield pid, txt, txt.lower(), self._approx_or_exact_tokens(txt, min_one=True)
            items = _fresh()
        for pid, txt, txt_lower, approx_tok in items:
            cov = {u for u in coverage_units if u in txt_lower}
            p_score = ppr_res.wave_passage_scores.get(pid, 0.0)
            passage_info[pid] = {
                "text": txt,
                "tokens": approx_tok,
                "cov": cov,
                "score": p_score,
            }
        lever_trace: dict[str, Any] = dict(ppr_res.lever_trace)
        if l4_trace is not None:
            lever_trace["L4"] = l4_trace
        if qp_trace is not None:  # plan08 QP: parsed / operation / answered / fallback reason
            lever_trace["QP"] = qp_trace
        if p8c_trace is not None:  # plan08 P8-C: fired / bound / kind / fallback reason
            lever_trace["P8C"] = p8c_trace
        if p8m4_trace is not None:  # plan08 P8-M4: fired / source / members / fallback reason
            lever_trace["P8M4"] = p8m4_trace
        if s1h_trace is not None:  # plan08 S1-H: the derivation's side (the renderer's drop counts join it at answer time)
            from src.pipeline.memory_renderer import s1h_new_trace

            lever_trace["S1H"] = {**s1h_new_trace(), **s1h_trace}
        l1 = lever_value(getattr(self, "levers", None), "L1")
        if (
            l1 is not None
            and passage_info
            and getattr(self, "stream2_mode", DEFAULT_STREAM2_MODE) != STREAM2_MODE_HYBRID
        ):  # plan07 S5 L1: proposition ranking mapped back to source spans
            lever_trace["L1"] = self._proposition_rerank(
                query_text, passage_info, graph_store, graph_key, all_nodes, all_edges, all_attrs, all_prov,
                ppr_res.ranked_edges, float(l1), l4_sig,
            )
        return symbolic_derivation, critic_ms, coverage_units, passage_info, lever_trace

    def _canonicalised(self, graph_key: Any, nodes: Any, edges: Any, attrs: Any, tau: float):
        """L4 merged view of the graph. A shared corpus graph (``graph_key``) is merged once and the SAME merged objects
        are returned for every question (the prepared-graph cache checks object identity); a per-sample graph is merged
        per call (cheap)."""
        from src.retrieval.entity_canonicalisation import canonicalise

        if graph_key is None:
            return canonicalise(nodes, edges, attrs, tau)
        key = (graph_key, tau, bool(self.ablate_interval_closure))
        with _GRAPH_LOAD_LOCK:  # concurrent samples of one corpus merge it once
            cached = self.__dict__.get("_l4_cache")
            if cached is None or cached[0] != key:
                cached = (key, canonicalise(nodes, edges, attrs, tau))
                self.__dict__["_l4_cache"] = cached
            return cached[1]

    def _proposition_rerank(
        self, query_text: str, passage_info: dict[int, dict[str, Any]], store: Any, graph_key: Any, nodes: Any,
        edges: Any, attrs: Any, prov: Any, ranked_edges: Any, weight: float, l4_sig: Any,
    ) -> dict[str, Any]:
        """L1: rank propositions (edge ranking + BM25 over proposition text, weighted RRF) and give each passage the
        score of its best proposition; the packed text stays the verbatim passage. Ingestion unchanged."""
        from src.retrieval.proposition_index import PropositionIndex

        db = getattr(store, "db_path", None)
        if graph_key is not None:
            key: Any = ("L1", graph_key)
        elif db and db != ":memory:":
            key = ("L1", "sample", db, len(nodes), len(edges), len(attrs or ()), len(prov), l4_sig)
        else:
            key = None
        with _GRAPH_LOAD_LOCK:  # concurrent samples of one corpus build the proposition index once
            cached = self.__dict__.get("_prop_cache")
            if key is not None and cached is not None and cached[0] == key:
                index = cached[1]
            else:
                index = PropositionIndex(self.renderer, nodes, edges, attrs, prov)
                if key is not None:
                    self.__dict__["_prop_cache"] = (key, index)
        per_passage, trace = index.rank(query_text, ranked_edges, weight)
        # The proposition ranking (edge rank + BM25, already fused inside ``rank``) orders the passages; the old passage
        # score only breaks ties (scaled below one RRF step) and orders passages that have no proposition.
        top_old = max((passage_info[p]["score"] for p in passage_info), default=0.0) or 1.0
        for p in passage_info:
            old = passage_info[p]["score"]
            passage_info[p]["graph_score"] = old
            passage_info[p]["score"] = per_passage.get(p, 0.0) + 1e-6 * (old / top_old)
        return trace

    MAX_DENSE_PASSAGES = 2048  # L3: dense scores are computed on the fly only for small per-document graphs

    def _bm25_stage(
        self, query_text: str, pids: list[int], texts: list[str], graph_key: Any
    ) -> dict[int, float]:
        from src.retrieval.hybrid_first_stage import BM25Passages

        if graph_key is not None:  # a shared corpus graph: one BM25 index per corpus
            with _GRAPH_LOAD_LOCK:
                cached = self.__dict__.get("_bm25_cache")
                if cached is None or cached[0] != (graph_key, len(pids)):
                    cached = ((graph_key, len(pids)), BM25Passages(pids, texts))
                    self.__dict__["_bm25_cache"] = cached
                index = cached[1]
        else:
            index = BM25Passages(pids, texts)
        return index.scores(query_text)

    @staticmethod
    def _apply_l3_fusion(
        passage_info: dict[int, dict[str, Any]],
        pids: list[int],
        bm25: dict[int, float],
        dense: dict[int, float] | None,
        weight: float,
    ) -> None:
        from src.retrieval.hybrid_first_stage import fuse_first_stage

        graph = {p: passage_info[p]["score"] for p in pids}
        fused = fuse_first_stage(graph, bm25, dense, weight=weight)
        for p in pids:
            passage_info[p].setdefault("graph_score", passage_info[p]["score"])
            passage_info[p]["score"] = fused.get(p, 0.0)

    async def _hybrid_first_stage(
        self, query_text: str, passage_info: dict[int, dict[str, Any]], graph_key: Any, weight: float
    ) -> dict[str, Any]:
        """L3: replace each passage's ``score`` by the RRF (k = 60) of its graph, BM25 and (when available) dense
        ranks. ``graph_score`` keeps the wavefront mass. Returns the trace entry."""
        pids = list(passage_info)
        texts = [passage_info[p]["text"] for p in pids]
        bm25 = await _capped_thread(self._bm25_stage, query_text, pids, texts, graph_key)
        dense, dense_note = await self._dense_passage_scores(query_text, pids, texts, graph_key)
        await _capped_thread(self._apply_l3_fusion, passage_info, pids, bm25, dense, weight)
        return {"weight": weight, "bm25_matched": len(bm25), "dense": dense_note, "rrf_k": 60}

    async def _dense_passage_scores(
        self, query_text: str, pids: list[int], texts: list[str], graph_key: Any
    ) -> tuple[dict[int, float] | None, str]:
        """Dense passage similarities: from ``self.passage_dense_scorer`` (async ``(query, pids, texts)`` returning
        ``{pid: score}``, e.g. a cached corpus matrix) when set, else a live embedding of the query and the
        passages of a small per-document graph, else none (the fusion then has two rankings; the trace says why)."""
        scorer = getattr(self, "passage_dense_scorer", None)
        try:
            if scorer is not None:
                return dict(await scorer(query_text, pids, texts)), "scorer"
            client = self.client
            if client is None or not getattr(client, "is_healthy", False) or not hasattr(client, "embed_texts"):
                return None, "unavailable"
            if graph_key is not None or len(pids) > self.MAX_DENSE_PASSAGES:
                return None, "skipped_large_graph"
            from src.core.embedding_query import format_embedding_query
            from src.evaluation.literature_baselines import _compute_chunk_similarities

            embs = await client.embed_texts(
                [format_embedding_query(query_text)] + list(texts), matryoshka_dim=256, quantize_int8=False
            )
            sims = await _capped_thread(_compute_chunk_similarities, embs[0], embs[1:])
            return {p: float(sims[i]) for i, p in enumerate(pids)}, "embedder"
        except Exception as exc:  # noqa: BLE001 - the lexical + graph rankings still fuse; the trace records the loss
            logger.warning("L3 dense component unavailable (%s)", exc)
            return None, "error"

    @staticmethod
    def select_pids(
        retr: DentateRetrieval,
        passage_budget: float,
        token_key: str = "tokens",
        strict: bool = False,
    ) -> list[int]:
        """Coverage-greedy passage selection under a passage-token budget (Task 4.3), in selection order.

        Phase A: max-coverage set cover over U(q). Phase B: score fill. ``passage_budget = inf`` yields the
        unbudgeted *full ranking* (coverage order, then score order) over every passage.
        """
        passage_info = retr.passage_info
        coverage_units = retr.coverage_units
        effective_passage_budget = passage_budget
        selected_pids: list[int] = []
        covered_units: set[str] = set()
        used_tokens = 0
        unselected_pids = set(passage_info.keys())

        # Phase A: Max-Coverage Set Cover over U(q)
        while unselected_pids and (coverage_units - covered_units):
            best_pid: int | None = None
            best_gain = 0
            best_score = -1e9

            for pid in unselected_pids:
                info = passage_info[pid]
                new_gain = len(info["cov"] - covered_units)
                if new_gain > best_gain or (new_gain == best_gain and new_gain > 0 and info["score"] > best_score):
                    if used_tokens + info[token_key] <= effective_passage_budget or not selected_pids:
                        best_gain = new_gain
                        best_score = info["score"]
                        best_pid = pid

            if best_pid is None or best_gain == 0:
                break

            selected_pids.append(best_pid)
            unselected_pids.remove(best_pid)
            covered_units.update(passage_info[best_pid]["cov"])
            used_tokens += passage_info[best_pid][token_key]

        # Phase B: Score Fill to Budget B
        remaining_ranked = [
            (pid, passage_info[pid]["score"])
            for pid in unselected_pids
        ]
        remaining_ranked.sort(key=lambda item: item[1], reverse=True)

        for pid, _ in remaining_ranked:
            info = passage_info[pid]
            if used_tokens + info[token_key] <= effective_passage_budget or not selected_pids:
                selected_pids.append(pid)
                unselected_pids.remove(pid)
                used_tokens += info[token_key]
            elif used_tokens >= effective_passage_budget:
                break

        # G10: never fall back to the first passages (document order) when nothing was selected.
        if not selected_pids and strict:
            raise ArmFallbackError("[dentate] passage selection produced no passages; refusing document-order fallback")
        return selected_pids

    def with_candidates(
        self,
        retr: DentateRetrieval,
        candidates: Sequence[CandidatePassage],
        *,
        passage_dates: dict[int, str] | None = None,
    ) -> DentateRetrieval:
        """plan08 S6 candidate stage: ``retr`` with its first-stage candidates and their ranks replaced by ``candidates``
        (best first). Everything the memory computed stays (Stream 1 branches, symbolic derivation, graph for the
        critics); only ``passage_info`` / ``full_order`` / ``coverage_units`` change, so the packer, Stream 1 reserve,
        prompt assembly and critics downstream are exactly Dentate's. Candidates carry no coverage units (no wavefront
        coverage notion applies to them), so the pack order is the given rank order; the score is the rank position.
        Passage ids must be unique."""
        cands = [(c, c.text.strip()) for c in candidates]
        cands = [(c, t) for c, t in cands if t]
        if not cands:
            raise ArmFallbackError("[dentate] candidate stage produced no passages")
        if len({c.pid for c, _ in cands}) != len(cands):
            raise ValueError("candidate passage ids must be unique")
        n = len(cands)
        info: dict[int, dict[str, Any]] = {}
        for rank, (c, txt) in enumerate(cands):
            entry: dict[str, Any] = {
                "text": txt, "tokens": self._approx_or_exact_tokens(txt, min_one=True), "cov": set(),
                "score": float(n - rank),
            }
            if c.source_idx is not None:
                entry["source_idx"] = int(c.source_idx)
            if c.char_start is not None and c.char_end is not None:
                entry["char_start"] = int(c.char_start)
                entry["char_end"] = int(c.char_end)
            info[c.pid] = entry
        extra: dict[str, Any] = {"passage_dates": passage_dates} if passage_dates is not None else {}
        return dc_replace(retr, passage_info=info, coverage_units=set(), full_order=[c.pid for c, _ in cands], **extra)

    def full_ranking_pids(self, retr: DentateRetrieval) -> list[int]:
        """Unbudgeted selection order over *all* passages (cached on ``retr``): the arm's full ranking."""
        if retr.full_order is None:
            retr.full_order = self.select_pids(retr, float("inf"), "tokens", strict=self.strict_retrieval)
        return retr.full_order

    @staticmethod
    def _golden_recall(
        top_passages: Sequence[str],
        supporting_facts: Sequence[str] | None,
        gold_triples: Sequence[dict[str, str]] | None,
    ) -> float | None:
        if not supporting_facts and not gold_triples:
            return None
        all_stream2_text = " ".join(top_passages).lower()
        if supporting_facts:
            hits = 0
            for fact in supporting_facts:
                clean_fact = fact.strip().lower()
                m_title = re.match(r"^\[([^\]]+)\]\s*(.*)", clean_fact)
                if m_title:
                    title = m_title.group(1).strip()
                    if title in all_stream2_text:
                        hits += 1
                        continue
                fact_words = [w for w in re.findall(r"\b\w{3,}\b", clean_fact) if w not in QUERY_STOPWORDS]
                if fact_words:
                    word_hits = sum(1 for w in fact_words if w in all_stream2_text)
                    if word_hits / len(fact_words) >= 0.5:
                        hits += 1
                elif clean_fact in all_stream2_text:
                    hits += 1
            return hits / len(supporting_facts)
        hits = 0
        for gt in gold_triples:
            s_tok = str(gt.get("subject", "")).strip().lower()
            o_tok = str(gt.get("object", "")).strip().lower()
            if (not s_tok or s_tok in all_stream2_text) and (not o_tok or o_tok in all_stream2_text):
                hits += 1
        return hits / len(gold_triples)

    def _budgeted_evidence(
        self,
        retr: DentateRetrieval,
        token_budget: int,
        *,
        s3: dict[str, Any] | None = None,
        ablate_override: bool | None = None,
    ) -> dict[str, Any]:
        """Select + pack passages and Stream 1 so that the whole evidence block is ``<= token_budget`` (G3).

        Stream 1 is counted *inside* ``B`` and truncated to its reservation ``min(600, B // 4)``; the passages
        get the rest (coverage-greedy, Task 4.3). The block is re-counted exactly with the shared
        ``TokenBudgeter`` counter; lowest-priority passages are dropped if it is over ``B`` and spare room
        (e.g. a short Stream 1) is filled with the next passages of the full ranking.
        """
        B = int(token_budget)
        if s3 is None and ablate_override is None:
            s3, ablate_override = _S3_CALL_CTX.get()
        no_s1 = bool(getattr(self, "ablate_stream1", False)) if ablate_override is None else bool(ablate_override)
        reserve = 0 if no_s1 else min(600, B // 4)
        passage_info = retr.passage_info
        from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

        client = getattr(self, "client", None)
        rt = active_reader_tokenizer(client) if exact_admission_enabled(client) else None
        exact_on = rt is not None
        tok_counter = TokenBudgeter(max(1, B), tokenizer=rt) if rt is not None else TokenBudgeter
        # A corpus question re-prices the same ~10^4 chunk texts every time: price each text once per process.
        # Bounded like the PreparedGraph cache: only the active corpus's counts are kept (a new graph_key drops them).
        tok_cache: dict[str, int] | None = None
        if retr.graph_key is not None:
            cache_key = (retr.graph_key, exact_on, id(rt) if rt is not None else None)
            with _GRAPH_LOAD_LOCK:  # worker threads of concurrent samples share (and may reset) one cache
                if self.__dict__.get("_chunk_tokens_key") != cache_key:
                    self.__dict__["_chunk_tokens"] = {}
                    self.__dict__["_chunk_tokens_key"] = cache_key
                tok_cache = self.__dict__.setdefault("_chunk_tokens", {})
        p_dates = retr.passage_dates or {}
        for pid, info in passage_info.items():
            if "tokens_exact" not in info or exact_on:
                txt = prefix_session_date(info["text"], p_dates.get(pid, "")) if p_dates else info["text"]
                n_tok = tok_cache.get(txt) if tok_cache is not None else None
                if n_tok is None:
                    n_tok = tok_counter.count_tokens(txt)
                    if tok_cache is not None:
                        tok_cache[txt] = n_tok
                info["tokens_exact"] = n_tok + PASSAGE_OVERHEAD_TOKENS

        s1h_state: dict[str, Any] | None = (
            {"query": retr.query_text} if lever_value(getattr(self, "levers", None), "S1H") is not None else None
        )

        tt_state = self._tt_state(retr)

        def build(
            pids: list[int],
            override: dict[int, str] | None = None,
            apply_dates: bool = True,
        ) -> tuple[str, str, int, int, list[str]]:
            ordered = sorted(pids)
            if p_dates and apply_dates:
                texts = [
                    prefix_session_date((override or {}).get(pid, passage_info[pid]["text"]), p_dates.get(pid, ""))
                    for pid in ordered
                ]
            else:
                texts = [(override or {}).get(pid, passage_info[pid]["text"]) for pid in ordered]
            mapping = {pid: idx + 1 for idx, pid in enumerate(ordered)}
            s1, s2 = self._dual_stream_blocks(
                symbolic_derivation=retr.symbolic_derivation,
                selected_branches=retr.entropy_dec.selected_branches,
                top_passages=texts,
                chunk_id_to_passage_idx=mapping,
                nodes_by_cid=retr.all_nodes,
                time_scope=getattr(retr, "time_scope", None),
                all_edges=retr.all_edges,
                query=retr.query_text,
                **({"s1h": s1h_state} if s1h_state is not None else {}),
                **({"tt": tt_state} if tt_state is not None else {}),
                **({"s3": s3} if s3 is not None else {}),
                **({"ablate_override": ablate_override} if ablate_override is not None else {}),
            )
            self._tt_record(retr, tt_state)
            if not no_s1:
                s1 = tok_counter.truncate_tokens(s1, reserve)
            evidence = self._compose_evidence(s1, s2, s3_active=(s3 is not None and not no_s1), ablate_override=ablate_override)
            return evidence, s1, tok_counter.count_tokens(evidence), tok_counter.count_tokens(s1), texts

        levers = getattr(self, "levers", None) or {}
        l2_mode = bool(levers.get("L2") or levers.get("L2r"))
        whole_unit_on = bool(getattr(self, "pack_whole_unit", False))
        whole_units_expanded = 0
        whole_units_deduped = 0
        override: dict[int, str] | None = None
        l2_pack = None
        if whole_unit_on and not l2_mode:
            from src.evaluation.whole_unit_packer import build_discourse_index

            src_text = getattr(retr, "source_text", "") or ""
            d_index = getattr(retr, "_discourse_index", None)
            if d_index is None or d_index.source_text != src_text:
                d_index = build_discourse_index(src_text)
                retr._discourse_index = d_index

            ranking = list(self.full_ranking_pids(retr))
            if not ranking and passage_info:
                ranking = [next(iter(passage_info))]
            if not ranking:
                raise ArmFallbackError("[dentate] no passages available to pack")

            selected = []
            unit_override: dict[int, str] = {}
            seen_unit_keys: set[Any] = set()
            packed_unit_spans: list[tuple[int, int]] = []
            packed_unit_texts: list[str] = []
            evidence = ""
            s1 = ""
            tok = 0
            s1_tok = 0
            texts: list[str] = []

            for pid in ranking:
                if selected and tok + PASSAGE_OVERHEAD_TOKENS >= B:
                    break
                p_entry = passage_info[pid]
                frag_text = p_entry["text"]
                f_start = p_entry.get("char_start")
                f_end = p_entry.get("char_end")
                if (f_start is None or f_end is None) and pid in retr.all_prov:
                    pv = retr.all_prov[pid]
                    f_start = int(pv.char_start)
                    f_end = int(pv.char_end)
                u_span, unit_text = d_index.resolve(f_start, f_end, frag_text)
                unit_stripped = unit_text.strip()
                dedup_key: Any = u_span if (src_text and u_span is not None) else unit_stripped
                span_contained = (
                    bool(src_text)
                    and u_span is not None
                    and any(ps <= u_span[0] and u_span[1] <= pe for ps, pe in packed_unit_spans)
                )
                text_contained = bool(unit_stripped) and any(unit_stripped in ut for ut in packed_unit_texts)
                if dedup_key in seen_unit_keys or span_contained or text_contained:
                    whole_units_deduped += 1
                    continue

                unit_fits = False
                if not (selected and tok + tok_counter.count_tokens(unit_text) > B):
                    trial_ov = dict(unit_override)
                    trial_ov[pid] = unit_text
                    t_ev, t_s1, t_tok, t_s1_tok, t_texts = build(selected + [pid], trial_ov)
                    if t_tok <= B:
                        selected.append(pid)
                        unit_override[pid] = unit_text
                        seen_unit_keys.add(dedup_key)
                        if src_text and u_span is not None:
                            packed_unit_spans.append(u_span)
                        packed_unit_texts.append(unit_text)
                        evidence, s1, tok, s1_tok, texts = t_ev, t_s1, t_tok, t_s1_tok, t_texts
                        if unit_text != frag_text:
                            whole_units_expanded += 1
                        unit_fits = True
                if unit_fits:
                    continue

                # Whole unit did not fit remaining budget: try original fragment unless already contained.
                if any(frag_text in ut for ut in packed_unit_texts):
                    whole_units_deduped += 1
                    continue
                if not (selected and tok + tok_counter.count_tokens(frag_text) > B):
                    trial_ov = dict(unit_override)
                    trial_ov[pid] = frag_text
                    tf_ev, tf_s1, tf_tok, tf_s1_tok, tf_texts = build(selected + [pid], trial_ov)
                    if tf_tok <= B:
                        selected.append(pid)
                        unit_override[pid] = frag_text
                        if src_text and f_start is not None and f_end is not None:
                            packed_unit_spans.append((int(f_start), int(f_end)))
                        packed_unit_texts.append(frag_text)
                        evidence, s1, tok, s1_tok, texts = tf_ev, tf_s1, tf_tok, tf_s1_tok, tf_texts

            if not selected:
                # Single-item fallback truncation (identical to baseline; never truncates a whole unit).
                only = ranking[0]
                full_text = passage_info[only]["text"]
                if p_dates:
                    full_text = prefix_session_date(full_text, p_dates.get(only, ""))
                lo, hi, best = 1, max(1, tok_counter.count_tokens(full_text)), 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if build([only], {only: tok_counter.truncate_tokens(full_text, mid)}, apply_dates=False)[2] <= B:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                selected = [only]
                override = {only: tok_counter.truncate_tokens(full_text, best)}
                evidence, s1, tok, s1_tok, texts = build([only], override, apply_dates=False)
        else:
            if l2_mode:
                l2_pack = self._coverage_pack(retr, max(0, B - reserve), levers, "L2r" if levers.get("L2r") else "L2")
                override = dict(l2_pack.texts)
                selected = list(l2_pack.pids)
            else:
                selected = self.select_pids(retr, max(0, B - reserve), "tokens_exact", strict=self.strict_retrieval)
            if not selected and passage_info:
                selected = [next(iter(passage_info))]  # non-strict only; select_pids raised already when strict
            if not selected:
                raise ArmFallbackError("[dentate] no passages available to pack")
            evidence, s1, tok, s1_tok, texts = build(selected, override)
            while tok > B and len(selected) > 1:
                selected.pop()  # lowest-priority selection first
                evidence, s1, tok, s1_tok, texts = build(selected, override)
            if tok > B:
                # A single passage does not fit next to Stream 1: cut that passage to the room that is left.
                only = selected[0]
                full_text = (override or {}).get(only, passage_info[only]["text"])
                if p_dates:
                    full_text = prefix_session_date(full_text, p_dates.get(only, ""))
                lo, hi, best = 1, max(1, tok_counter.count_tokens(full_text)), 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if build([only], {only: tok_counter.truncate_tokens(full_text, mid)}, apply_dates=False)[2] <= B:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                override = {only: tok_counter.truncate_tokens(full_text, best)}
                evidence, s1, tok, s1_tok, texts = build([only], override, apply_dates=False)
            if l2_mode:
                # Slack left by a Stream 1 shorter than its reservation: re-pack once with the spare room.
                slack = B - tok
                if slack > 0 and len(selected) > 0 and tok <= B:
                    bigger = self._coverage_pack(
                        retr, max(0, B - reserve) + slack, levers, "L2r" if levers.get("L2r") else "L2"
                    )
                    if bigger.pids and bigger.estimated_tokens > l2_pack.estimated_tokens:
                        t_ov = dict(bigger.texts)
                        t_sel = list(bigger.pids)
                        t = build(t_sel, t_ov)
                        while t[2] > B and len(t_sel) > 1:
                            t_sel.pop()
                            t = build(t_sel, t_ov)
                        if t[2] <= B and t[2] >= tok:
                            selected, override, l2_pack = t_sel, t_ov, bigger
                            evidence, s1, tok, s1_tok, texts = t
            else:
                # Grow: fill the room left by a Stream 1 shorter than its reservation with the next-ranked passages.
                chosen = set(selected)
                for pid in self.full_ranking_pids(retr):
                    if pid in chosen or tok + passage_info[pid]["tokens_exact"] > B:
                        continue
                    trial = selected + [pid]
                    t_evidence, t_s1, t_tok, t_s1_tok, t_texts = build(trial)
                    if t_tok <= B:
                        selected, chosen = trial, chosen | {pid}
                        evidence, s1, tok, s1_tok, texts = t_evidence, t_s1, t_tok, t_s1_tok, t_texts
        ordered = sorted(selected)
        info = {
            "evidence": evidence,
            "stream1_text": s1,
            "packed_token_count": tok,
            "stream1_tokens": s1_tok,
            "pids": ordered,
            "texts": texts,
            "exhausted": len(ordered) == len(passage_info) and tok <= B,
            "content_hash": compute_content_hash(evidence, s1),
            "reserved_stream1_tokens": reserve,
        }
        if whole_unit_on:
            info["pack_whole_unit"] = True
            info["whole_units_expanded"] = whole_units_expanded
            info["whole_units_deduped"] = whole_units_deduped
        if s1h_state is not None and not no_s1:  # plan08 S1-H: renderer-side counts of the FINAL render (not a build attempt)
            final_state: dict[str, Any] = {"query": retr.query_text}
            self._dual_stream_blocks(
                symbolic_derivation=retr.symbolic_derivation, selected_branches=retr.entropy_dec.selected_branches,
                top_passages=texts, chunk_id_to_passage_idx={pid: i + 1 for i, pid in enumerate(ordered)},
                nodes_by_cid=retr.all_nodes, time_scope=getattr(retr, "time_scope", None), s1h=final_state,
                all_edges=retr.all_edges, query=retr.query_text,
                **({"tt": tt_state} if tt_state is not None else {}),
            )
            self._tt_record(retr, tt_state)
            if final_state.get("trace") is not None:
                info["s1h_trace"] = dict(final_state["trace"])
        if l2_mode and l2_pack is not None:
            kept = set(ordered)
            info["packing_mode"] = "L2r" if levers.get("L2r") else "L2"
            info["packed_spans"] = [t for t in l2_pack.trace() if t["pid"] in kept]
            info["packed_candidate_sentences"] = l2_pack.n_candidate_sentences
        if _collect_ledger_provenance_ids(retr):
            from src.verification.arv import INCOMPLETE_SCOPE

            incomplete, dropped_ledger = _ledger_incomplete_scope(retr, set(ordered))
            info["incomplete_scope"] = incomplete
            info["ledger_flags"] = [INCOMPLETE_SCOPE] if incomplete else []
            info["dropped_ledger_provenance_ids"] = dropped_ledger
        return info

    def _coverage_pack(self, retr: DentateRetrieval, passage_budget: int, levers: dict[str, Any], mode: str):
        """L2 / L2r: sentence-window packing over the head of the full ranking (see ``coverage_packer``)."""
        scorer = None
        if mode == "L2r":
            raw = getattr(self, "sentence_scorer", None)
            if raw is None:
                raise ArmFallbackError("[dentate] lever L2r needs engine.sentence_scorer(query, sentences) -> scores")
            q = retr.query_text
            scorer = lambda sents: raw(q, list(sents))  # noqa: E731
        info = retr.passage_info
        cands: list[CoveragePassage] = []
        acc = 0
        want = 6 * max(1, passage_budget)
        for pid in self.full_ranking_pids(retr):
            cands.append(CoveragePassage(pid, info[pid]["text"], float(info[pid]["score"])))
            acc += info[pid]["tokens_exact"]
            if acc >= want and len(cands) >= 100:
                break
        ctx = levers.get("L2_context")
        red = levers.get("L2_redundancy")
        return TokenBudgeter(max(1, passage_budget)).pack_coverage(
            cands, retr.coverage_units, passage_budget,
            context=int(ctx) if isinstance(ctx, int) and not isinstance(ctx, bool) else 1,
            redundancy_weight=float(red) if isinstance(red, (int, float)) and not isinstance(red, bool) else 0.5,
            sentence_scorer=scorer,
            pack_whole_unit=bool(getattr(self, "pack_whole_unit", False)),
        )

    async def query(
        self,
        query_text: str,
        context_text: str = "",
        store: SQLiteHyperGraphStore | None = None,
        plan_spec: dict[str, Any] | None = None,
        task_type: str = "short_qa",
        routing_mode: str = "wavefront_prior_debiased",
        token_budget: int = 4096,
        supporting_facts: Sequence[str] | None = None,
        gold_triples: Sequence[dict[str, str]] | None = None,
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        thinking_budget: int | None = None,
        disable_thinking: bool | None = None,
        adaptive_thinking: bool | None = None,
        question_date: str = "",
        session_ranges: Sequence[tuple[int, int, str, str]] | None = None,
    ) -> DentateQueryResponse:
        """Execute full Dentate v7 neuro-symbolic pipeline (Section 7 behaviour; ``token_budget`` is the
        legacy approximate-count budget with a fixed 600-token Stream 1 reservation)."""
        t0 = time.perf_counter()
        retr = await self.prepare_retrieval(
            query_text=query_text,
            context_text=context_text,
            store=store,
            plan_spec=plan_spec,
            task_type=task_type,
            routing_mode=routing_mode,
            question_date=question_date,
            session_ranges=session_ranges,
        )
        return await self.answer_from_retrieval(
            retr,
            token_budget=token_budget,
            budgeted=False,
            supporting_facts=supporting_facts,
            gold_triples=gold_triples,
            reasoning_directive=reasoning_directive,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            disable_thinking=disable_thinking,
            adaptive_thinking=adaptive_thinking,
            t_start=t0,
        )

    def _top_k_prompt(
        self,
        retr: DentateRetrieval,
        token_budget: int,
        supporting_facts: Sequence[str] | None,
        gold_triples: Sequence[dict[str, str]] | None,
        s1h_out: dict[str, Any] | None = None,
        *,
        s3: dict[str, Any] | None = None,
        ablate_override: bool | None = None,
    ) -> tuple[list[int], list[int], list[str], float | None, str]:
        """Step 5 + prompt assembly for ``budgeted=False`` (synchronous CPU/token work, run off the loop)."""
        passage_info = retr.passage_info
        all_prov = retr.all_prov
        if s3 is None and ablate_override is None:
            s3, ablate_override = _S3_CALL_CTX.get()
        no_s1 = bool(getattr(self, "ablate_stream1", False)) if ablate_override is None else bool(ablate_override)
        effective_passage_budget = max(400, token_budget - (0 if no_s1 else 600))
        selected_pids = self.select_pids(retr, effective_passage_budget, "tokens", strict=self.strict_retrieval)
        if not selected_pids and all_prov:
            for pid in list(all_prov.keys())[:3]:
                selected_pids.append(pid)
        selection_order_pids = [pid for pid in selected_pids if pid in passage_info]
        selected_pids.sort()
        p_dates = retr.passage_dates or {}
        if p_dates:
            top_passages = [
                prefix_session_date(passage_info[pid]["text"], p_dates.get(pid, ""))
                for pid in selected_pids if pid in passage_info
            ]
        else:
            top_passages = [passage_info[pid]["text"] for pid in selected_pids if pid in passage_info]
        chunk_id_to_passage_idx = {pid: idx + 1 for idx, pid in enumerate(selected_pids)}
        golden_recall_at_b = self._golden_recall(top_passages, supporting_facts, gold_triples)
        s1h_state: dict[str, Any] | None = {"query": retr.query_text} if s1h_out is not None else None
        tt_state = self._tt_state(retr)
        prompt_text = self._assemble_dual_stream_prompt(
            query_text=retr.query_text,
            symbolic_derivation=retr.symbolic_derivation,
            selected_branches=retr.entropy_dec.selected_branches,
            top_passages=top_passages,
            plan_spec=retr.plan_spec,
            chunk_id_to_passage_idx=chunk_id_to_passage_idx,
            nodes_by_cid=retr.all_nodes,
            time_scope=getattr(retr, "time_scope", None),
            question_date=getattr(retr, "question_date", ""),
            all_edges=retr.all_edges,
            **({"s1h": s1h_state} if s1h_state is not None else {}),
            **({"tt": tt_state} if tt_state is not None else {}),
            **({"s3": s3} if s3 is not None else {}),
            **({"ablate_override": ablate_override} if ablate_override is not None else {}),
        )
        self._tt_record(retr, tt_state)
        if s1h_out is not None and s1h_state is not None and s1h_state.get("trace") is not None:
            s1h_out.update(s1h_state["trace"])  # plan08 S1-H: renderer-side counts of the (single) render
        return selected_pids, selection_order_pids, top_passages, golden_recall_at_b, prompt_text

    async def answer_from_retrieval(
        self,
        retr: DentateRetrieval,
        token_budget: int = 4096,
        budgeted: bool = False,
        supporting_facts: Sequence[str] | None = None,
        gold_triples: Sequence[dict[str, str]] | None = None,
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        thinking_budget: int | None = None,
        disable_thinking: bool | None = None,
        adaptive_thinking: bool | None = None,
        t_start: float | None = None,
        require_cache: bool | None = None,
        g2d_retry: dict[str, Any] | None = None,
    ) -> DentateQueryResponse:
        """Steps 5-7 of :meth:`query` on a (possibly cached) :class:`DentateRetrieval`.

        ``g2d_retry`` (plan08 §2d, ``None`` = the normal path, byte-identical): this call is the ONE retry of the
        sufficiency gate: a single Reader turn on the given (re-ranked) retrieval with the same prompt template, no
        in-loop repair rounds, and ``g2d_retry["prefix"]`` (a current-value line, may be empty) inside the budget.

        ``budgeted=False`` is the Section 7 behaviour (approximate token counts, fixed 600-token Stream 1
        reservation). ``budgeted=True`` is the Section 8 behaviour: ``token_budget`` is a hard cap on the
        whole evidence block (Stream 1 inside ``B``), counted with the shared ``TokenBudgeter``.
        """
        t0 = t_start if t_start is not None else time.perf_counter()
        query_text = retr.query_text
        plan_spec = retr.plan_spec
        task_type = retr.task_type
        all_nodes, all_edges, all_attrs = retr.all_nodes, retr.all_edges, retr.all_attrs
        ppr_res, entropy_dec = retr.ppr_res, retr.entropy_dec
        symbolic_derivation = retr.symbolic_derivation
        passage_info = retr.passage_info
        all_prov = retr.all_prov
        ingestion_ms, critic_ms, cache_hit = retr.ingestion_ms, retr.critic_ms, retr.cache_hit

        # plan09 S.3 CV certified views (off or Stream 1 ablated = untouched)
        from src.verification.p8k import s3_variant

        s3_var = None if getattr(self, "ablate_stream1", False) else s3_variant(getattr(self, "levers", None))
        s3_cfg: dict[str, Any] | None = None
        s3_empty = False
        s3_cert_vals: list[str] = []
        s3_trace: dict[str, Any] | None = None
        if s3_var is not None:
            from dataclasses import asdict
            from src.ingestion.policy_algebra_v10 import edge_tier
            from src.verification import arv
            from src.verification.functional_state import build_slots
            from src.verification.p8k import (
                S3_ARM_KIND,
                certified_values,
                s3_precedence_cost,
                s3_rendered_views,
                s3_views,
            )

            s1_edges = [
                e for b in entropy_dec.selected_branches
                if getattr(b, "path", None) for e in b.path.edges if edge_tier(e) != 2
            ]
            s1_slots = [s for s in build_slots(s1_edges, all_nodes) if s.functional]
            s3_store = arv.ArvStore(all_nodes, all_edges, all_prov)
            s3_view_tup = s3_views(
                query_text,
                s1_slots,
                s3_store,
                extractor=getattr(self, "arv_extractor", None),
                embedder=getattr(self, "arv_embedder", None),
                time_scope=getattr(retr, "time_scope", None),
                derivation=symbolic_derivation,
            )
            s3_cfg = {"variant": s3_var}
            s3_cfg["views"] = s3_view_tup
            s3_renderer = getattr(self, "renderer", None) or MemoryRenderer(
                render_mode=getattr(self, "render_mode", "hybrid_grounded")
            )
            s3_s1h = (
                {"query": query_text}
                if lever_value(getattr(self, "levers", None), "S1H") is not None
                else None
            )
            s3_preview = s3_renderer.render_stream1(
                selected_branches=entropy_dec.selected_branches,
                symbolic_derivation=symbolic_derivation,
                nodes_by_cid=all_nodes,
                time_scope=getattr(retr, "time_scope", None),
                s1h=s3_s1h,
                s3=s3_cfg,
                **({"control_mode": getattr(self, "stream1_control_mode", STREAM1_CONTROL_NONE),
                    "all_edges": all_edges, "query": query_text}
                   if getattr(self, "stream1_control_mode", STREAM1_CONTROL_NONE) != STREAM1_CONTROL_NONE
                   else {}),
            )
            s3_empty = not bool(s3_preview.strip())
            s3_rendered = s3_rendered_views(s3_view_tup, symbolic_derivation)
            s3_cert_vals = certified_values(s3_rendered)
            s3_trace = {"variant": s3_var}
            s3_trace["views"] = [asdict(v) for v in s3_view_tup]
            s3_trace["n_certified"] = len(s3_cert_vals)
            s3_trace["authority_values"] = list(s3_cert_vals)
            s3_trace["stream1_rendered"] = not s3_empty

        eff_ablate = bool(getattr(self, "ablate_stream1", False)) or (s3_var is not None and s3_empty)
        eff_arm_kind = S3_ARM_KIND if (s3_var is not None and not s3_empty) else "dentate"

        # plan08 P8-K (lever P8K; off or Stream 1 ablated = untouched): sentence tokens come out of the evidence budget
        p8k_on = lever_value(getattr(self, "levers", None), "P8K") is not None and not eff_ablate
        p8k_done = False
        p8k_prev: str | None = None
        fit_budget = token_budget
        if p8k_on:
            if s3_var is not None:
                if s3_cert_vals:
                    fit_budget = max(1, token_budget - s3_precedence_cost())
            else:
                from src.verification.p8k import precedence_cost, precedence_values

                if precedence_values(symbolic_derivation):
                    fit_budget = max(1, token_budget - precedence_cost())

        g2d_prefix = str((g2d_retry or {}).get("prefix") or "")
        if g2d_prefix:  # plan08 §2d: the current-value line is part of the evidence, so it comes out of the budget
            fit_budget = max(1, fit_budget - TokenBudgeter.count_tokens(g2d_prefix) - 2)

        # Step 5: Coverage-Greedy Passage Selection Under Token Budget B (Task 4.3)
        t_sel0 = time.perf_counter()
        budget_info: dict[str, Any] = {}
        top_k_s1h: dict[str, Any] = {}
        _s3_tok = (
            _S3_CALL_CTX.set((s3_cfg if (s3_cfg is not None and not s3_empty) else None, eff_ablate))
            if s3_var is not None
            else None
        )
        try:
            if budgeted:
                budget_info = await _capped_thread(self._budgeted_evidence, retr, fit_budget)  # CPU-bound: off the loop
                selected_pids = list(budget_info["pids"])
                selection_order_pids = list(selected_pids)
                top_passages = list(budget_info["texts"])
                golden_recall_at_b = self._golden_recall(top_passages, supporting_facts, gold_triples)
                planning_cue = ""
                if plan_spec is not None and bool(plan_spec):
                    planning_cue = "\nOutput ONLY the plan: the actions separated by a semicolon followed by a space, worded exactly like the actions of the example plan."
                g2d_block = f"\n{g2d_prefix}" if g2d_prefix else ""
                q_line = format_question_line(query_text.strip(), getattr(retr, "question_date", ""))
                prompt_text = f"{budget_info['evidence']}{g2d_block}\n\n{q_line}{planning_cue}\n\nAnswer:"
            else:
                selected_pids, selection_order_pids, top_passages, golden_recall_at_b, prompt_text = await _capped_thread(
                    self._top_k_prompt, retr, fit_budget, supporting_facts, gold_triples,
                    **({"s1h_out": top_k_s1h} if lever_value(getattr(self, "levers", None), "S1H") is not None else {}),
                )
        finally:
            if _s3_tok is not None:
                _S3_CALL_CTX.reset(_s3_tok)
        retrieval_ms = max(0.001, retr.retrieval_ms + (time.perf_counter() - t_sel0) * 1000.0)

        # plan08 P8-K (lever P8K, off = untouched): the precedence sentence goes in after the budget fit
        p8k: dict[str, Any] | None = None
        if p8k_on:
            from src.verification.p8k import p8k_trace, with_precedence

            if s3_var is not None:
                prompt_text, _added = with_precedence(prompt_text, symbolic_derivation, certified=s3_cert_vals)
            else:
                prompt_text, _added = with_precedence(prompt_text, symbolic_derivation)
            p8k = p8k_trace(_added)

        s1h_final: dict[str, Any] | None = None  # plan08 S1-H: lever_trace["S1H"] = derivation + renderer counts
        if lever_value(getattr(self, "levers", None), "S1H") is not None:
            from src.pipeline.memory_renderer import s1h_new_trace

            s1h_final = s1h_new_trace()
            for part in ((getattr(retr, "lever_trace", None) or {}).get("S1H"), budget_info.get("s1h_trace") or top_k_s1h):
                for k, v in (part or {}).items():
                    s1h_final[k] = s1h_final.get(k, 0) + int(v)

        # Step 6: Reader LLM Decoding (Round 0)
        round_count = 0
        raw_draft = ""
        current_answer = ""
        thinking_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        thinking_truncated = False
        reader_comps: list[Any] = []

        t_reader0 = time.perf_counter()
        # Determine thinking budget and max_tokens (Task 6.1 & 6.2)
        eff_adaptive = self.adaptive_thinking if adaptive_thinking is None else adaptive_thinking
        eff_thinking_budget = self.thinking_budget if thinking_budget is None else thinking_budget
        eff_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        eff_reasoning_directive = self.reasoning_directive if reasoning_directive is None else reasoning_directive
        eff_disable_thinking = self.disable_thinking if disable_thinking is not None else (
            eff_thinking_budget == 0 or eff_thinking_budget == "0"
        )

        if eff_adaptive or eff_thinking_budget in (-1, "adaptive"):
            tier_info = select_thinking_budget_tier(
                query_text=query_text,
                task_type=task_type,
                symbolic_derivation=symbolic_derivation,
                retrieved_paths=ppr_res.paths,
                edges=all_edges,
                plan_spec=plan_spec,
            )
            eff_thinking_budget = tier_info.thinking_budget
            if eff_max_tokens is None:
                eff_max_tokens = tier_info.max_tokens
            if eff_reasoning_directive is None:
                eff_reasoning_directive = tier_info.reasoning_directive
            eff_disable_thinking = False
        elif eff_max_tokens is None:
            tb_val = int(eff_thinking_budget) if isinstance(eff_thinking_budget, (int, str)) and str(eff_thinking_budget).isdigit() else 0
            if tb_val <= 0:
                eff_max_tokens = 384
            else:
                eff_max_tokens = tb_val + 384

        tb_int = int(eff_thinking_budget) if isinstance(eff_thinking_budget, (int, str)) and str(eff_thinking_budget).isdigit() else 0

        eff_require_cache = bool(getattr(self, "require_cache", False)) if require_cache is None else bool(require_cache)
        if self.client is not None and self.client.is_healthy:
            comp, current_answer, _schema = await reader_turn(
                self.client, prompt_text, eff_arm_kind, self.prompt_style, task_type,
                tb_int, eff_reasoning_directive, eff_max_tokens, self.reasoning_config,
                disable_thinking=eff_disable_thinking,
            )
            reader_comps.append(comp)
            raw_draft = comp.content
            thinking_text = comp.thinking_text or ""
            prompt_tokens = comp.prompt_tokens
            completion_tokens = comp.completion_tokens
            thinking_tokens = comp.thinking_tokens
            thinking_truncated = comp.thinking_truncated
        elif eff_require_cache:
            reason = "client is None" if self.client is None else "Reader health check failed"
            raise ReaderBypassError(
                f"[dentate] Reader unavailable under require_cache=True ({reason}); refusing offline answer derivation"
            )
        else:
            # Offline deterministic derivation fallback
            raw_draft, current_answer = self._derive_offline_answer(
                query_text=query_text,
                symbolic_derivation=symbolic_derivation,
                top_passages=top_passages,
                plan_spec=plan_spec,
            )
        reader_ms = max(0.001, (time.perf_counter() - t_reader0) * 1000.0)

        # Step 7: In-Loop Modulo Verification & Constructive Back-Prompting (Stage 5B)
        verdict = CriticVerdict(passed=True, critic_name="none")
        critic_round_verdicts: list[dict[str, Any]] = []

        # The routed critics run when the router or a plan asks for them; the superseded-answer check reads only the
        # memory's interval data and runs on every query (plan07 S6), so it is not behind the routing trigger.
        _full_verify = bool(entropy_dec.trigger_modulo_verification or plan_spec is not None)

        p8ja = None  # plan08 P8-J(a) (lever P8JA, off = untouched): ordering confidence before superseded / timeline critiques
        if lever_value(getattr(self, "levers", None), "P8JA") is not None:
            from src.verification.p8ja import p8ja_new_trace

            p8ja = p8ja_new_trace()

        def _verify_sync(answer: str) -> CriticVerdict:
            ts_kw = {"time_scope": retr.time_scope} if getattr(retr, "time_scope", None) is not None else {}
            if p8ja is not None:
                ts_kw.update(p8ja_trace=p8ja, p8ja_prov=all_prov)
            if _full_verify:
                return self.modulo_bank.verify_candidate(
                    query_text=query_text,
                    candidate_answer=answer,
                    edges=all_edges,
                    nodes_by_cid=all_nodes,
                    unary_attributes=all_attrs,
                    plan_spec=plan_spec,
                    active_critic_types=entropy_dec.active_critic_types,
                    **ts_kw,
                )
            return self.modulo_bank.verify_superseded(query_text, answer, all_edges, all_nodes, **ts_kw)

        def _verify_locked(answer: str) -> CriticVerdict:
            with _VERIFY_LOCK:
                return _verify_sync(answer)

        async def _verify(answer: str) -> CriticVerdict:  # CPU work off the loop; the repair loop's LLM awaits stay on it
            nonlocal p8k_done
            v = await _capped_thread(_verify_locked, answer)
            # plan08 P8-K: at most one consistency back-prompt, only when a repair round is left (a passing base
            # verdict is never replaced otherwise)
            if (p8k_on and v.passed and not p8k_done and round_count < self.max_modulo_rounds
                    and self.client is not None and self.client.is_healthy):
                if s3_var is not None:
                    cv = self.modulo_bank.verify_consistency(answer, symbolic_derivation, query_text, certified=s3_cert_vals)
                else:
                    cv = self.modulo_bank.verify_consistency(answer, symbolic_derivation, query_text)
                if not cv.passed:
                    p8k_done = True
                    v = cv
            critic_round_verdicts.append({
                "critic": v.critic_name,
                "passed": v.passed,
                "critique": v.constructive_backprompt,
            })
            return v

        if self.enable_modulo and getattr(self, "critic_loop", True) and g2d_retry is None:
            t_loop_crit0 = time.perf_counter()
            verdict = await _verify(current_answer)
            critic_ms += (time.perf_counter() - t_loop_crit0) * 1000.0

            # In-Loop Repair Loop (K <= max_modulo_rounds)
            while not verdict.passed and round_count < self.max_modulo_rounds and self.client is not None and self.client.is_healthy:
                round_count += 1
                if p8k is not None and verdict.critic_name == "p8k_consistency":
                    p8k["critic_fired"] += 1
                    p8k_prev = current_answer
                logger.info(
                    "[MODULO_REPAIR] Round %d: Critic '%s' rejected draft '%s'. Back-prompting Reader LLM.",
                    round_count,
                    verdict.critic_name,
                    current_answer,
                )

                # G9: under a schema contract the back-prompt asks for the same JSON object (scored on
                # `final_answer` only); the legacy `FINAL_ANSWER:` cue is used only without a schema.
                _repair_schema = resolve_reasoning_schema(self.reasoning_config, _reader_model_of(self.client))
                if _repair_schema is not None and _repair_schema.json_schema is not None:
                    _repair_cue = (
                        "Please resolve this critique, correct any arithmetic, logical, or temporal errors, "
                        "and respond with the required JSON object again, with your revised answer in `final_answer`."
                    )
                else:
                    _repair_cue = (
                        "Please resolve this critique, correct any arithmetic, logical, or temporal errors, "
                        "and output your revised final answer:\nFINAL_ANSWER:"
                    )
                repair_prompt = (
                    f"{prompt_text}\n\n"
                    f"Previous Candidate Draft:\n{raw_draft}\n\n"
                    f"Deterministic Verification Critique:\n{verdict.constructive_backprompt}\n\n"
                    f"{_repair_cue}"
                )

                t_rep_read = time.perf_counter()
                repair_comp, current_answer, _schema = await reader_turn(
                    self.client, repair_prompt, eff_arm_kind, self.prompt_style, task_type,
                    tb_int, eff_reasoning_directive, eff_max_tokens, self.reasoning_config,
                    disable_thinking=eff_disable_thinking,
                )
                reader_comps.append(repair_comp)
                reader_ms += (time.perf_counter() - t_rep_read) * 1000.0
                completion_tokens += repair_comp.completion_tokens
                if repair_comp.thinking_tokens > 0:
                    thinking_tokens += repair_comp.thinking_tokens
                if repair_comp.thinking_truncated:
                    thinking_truncated = True

                raw_draft = repair_comp.content
                if repair_comp.thinking_text:
                    thinking_text = repair_comp.thinking_text

                # Re-verify revised candidate
                t_rep_crit = time.perf_counter()
                verdict = await _verify(current_answer)
                critic_ms += (time.perf_counter() - t_rep_crit) * 1000.0

        if p8k is not None and p8k_prev is not None:  # the final answer against the one before the P8-K round
            p8k["answer_changed"] = int(normalize_answer(current_answer) != normalize_answer(p8k_prev))

        arv_meta: dict[str, Any] = {}  # plan09 ARV (lever ARV, off = no key): runs after the final answer is fixed
        if lever_value(getattr(self, "levers", None), "ARV") is not None:
            _arv_inc = bool(budget_info.get("incomplete_scope", False)) if budgeted else False
            arv_meta = await _capped_thread(
                self._arv_trace, retr, current_answer, raw_draft, incomplete_scope=_arv_inc
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0 + (retr.prep_ms if budgeted else 0.0)

        if not thinking_tokens and thinking_text:
            thinking_tokens = await _capped_thread(self._approx_or_exact_tokens, thinking_text, min_one=False)

        from src.core.reader_tokenizer import reader_admission_mode

        _last_comp = reader_comps[-1] if reader_comps else None
        _exact_adm_meta: dict[str, Any] = {
            "admission_mode": getattr(_last_comp, "admission_mode", None)
            or reader_admission_mode(self.client),
        }
        if _exact_adm_meta["admission_mode"] == "overflow_retry":
            _exact_adm_meta["admission_retries"] = sum(int(getattr(c, "admission_retries", 0) or 0) for c in reader_comps)
            _exact_adm_meta["admission_cuts"] = [
                cut for c in reader_comps for cut in (getattr(c, "admission_cuts", None) or [])
            ]
            _exact_adm_meta["prompt_tokens_server"] = int(getattr(_last_comp, "prompt_tokens", 0) or 0)
        if getattr(_last_comp, "prompt_tokens_exact", None) is not None:
            _exact_adm_meta["prompt_tokens_exact"] = _last_comp.prompt_tokens_exact
        if getattr(_last_comp, "chat_template_source", ""):
            _exact_adm_meta["chat_template_source"] = _last_comp.chat_template_source

        return DentateQueryResponse(
            answer=current_answer,
            raw_draft=raw_draft,
            num_modulo_rounds=round_count,
            modulo_verdict=verdict,
            retrieved_paths=ppr_res.paths,
            retrieved_passages=top_passages,
            entropy_decision=entropy_dec,
            symbolic_derivation=symbolic_derivation,
            latency_ms=latency_ms,
            nodes_by_cid=all_nodes,
            metadata={
                "task_type": task_type,
                "routing_mode": entropy_dec.routing_mode,
                "normalized_entropy": entropy_dec.normalized_entropy,
                "thinking_text": thinking_text,
                "thinking_tokens": thinking_tokens,
                "thinking_truncated": thinking_truncated,
                "thinking_budget": eff_thinking_budget,
                "max_tokens": eff_max_tokens,
                "reasoning_directive": eff_reasoning_directive,
                "ingestion_ms": ingestion_ms,
                "retrieval_ms": retrieval_ms,
                "critic_ms": critic_ms,
                "reader_ms": reader_ms,
                "cache_hit": cache_hit,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **_exact_adm_meta,
                **telemetry_from_completions(reader_comps),
                "golden_recall_at_b": golden_recall_at_b,
                "token_budget": token_budget,
                "ranking_texts": [passage_info[pid]["text"] for pid in selection_order_pids],
                "ranking_positions": list(selection_order_pids),
                "n_chunks_total": len(passage_info),
                "routing_mode_used": entropy_dec.routing_mode,
                "critic_round_verdicts": critic_round_verdicts,
                **({"critic_loop_skipped": True} if not getattr(self, "critic_loop", True) else {}),
                **({"p8k_trace": p8k} if p8k is not None else {}),
                **({"s3_trace": s3_trace} if s3_trace is not None else {}),
                **({"s1h_trace": s1h_final} if s1h_final is not None else {}),
                **({"p8ja_trace": p8ja} if p8ja is not None else {}),
                **arv_meta,
                **(  # plan08 §2d: the evidence block the Reader saw (the gate's grounding check); absent with the levers off
                    {"g2d_evidence": budget_info["evidence"]}
                    if budgeted and (lever_value(getattr(self, "levers", None), "G2D") is not None
                                     or lever_value(getattr(self, "levers", None), "G2D_RANDOM") is not None)
                    else {}
                ),
                **(
                    {
                        "packed_token_count": budget_info["packed_token_count"],
                        "stream1_tokens": budget_info["stream1_tokens"],
                        "packed_pids": list(budget_info["pids"]),
                        "packed_texts": list(budget_info["texts"]),
                        "packed_exhausted": budget_info["exhausted"],
                        "packed_content_hash": budget_info["content_hash"],
                        "reserved_stream1_tokens": budget_info["reserved_stream1_tokens"],
                        **(
                            {
                                "pack_whole_unit": True,
                                "whole_units_expanded": budget_info["whole_units_expanded"],
                                "whole_units_deduped": budget_info["whole_units_deduped"],
                            }
                            if budget_info.get("pack_whole_unit")
                            else {}
                        ),
                    }
                    if budgeted else {}
                ),
            },
        )

    def select_passages_budgeted_coverage(
        self,
        passages: list[str],
        scores: list[float],
        query_text: str,
        hyperpaths: Sequence[HyperPath] = (),
        token_budget: int = 4096,
        reserved_stream1_tokens: int = 600,
    ) -> tuple[list[str], list[int]]:
        """Phase A Set Cover over U(q) + Phase B Score Fill up to token budget B (Task 4.3)."""
        q_tokens = {w for w in re.findall(r"\b\w{3,}\b", query_text.lower()) if w not in QUERY_STOPWORDS}
        bridge_units: set[str] = set()
        for p in hyperpaths:
            for c in getattr(p, "bridge_entity_cids", ()):
                bridge_units.add(str(c).lower())

        coverage_units = q_tokens | bridge_units
        effective_passage_budget = max(20, token_budget - reserved_stream1_tokens)

        passage_info: list[dict[str, Any]] = []
        for idx, (txt, score) in enumerate(zip(passages, scores)):
            txt_lower = txt.lower()
            approx_tok = self._approx_or_exact_tokens(txt, min_one=True)
            cov = {u for u in coverage_units if u in txt_lower}
            passage_info.append({
                "idx": idx,
                "text": txt,
                "tokens": approx_tok,
                "cov": cov,
                "score": score,
            })

        selected_indices: list[int] = []
        covered_units: set[str] = set()
        used_tokens = 0
        unselected = list(range(len(passage_info)))

        # Phase A: Max-Coverage Set Cover over U(q)
        while unselected and (coverage_units - covered_units):
            best_idx = None
            best_gain = 0
            best_score = -1e9
            for idx in unselected:
                info = passage_info[idx]
                gain = len(info["cov"] - covered_units)
                if gain > best_gain or (gain == best_gain and gain > 0 and info["score"] > best_score):
                    if used_tokens + info["tokens"] <= effective_passage_budget or not selected_indices:
                        best_gain = gain
                        best_score = info["score"]
                        best_idx = idx
            if best_idx is None or best_gain == 0:
                break
            selected_indices.append(best_idx)
            unselected.remove(best_idx)
            covered_units.update(passage_info[best_idx]["cov"])
            used_tokens += passage_info[best_idx]["tokens"]

        # Phase B: Score Fill to budget B
        rem_ranked = sorted([(idx, passage_info[idx]["score"]) for idx in unselected], key=lambda x: x[1], reverse=True)
        for idx, _ in rem_ranked:
            info = passage_info[idx]
            if used_tokens + info["tokens"] <= effective_passage_budget or not selected_indices:
                selected_indices.append(idx)
                unselected.remove(idx)
                used_tokens += info["tokens"]
            elif used_tokens >= effective_passage_budget:
                break

        if not selected_indices and passages:
            selected_indices = [0]

        selected_indices.sort()
        selected_passages = [passages[i] for i in selected_indices]
        return selected_passages, selected_indices

    def _tt_state(self, retr: DentateRetrieval) -> dict[str, Any] | None:
        """plan09 S.2: the renderer's TT input ``{"t_tx": edge_id -> epoch day}`` (``None`` = lever off: kwarg not passed)."""
        if lever_value(getattr(self, "levers", None), "TT") is None:
            return None
        return {"t_tx": getattr(retr, "tx_days", None) or {}}

    @staticmethod
    def _tt_record(retr: DentateRetrieval, tt_state: dict[str, Any] | None) -> None:
        """Copy the last render's TT counters to ``lever_trace["TT"]`` (last render wins)."""
        if tt_state is not None and tt_state.get("trace") is not None:
            retr.lever_trace["TT"] = dict(tt_state["trace"])

    def _dual_stream_blocks(
        self,
        symbolic_derivation: str,
        selected_branches: list[CandidateHyperPathBranch],
        top_passages: list[str],
        chunk_id_to_passage_idx: dict[int, int] | None = None,
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        time_scope: TimeScope | None = None,
        s1h: dict[str, Any] | None = None,
        tt: dict[str, Any] | None = None,
        s3: dict[str, Any] | None = None,
        ablate_override: bool | None = None,
        all_edges: Sequence[HyperEdgeRecord] | None = None,
        query: str = "",
    ) -> tuple[str, str]:
        """Render Stream 1 (symbolic state + HyperPaths) and Stream 2 (verbatim passages) as text blocks.
        With ``ablate_stream1`` Stream 1 is not rendered (``""``); ``_compose_evidence`` then drops its banner.
        ``s1h`` (plan08 S1-H, ``None`` = off): the renderer's hygiene state ``{"query": ...}`` (counts come back in it)."""
        # Stream 1: Rendered via MemoryRenderer (DV-MH #4)
        no_s1 = bool(getattr(self, "ablate_stream1", False)) if ablate_override is None else bool(ablate_override)
        if no_s1:
            stream1_text = ""
        else:
            renderer = getattr(self, "renderer", None) or MemoryRenderer(render_mode=getattr(self, "render_mode", "hybrid_grounded"))
            ctrl_mode = getattr(self, "stream1_control_mode", STREAM1_CONTROL_NONE)
            eff_deriv = "" if ctrl_mode != STREAM1_CONTROL_NONE else symbolic_derivation
            stream1_text = renderer.render_stream1(
                selected_branches=selected_branches,
                symbolic_derivation=eff_deriv,
                nodes_by_cid=nodes_by_cid,
                chunk_id_to_passage_idx=chunk_id_to_passage_idx,
                **({"time_scope": time_scope} if time_scope is not None else {}),
                **({"s1h": s1h} if s1h is not None else {}),
                **({"tt": tt} if tt is not None else {}),
                **({"s3": s3} if s3 is not None else {}),
                **({"control_mode": ctrl_mode, "all_edges": all_edges, "query": query}
                   if ctrl_mode != STREAM1_CONTROL_NONE else {}),
            )

        # Stream 2: Verbatim source passages (zero silent passage truncation, Guardrail 11)
        stream2_parts: list[str] = []
        for i, p_txt in enumerate(top_passages):
            p_clean = p_txt.strip()
            # Guardrail 11: verify zero silent passage clipping
            if len(p_clean) > 32000:
                TruncationMonitor.record_error(
                    kind=TruncationMonitor.RETRIEVED_PASSAGE_CLIPPED,
                    details=f"Retrieved passage exceeds safety threshold: {len(p_clean)} chars",
                    arm_id="dentate",
                )
            stream2_parts.append(f"[Passage {i+1}] {p_clean}")
        stream2_text = "\n\n".join(stream2_parts) if stream2_parts else "[No passages available]"
        return stream1_text, stream2_text

    @staticmethod
    def _dual_stream_evidence(stream1_text: str, stream2_text: str) -> str:
        return (
            f"[STREAM 1: VERIFIED SYMBOLIC DERIVATIONS & KNOWLEDGE GRAPH TRAVERSAL]\n"
            f"{stream1_text}\n\n"
            f"[STREAM 2: SOURCE PASSAGES]\n"
            f"{stream2_text}"
        )

    def _compose_evidence(
        self,
        stream1_text: str,
        stream2_text: str,
        *,
        s3_active: bool = False,
        ablate_override: bool | None = None,
    ) -> str:
        """The evidence block: both streams, or Stream 2 alone (no ``[STREAM 1 ...]`` banner) under ``ablate_stream1``."""
        no_s1 = bool(getattr(self, "ablate_stream1", False)) if ablate_override is None else bool(ablate_override)
        if no_s1:
            return f"[STREAM 2: SOURCE PASSAGES]\n{stream2_text}"
        if s3_active:
            from src.verification.p8k import S3_STREAM1_BANNER

            return (
                f"{S3_STREAM1_BANNER}\n"
                f"{stream1_text}\n\n"
                f"[STREAM 2: SOURCE PASSAGES]\n"
                f"{stream2_text}"
            )
        return self._dual_stream_evidence(stream1_text, stream2_text)

    def _assemble_dual_stream_prompt(
        self,
        query_text: str,
        symbolic_derivation: str,
        selected_branches: list[CandidateHyperPathBranch],
        top_passages: list[str],
        plan_spec: dict[str, Any] | None = None,
        chunk_id_to_passage_idx: dict[int, int] | None = None,
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        time_scope: TimeScope | None = None,
        s1h: dict[str, Any] | bool = False,
        question_date: str = "",
        tt: dict[str, Any] | None = None,
        s3: dict[str, Any] | None = None,
        ablate_override: bool | None = None,
        all_edges: Sequence[HyperEdgeRecord] | None = None,
    ) -> str:
        """Assemble Stream 1 (Symbolic state + HyperPaths) and Stream 2 (Verbatim passages)."""
        stream1_text, stream2_text = self._dual_stream_blocks(
            symbolic_derivation, selected_branches, top_passages, chunk_id_to_passage_idx, nodes_by_cid, time_scope,
            all_edges=all_edges, query=query_text,
            **({"s1h": s1h if isinstance(s1h, dict) else {"query": query_text}} if s1h else {}),
            **({"tt": tt} if tt is not None else {}),
            **({"s3": s3} if s3 is not None else {}),
            **({"ablate_override": ablate_override} if ablate_override is not None else {}),
        )

        planning_cue = ""
        if plan_spec is not None and bool(plan_spec):
            planning_cue = "\nOutput ONLY the plan: the actions separated by a semicolon followed by a space, worded exactly like the actions of the example plan."

        q_line = format_question_line(query_text.strip(), question_date)
        prompt_str = (
            f"{self._compose_evidence(stream1_text, stream2_text, s3_active=(s3 is not None), ablate_override=ablate_override)}\n\n"
            f"{q_line}{planning_cue}\n\n"
            f"Answer:"
        )

        from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

        client = getattr(self, "client", None)
        rt = active_reader_tokenizer(client) if exact_admission_enabled(client) else None
        if rt is not None:
            est_tokens = rt.count_tokens(prompt_str)
            limit = int(getattr(getattr(client, "admission", None), "capacity_tokens", 0) or 16384)
            if est_tokens > limit:
                TruncationMonitor.record_error(
                    kind=TruncationMonitor.LMSTUDIO_CONTEXT_OVERFLOW,
                    details=f"Dentate assembled prompt exceeds {limit} context: {est_tokens} exact tokens",
                    arm_id="dentate",
                )
        else:
            est_tokens = len(prompt_str) // 4
            if est_tokens > 16384:
                TruncationMonitor.record_error(
                    kind=TruncationMonitor.LMSTUDIO_CONTEXT_OVERFLOW,
                    details=f"Dentate assembled prompt exceeds 16K context: ~{est_tokens} tokens",
                    arm_id="dentate",
                )

        return prompt_str

    def _derive_offline_answer(
        self,
        query_text: str,
        symbolic_derivation: str,
        top_passages: list[str],
        plan_spec: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Offline deterministic answer extraction when LM Studio is not active."""
        # Check ledger derivation
        m_bal = re.search(r"= Verified Final Balance:\s*([-+]?\d[\d.,]*\s*[A-Za-z]*)", symbolic_derivation)
        if m_bal:
            ans = m_bal.group(1).strip()
            return f"FINAL_ANSWER: {ans}", ans

        # Check Horn logic derivation
        m_horn = re.search(r"Evaluated Ground Truth:\s*(TRUE|FALSE|UNKNOWN)", symbolic_derivation)
        if m_horn:
            ans = m_horn.group(1).lower()
            return f"FINAL_ANSWER: {ans}", ans

        # Check temporal active location derivation
        m_loc = re.search(r"Verified (?:Current Active|Time-Scoped) State:\s*(.+)", symbolic_derivation)
        if m_loc is None and "CHAIN LIST]" in symbolic_derivation:  # plan08 P8-M4 (only emitted with the lever on)
            m_loc = re.search(r"Verified List Answer:\s*(.+)", symbolic_derivation)
        if m_loc:
            ans = m_loc.group(1).strip()
            return f"FINAL_ANSWER: {ans}", ans

        # Fallback to top passage snippet
        if top_passages:
            p = top_passages[0].strip()
            # Try to grab a concise entity or first sentence
            first_sent = p.split(".")[0].strip()
            return f"FINAL_ANSWER: {first_sent}", first_sent

        return "FINAL_ANSWER: unknown", "unknown"
