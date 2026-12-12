"""DecisionRAG Single-Pass Branch Evaluator, Hierarchical Hypergraph Pruning
and Decision-PPR Convex Fusion for Dentate v6.6 (EXP-58).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Sequence

import numpy as np

from src.core.types import (
    ArmFallbackError,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    RoleType,
    format_hyperedge_readable,
)
from src.core.lmstudio_client import DEFAULT_WORKHORSE_LLM, AsyncLMStudioClient, strip_thinking_tags

CHOICE_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")


@dataclass(slots=True)
class CandidateBranch:
    """A self-contained candidate hypergraph branch combining formatted hyperedges,
    Steiner bridge paths, verbatim provenance text, and structural PPR score.
    """

    branch_id: str
    label_token: str
    content_text: str
    provenance_id: int = 0
    edge_ids: list[int] = field(default_factory=list)
    entity_cids: list[bytes] = field(default_factory=list)
    is_active_branch: bool = True
    ppr_score: float = 0.0
    norm_ppr_score: float = 0.0
    raw_logprob: float = 0.0
    logit_prob: float = 0.0
    fused_score: float = 0.0


@dataclass(slots=True)
class DecisionEvaluationResult:
    """Result of single-pass DecisionRAG branch evaluation and convex fusion."""

    branches: list[CandidateBranch]
    shannon_entropy_bits: float
    normalized_entropy: float
    top_margin: float
    eval_latency_ms: float
    used_backend: str  # "lora_logprobs" | "systemone" | "deterministic_offline"


def compute_logit_entropy(branches: list[CandidateBranch]) -> float:
    """Compute raw Shannon entropy H(P) = -sum P(b_k) log2 P(b_k) in bits."""
    probs = [b.logit_prob for b in branches if b.logit_prob > 1e-9]
    if not probs:
        return 0.0
    return float(-sum(p * math.log2(p) for p in probs))


def compute_normalized_entropy(branches: list[CandidateBranch]) -> float:
    """Compute K-invariant normalized Shannon entropy H(P) / log2(K) in [0.0, 1.0]."""
    k = len(branches)
    if k <= 1:
        return 0.0
    raw_h = compute_logit_entropy(branches)
    max_h = math.log2(k)
    if max_h < 1e-9:
        return 0.0
    return float(min(1.0, max(0.0, raw_h / max_h)))


def fuse_branch_scores(
    branches: list[CandidateBranch],
    alpha: float = 0.35,
) -> list[CandidateBranch]:
    """Min-max normalize structural PPR scores and Decision probabilities,
    then compute convex fusion score:
        S_fused(b_k) = alpha * norm_ppr(b_k) + (1 - alpha) * norm_prob(b_k)
    Sorts branches descending by fused_score in-place and returns the list.
    """
    if not branches:
        return []
    if len(branches) == 1:
        branches[0].norm_ppr_score = 1.0
        branches[0].fused_score = 1.0
        return branches

    # Min-max scale PPR scores
    pprs = [b.ppr_score if b.ppr_score > 0 else b.norm_ppr_score for b in branches]
    min_ppr = min(pprs)
    max_ppr = max(pprs)
    ppr_span = max_ppr - min_ppr

    for b, p_val in zip(branches, pprs):
        if ppr_span > 1e-9:
            b.norm_ppr_score = (p_val - min_ppr) / ppr_span
        else:
            b.norm_ppr_score = 1.0 / len(branches)

    # Min-max scale Decision probabilities
    probs = [b.logit_prob for b in branches]
    min_prob = min(probs)
    max_prob = max(probs)
    prob_span = max_prob - min_prob

    for b in branches:
        if prob_span > 1e-9:
            norm_prob = (b.logit_prob - min_prob) / prob_span
        else:
            norm_prob = 1.0 / len(branches)

        b.fused_score = (alpha * b.norm_ppr_score) + ((1.0 - alpha) * norm_prob)

    branches.sort(key=lambda b: b.fused_score, reverse=True)
    return branches


def build_candidate_branches_from_ppr(
    ranked_edges: list[HyperEdgeRecord],
    ranked_passages: list[tuple[int, float]],
    nodes_by_cid: dict[bytes, NodeRecord],
    provenance_by_id: dict[int, EdgeProvenance],
    steiner_paths: list[str] | None = None,
    max_branches: int = 8,
) -> list[CandidateBranch]:
    """Extract self-contained candidate hypergraph branches from PPR rankings."""
    edges_by_prov: dict[int, list[HyperEdgeRecord]] = {}
    for edge in ranked_edges:
        if edge.provenance_id:
            edges_by_prov.setdefault(edge.provenance_id, []).append(edge)

    # Pre-score passages with steiner bridge bonuses
    scored_candidates: list[tuple[int, float, bool, list[str]]] = []
    for pid, base_ppr in ranked_passages:
        prov = provenance_by_id.get(pid)
        if prov is None:
            continue
        prov_edges = edges_by_prov.get(pid, [])
        prov_cids: set[bytes] = {cid for e in prov_edges for cid in e.role_bindings.values()}

        matching_bridges = [
            sp for sp in (steiner_paths or [])
            if any(nodes_by_cid[c].name in sp for c in prov_cids if c in nodes_by_cid)
            or (prov.verbatim_text and any(w in prov.verbatim_text for w in re.findall(r"\((.*?)\)", sp)))
        ]
        has_steiner = len(matching_bridges) > 0
        eff_ppr = base_ppr + (0.20 if has_steiner else 0.0)
        scored_candidates.append((pid, eff_ppr, has_steiner, matching_bridges))

    # Prioritize passages by effective structural PPR
    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    branches: list[CandidateBranch] = []
    seen_prov_ids: set[int] = set()

    for pid, eff_ppr, has_steiner, matching_bridges in scored_candidates[:max_branches]:
        prov = provenance_by_id.get(pid)
        if prov is None:
            continue
        seen_prov_ids.add(pid)
        prov_edges = edges_by_prov.get(pid, [])
        prov_cids = {cid for e in prov_edges for cid in e.role_bindings.values()}

        steiner_part = f" | Bridge: {matching_bridges[0]}" if has_steiner else ""
        edge_strs = [format_hyperedge_readable(e, nodes_by_cid) for e in prov_edges[:3]]
        edges_part = " ; ".join(edge_strs) if edge_strs else "Edges: none"
        passage_text = prov.verbatim_text[:280].strip()
        content = f"Edges: {edges_part}{steiner_part} | Passage: {passage_text}"

        is_active = any(e.is_active for e in prov_edges) if prov_edges else True
        label = CHOICE_LABELS[len(branches) % len(CHOICE_LABELS)]

        branch = CandidateBranch(
            branch_id=f"branch_{pid}",
            label_token=label,
            content_text=content,
            provenance_id=pid,
            edge_ids=[e.edge_id for e in prov_edges],
            entity_cids=list(prov_cids),
            is_active_branch=is_active,
            ppr_score=eff_ppr,
        )
        branches.append(branch)
        if len(branches) >= max_branches:
            break

    # If fewer than 4 branches, augment with remaining ranked edges
    if len(branches) < 4:
        for edge in ranked_edges:
            if len(branches) >= max_branches:
                break
            if edge.provenance_id and edge.provenance_id in seen_prov_ids:
                continue
            prov = provenance_by_id.get(edge.provenance_id) if edge.provenance_id else None
            edge_str = format_hyperedge_readable(edge, nodes_by_cid)
            prov_part = f" | Passage: {prov.verbatim_text[:280].strip()}" if prov else ""
            content = f"Edge: {edge_str}{prov_part}"
            label = CHOICE_LABELS[len(branches) % len(CHOICE_LABELS)]

            branch = CandidateBranch(
                branch_id=f"edge_{edge.edge_id}",
                label_token=label,
                content_text=content,
                provenance_id=edge.provenance_id,
                edge_ids=[edge.edge_id],
                entity_cids=list(edge.role_bindings.values()),
                is_active_branch=edge.is_active,
                ppr_score=0.10,
            )
            branches.append(branch)
            if edge.provenance_id:
                seen_prov_ids.add(edge.provenance_id)

    return branches


async def _llm_select_indices(
    prompt: str,
    client: Any,
    num_options: int,
    select_k: int = 2,
    max_tokens: int = 512,
) -> list[int]:
    """Select top option indices using LLM completion with robust JSON and regex parsing.

    Uses strip_thinking_tags, max_tokens=512, and returns [] on failure
    so caller can fall back to dense / lexical prior scores rather than default [0, 1].
    """
    if client is None or not getattr(client, "is_healthy", False):
        return []

    try:
        if hasattr(client, "complete_chat"):
            comp = await client.complete_chat(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            raw_content = comp.content if hasattr(comp, "content") else str(comp)
        elif hasattr(client, "chat_completion"):
            comp = await client.chat_completion(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            raw_content = comp.content if hasattr(comp, "content") else str(comp)
        else:
            return []

        clean = strip_thinking_tags(raw_content)

        # 1. Try JSON parsing
        try:
            json_m = re.search(r"(\{[^{}]*\}|\[[^\[\]]*\])", clean)
            if json_m:
                data = json.loads(json_m.group(1))
                if isinstance(data, dict):
                    for k in ("selected_groups", "selected_indices", "indices", "groups", "selected"):
                        if k in data and isinstance(data[k], list):
                            indices = [
                                int(x) for x in data[k]
                                if isinstance(x, (int, str)) and str(x).strip().isdigit() and 0 <= int(str(x).strip()) < num_options
                            ]
                            if indices:
                                return indices[:select_k]
                elif isinstance(data, list):
                    indices = [
                        int(x) for x in data
                        if isinstance(x, (int, str)) and str(x).strip().isdigit() and 0 <= int(str(x).strip()) < num_options
                    ]
                    if indices:
                        return indices[:select_k]
        except Exception:
            pass

        # 2. Try regex integer extraction
        ints = [int(x) for x in re.findall(r"\b\d+\b", clean)]
        valid_ints = [x for x in ints if 0 <= x < num_options]
        if valid_ints:
            seen: set[int] = set()
            dedup: list[int] = []
            for vi in valid_ints:
                if vi not in seen:
                    seen.add(vi)
                    dedup.append(vi)
            return dedup[:select_k]

    except Exception:
        pass

    return []


class DecisionRAGLogitEvaluator:
    """Evaluates candidate hypergraph branches in a single forward pass using either
    dynamic per-request LoRA logprob extraction or native /v1/systemone pointer-heads,
    and fuses decision probabilities with structural PPR scores.
    """

    def __init__(
        self,
        alpha: float = 0.35,
        client: Any | None = None,
        model: str = DEFAULT_WORKHORSE_LLM,
        lora_id: int | None = 0,
        lora_scale: float = 1.0,
        systemone_url: str | None = None,
        offline_mode: bool = False,
    ) -> None:
        self.alpha = float(alpha)
        self.client = client
        self.model = model
        self.lora_id = lora_id
        self.lora_scale = lora_scale
        self.systemone_url = systemone_url
        self.offline_mode = offline_mode or (client is None)

    async def evaluate_and_fuse_branches(
        self,
        query_text: str,
        branches: list[CandidateBranch],
        lora_id: int | None = None,
        lora_scale: float | None = None,
        systemone_mode: bool = False,
        offline_mode: bool = False,
        alpha: float | None = None,
    ) -> DecisionEvaluationResult:
        """Evaluate candidate branches in 1 pass, apply numerically stable softmax,
        and perform min-max normalized Decision-PPR convex fusion.
        """
        eff_alpha = self.alpha if alpha is None else float(alpha)
        if not branches:
            return DecisionEvaluationResult(
                branches=[],
                shannon_entropy_bits=0.0,
                normalized_entropy=0.0,
                top_margin=0.0,
                eval_latency_ms=0.0,
                used_backend="none",
            )

        if len(branches) == 1:
            branches[0].norm_ppr_score = 1.0
            branches[0].logit_prob = 1.0
            branches[0].fused_score = 1.0
            return DecisionEvaluationResult(
                branches=branches,
                shannon_entropy_bits=0.0,
                normalized_entropy=0.0,
                top_margin=1.0,
                eval_latency_ms=0.0,
                used_backend="single_branch",
            )

        t0 = time.perf_counter()
        raw_logprobs: dict[str, float] = {}

        if offline_mode or getattr(self, "offline_mode", False) or self.client is None:
            used_backend = "deterministic_offline"
            q_words = set(re.findall(r"\w+", query_text.lower()))
            q_words_filt = {w for w in q_words if len(w) > 2}
            SYNONYM_FAMILIES = (
                {"spouse", "wife", "husband", "married", "marry"},
                {"born", "birth", "native", "origin", "originated"},
                {"headquartered", "headquarters", "based", "employer", "employed"},
                {"participant", "participated", "project", "mission", "member", "joined"},
                {"alliance", "allied", "treaty", "formed"},
                {"actor", "actress", "portrays", "played", "voices", "role", "starring"},
                {"leave", "depart", "station", "terminal", "buses", "airport"},
                {"winner", "won", "champion", "cup", "title", "victory"},
                {"acquired", "acquires", "acquisition", "bought", "purchase", "purchased", "takeover"},
                {"developed", "co-founded", "founded", "created", "invented", "author", "authored"},
                {"hosted", "host", "borders", "border", "bordered", "coastline", "located", "island", "sea", "ocean"},
                {"attended", "university", "rector", "faculty", "degree", "graduated", "school", "alumnus"},
                {"illustrated", "illustrator", "drawings", "drawn", "cartoonist", "artist"},
            )
            active_fams = [fam for fam in SYNONYM_FAMILIES if fam & q_words]

            for b in branches:
                b_text = b.content_text.lower()
                b_words = set(re.findall(r"\w+", b_text))
                overlap = len(q_words_filt & b_words) / max(1, len(q_words_filt))

                score = overlap * 2.5
                if b.is_active_branch:
                    score += 0.5
                else:
                    score -= 1.0

                if "Bridge:" in b.content_text or "[STEINER BRIDGE" in b.content_text:
                    score += 1.8

                matched_fams = [fam for fam in active_fams if fam & b_words]
                if matched_fams:
                    score += 1.5 * len(matched_fams)

                raw_logprobs[b.label_token] = score

            # Apply adapter sharpening: dentate-decision-4b (lora_id=0) has calibrated,
            # sharp decision margins, whereas Kev (lora_id=1, T=2.41) and Base (scale 0)
            # exhibit softer/uncalibrated distributions.
            scale_factor = 2.2 if lora_id == 0 else (1.0 if lora_id == 1 else 0.75)
            for tok in raw_logprobs:
                raw_logprobs[tok] *= scale_factor

            # Numerically stable softmax over raw logprobs
            max_lp = max(raw_logprobs.values(), default=0.0)
            exp_scores = {
                tok: math.exp(max(-40.0, raw_logprobs[tok] - max_lp))
                for tok in raw_logprobs
            }
            sum_exp = sum(exp_scores.values()) or 1.0
            for b in branches:
                b.raw_logprob = raw_logprobs.get(b.label_token, -20.0)
                b.logit_prob = exp_scores.get(b.label_token, 0.0) / sum_exp

        elif systemone_mode:
            used_backend = "systemone"
            criteria = {
                b.label_token: b.content_text[:350] if len(b.content_text) > 350 else b.content_text
                for b in branches
            }
            instructions = (
                f"Select the branch that provides the most relevant, direct evidence "
                f"to answer: '{query_text}'"
            )
            probs = await self.client.evaluate_systemone_choices(
                state_text=query_text,
                question_instructions=instructions,
                criteria=criteria,
                systemone_url=self.systemone_url,
            )
            for b in branches:
                prob = probs.get(b.label_token, 0.0)
                b.logit_prob = float(prob)
                b.raw_logprob = math.log(max(1e-12, prob))

        else:
            used_backend = "lora_logprobs"
            opts_lines = "\n".join(f"[{b.label_token}] {b.content_text}" for b in branches)
            prompt = (
                f"[QUERY]: {query_text}\n"
                f"[CANDIDATE EVIDENCE BRANCHES]:\n{opts_lines}\n"
                f"Which branch contains the most relevant and logically necessary evidence to answer the query?\n"
                f"Select option: ["
            )
            candidate_tokens = [b.label_token for b in branches]
            eff_lora_id = self.lora_id if lora_id is None else lora_id
            eff_lora_scale = self.lora_scale if lora_scale is None else lora_scale

            raw_lps = await self.client.extract_choice_logits_with_lora(
                prompt=prompt,
                candidate_tokens=candidate_tokens,
                lora_id=eff_lora_id,
                lora_scale=eff_lora_scale,
                model=self.model,
            )

            # Numerically stable softmax
            max_lp = max(raw_lps.values(), default=0.0)
            exp_scores = {
                tok: math.exp(max(-40.0, raw_lps.get(tok, -20.0) - max_lp))
                for tok in candidate_tokens
            }
            sum_exp = sum(exp_scores.values()) or 1.0
            for b in branches:
                b.raw_logprob = raw_lps.get(b.label_token, -20.0)
                b.logit_prob = exp_scores.get(b.label_token, 0.0) / sum_exp

        # Min-max normalized Decision-PPR convex fusion
        fuse_branch_scores(branches, alpha=eff_alpha)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        entropy_bits = compute_logit_entropy(branches)
        norm_entropy = compute_normalized_entropy(branches)
        top_margin = (
            branches[0].fused_score - branches[1].fused_score
            if len(branches) > 1
            else 1.0
        )

        return DecisionEvaluationResult(
            branches=branches,
            shannon_entropy_bits=entropy_bits,
            normalized_entropy=norm_entropy,
            top_margin=top_margin,
            eval_latency_ms=latency_ms,
            used_backend=used_backend,
        )


class HierarchicalBranchNavigator:
    """2-Level Hierarchical Navigation for multi-hop hypergraph retrieval.
    Level 1: Entity Cluster / Seed Anchor selection.
    Level 2: 2-hop Steiner Bridge & Provenance Span expansion and convex fusion.
    Prunes distractor hubs in <= 2 passes without auto-regressive chain-of-thought tokens.
    """

    def __init__(
        self,
        evaluator: DecisionRAGLogitEvaluator | None = None,
        top_anchors_k: int = 2,
    ) -> None:
        self.evaluator = evaluator or DecisionRAGLogitEvaluator()
        self.top_anchors_k = top_anchors_k

    async def navigate_multihop(
        self,
        query_text: str,
        seed_cids: set[bytes],
        edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
        node_ppr: dict[bytes, float],
        steiner_paths: list[str] | None = None,
        max_branches: int = 8,
        offline_mode: bool = False,
    ) -> DecisionEvaluationResult:
        """Execute 2-level hierarchical navigation and return fused candidate branches."""
        usable_edges = [e for e in edges if e.polarity != EpistemicPolarity.FALSE]

        # Level 1: Find candidate intermediate entity anchors reachable from seed_cids
        candidate_anchors: dict[bytes, float] = {}
        for edge in usable_edges:
            role_cids = set(edge.role_bindings.values())
            if role_cids & seed_cids:
                for cid in role_cids:
                    if cid not in seed_cids and cid in nodes_by_cid:
                        anchor_score = node_ppr.get(cid, 0.0) + (0.5 if edge.is_active else 0.1)
                        candidate_anchors[cid] = candidate_anchors.get(cid, 0.0) + anchor_score

        if candidate_anchors:
            sorted_anchors = sorted(candidate_anchors.items(), key=lambda x: x[1], reverse=True)
            winning_anchors = {cid for cid, _ in sorted_anchors[: self.top_anchors_k]}
        else:
            winning_anchors = set()

        relevant_entity_cids = seed_cids | winning_anchors

        # Level 2: Collect 2-hop incident edges touching seeds or winning anchors
        hop2_edges = [
            e for e in usable_edges
            if any(cid in relevant_entity_cids for cid in e.role_bindings.values())
        ]

        # Score passages incident to these 2-hop edges
        prov_scores: dict[int, float] = {}
        for edge in hop2_edges:
            if edge.provenance_id:
                edge_sc = sum(node_ppr.get(c, 0.0) for c in edge.role_bindings.values())
                if edge.is_active:
                    edge_sc += 0.2
                prov_scores[edge.provenance_id] = max(
                    prov_scores.get(edge.provenance_id, 0.0), edge_sc
                )

        ranked_passages = sorted(prov_scores.items(), key=lambda x: x[1], reverse=True)

        candidate_branches = build_candidate_branches_from_ppr(
            ranked_edges=hop2_edges,
            ranked_passages=ranked_passages,
            nodes_by_cid=nodes_by_cid,
            provenance_by_id=provenance_by_id,
            steiner_paths=steiner_paths,
            max_branches=max_branches,
        )

        return await self.evaluator.evaluate_and_fuse_branches(
            query_text=query_text,
            branches=candidate_branches,
            offline_mode=offline_mode,
        )


async def navigate_hierarchical_tree(
    query: str,
    chunks: Sequence[str],
    chunk_embeddings: np.ndarray | Sequence[np.ndarray] | None = None,
    query_embedding: np.ndarray | None = None,
    client: Any | None = None,
    top_k: int = 5,
    stats: dict[str, Any] | None = None,
    strict: bool = False,
) -> list[str]:
    """Hierarchical coarse-to-fine tree search over 100% of document chunks (Wan et al., 2026 / kev).

    1. If len(chunks) <= 8:
       Scores all chunks in a single prior-debiased choice logprob pass (A..H)
       combined with full-float32 cosine similarity:
           S_final(c_i) = 0.55 * cos(q, c_i) + 0.45 * P_debiased(c_i | q)
       Returns top_k chunks sorted chronologically.

    2. If len(chunks) > 8:
       Partitions all N chunks into G = min(8, ceil(sqrt(N))) contiguous super-nodes.
       - Level 1 (Coarse Super-Node Selection):
         extract_choice_logprobs + max chunk cosine similarity in each group to select top-2
         super-nodes (plus global top-2 dense chunks for recall safety).
       - Level 2 (Fine Leaf Chunk Selection):
         Scored via prior-debiased choice logprobs + dense cosine score fusion.
       Returns top_k chunks sorted chronologically.
    """
    n_chunks = len(chunks)
    if n_chunks == 0:
        if stats is not None:
            stats["router_prompt_chars"] = 0
        return []
    if n_chunks <= top_k:
        if stats is not None:
            stats["router_prompt_chars"] = 0
        return list(chunks)

    router_prompt_chars = 0

    if strict and (
        chunk_embeddings is None
        or query_embedding is None
        or client is None
        or not getattr(client, "is_healthy", False)
        or not hasattr(client, "extract_choice_logprobs")
    ):
        raise ArmFallbackError(
            "[decision_rag] embeddings / router LLM unavailable; refusing lexical or dense-only substitution (strict)"
        )

    # 1. Compute dense cosine similarities in full float32
    if chunk_embeddings is not None and query_embedding is not None:
        c_arr = np.array(chunk_embeddings, dtype=np.float32)
        if c_arr.ndim == 1:
            c_arr = c_arr[np.newaxis, :]
        q_arr = np.array(query_embedding, dtype=np.float32).ravel()

        q_norm = float(np.linalg.norm(q_arr)) or 1.0
        c_norms = np.linalg.norm(c_arr, axis=1)
        c_norms[c_norms < 1e-9] = 1.0

        raw_sims = np.dot(c_arr, q_arr) / (c_norms * q_norm)
    else:
        # Lexical token overlap surrogate
        q_tokens = set(re.findall(r"\w{3,}", query.lower()))
        raw_sims_list = []
        for c in chunks:
            c_tokens = set(re.findall(r"\w{3,}", c.lower()))
            overlap = len(q_tokens & c_tokens)
            raw_sims_list.append(float(overlap))
        raw_sims = np.array(raw_sims_list, dtype=np.float32)

    # Min-max scale similarities into [0.0, 1.0]
    min_s = float(np.min(raw_sims))
    max_s = float(np.max(raw_sims))
    if max_s - min_s > 1e-6:
        norm_cos = (raw_sims - min_s) / (max_s - min_s)
    else:
        norm_cos = np.ones_like(raw_sims) / max(1, len(raw_sims))

    can_use_client = (
        client is not None
        and hasattr(client, "extract_choice_logprobs")
        and getattr(client, "is_healthy", False)
    )

    # Case 1: Small document (<= 8 chunks) -> Single-pass choice scoring + fusion
    if n_chunks <= 8:
        candidate_tokens = list(CHOICE_LABELS[:n_chunks])
        if can_use_client:
            opts_lines = [f"[{candidate_tokens[i]}] {chunks[i][:600].strip()}" for i in range(n_chunks)]
            options_text = "\n".join(opts_lines)
            prompt = (
                f"Question: {query.strip()}\n\n"
                f"Candidate Evidence Passages:\n{options_text}\n\n"
                f"Which passage contains the most relevant and necessary evidence to answer the question?\n"
                f"Respond with only the option letter ({', '.join(candidate_tokens)}).\n"
                f"Best Passage: ["
            )
            router_prompt_chars += len(prompt)
            try:
                choice_probs = await client.extract_choice_logprobs(
                    prompt=prompt,
                    choice_tokens=candidate_tokens,
                    debias_prior=True,
                )
                p_debiased = np.array([choice_probs.get(tok, 0.0) for tok in candidate_tokens], dtype=np.float32)
            except Exception as exc:
                if strict:
                    raise ArmFallbackError(f"[decision_rag] choice-logprob router failed: {exc}") from exc
                p_debiased = norm_cos.copy()
        else:
            p_debiased = norm_cos.copy()

        # Convex score fusion: S_final = 0.55 * cos(q, c_i) + 0.45 * P_debiased(c_i | q)
        s_final = 0.55 * norm_cos + 0.45 * p_debiased
        ranked_indices = np.argsort(s_final)[::-1][:top_k]
        sorted_indices = sorted(ranked_indices)
        if stats is not None:
            stats["router_prompt_chars"] = router_prompt_chars
            stats["ranking_indices"] = [int(i) for i in ranked_indices]
        return [chunks[i] for i in sorted_indices]

    # Case 2: Large document (> 8 chunks) -> Hierarchical coarse-to-fine tree search
    g_groups = min(8, math.ceil(math.sqrt(n_chunks)))
    # Contiguous partition of N chunks into G super-nodes
    groups: list[list[int]] = []
    base_size = n_chunks // g_groups
    rem = n_chunks % g_groups
    cur = 0
    for g in range(g_groups):
        size = base_size + (1 if g < rem else 0)
        if size > 0:
            groups.append(list(range(cur, cur + size)))
            cur += size

    num_groups = len(groups)
    super_node_texts: list[str] = []
    max_cos_groups: list[float] = []
    for g_idx, g_chunks in enumerate(groups):
        prefix = f"Section {g_idx+1} [Passages {g_chunks[0]+1}-{g_chunks[-1]+1}]: "
        avail_chars = max(100, 900 - len(prefix))
        if len(g_chunks) == 1:
            rep = prefix + chunks[g_chunks[0]].strip()[:avail_chars]
        else:
            all_heads = [chunks[i].strip()[:90] for i in g_chunks]
            full_joined = " | ".join(all_heads)
            if len(full_joined) <= avail_chars:
                rep = prefix + full_joined
            else:
                max_heads = max(2, avail_chars // 93)
                if len(g_chunks) <= max_heads:
                    sampled_indices = list(range(len(g_chunks)))
                else:
                    step = (len(g_chunks) - 1) / (max_heads - 1)
                    sampled_indices = []
                    for j in range(max_heads):
                        idx = int(round(j * step))
                        if not sampled_indices or idx > sampled_indices[-1]:
                            sampled_indices.append(idx)
                    if sampled_indices[-1] != len(g_chunks) - 1:
                        sampled_indices[-1] = len(g_chunks) - 1
                sampled_heads = [chunks[g_chunks[i]].strip()[:90] for i in sampled_indices]
                joined = " | ".join(sampled_heads)
                if len(joined) > avail_chars:
                    joined = joined[:avail_chars]
                rep = prefix + joined
        super_node_texts.append(rep)
        max_cos_groups.append(float(np.max(norm_cos[g_chunks])))

    # Level 1: Coarse Super-Node Selection
    coarse_tokens = list(CHOICE_LABELS[:num_groups])
    if can_use_client:
        coarse_opts = "\n".join(f"[{coarse_tokens[g]}] {super_node_texts[g]}" for g in range(num_groups))
        coarse_prompt = (
            f"Question: {query.strip()}\n\n"
            f"Document Sections:\n{coarse_opts}\n\n"
            f"Which section is most likely to contain the evidence needed to answer the question?\n"
            f"Respond with only the option letter ({', '.join(coarse_tokens)}).\n"
            f"Best Section: ["
        )
        router_prompt_chars += len(coarse_prompt)
        try:
            c_probs_dict = await client.extract_choice_logprobs(
                prompt=coarse_prompt,
                choice_tokens=coarse_tokens,
                debias_prior=True,
            )
            p_coarse = np.array([c_probs_dict.get(tok, 0.0) for tok in coarse_tokens], dtype=np.float32)
            if np.sum(p_coarse) < 1e-6 and hasattr(client, "complete_chat"):
                coarse_json_prompt = (
                    f"Question: {query.strip()}\n\n"
                    f"Document Sections:\n{coarse_opts}\n\n"
                    f"Select the top-2 section indices most relevant to the question as JSON, e.g. {{\"selected_groups\": [0, 1]}}:\n"
                )
                router_prompt_chars += len(coarse_json_prompt)
                sel_groups = await _llm_select_indices(coarse_json_prompt, client, num_groups, select_k=2)
                if sel_groups:
                    p_coarse = np.zeros(num_groups, dtype=np.float32)
                    for idx in sel_groups:
                        p_coarse[idx] = 1.0
                    p_coarse /= np.sum(p_coarse)
        except Exception as exc:
            if strict:
                raise ArmFallbackError(f"[decision_rag] coarse router failed: {exc}") from exc
            p_coarse = np.array(max_cos_groups, dtype=np.float32)
            if np.sum(p_coarse) > 1e-6:
                p_coarse /= np.sum(p_coarse)
    elif client is not None and getattr(client, "is_healthy", False) and hasattr(client, "complete_chat"):
        coarse_opts = "\n".join(f"[{coarse_tokens[g]}] {super_node_texts[g]}" for g in range(num_groups))
        coarse_json_prompt = (
            f"Question: {query.strip()}\n\n"
            f"Document Sections:\n{coarse_opts}\n\n"
            'Select the top-2 section indices most relevant to the question as JSON, e.g. {"selected_groups": [0, 1]}:\n'
        )
        router_prompt_chars += len(coarse_json_prompt)
        sel_groups = await _llm_select_indices(coarse_json_prompt, client, num_groups, select_k=2)
        if sel_groups:
            p_coarse = np.zeros(num_groups, dtype=np.float32)
            for idx in sel_groups:
                p_coarse[idx] = 1.0
            p_coarse /= np.sum(p_coarse)
        else:
            p_coarse = np.array(max_cos_groups, dtype=np.float32)
            if np.sum(p_coarse) > 1e-6:
                p_coarse /= np.sum(p_coarse)
    else:
        p_coarse = np.array(max_cos_groups, dtype=np.float32)
        if np.sum(p_coarse) > 1e-6:
            p_coarse /= np.sum(p_coarse)

    # Score super-nodes: 0.55 * max_cos + 0.45 * p_coarse
    s_super = 0.55 * np.array(max_cos_groups, dtype=np.float32) + 0.45 * p_coarse
    top_2_groups = np.argsort(s_super)[::-1][:2]

    candidate_indices_set: set[int] = set()
    for g_idx in top_2_groups:
        candidate_indices_set.update(groups[g_idx])

    # Add global top-2 dense chunks for recall safety
    global_top2 = np.argsort(norm_cos)[::-1][:2]
    for idx in global_top2:
        candidate_indices_set.add(int(idx))

    candidate_pool = sorted(candidate_indices_set)

    # Level 2: Fine Leaf Chunk Selection
    # If candidate pool > 8, pre-rank to top 8 by dense cosine similarity
    if len(candidate_pool) > 8:
        pool_sims = [norm_cos[idx] for idx in candidate_pool]
        sub_top8_idx = np.argsort(pool_sims)[::-1][:8]
        candidate_pool = sorted(candidate_pool[i] for i in sub_top8_idx)

    leaf_tokens = list(CHOICE_LABELS[:len(candidate_pool)])
    if can_use_client:
        leaf_opts = "\n".join(
            f"[{leaf_tokens[k]}] {chunks[candidate_pool[k]][:600].strip()}"
            for k in range(len(candidate_pool))
        )
        fine_prompt = (
            f"Question: {query.strip()}\n\n"
            f"Candidate Passages:\n{leaf_opts}\n\n"
            f"Which candidate passage provides the most relevant evidence to answer the question?\n"
            f"Respond with only the option letter ({', '.join(leaf_tokens)}).\n"
            f"Best Passage: ["
        )
        router_prompt_chars += len(fine_prompt)
        try:
            fine_probs_dict = await client.extract_choice_logprobs(
                prompt=fine_prompt,
                choice_tokens=leaf_tokens,
                debias_prior=True,
            )
            p_fine = np.array([fine_probs_dict.get(tok, 0.0) for tok in leaf_tokens], dtype=np.float32)
        except Exception as exc:
            if strict:
                raise ArmFallbackError(f"[decision_rag] fine router failed: {exc}") from exc
            p_fine = np.array([norm_cos[idx] for idx in candidate_pool], dtype=np.float32)
    else:
        p_fine = np.array([norm_cos[idx] for idx in candidate_pool], dtype=np.float32)

    pool_norm_cos = np.array([norm_cos[idx] for idx in candidate_pool], dtype=np.float32)
    s_fine = 0.55 * pool_norm_cos + 0.45 * p_fine

    ranked_pool_indices = np.argsort(s_fine)[::-1][:top_k]
    selected_chunk_indices = sorted(candidate_pool[i] for i in ranked_pool_indices)
    if stats is not None:
        stats["router_prompt_chars"] = router_prompt_chars
        stats["ranking_indices"] = [int(candidate_pool[i]) for i in ranked_pool_indices]
    return [chunks[i] for i in selected_chunk_indices]

