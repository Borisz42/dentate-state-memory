"""Training-Free & Hardware-Scaled Entropy Branch Router for Dentate v7.0 (Section 4).

Fixes RC #12-#14 by permanently eliminating dummy 24-byte LoRA GGUFs and unwired decision scoring:
1. CandidateHyperPathBranch bundles formatted hyperedges, unary attributes, and verbatim provenance.
2. Three real scoring modes:
   - "wavefront_prior_debiased" (Default, 0 extra VRAM): Single-pass choice logprobs on primary 4B LLM with prior debiasing.
   - "kev_0.8b": Dedicated 775 MB hardware-scaled decision model.
   - "wavefront_only": Zero-LLM pure graph fast mode.
3. Normalized Shannon entropy H_hat(P) in [0.0, 1.0].
4. Context budgeting and selective activation of Stage 5 Modulo critics (ledger, temporal, horn, bfs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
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
    HyperPath,
    NodeRecord,
    RoleType,
    UnaryAttributeRecord,
    format_hyperedge_readable,
    format_unary_attribute_readable,
)
from src.core.lmstudio_client import AsyncLMStudioClient
from src.verification.strips_domain import PLANNING_PROMPT_RE

logger = logging.getLogger("dentate.retrieval.entropy_router")

CHOICE_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")


@dataclass(slots=True)
class CandidateHyperPathBranch:
    """A self-contained candidate hypergraph branch combining a multi-hop HyperPath,
    formatted symbolic relations, unary attributes, verbatim provenance text, and fused probabilities.
    """

    branch_id: str
    label_token: str                            # e.g. "A", "B", "C", ...
    path: HyperPath
    formatted_hyperedges: str
    formatted_unary_attributes: str
    provenance_texts: list[str]
    provenance_ids: list[int]
    wave_score: float = 0.0
    norm_wave_score: float = 0.0
    choice_prob: float = 0.0
    fused_prob: float = 0.0
    is_active_branch: bool = True
    has_ledger_mutation: bool = False
    has_rule_or_attribute: bool = False
    has_state_transition: bool = False

    def get_summary_text(self, max_chars_per_prov: int = 150) -> str:
        """Render a concise single-pass prompt summary of this branch."""
        parts: list[str] = []
        if self.formatted_hyperedges:
            parts.append(f"Relations: {self.formatted_hyperedges}")
        if self.formatted_unary_attributes:
            parts.append(f"Properties: {self.formatted_unary_attributes}")
        if self.provenance_texts:
            p_snippet = self.provenance_texts[0][:max_chars_per_prov].strip()
            parts.append(f"Passage: {p_snippet}")
        return " | ".join(parts) if parts else "[No text available]"


@dataclass(slots=True)
class EntropyRoutingDecision:
    """Routing and verification decision based on normalized Shannon branch entropy."""

    selected_branches: list[CandidateHyperPathBranch]
    normalized_entropy: float                   # H_hat(P) in [0.0, 1.0]
    raw_entropy_bits: float
    trigger_modulo_verification: bool
    active_critic_types: list[str]              # e.g. ["ledger", "temporal", "horn", "bfs"]
    routing_reason: str
    routing_mode: str                           # "wavefront_prior_debiased" | "kev_0.8b" | "wavefront_only"
    eval_latency_ms: float = 0.0


def compute_normalized_entropy(branches: Sequence[CandidateHyperPathBranch]) -> tuple[float, float]:
    """Compute K-invariant normalized Shannon entropy H_hat(P) in [0.0, 1.0] and raw entropy in bits.

    H_hat(P) = -1 / log2(K) * sum(p_k * log2(p_k))
    """
    k = len(branches)
    if k <= 1:
        return 0.0, 0.0

    probs = [b.fused_prob if b.fused_prob > 1e-9 else b.norm_wave_score for b in branches]
    s = sum(probs) or 1.0
    norm_p = [p / s for p in probs]

    raw_h = float(-sum(p * math.log2(p) for p in norm_p if p > 1e-9))
    max_h = math.log2(k)
    if max_h < 1e-9:
        return 0.0, raw_h

    norm_h = float(min(1.0, max(0.0, raw_h / max_h)))
    return norm_h, raw_h


class EntropyBranchRouter:
    """Hardware-scaled entropy-gated router for multi-hop hypergraph branches."""

    def __init__(
        self,
        alpha: float = 0.45,
        entropy_threshold: float = 0.65,
        top_k: int = 3,
        client: AsyncLMStudioClient | None = None,
    ) -> None:
        self.alpha = alpha
        self.entropy_threshold = entropy_threshold
        self.top_k = top_k
        self.client = client

    def build_candidate_branches(
        self,
        paths: list[HyperPath],
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
        unary_attributes: list[UnaryAttributeRecord] | None = None,
        max_branches: int = 8,
    ) -> list[CandidateHyperPathBranch]:
        """Bundle HyperPaths, relations, unary attributes, and verbatim passages into CandidateHyperPathBranches."""
        branches: list[CandidateHyperPathBranch] = []
        attrs = unary_attributes or []

        # Index unary attributes by entity cid
        attrs_by_cid: dict[bytes, list[UnaryAttributeRecord]] = {}
        for ua in attrs:
            if ua.polarity != EpistemicPolarity.FALSE:
                attrs_by_cid.setdefault(ua.entity_cid, []).append(ua)

        for i, path in enumerate(paths[:max_branches]):
            label = CHOICE_LABELS[i] if i < len(CHOICE_LABELS) else f"Opt{i+1}"

            # Format hyperedges
            edge_strs = [format_hyperedge_readable(e, nodes_by_cid) for e in path.edges]
            formatted_edges = " ; ".join(edge_strs)

            # Find incident unary attributes
            path_cids = {c for e in path.edges for c in e.all_entity_cids()}
            relevant_attrs: list[UnaryAttributeRecord] = []
            for c in path_cids:
                if c in attrs_by_cid:
                    relevant_attrs.extend(attrs_by_cid[c])

            formatted_attrs = " ; ".join(format_unary_attribute_readable(ua, nodes_by_cid) for ua in relevant_attrs)

            # Collect verbatim passage texts
            p_texts: list[str] = []
            for pid in path.provenance_ids:
                if pid in provenance_by_id:
                    txt = provenance_by_id[pid].verbatim_text.strip()
                    if txt and txt not in p_texts:
                        p_texts.append(txt)

            # Detect symbolic critic triggers
            has_ledger = any(
                e.predicate in ("deposit", "withdraw", "initial_balance") or e.quantity_val is not None
                for e in path.edges
            )
            has_rule_attr = any(
                e.predicate in ("implies_rule", "has_attribute") for e in path.edges
            ) or bool(relevant_attrs)

            has_trans = (
                not all(e.is_active for e in path.edges)
                or any(not ua.is_active for ua in relevant_attrs)
            )

            is_active = all(e.is_active for e in path.edges) and all(ua.is_active for ua in relevant_attrs)

            branches.append(
                CandidateHyperPathBranch(
                    branch_id=path.path_id,
                    label_token=label,
                    path=path,
                    formatted_hyperedges=formatted_edges,
                    formatted_unary_attributes=formatted_attrs,
                    provenance_texts=p_texts,
                    provenance_ids=path.provenance_ids,
                    wave_score=path.path_coherence_score,
                    norm_wave_score=0.0,
                    choice_prob=0.0,
                    fused_prob=0.0,
                    is_active_branch=is_active,
                    has_ledger_mutation=has_ledger,
                    has_rule_or_attribute=has_rule_attr,
                    has_state_transition=has_trans,
                )
            )

        # Compute normalized wave scores
        if branches:
            sum_w = sum(max(0.0, b.wave_score) for b in branches)
            if sum_w > 1e-9:
                for b in branches:
                    b.norm_wave_score = max(0.0, b.wave_score) / sum_w
            else:
                uniform_p = 1.0 / len(branches)
                for b in branches:
                    b.norm_wave_score = uniform_p

        return branches

    async def evaluate_and_route(
        self,
        query_text: str,
        branches: list[CandidateHyperPathBranch],
        mode: str = "wavefront_prior_debiased",
        entropy_threshold: float | None = None,
        top_k: int | None = None,
        client: AsyncLMStudioClient | None = None,
        strict: bool = False,
        time_scope: Any = None,
    ) -> EntropyRoutingDecision:
        """Score candidate branches, compute normalized Shannon entropy, and route to Modulo critics."""
        t0 = time.perf_counter()
        eff_client = client or self.client
        eff_thresh = entropy_threshold if entropy_threshold is not None else self.entropy_threshold
        eff_top_k = top_k or self.top_k
        eff_mode = mode

        if not branches:
            return EntropyRoutingDecision(
                selected_branches=[],
                normalized_entropy=0.0,
                raw_entropy_bits=0.0,
                trigger_modulo_verification=False,
                active_critic_types=[],
                routing_reason="Empty candidate branch set",
                routing_mode=eff_mode,
                eval_latency_ms=0.0,
            )

        if len(branches) == 1:
            branches[0].norm_wave_score = 1.0
            branches[0].fused_prob = 1.0
            critics = self._identify_active_critics(query_text, branches)
            return EntropyRoutingDecision(
                selected_branches=branches,
                normalized_entropy=0.0,
                raw_entropy_bits=0.0,
                trigger_modulo_verification=len(critics) > 0,
                active_critic_types=critics,
                routing_reason="Single branch available",
                routing_mode=eff_mode,
                eval_latency_ms=0.0,
            )

        # 1. Scoring & Fusion based on mode
        used_mode = eff_mode
        if eff_mode in ("wavefront_prior_debiased", "kev_0.8b") and eff_client is not None:
            candidate_tokens = [b.label_token for b in branches]
            options_text = "\n".join(f"[{b.label_token}] {b.get_summary_text()}" for b in branches)
            prompt = (
                f"Question: {query_text.strip()}\n\n"
                f"Candidate Evidence Branches:\n{options_text}\n\n"
                f"Which candidate branch provides the most relevant, coherent, and correct evidence to answer the question?\n"
                f"Respond with only the single option letter ({', '.join(candidate_tokens)}).\n"
                f"Best Option:"
            )

            try:
                choice_probs = await eff_client.extract_choice_logprobs(
                    prompt=prompt,
                    choice_tokens=candidate_tokens,
                    debias_prior=(eff_mode == "wavefront_prior_debiased"),
                )

                # Convex fusion: P_fused(b_k) = alpha * norm_wave + (1 - alpha) * choice_prob
                for b in branches:
                    b.choice_prob = float(choice_probs.get(b.label_token, 1.0 / len(branches)))
                    b.fused_prob = (self.alpha * b.norm_wave_score) + ((1.0 - self.alpha) * b.choice_prob)

            except Exception as exc:
                # G10: under strict retrieval (--require-cache) a failed branch-scoring request is an error,
                # never a silent switch to wavefront-only routing. Otherwise: warn loudly and record the mode.
                if strict:
                    raise ArmFallbackError(f"[dentate] entropy-router choice scoring failed: {exc!r}") from exc
                logger.warning("[EntropyRouter] choice-logprob scoring failed, routing by wavefront score only: %r", exc)
                used_mode = "wavefront_only"
                for b in branches:
                    b.choice_prob = 1.0 / len(branches)
                    b.fused_prob = b.norm_wave_score
        else:
            used_mode = "wavefront_only"
            for b in branches:
                b.choice_prob = 1.0 / len(branches)
                b.fused_prob = b.norm_wave_score

        # Normalize fused probabilities
        s_fused = sum(b.fused_prob for b in branches) or 1.0
        for b in branches:
            b.fused_prob /= s_fused

        # Sort branches descending by fused_prob
        branches.sort(key=lambda b: b.fused_prob, reverse=True)

        # 2. Shannon Entropy Computation
        norm_h, raw_h = compute_normalized_entropy(branches)

        # 3. Critic Activation Determination
        selected = branches[:eff_top_k]
        active_critics = (
            self._identify_active_critics(query_text, selected, time_scope=time_scope)
            if time_scope is not None
            else self._identify_active_critics(query_text, selected)
        )

        # Trigger modulo verification if high entropy (branch ambiguity) OR symbolic constraints present
        trigger_modulo = False
        reasons: list[str] = []

        if norm_h > eff_thresh:
            trigger_modulo = True
            reasons.append(f"High Shannon branch entropy (H={norm_h:.3f} > tau={eff_thresh:.2f})")

        if active_critics:
            trigger_modulo = True
            reasons.append(f"Active symbolic critics required: {', '.join(active_critics)}")

        if not trigger_modulo:
            reasons.append(f"Confident branch selection (H={norm_h:.3f} <= tau={eff_thresh:.2f}) with zero critic constraints")

        routing_reason = "; ".join(reasons)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return EntropyRoutingDecision(
            selected_branches=selected,
            normalized_entropy=norm_h,
            raw_entropy_bits=raw_h,
            trigger_modulo_verification=trigger_modulo,
            active_critic_types=active_critics,
            routing_reason=routing_reason,
            routing_mode=used_mode,
            eval_latency_ms=latency_ms,
        )

    def _identify_active_critics(
        self,
        query_text: str,
        branches: Sequence[CandidateHyperPathBranch],
        time_scope: Any = None,
    ) -> list[str]:
        """Determine which Stage 5 Modulo critics must be activated (``time_scope``: plan08 RB2 resolved shared scope)."""
        critics: list[str] = []
        q_l = query_text.lower()

        # 1. Quantitative Ledger Critic
        has_ledger_edge = any(b.has_ledger_mutation for b in branches)
        q_ledger = bool(
            re.search(r"\b(balance|count|amount|total|sum|cost|dollars|credits|value of|quantity|number of)\b", q_l)
        )
        if has_ledger_edge or q_ledger:
            critics.append("ledger")

        # 2. Temporal State & Horn Logic Critic (Interval Closure & State Transitions)
        has_trans = any(b.has_state_transition or not b.is_active_branch for b in branches)
        if time_scope is not None and time_scope.active:  # plan08 RB2: the resolved shared time scope
            q_temporal = True
        else:
            q_temporal = bool(
                re.search(r"\b(where was|where did|before|originally|initially|past|former|previous|in \d{4}|in [a-z]+ \d{4})\b", q_l)
            )
        if has_trans or q_temporal:
            critics.append("temporal")

        # 3. Deductive Horn Logic Critic (ProofWriter / universal rules)
        has_rules = any(b.has_rule_or_attribute for b in branches)
        q_horn = bool(
            re.search(r"\b(rule|implies|if .* then|is .* true|is .* false|is .* unknown|trait|furry|kind|quiet|round|rough)\b", q_l)
        )
        if has_rules or q_horn:
            if "horn" not in critics:
                critics.append("horn")

        # 4. State-Transition Critic: activated by the structure of a one-shot planning prompt
        # (cues in strips_domain); the domain itself is read from the prompt by the critic (G14).
        q_planning = bool(PLANNING_PROMPT_RE.search(query_text))
        if q_planning:
            critics.append("bfs")

        return critics
