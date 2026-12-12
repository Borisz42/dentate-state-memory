"""Deterministic Query/Graph Complexity Selector for T6 Adaptive Thinking (Task 6.2, Guardrail G2).

Strict structure-based thinking budget and max_tokens selector:
- simple (1024 thinking tokens, max_tokens = 1408):
    Single-hop query with direct pre-decoding symbolic derivation
    (len(symbolic_derivation) > 0 and no planning spec).
- medium (2048 thinking tokens, max_tokens = 2432):
    2-hop multi-entity query without planning search.
- complex (4096 thinking tokens, max_tokens = 4480):
    >= 3-hop bridge paths, deductive rule chaining (implies_rule active),
    or multi-step action planning (a prompt-derived planning spec is present).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

CONCISE_DIRECTIVE = "Think concisely; only reason as much as needed."


@dataclass(frozen=True, slots=True)
class ComplexityTier:
    """Represents a deterministic complexity classification."""

    tier: str  # "simple", "medium", "complex"
    thinking_budget: int  # 1024, 2048, 4096
    max_tokens: int  # 1408, 2432, 4480
    reasoning_directive: str  # "Think concisely; only reason as much as needed."
    description: str


TIER_SIMPLE = ComplexityTier(
    tier="simple",
    thinking_budget=1024,
    max_tokens=1408,
    reasoning_directive=CONCISE_DIRECTIVE,
    description="Single-hop query with direct pre-decoding symbolic derivation",
)

TIER_MEDIUM = ComplexityTier(
    tier="medium",
    thinking_budget=2048,
    max_tokens=2432,
    reasoning_directive=CONCISE_DIRECTIVE,
    description="2-hop multi-entity query without planning search",
)

TIER_COMPLEX = ComplexityTier(
    tier="complex",
    thinking_budget=4096,
    max_tokens=4480,
    reasoning_directive=CONCISE_DIRECTIVE,
    description=">= 3-hop bridge paths, deductive rule chaining, or multi-step action planning",
)


def select_thinking_budget_tier(
    query_text: str = "",
    task_type: str = "short_qa",
    symbolic_derivation: str = "",
    retrieved_paths: Sequence[Any] | None = None,
    edges: Sequence[Any] | None = None,
    max_hops: int | None = None,
    plan_spec: dict[str, Any] | None = None,
) -> ComplexityTier:
    """Deterministically selects thinking tier strictly from query and graph structure (G2).

    Guarantees zero benchmark or ground-truth leakage:
    Never inspects sample_id, suite_name, or ground_truth.
    """
    norm_task = (task_type or "").lower().strip()

    # Rule 1: Multi-step action planning -> complex (4096 tokens). Decided from the input: a planning spec
    # derived from the prompt (strips_domain.plan_spec_from_prompt) is present; never from a suite/task label.
    if plan_spec:
        return TIER_COMPLEX

    # Rule 2: Deductive rule chaining (implies_rule active) -> complex (4096 tokens)
    has_rule_chain = False
    if edges:
        for e in edges:
            rel = str(getattr(e, "predicate", "") or getattr(e, "relation", "")).lower()
            if "implies" in rel or "rule" in rel:
                has_rule_chain = True
                break

    deriv_lower = (symbolic_derivation or "").lower()
    if has_rule_chain or (
        "implies" in deriv_lower
        or "horn" in deriv_lower
        or "rule chain" in deriv_lower
        or "evaluated ground truth:" in deriv_lower
    ):
        return TIER_COMPLEX

    # Rule 3: Path hop computation
    computed_hops = 1
    if max_hops is not None:
        computed_hops = max_hops
    elif retrieved_paths:
        for p in retrieved_paths:
            # Check length of steps or edge_ids or cids or bridge_entities
            steps = getattr(p, "steps", None)
            if steps and isinstance(steps, (list, tuple)):
                computed_hops = max(computed_hops, len(steps))
            edge_ids = getattr(p, "edge_ids", None)
            if edge_ids and isinstance(edge_ids, (list, tuple)):
                computed_hops = max(computed_hops, len(edge_ids))
            cids = getattr(p, "cids", None) or getattr(p, "node_cids", None)
            if cids and isinstance(cids, (list, tuple)):
                computed_hops = max(computed_hops, max(1, len(cids) - 1))
            bridge_cids = getattr(p, "bridge_entity_cids", None)
            if bridge_cids and isinstance(bridge_cids, (list, tuple, set)):
                if len(bridge_cids) >= 2:
                    computed_hops = max(computed_hops, 3)
                elif len(bridge_cids) == 1:
                    computed_hops = max(computed_hops, 2)

    # Bridge paths >= 3 hops -> complex (4096 tokens)
    if computed_hops >= 3:
        return TIER_COMPLEX

    # Rule 4: Direct pre-decoding symbolic derivation with single-hop -> simple (1024 tokens)
    has_sym_deriv = bool(
        symbolic_derivation
        and symbolic_derivation.strip()
        and "no active state" not in deriv_lower
        and "none" not in deriv_lower
    )
    if has_sym_deriv and computed_hops <= 1:
        return TIER_SIMPLE

    # Rule 5: 2-hop multi-entity query without planning search -> medium (2048 tokens)
    q_words = [
        w
        for w in re.findall(r"\b[A-Z][a-z]+\b", query_text)
        if w.lower()
        not in {
            "where",
            "what",
            "who",
            "when",
            "why",
            "how",
            "is",
            "was",
            "did",
            "the",
            "are",
            "were",
            "which",
        }
    ]
    if computed_hops == 2 or len(q_words) >= 2:
        return TIER_MEDIUM

    # Default fallback: single-hop without derivation -> simple; multi-hop -> medium
    if computed_hops <= 1:
        return TIER_SIMPLE

    return TIER_MEDIUM
