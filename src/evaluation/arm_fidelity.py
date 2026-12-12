"""Arm-fidelity guards (Guardrail G10): no silent fallbacks, rankings that are real and distinct.

An arm's retrieval must never be replaced by document order, another arm's output, or a heuristic when
it fails. Under ``--require-cache`` a retrieval exception or an empty ranking raises
:class:`ArmFallbackError`. Every retrieval arm records, per trace:

* ``retrieval_source``  - which mechanism produced the ranking (``"dense"``, ``"hipporag2_ppr"``, ...)
* ``ranking_chunk_ids`` - content ids of the retrieved chunks in *score order* (best first)
* ``ranking_hash``      - hash of the ordered ids
* ``ranking_positions`` - document positions of those chunks, in the same (score) order
* ``kendall_tau_vs_doc_order`` - Kendall tau-a between the score order and document order

Post-run checks (written to ``gates.json`` by Sections 7 and 8) work on the parsed ``sample_traces.jsonl``
records: :func:`fallback_event_count`, :func:`doc_order_rankings_ok`, :func:`arms_distinct_ok`.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from typing import Any, Iterable, Mapping, Sequence

RETRIEVAL_ARMS: tuple[str, ...] = (
    "dense_rag", "hybrid_rag", "dense_rag_tm", "hybrid_rag_tm", "hipporag2", "decision_rag", "llm_modulo_raw",
    "llm_modulo_tools", "dentate", "dentate_hybrid_r", "graphiti_llm", "graphiti_gliner",
    "supersession_filter", "edgemem_style", "date_recency_hybrid",
)
# llm_modulo_raw is, by construction, Dense RAG's retrieval plus a generate-test-critique loop (it isolates
# the critic loop), so its top-k set equals Dense RAG's; llm_modulo_tools likewise equals hybrid_rag's. They are still
# checked against document order, but are excluded from the pairwise-distinctness gate (pairs reported in the details).
# hybrid_rag is gated like the other retrievers, so hybrid vs dense (and vs every other arm) is compared.
# dentate_hybrid_r (plan08 R-SWAP) is Hybrid's retrieval by construction (its top-k set equals hybrid_rag's), so like
# llm_modulo_tools it is doc-order checked and its pairs are reported, but not in the pairwise-distinctness gate; it is
# distinct from dentate and hybrid_rag by arm id, cell hash and (packed set, Stream 1) prompt, not by first-stage set.
# graphiti_llm / graphiti_gliner (plan08 RA1 / RA1b) retrieve facts and episodes, not Dentate-style chunks: doc-order checked
# (the trace carries the document position of each fact's source episode) and their pairs are reported, never gated.
DISTINCT_CHECK_ARMS: tuple[str, ...] = ("dense_rag", "hybrid_rag", "hipporag2", "decision_rag", "dentate")

FALLBACK_SOURCES = frozenset({"", "fallback", "doc_order", "document_order", "heuristic_fallback", "lexical_fallback", "none"})
SECTION8_TOP_K = 5  # Section 8: samples with <= 5 chunks are skipped by the doc-order check (every arm returns all)
DOC_ORDER_TAU_MAX = 0.9
DOC_ORDER_MIN_FRACTION = 0.9
IDENTICAL_SET_MAX_FRACTION = 0.10


from src.core.types import ArmFallbackError  # noqa: E402  (defined in core to avoid import cycles)

__all__ = ["ArmFallbackError"]


def chunk_id(text: str) -> str:
    """Content id of a chunk (whitespace-normalised, so every arm gives the same id for the same chunk)."""
    norm = re.sub(r"\s+", " ", str(text)).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def ranking_hash(chunk_ids: Sequence[str]) -> str:
    """Hash of the *ordered* chunk ids."""
    return hashlib.sha1("|".join(chunk_ids).encode("utf-8")).hexdigest()[:16]


def kendall_tau_vs_doc_order(positions: Sequence[int]) -> float:
    """Kendall tau-a between a ranking (document positions listed best-first) and document order.

    1.0 means the ranking is exactly document order; -1.0 reverse order. Fewer than two items -> 1.0.
    """
    n = len(positions)
    if n < 2:
        return 1.0
    # O(n log n) with a Fenwick tree (a corpus ranking has ~10^4 items; the all-pairs loop was O(n^2)).
    # Pairs i < j: concordant if positions[i] < positions[j], discordant if >, ties count for neither.
    ranks = {v: r for r, v in enumerate(sorted(set(positions)), start=1)}
    tree = [0] * (len(ranks) + 1)
    conc = disc = 0
    for j, p in enumerate(positions):
        r = ranks[p]
        k, le_below = r - 1, 0
        while k > 0:
            le_below += tree[k]
            k -= k & -k
        k, le_equal = r, 0
        while k > 0:
            le_equal += tree[k]
            k -= k & -k
        conc += le_below  # earlier items with a smaller position
        disc += j - le_equal  # earlier items with a larger position
        k = r
        while k < len(tree):
            tree[k] += 1
            k += k & -k
    return (conc - disc) / (n * (n - 1) / 2)


def retrieval_trace_fields(
    source: str,
    ranked_texts: Sequence[str],
    doc_positions: Sequence[int],
    n_chunks_total: int,
    top_k: int | None = None,
    fallback_events: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Per-trace fidelity fields for one retrieval (``ranked_texts`` / ``doc_positions`` are best-first)."""
    ids = [chunk_id(t) for t in ranked_texts]
    return {
        "retrieval_source": source,
        "ranking_hash": ranking_hash(ids),
        "ranking_chunk_ids": ids,
        "ranking_positions": [int(p) for p in doc_positions],
        "kendall_tau_vs_doc_order": kendall_tau_vs_doc_order(doc_positions),
        "n_chunks_total": int(n_chunks_total),
        "top_k": int(top_k if top_k is not None else len(ids)),
        "fallback_events": list(fallback_events or []),
    }


def no_retrieval_trace_fields(source: str = "full_context") -> dict[str, Any]:
    """Fidelity fields for an arm that does no retrieval (``base_llm``)."""
    return {
        "retrieval_source": source, "ranking_hash": "", "ranking_chunk_ids": [], "ranking_positions": [],
        "kendall_tau_vs_doc_order": None, "n_chunks_total": 0, "top_k": 0, "fallback_events": [],
    }


def require_nonempty_ranking(arm_id: str, sample_id: str, ranked: Sequence[Any], require_cache: bool) -> None:
    """Raise ``ArmFallbackError`` when a retrieval produced nothing (never substitute document order)."""
    if not ranked:
        raise ArmFallbackError(
            f"[{arm_id}] empty ranking on sample {sample_id}; refusing to substitute document order"
            + (" (require_cache=True)" if require_cache else "")
        )


# ---------------------------------------------------------------------------------------------
# Post-run checks over parsed sample_traces.jsonl records
# ---------------------------------------------------------------------------------------------

def _arm_traces(rec: Any) -> Mapping[str, Any]:
    if isinstance(rec, Mapping):
        return rec.get("arm_traces") or {}
    return getattr(rec, "arm_traces", {}) or {}


def _as_dict(tr: Any) -> Mapping[str, Any]:
    if isinstance(tr, Mapping):
        return tr
    to_dict = getattr(tr, "to_dict", None)
    return to_dict() if callable(to_dict) else {}


def fallback_event_count(records: Iterable[Any], arms: Sequence[str] | None = None) -> int:
    """Number of fallback events: explicit events, arm exceptions, and retrieval traces without a real source."""
    total = 0
    for rec in records:
        for arm_id, raw in _arm_traces(rec).items():
            if arms is not None and arm_id not in arms:
                continue
            tr = _as_dict(raw)
            total += len(tr.get("fallback_events") or [])
            if str(tr.get("raw_completion") or "").startswith("EXCEPTION:"):
                total += 1
            if arm_id in RETRIEVAL_ARMS and str(tr.get("retrieval_source") or "").strip().lower() in FALLBACK_SOURCES:
                total += 1
    return total


def _evaluable(tr: Mapping[str, Any], min_items: int = 2, full_ranking: bool = False) -> bool:
    ids = tr.get("ranking_chunk_ids") or []
    n_total = int(tr.get("n_chunks_total") or 0)
    top_k = int(tr.get("top_k") or len(ids))
    if full_ranking:
        # Section 8: the trace holds the *full* ranking (len == n_chunks_total); skip samples with <= top_k chunks,
        # where every arm returns everything.
        return len(ids) >= min_items and n_total > top_k
    return len(ids) >= min_items and n_total > max(top_k, len(ids))


SMALL_POOL_FACTOR = 2  # arms_distinct only: skip samples with n_chunks_total < SMALL_POOL_FACTOR * top_k


def _small_pool(tr: Mapping[str, Any]) -> bool:
    ids = tr.get("ranking_chunk_ids") or []
    top_k = int(tr.get("top_k") or len(ids))
    return int(tr.get("n_chunks_total") or 0) < SMALL_POOL_FACTOR * top_k


# Arms added in plan07 S4: gated when present in the records, ignored (not failed) when the run did not include them.
_OPTIONAL_ARMS = frozenset({
    "hybrid_rag", "dense_rag_tm", "hybrid_rag_tm", "llm_modulo_tools", "dentate_hybrid_r", "graphiti_llm",
    "graphiti_gliner", "supersession_filter", "edgemem_style", "date_recency_hybrid",
})


def _arms_that_ran(records: Sequence[Any]) -> set[str]:
    out: set[str] = set()
    for rec in records:
        out.update(_arm_traces(rec).keys())
    return out


def doc_order_report(
    records: Iterable[Any],
    arms: Sequence[str] = RETRIEVAL_ARMS,
    tau_max: float = DOC_ORDER_TAU_MAX,
    min_fraction: float = DOC_ORDER_MIN_FRACTION,
    full_ranking: bool = False,
) -> dict[str, Any]:
    """Per arm: fraction of evaluable samples whose ranking differs from document order (tau < tau_max).

    ``full_ranking=True`` (Section 8): the traces carry the full ranking over all chunks.
    """
    recs = list(records)
    per_arm: dict[str, Any] = {}
    ok_all = True
    ran = _arms_that_ran(recs)
    for arm in arms:
        if arm in _OPTIONAL_ARMS and arm not in ran:
            continue  # an optional arm (hybrid_rag, llm_modulo_tools) that was not part of this run is not gated
        n_eval = n_ok = n_skipped = 0
        for rec in recs:
            raw = _arm_traces(rec).get(arm)
            if raw is None:
                continue
            tr = _as_dict(raw)
            if not _evaluable(tr, full_ranking=full_ranking):
                n_skipped += 1
                continue
            tau = tr.get("kendall_tau_vs_doc_order")
            n_eval += 1
            if tau is not None and float(tau) < tau_max:
                n_ok += 1
        frac = (n_ok / n_eval) if n_eval else 0.0
        arm_ok = n_eval > 0 and frac >= min_fraction
        ok_all = ok_all and arm_ok
        per_arm[arm] = {"evaluable": n_eval, "tau_below_max": n_ok, "fraction": round(frac, 4),
                        "skipped": n_skipped, "ok": arm_ok}
    return {"ok": ok_all, "tau_max": tau_max, "min_fraction": min_fraction, "per_arm": per_arm}


def doc_order_rankings_ok(
    records: Iterable[Any],
    arms: Sequence[str] = RETRIEVAL_ARMS,
    tau_max: float = DOC_ORDER_TAU_MAX,
    min_fraction: float = DOC_ORDER_MIN_FRACTION,
    full_ranking: bool = False,
) -> bool:
    """True iff every retrieval arm has kendall_tau_vs_doc_order < tau_max on >= min_fraction of evaluable samples."""
    return bool(doc_order_report(records, arms, tau_max, min_fraction, full_ranking)["ok"])


def arms_distinct_report(
    records: Iterable[Any],
    arms: Sequence[str] = DISTINCT_CHECK_ARMS,
    max_fraction: float = IDENTICAL_SET_MAX_FRACTION,
    report_arms: Sequence[str] = RETRIEVAL_ARMS,
) -> dict[str, Any]:
    """For every pair of arms: fraction of jointly evaluable samples whose top-k chunk sets are identical."""
    recs = list(records)
    pairs: dict[str, Any] = {}
    ok_all = True
    ran = _arms_that_ran(recs)
    for a, b in itertools.combinations(report_arms, 2):
        n_eval = n_same = n_small = 0
        for rec in recs:
            traces = _arm_traces(rec)
            if a not in traces or b not in traces:
                continue
            ta, tb = _as_dict(traces[a]), _as_dict(traces[b])
            if not (_evaluable(ta, 1) and _evaluable(tb, 1)):
                continue
            # Small candidate pools (n_chunks_total < 2 * top_k) are excluded: two genuinely
            # different rankers must share most of their top-k there (e.g. top-5 of 8 chunks).
            # Rule clarification approved by the user on 2026-11-10 after the EXP-30 primary run
            # (PlanBench, 8 chunks); recorded in plans/plan06.md Section 7 session log.
            if _small_pool(ta) or _small_pool(tb):
                n_small += 1
                continue
            n_eval += 1
            if set(ta.get("ranking_chunk_ids") or []) == set(tb.get("ranking_chunk_ids") or []):
                n_same += 1
        frac = (n_same / n_eval) if n_eval else 1.0
        checked = a in arms and b in arms and not any(x in _OPTIONAL_ARMS and x not in ran for x in (a, b))
        pair_ok = (n_eval > 0 and frac < max_fraction) if checked else None
        if checked:
            ok_all = ok_all and bool(pair_ok)
        pairs[f"{a}|{b}"] = {"evaluable": n_eval, "identical": n_same, "fraction": round(frac, 4),
                             "skipped_small_pool": n_small, "gated": checked, "ok": pair_ok}
    return {"ok": ok_all, "max_fraction": max_fraction, "small_pool_factor": SMALL_POOL_FACTOR, "pairs": pairs}


def arms_distinct_ok(
    records: Iterable[Any],
    arms: Sequence[str] = DISTINCT_CHECK_ARMS,
    max_fraction: float = IDENTICAL_SET_MAX_FRACTION,
) -> bool:
    """True iff for every pair of gated retrieval arms the top-k chunk sets are identical on < max_fraction of samples."""
    return bool(arms_distinct_report(records, arms, max_fraction)["ok"])


# ---------------------------------------------------------------------------------------------
# Section 8 (EXP-31): arms_distinct on the *packed* passage sets, per budget B
# (pre-registered 2026-11-10 before the EXP-31 run, plans/plan06.md Task 8.2)
# ---------------------------------------------------------------------------------------------

PACKED_DISTINCT_ARMS: tuple[str, ...] = ("dense_rag", "hipporag2", "dentate")


def packed_sets_distinct_report(
    cells: Iterable[Mapping[str, Any]],
    arms: Sequence[str] = PACKED_DISTINCT_ARMS,
    max_fraction: float = IDENTICAL_SET_MAX_FRACTION,
) -> dict[str, Any]:
    """Pairwise identical-packed-set rate per budget ``B``.

    ``cells`` are per-``(sample, arm, B)`` records with ``sample_id``, ``budget``, ``arm_id``,
    ``packed_chunk_ids`` (content ids of the packed passages), ``packed_exhausted`` (all chunks were packed)
    and ``n_chunks_total``. A ``(sample, B)`` cell is skipped for a pair when either arm's candidate list is
    exhausted at ``B``, or when ``n_chunks_total < 2 x`` the number of packed passages of either arm (the
    Section 7 ``SMALL_POOL_FACTOR`` rule generalised). The check passes iff, for every pair and every ``B``,
    identical packed sets occur on < ``max_fraction`` of the evaluable cells (a pair/B with no evaluable cell
    is reported as ``vacuous`` and does not fail).
    """
    by_key: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    budgets: set[int] = set()
    for c in cells:
        if c.get("arm_id") not in arms:
            continue
        b = int(c["budget"])
        budgets.add(b)
        by_key.setdefault((str(c["sample_id"]), b), {})[str(c["arm_id"])] = c
    pairs: dict[str, Any] = {}
    ok_all = True
    for a, b_arm in itertools.combinations(arms, 2):
        per_budget: dict[str, Any] = {}
        for B in sorted(budgets):
            n_eval = n_same = n_exh = n_small = 0
            for (sid, bb), traces in by_key.items():
                if bb != B or a not in traces or b_arm not in traces:
                    continue
                ta, tb = traces[a], traces[b_arm]
                if bool(ta.get("packed_exhausted")) or bool(tb.get("packed_exhausted")):
                    n_exh += 1
                    continue
                ia, ib = list(ta.get("packed_chunk_ids") or []), list(tb.get("packed_chunk_ids") or [])
                n_total = min(int(ta.get("n_chunks_total") or 0), int(tb.get("n_chunks_total") or 0))
                if n_total < SMALL_POOL_FACTOR * max(len(ia), len(ib), 1):
                    n_small += 1
                    continue
                n_eval += 1
                if set(ia) == set(ib):
                    n_same += 1
            frac = (n_same / n_eval) if n_eval else 0.0
            ok = (n_eval == 0) or frac < max_fraction
            ok_all = ok_all and ok
            per_budget[str(B)] = {"evaluable": n_eval, "identical": n_same, "fraction": round(frac, 4),
                                  "skipped_exhausted": n_exh, "skipped_small_pool": n_small,
                                  "vacuous": n_eval == 0, "ok": ok}
        pairs[f"{a}|{b_arm}"] = per_budget
    return {"ok": ok_all, "max_fraction": max_fraction, "small_pool_factor": SMALL_POOL_FACTOR, "pairs": pairs}


def packed_sets_distinct_ok(cells: Iterable[Mapping[str, Any]], arms: Sequence[str] = PACKED_DISTINCT_ARMS) -> bool:
    return bool(packed_sets_distinct_report(cells, arms)["ok"])
