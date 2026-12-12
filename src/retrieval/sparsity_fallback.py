"""plan08 S5 / U2: graph-sparsity fallback (flag ``u2_sparsity_tau``, off by default).

A *segment* is exactly what the engine and the L2 coverage packer see as a passage: one provenance row (a chunk of
the document, or a corpus passage) with non-empty text, i.e. one entry of ``DentateRetrieval.passage_info``. Its
*triple density* is the number of graph triples attributed to it (hyperedges and unary attributes whose
``provenance_id`` is the segment) per 100 segment tokens, the token count being the one the packer uses
(``passage_info[pid]["tokens"]``). A segment with no triple has density 0.

Segments with density below the threshold tau are re-scored by the plan07 hybrid first stage (BM25 + dense, the
RRF of ``hybrid_first_stage`` WITHOUT the graph ranking, because a sparse segment carries no graph signal). The hybrid
rank r (0 = best, among all segments) is mapped onto the graph-score scale by rank matching: the segment gets the r-th
largest graph score of the query (0 beyond the positive graph scores). Dense segments keep their score untouched, so
their relative order is unchanged and the sparse segments enter the same coverage-greedy selection / L2 packer.

Unlike the rejected plan07 L3 (an RRF of graph, BM25 and dense rankings that replaced the score of EVERY segment),
U2 acts only on segments below tau; tau is the 5th percentile of segment density on the R1-R4 dev samples (E5).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.retrieval.hybrid_first_stage import fuse_first_stage, ranking_of

LEVER = "u2_sparsity_tau"
DENSITY_PER_TOKENS = 100.0
E5_PERCENTILE = 5.0
TIE_EPS = 1e-9  # relative: a rescored sparse segment ranks just below the dense segment whose score it takes


def triple_counts(edges: Iterable[Any], attrs: Iterable[Any] | None = None) -> dict[int, int]:
    """``{provenance_id: n_triples}``: hyperedges plus unary attributes attributed to each provenance row."""
    out: dict[int, int] = {}
    for e in edges:
        out[e.provenance_id] = out.get(e.provenance_id, 0) + 1
    for a in attrs or ():
        out[a.provenance_id] = out.get(a.provenance_id, 0) + 1
    return out


def segment_triple_density(
    counts: Mapping[int, int], tokens: Mapping[int, int | float]
) -> dict[int, float]:
    """Triple density per segment: ``100 * n_triples / tokens`` for every segment in ``tokens`` (the packer's segment
    universe and token counts); a segment without triple has density 0.0."""
    return {
        pid: DENSITY_PER_TOKENS * float(counts.get(pid, 0)) / max(1.0, float(tok)) for pid, tok in tokens.items()
    }


def density_threshold(densities: Sequence[float] | np.ndarray, percentile: float = E5_PERCENTILE) -> float:
    """E5: tau = the ``percentile``-th percentile (numpy linear interpolation) of the pooled segment densities."""
    arr = np.asarray(list(densities) if not isinstance(densities, np.ndarray) else densities, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no segment density to take a percentile of")
    return float(np.percentile(arr, percentile))


def sparse_segments(density: Mapping[int, float], tau: float) -> list[int]:
    """Segments strictly below tau (U2 fires on these only), in pid order."""
    return sorted(pid for pid, d in density.items() if d < tau)


def hybrid_order(
    bm25: Mapping[int, float] | None, dense: Mapping[int, float] | None, *, weight: float = 1.0
) -> list[int]:
    """The plan07 hybrid first stage without the graph ranking: pids best first (RRF k = 60 of BM25 and dense)."""
    fused = fuse_first_stage({}, bm25, dense, weight=weight)
    return ranking_of(fused)


def rescore_sparse(
    scores: Mapping[int, float], sparse: Sequence[int], order: Sequence[int]
) -> dict[int, float]:
    """New scores ``{pid: score}`` for the sparse segments that the hybrid order ranks: the hybrid rank r is mapped to the
    r-th largest of the graph ``scores`` (the scale the dense segments are on); 0.0 beyond them. Sparse segments the
    hybrid stage does not rank keep their graph score. Dense segments are not in the result."""
    graph_sorted = sorted((float(v) for v in scores.values()), reverse=True)
    sparse_set = set(sparse)
    out: dict[int, float] = {}
    for rank, pid in enumerate(order):
        if pid in sparse_set:
            base = graph_sorted[rank] if rank < len(graph_sorted) else 0.0
            out[pid] = base * (1.0 - TIE_EPS)  # strictly below the dense segment it ties with (0 stays 0)
    return out


def apply_u2(
    passage_info: dict[int, dict[str, Any]],
    density: Mapping[int, float],
    tau: float,
    bm25: Mapping[int, float] | None,
    dense: Mapping[int, float] | None,
    *,
    weight: float = 1.0,
) -> dict[str, Any]:
    """Re-score the sparse segments of ``passage_info`` in place (``graph_score`` keeps the wavefront mass) and return
    the trace entry (firing counts)."""
    pids = list(passage_info)
    sparse = [p for p in sparse_segments({p: density.get(p, 0.0) for p in pids}, tau)]
    trace: dict[str, Any] = {"tau": tau, "n_segments": len(pids), "n_sparse": len(sparse), "n_rescored": 0}
    if not sparse:
        return trace
    order = hybrid_order(bm25, dense, weight=weight)
    graph_scores = {p: float(passage_info[p]["score"]) for p in pids}
    new = rescore_sparse(graph_scores, sparse, order)
    for pid, sc in new.items():
        passage_info[pid].setdefault("graph_score", passage_info[pid]["score"])
        passage_info[pid]["score"] = sc
    trace["n_rescored"] = len(new)
    trace["sparse_pids"] = sparse[:50]
    return trace


async def u2_sparsity_fallback(
    engine: Any, query_text: str, passage_info: dict[int, dict[str, Any]], edges: Any, attrs: Any, graph_key: Any,
    tau: float,
) -> dict[str, Any]:
    """Engine hook (``DentateV7Engine.prepare_retrieval``): segment density, then the hybrid re-scoring of the sparse
    segments. BM25 and the embedder are only asked when some segment is sparse. Returns the trace entry."""
    from src.pipeline.dentate_engine import _GRAPH_LOAD_LOCK, _capped_thread

    def density_of() -> dict[int, float]:
        if graph_key is not None:  # a shared corpus graph: the per-provenance triple counts are computed once per graph
            with _GRAPH_LOAD_LOCK:
                cached = engine.__dict__.get("_u2_counts_cache")
                if cached is None or cached[0] != (graph_key, len(edges)):
                    cached = ((graph_key, len(edges)), triple_counts(edges, attrs))
                    engine.__dict__["_u2_counts_cache"] = cached
                counts = cached[1]
        else:
            counts = triple_counts(edges, attrs)
        return segment_triple_density(counts, {p: info["tokens"] for p, info in passage_info.items()})

    density = await _capped_thread(density_of)
    n_sparse = sum(1 for d in density.values() if d < tau)
    if n_sparse == 0:
        return {"tau": tau, "n_segments": len(passage_info), "n_sparse": 0, "n_rescored": 0}
    pids = list(passage_info)
    texts = [passage_info[p]["text"] for p in pids]
    bm25 = await _capped_thread(engine._bm25_stage, query_text, pids, texts, graph_key)
    dense, dense_note = await engine._dense_passage_scores(query_text, pids, texts, graph_key)
    trace = await _capped_thread(apply_u2, passage_info, density, tau, bm25, dense)
    trace["dense"] = dense_note
    trace["bm25_matched"] = len(bm25)
    return trace
