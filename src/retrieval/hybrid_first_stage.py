"""plan07 S5 / L3: hybrid first stage for Dentate: BM25 + dense + graph (PPR) rankings of the passages fused by RRF.

The same BM25 implementation (``rank_bm25.BM25Okapi``), tokenizer (``bm25_tokenize``) and RRF constant (``RRF_K`` = 60,
``rrf_fuse``) as the ``hybrid_rag`` arm, applied to Dentate's own passages (provenance spans). Rankings:

* graph: the passages with positive wavefront mass, best first (what the engine ranks by today);
* BM25: only the passages the lexical retriever matched (score > 0), as in the hybrid arm;
* dense (optional): every passage by cosine similarity, when a dense scorer is available.

The fused value replaces the passage ``score`` the coverage-greedy selection uses as its tie-breaker and its fill order.
The lever value is the weight of the BM25 / dense rankings (1.0 = plain RRF).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _shared() -> tuple[Any, Any, int]:
    # lazy: literature_baselines holds the single BM25 tokenizer / RRF of the hybrid arm and imports the engine lazily
    from src.evaluation.literature_baselines import RRF_K, bm25_tokenize, rrf_fuse

    return bm25_tokenize, rrf_fuse, RRF_K


class BM25Passages:
    """A BM25 index over a fixed list of passages (``rank_bm25.BM25Okapi``, tokenizer shared with ``hybrid_rag``)."""

    def __init__(self, pids: Sequence[int], texts: Sequence[str]) -> None:
        from rank_bm25 import BM25Okapi

        tokenize, _rrf, _k = _shared()
        self.pids = list(pids)
        self._tokenize = tokenize
        corpus = [tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    def scores(self, query: str) -> dict[int, float]:
        if self._bm25 is None:
            return {}
        q = self._tokenize(query)
        if not q:
            return {}
        arr = np.asarray(self._bm25.get_scores(q), dtype=np.float64)
        return {pid: float(arr[i]) for i, pid in enumerate(self.pids) if arr[i] > 0.0}


def ranking_of(scores: Mapping[int, float], *, positive_only: bool = True) -> list[int]:
    """Best-first pids (ties by pid, so the order is deterministic)."""
    items = [(pid, sc) for pid, sc in scores.items() if sc > 0.0 or not positive_only]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return [pid for pid, _ in items]


def fuse_first_stage(
    graph: Mapping[int, float],
    bm25: Mapping[int, float] | None = None,
    dense: Mapping[int, float] | None = None,
    *,
    weight: float = 1.0,
) -> dict[int, float]:
    """Weighted RRF over the graph ranking (weight 1) and the BM25 / dense rankings (weight ``weight`` each):
    ``sum_r w_r / (k + rank_r)``, k = 60. With ``weight = 1`` this is ``rrf_fuse`` exactly."""
    _tok, rrf_fuse, k = _shared()
    fused: dict[int, float] = {}
    lists: list[tuple[float, list[int]]] = [(1.0, ranking_of(graph))]
    if bm25:
        lists.append((float(weight), ranking_of(bm25)))
    if dense:
        lists.append((float(weight), ranking_of(dense, positive_only=False)))
    for w, order in lists:
        for pid, v in rrf_fuse([order], k).items():
            fused[pid] = fused.get(pid, 0.0) + w * v
    return fused
