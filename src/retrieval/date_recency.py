"""Date-recency Hybrid helpers: near-duplicate deduplication keeping latest and chronological sorting (plan09 S.9c).

Fixed constants (G16): never tuned on test.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from src.evaluation.budget import ScoredPassage

NEAR_DUP_COSINE_MIN: float = 0.85
NEAR_DUP_RANK1_MARGIN: float = 0.03
NEAR_DUP_HARD_COSINE: float = 0.92


def chronological_order_key(pid: int, epoch_day: int | None) -> tuple[int, int, int]:
    """Sort key placing dated passages oldest-first and undated passages after in document order."""
    if epoch_day is not None:
        return (0, int(epoch_day), int(pid))
    return (1, int(pid), int(pid))


def dedup_near_duplicates_keep_latest(
    cands: Sequence[ScoredPassage],
    embeddings: np.ndarray,
    epoch_days: Mapping[int, int | None],
) -> tuple[list[ScoredPassage], int]:
    """Collapse connected near-duplicate components in ``cands`` keeping only the latest candidate per component.

    Uses the rank-1 margin rule: undirected edge ``(a, b)`` iff
    ``S_ab >= 0.85 and (S_ab - s2(a) >= 0.03 or S_ab - s2(b) >= 0.03 or S_ab >= 0.92)``.
    Returns ``(surviving_cands_in_input_order, n_dropped)``.
    """
    m = len(cands)
    if m <= 1:
        return list(cands), 0

    pids = [int(c.passage_id) for c in cands]
    u = np.asarray(embeddings[pids], dtype=np.float32)
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    u = u / norms
    sim = u @ u.T
    np.fill_diagonal(sim, -np.inf)

    if m >= 3:
        s2 = np.partition(sim, -2, axis=1)[:, -2]
    else:
        s2 = np.zeros(m, dtype=np.float32)

    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in range(m):
        for b in range(a + 1, m):
            s_ab = float(sim[a, b])
            if s_ab >= NEAR_DUP_COSINE_MIN and (
                s_ab - float(s2[a]) >= NEAR_DUP_RANK1_MARGIN
                or s_ab - float(s2[b]) >= NEAR_DUP_RANK1_MARGIN
                or s_ab >= NEAR_DUP_HARD_COSINE
            ):
                union(a, b)

    components: dict[int, list[int]] = {}
    for idx in range(m):
        components.setdefault(find(idx), []).append(idx)

    def _keep_key(idx: int) -> tuple[int, int]:
        pid = int(cands[idx].passage_id)
        day = epoch_days.get(pid)
        return (int(day) if day is not None else -(10**9), pid)

    kept_indices = sorted(max(comp, key=_keep_key) for comp in components.values())
    surviving = [cands[idx] for idx in kept_indices]
    return surviving, m - len(surviving)
