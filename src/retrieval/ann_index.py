"""plan07 S5 scale track: one vector-search abstraction for the dense similarity steps that are brute force today.

Call sites (all default OFF; ``ann=None`` keeps the existing code path byte-for-byte):

* Dentate's dense synonymy block, ``ForwardBackwardWavefrontPPR.build_synonymy_pairs(ann=...)``;
* HippoRAG 2 synonymy edges, ``synonymy_edges_blockwise(ann=...)`` (corpus graph) and
  ``FaithfulHippoRAG2Retriever.add_synonymy_edges`` (``retriever.ann``);
* dense / hybrid ranking of a (corpus) matrix, ``DenseRAGArm.ann`` (via :func:`ann_dense_scores`).

Not hooked, on purpose: HippoRAG 2 fact linking and its DPR passage weights. Both min-max normalise over EVERY
fact / passage score (the global minimum is part of the result), and the DPR scores are all fed to PPR as passage
weights, so a top-k index cannot reproduce them; they stay one exact matrix-vector product per query, which is
cheap next to the index build (F x 256 floats).

Backends (``AnnConfig.backend``):

``exact``        blocked numpy matmul, no extra dependency. The reference for every equality test.
``faiss_flat``   ``faiss.IndexFlatIP`` (exact search; same neighbours as ``exact`` up to float rounding of the dot).
``faiss_hnsw``   ``faiss.IndexHNSWFlat`` (approximate; ``hnsw_m``, ``ef_construction``, ``ef_search``).
``faiss_ivf``    ``faiss.IndexIVFFlat`` (approximate; ``nlist``, ``nprobe``).

``faiss-cpu`` is optional: :func:`faiss_available` is False when it is not installed and a FAISS backend then
raises :class:`AnnUnavailable` (callers can fall back with ``AnnConfig.fallback_exact=True``). Vectors are L2-normalised
here, so inner product = cosine.
"""
# ruff: noqa: E501

from __future__ import annotations

import dataclasses
import importlib
import math
from typing import Any

import numpy as np

BACKENDS: tuple[str, ...] = ("exact", "faiss_flat", "faiss_hnsw", "faiss_ivf")
EXACT_BACKENDS: tuple[str, ...] = ("exact", "faiss_flat")
RANGE_MARGIN = 1e-4  # candidate slack, same as the 1e-4 the Dentate block re-verifies against
NO_SCORE = -2.0  # score given to passages beyond the ANN depth (cosine >= -1)


class AnnUnavailable(RuntimeError):
    """A FAISS backend was requested but ``faiss`` is not installed."""


def _import_faiss() -> Any:
    return importlib.import_module("faiss")


def faiss_available() -> bool:
    try:
        _import_faiss()
    except Exception:  # noqa: BLE001 - ImportError, or a broken binary wheel
        return False
    return True


@dataclasses.dataclass(frozen=True)
class AnnConfig:
    backend: str = "exact"
    hnsw_m: int = 32
    ef_construction: int = 200
    ef_search: int = 128
    nlist: int = 0  # 0: ceil(sqrt(n))
    nprobe: int = 16
    min_rows: int = 0  # fewer rows than this: the caller's exact path is used (an index does not pay off)
    depth: int | None = None  # dense ranking: first ``depth`` passages come from the index, None = all of them
    k0: int = 64  # first neighbour count of a range query (quadrupled until the threshold is passed)
    threads: int | None = None
    fallback_exact: bool = False  # FAISS missing -> the exact backend instead of AnnUnavailable

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown ANN backend {self.backend!r}; known: {list(BACKENDS)}")

    @property
    def is_exact_search(self) -> bool:
        return self.backend in EXACT_BACKENDS

    def resolved(self) -> AnnConfig:
        """The config actually used: a FAISS backend degrades to ``exact`` when FAISS is absent and allowed to."""
        if self.backend != "exact" and not faiss_available():
            if self.fallback_exact:
                return dataclasses.replace(self, backend="exact")
            raise AnnUnavailable(f"backend {self.backend!r} needs faiss-cpu, which is not installed")
        return self

    def describe(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def parse_ann(arg: str | None) -> AnnConfig | None:
    """``"faiss_hnsw,ef_search=256"`` -> AnnConfig; None / ``off`` / ``none`` -> None (the existing path)."""
    if arg is None or arg.strip().lower() in ("", "off", "none"):
        return None
    parts = [p.strip() for p in arg.split(",") if p.strip()]
    kw: dict[str, Any] = {"backend": parts[0]}
    fields = {f.name: f for f in dataclasses.fields(AnnConfig)}
    for p in parts[1:]:
        name, _, raw = p.partition("=")
        if name not in fields or name == "backend":
            raise ValueError(f"unknown ANN option {name!r}; known: {sorted(fields)}")
        kw[name] = raw.lower() in ("1", "true", "yes", "on") if name == "fallback_exact" else int(raw)
    return AnnConfig(**kw)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def _order_row(sims: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Best ``k`` by (-similarity, id): the tie rule of the brute-force code (``np.lexsort`` / stable argsort)."""
    o = np.lexsort((ids, -sims))[:k]
    return sims[o], ids[o]


class VectorIndex:
    """Inner-product index over L2-normalised float32 rows. ``search`` returns ``(sims, ids)`` of shape (q, k), each row
    ordered by (-sim, id); rows with fewer than ``k`` hits are padded with ``(-inf, -1)`` (FAISS convention)."""

    def __init__(self, matrix: np.ndarray, cfg: AnnConfig | None = None, *, normalised: bool = False) -> None:
        self.cfg = (cfg or AnnConfig()).resolved()
        m = np.asarray(matrix, dtype=np.float32)
        if m.ndim != 2:
            raise ValueError(f"matrix must be 2-D, got shape {m.shape}")
        self.mat = np.ascontiguousarray(m if normalised else l2_normalise(m))
        self.n, self.dim = self.mat.shape
        self._faiss: Any = None
        self._index: Any = None
        self._quantizer: Any = None  # IVF keeps a reference
        if self.cfg.backend != "exact" and self.n > 0:
            self._build_faiss()

    # -- construction
    def _build_faiss(self) -> None:
        faiss = _import_faiss()
        self._faiss = faiss
        c = self.cfg
        if c.threads:
            faiss.omp_set_num_threads(int(c.threads))
        ip = faiss.METRIC_INNER_PRODUCT
        if c.backend == "faiss_flat":
            idx = faiss.IndexFlatIP(self.dim)
        elif c.backend == "faiss_hnsw":
            idx = faiss.IndexHNSWFlat(self.dim, int(c.hnsw_m), ip)
            idx.hnsw.efConstruction = int(c.ef_construction)
            idx.hnsw.efSearch = int(c.ef_search)
        else:  # faiss_ivf
            nlist = int(c.nlist) or max(1, int(math.ceil(math.sqrt(self.n))))
            nlist = max(1, min(nlist, self.n))
            self._quantizer = faiss.IndexFlatIP(self.dim)
            idx = faiss.IndexIVFFlat(self._quantizer, self.dim, nlist, ip)
            idx.train(self.mat)
            idx.nprobe = int(c.nprobe)
        idx.add(self.mat)
        self._index = idx

    # -- search
    def search(
        self, queries: np.ndarray, k: int, *, block: int = 256, normalised: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(queries, dtype=np.float32) if normalised else l2_normalise(queries)
        k = max(1, min(int(k), self.n)) if self.n else 0
        nq = q.shape[0]
        sims = np.full((nq, k), -np.inf, dtype=np.float32)
        ids = np.full((nq, k), -1, dtype=np.int64)
        if self.n == 0 or k == 0:
            return sims, ids
        if self._index is not None:
            d, i = self._index.search(np.ascontiguousarray(q), k)
            for r in range(nq):
                ok = i[r] >= 0
                s, ix = _order_row(np.asarray(d[r][ok], dtype=np.float32), np.asarray(i[r][ok], dtype=np.int64), k)
                sims[r, : len(s)], ids[r, : len(ix)] = s, ix
            return sims, ids
        for b0 in range(0, nq, block):
            s_block = q[b0 : b0 + block] @ self.mat.T
            for r in range(s_block.shape[0]):
                row = s_block[r]
                if k < self.n:
                    kth = np.partition(row, self.n - k)[self.n - k]
                    cand = np.flatnonzero(row >= kth)
                else:
                    cand = np.arange(self.n)
                s, ix = _order_row(row[cand], cand.astype(np.int64), k)
                sims[b0 + r, : len(s)], ids[b0 + r, : len(ix)] = s, ix
        return sims, ids

    def range_neighbours(
        self, queries: np.ndarray, threshold: float, *, margin: float = RANGE_MARGIN, k0: int | None = None,
        max_k: int | None = None, normalised: bool = False,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per query: ``(ids, sims)`` of the rows with similarity >= ``threshold - margin``, ordered by (-sim, id).

        The neighbour count starts at ``k0`` and is quadrupled for every query whose last hit still passes the
        threshold, up to ``max_k`` (default: all rows). With an exact backend the result therefore does not depend on
        ``k0``; with an approximate one it is whatever the index returns (recall measured by :func:`recall_at_k`)."""
        q = np.ascontiguousarray(queries, dtype=np.float32) if normalised else l2_normalise(queries)
        lim = self.n if max_k is None else min(self.n, int(max_k))
        out: list[tuple[np.ndarray, np.ndarray] | None] = [None] * q.shape[0]
        pending = list(range(q.shape[0]))
        k = min(int(k0 or self.cfg.k0), lim) if lim else 0
        cut = threshold - margin
        while pending and k > 0:
            s, ix = self.search(q[pending], k, normalised=True)
            nxt: list[int] = []
            for pos, r in enumerate(pending):
                good = (ix[pos] >= 0) & (s[pos] >= cut)
                full = k >= lim or not (s[pos, -1] >= cut and ix[pos, -1] >= 0)
                if full:
                    out[r] = (ix[pos][good], s[pos][good])
                else:
                    nxt.append(r)
            pending = nxt
            k = min(k * 4, lim)
        for r in pending:  # lim == 0
            out[r] = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        return [o for o in out if o is not None]


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    """Mean over queries of |approx ∩ exact| / |exact| (ids < 0 are padding)."""
    rec = []
    for a, e in zip(approx_ids, exact_ids):
        es = {int(x) for x in e if x >= 0}
        if es:
            rec.append(len(es & {int(x) for x in a if x >= 0}) / len(es))
    return float(np.mean(rec)) if rec else 1.0


def ann_dense_scores(
    matrix: np.ndarray, query: np.ndarray, cfg: AnnConfig, *, index_cache: dict[Any, VectorIndex] | None = None,
    cache_key: Any = None,
) -> np.ndarray:
    """Cosine score per row like ``_compute_chunk_similarities``, taken from an index: the best ``cfg.depth`` rows (all
    rows when ``depth`` is None or >= n) get their EXACT cosine, every other row gets :data:`NO_SCORE`. With an exact
    backend and ``depth >= n`` the vector is the brute-force one (up to the float rounding of the dot), so a ranking
    built from it is identical; with ``depth < n`` the first ``depth`` ranks are identical and the tail is in index order.
    """
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat[None, :]
    n = mat.shape[0]
    idx = index_cache.get(cache_key) if (index_cache is not None and cache_key is not None) else None
    if idx is None:
        idx = VectorIndex(mat, cfg)
        if index_cache is not None and cache_key is not None:
            index_cache[cache_key] = idx
    depth = n if cfg.depth is None else min(n, int(cfg.depth))
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    _s, ids = idx.search(q[None, :], depth)
    ids = ids[0][ids[0] >= 0]
    scores = np.full(n, NO_SCORE, dtype=np.float32)
    # exact cosine of the retrieved rows, computed like the reference (raw vectors, not the normalised copies)
    qn = float(np.linalg.norm(q)) or 1.0
    rows = mat[ids].astype(np.float32)
    rn = np.linalg.norm(rows, axis=1)
    rn[rn < 1e-9] = 1.0
    scores[ids] = (rows @ q) / (rn * qn)
    return scores
