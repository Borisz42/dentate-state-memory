"""plan07 S5 / L1: proposition index built from the EXISTING store (ingestion is unchanged: no re-extraction, no LLM).

One short self-contained proposition sentence per hyperedge (and per unary attribute), rendered generically from its
roles / entities / predicate / qualifiers with ``MemoryRenderer.render_edge_nl`` (the renderer the engine already uses),
each carrying a pointer to its source span (provenance id, char range). Retrieval ranks propositions with the same
scoring Dentate uses for edges (the wavefront edge ranking: entity mass + passage mass) FUSED with BM25 over the
proposition text (weighted RRF, k = 60, the constants of the ``hybrid_rag`` arm), then maps each proposition back to
its source passage (best proposition per passage). The packed context therefore stays verbatim source text: the
propositions only change which spans rank first. The index is built lazily at retrieval time and cached in process
(corpus: keyed by ``graph_key`` + merge signature; per-sample: by store file + counts); nothing is written to a store.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.core.types import EdgeProvenance, EpistemicPolarity, HyperEdgeRecord, NodeRecord, UnaryAttributeRecord
from src.retrieval.hybrid_first_stage import BM25Passages, fuse_first_stage

GRAPH_TOP_EDGES = 200  # the head of the wavefront edge ranking that enters the fusion


@dataclass(frozen=True)
class Proposition:
    text: str
    provenance_id: int
    char_start: int
    char_end: int
    kind: str  # "edge" | "attribute"
    ref: int  # edge_id / attr_id


class PropositionIndex:
    def __init__(
        self,
        renderer: Any,
        nodes: Mapping[bytes, NodeRecord],
        edges: Sequence[HyperEdgeRecord],
        attrs: Sequence[UnaryAttributeRecord] | None,
        provenance: Mapping[int, EdgeProvenance],
    ) -> None:
        self.props: list[Proposition] = []
        self.edge_to_prop: dict[int, int] = {}
        node_map = dict(nodes)
        for e in edges:
            prov = provenance.get(e.provenance_id)
            if prov is None or not prov.verbatim_text.strip():
                continue
            text = renderer.render_edge_nl(e, node_map).strip()
            if text and not text.endswith("."):
                text += "."
            self.edge_to_prop[e.edge_id] = len(self.props)
            self.props.append(Proposition(text, e.provenance_id, prov.char_start, prov.char_end, "edge", e.edge_id))
        for a in attrs or ():
            prov = provenance.get(a.provenance_id)
            node = node_map.get(a.entity_cid)
            if prov is None or node is None or not prov.verbatim_text.strip():
                continue
            neg = " not" if a.polarity == EpistemicPolarity.FALSE else ""
            self.props.append(
                Proposition(f"{node.name} is{neg} {a.attribute}.", a.provenance_id, prov.char_start, prov.char_end,
                            "attribute", a.attr_id)
            )
        self._bm25 = BM25Passages(list(range(len(self.props))), [p.text for p in self.props])

    def __len__(self) -> int:
        return len(self.props)

    def rank(
        self, query: str, ranked_edges: Sequence[HyperEdgeRecord], weight: float = 1.0
    ) -> tuple[dict[int, float], dict[str, Any]]:
        """``({provenance_id: score}, trace)``: proposition ranking = weighted RRF of the wavefront edge ranking and
        BM25 over proposition text; a passage scores as its best proposition."""
        graph: dict[int, float] = {}
        for rank, e in enumerate(ranked_edges[:GRAPH_TOP_EDGES]):
            idx = self.edge_to_prop.get(e.edge_id)
            if idx is not None:
                graph[idx] = float(GRAPH_TOP_EDGES - rank)
        bm25 = self._bm25.scores(query)
        fused = fuse_first_stage(graph, bm25, None, weight=weight)
        per_passage: dict[int, float] = {}
        best: dict[int, int] = {}
        for idx, v in fused.items():
            pid = self.props[idx].provenance_id
            if v > per_passage.get(pid, 0.0):
                per_passage[pid], best[pid] = v, idx
        top = sorted(per_passage, key=lambda p: (-per_passage[p], p))[:3]
        trace = {
            "n_propositions": len(self.props), "bm25_matched": len(bm25), "weight": weight,
            "top": [{"pid": p, "proposition": self.props[best[p]].text} for p in top],
        }
        return per_passage, trace
