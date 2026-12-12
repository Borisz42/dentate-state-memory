"""Real ``ArvExtractor`` adapter (plan09 step 1.2, SPEC_arv section 5): the store's own LLM-free ingester.

Wraps the sample's ``NeuralSpanRelationIngester``. A throw-away ingester shares its adapter (same extractor id and label
set as the store: G19 / G20) but has no store and no cache (``bypass_cache=True``), so nothing is ever written to the
sample's store. ``query=""``: no induction over the question. Not exercised by unit tests (no GLiNER weights offline).
"""

from __future__ import annotations

from typing import Any

from src.core.types import EdgeProvenance, HyperEdgeRecord, NodeRecord


class IngesterExtractor:
    def __init__(self, ingester: Any) -> None:
        self.source = ingester
        from src.ingestion.neural_ingester import NeuralSpanRelationIngester

        # the store's frozen label set (G19 / G20): never re-induced from the reasoning text or the question
        self.label_set = getattr(ingester, "label_set", None) or getattr(ingester, "last_label_set", None)
        kw: dict[str, Any] = {}
        if self.label_set is not None:
            kw = dict(
                induce_labels=True, label_set=self.label_set,
                induce_prune_core=getattr(ingester, "induce_prune_core", False),
                induce_entity_labels=getattr(ingester, "induce_entity_labels", False),
                induce_distance_threshold=getattr(ingester, "induce_distance_threshold", 0.30),
                induce_embedder=getattr(ingester, "induce_embedder", None),
                induce_nlp=getattr(ingester, "induce_nlp", None),
                label_set_dir=getattr(ingester, "label_set_dir", None),
            )
        self._ing = NeuralSpanRelationIngester(
            adapter=ingester.adapter,
            store=None,
            bypass_cache=True,
            chunk_size_words=ingester.chunk_size_words,
            chunk_overlap_words=ingester.chunk_overlap_words,
            batch_size=ingester.batch_size,
            chunk_size_tokens=ingester.chunk_size_tokens,
            chunk_overlap_tokens=ingester.chunk_overlap_tokens,
            token_counter=ingester.token_counter,
            batch_token_budget=ingester.batch_token_budget,
            **kw,
        )

    def labels(self, text: str) -> tuple[list[str], list[str]]:
        """Entity / relation labels of the store's extractor, independent of any earlier ``ingest`` call."""
        from src.ingestion import label_induction as li
        from src.ingestion.ontology import build_dynamic_ontology_for_context

        if self.label_set is not None:
            core_e, core_r = build_dynamic_ontology_for_context(text, "")  # as the ingester's own induced path
            return li.effective_labels(self.label_set, core_e, core_r)
        return build_dynamic_ontology_for_context(text, "")

    def entity_spans(self, text: str) -> list[str]:
        if not text.strip():
            return []
        memo = self.__dict__.setdefault("_spans_memo", {})  # deterministic CPU GLiNER: one extraction per exact text
        hit = memo.get(text)
        if hit is None:
            ents, rels = self.labels(text)
            res = self._ing._extract_chunk(text, ents, rels)
            spans = sorted(res.entities, key=lambda e: (e.start, e.end))
            hit = memo[text] = tuple(dict.fromkeys(e.text for e in spans if e.text.strip()))
        return list(hit)

    def ingest(
        self, doc_id: str, text: str
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], dict[int, EdgeProvenance]]:
        nodes, edges, _attrs, prov = self._ing.ingest_document(doc_id, text, query="", store=None, bypass_cache=True)
        return nodes, edges, prov
