"""Canonical neural span and relation extraction adapter for Dentate v7.1.

In Dentate v7.1 (EXP-00 / EXP-10), GLiNERRelexJointAdapter (knowledgator/gliner-relex-large-v1.0)
serves as the sole canonical zero-shot neural span and relation extractor.
All legacy shootout adapters (GLiNERMultitask, ModernGLiNER+GLiREL, Relik) have been purged.
Deterministic MockSpanRelationAdapter (OfflineGLiNERStubAdapter) is retained strictly
for fast offline unit tests and deterministic CI where PyTorch/CUDA is not invoked.

Adheres strictly to Guardrail 7 & 9 (unload PyTorch models and clear CUDA cache between pipeline phases).
"""

from __future__ import annotations

import gc
import inspect
import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.core.backbones import GLINER_MODEL_ID

logger = logging.getLogger(__name__)

DEFAULT_NEURAL_EXTRACTOR_BACKEND: str = "gliner_relex_joint"
DEFAULT_V10_RELATION_THRESHOLD: float = 0.80
DEFAULT_V10_ADJACENCY_THRESHOLD: float = 0.55
RAW_SCORE_CACHE_FLOOR: float = 0.30


@dataclass(slots=True)
class ExtractedEntity:
    start: int
    end: int
    text: str
    label: str
    score: float = 1.0


@dataclass(slots=True)
class ExtractedRelation:
    head_text: str
    tail_text: str
    relation: str
    score: float = 1.0
    head_span: tuple[int, int] | None = None
    tail_span: tuple[int, int] | None = None
    relation_score: float | None = None
    adjacency_score: float | None = None


@dataclass(slots=True)
class ExtractionResult:
    entities: list[ExtractedEntity] = field(default_factory=list)
    relations: list[ExtractedRelation] = field(default_factory=list)
    latency_ms: float = 0.0
    backend_id: str = ""


class BaseSpanRelationAdapter(ABC):
    """Abstract base class for neural span and relation extractors."""

    backend_id: str
    model_id: str

    def __init__(self, model_id: str = "", device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = device
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @abstractmethod
    def load(self) -> None:
        """Load model weights onto target device."""
        ...

    def unload(self) -> None:
        """Release weights and free GPU memory (Flash-Model Guardrails 7 & 9)."""
        self._is_loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @abstractmethod
    def extract(
        self,
        text: str,
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> ExtractionResult:
        """Extract typed entity spans and relation pairs from text."""
        ...

    def extract_batch(
        self,
        texts: Sequence[str],
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> list[ExtractionResult]:
        """Extract typed entity spans and relation pairs across a batch of texts."""
        if relation_threshold is None and adjacency_threshold is None:
            return [self.extract(t, entity_labels, relation_labels, threshold=threshold) for t in texts]
        return [
            self.extract(
                t,
                entity_labels,
                relation_labels,
                threshold=threshold,
                relation_threshold=relation_threshold,
                adjacency_threshold=adjacency_threshold,
            )
            for t in texts
        ]

    def extract_many(
        self,
        texts: Sequence[str],
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        batch_size: int = 1,
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> list[ExtractionResult]:
        """One GPU call over ``texts`` (all sharing one label set); ``batch_size`` is the model's internal batch.
        Default: ``extract_batch`` (adapters without native batching ignore ``batch_size``)."""
        if relation_threshold is None and adjacency_threshold is None:
            return self.extract_batch(texts, entity_labels, relation_labels, threshold=threshold)
        return self.extract_batch(
            texts,
            entity_labels,
            relation_labels,
            threshold=threshold,
            relation_threshold=relation_threshold,
            adjacency_threshold=adjacency_threshold,
        )

    def count_tokens(self, text: str) -> int:
        """Deterministic offline token estimate for adapters without a backing subword tokenizer."""
        if not text:
            return 0
        words = text.split()
        if not words:
            return 0
        return math.ceil(1.3 * len(words)) + sum(map(len, words)) // 4


class IngestBatchOOMError(RuntimeError):
    """CUDA out-of-memory while running a batched ingestion call. Never retried at a smaller batch size automatically:
    that would mix outputs of different batch sizes inside one store version."""


class MockSpanRelationAdapter(BaseSpanRelationAdapter):
    """Deterministic offline adapter for unit testing and offline CI."""

    backend_id: str = "mock"

    def __init__(self, model_id: str = "mock-extractor", device: str = "cpu") -> None:
        super().__init__(model_id=model_id, device=device)
        self._is_loaded = True

    def load(self) -> None:
        self._is_loaded = True

    def unload(self) -> None:
        self._is_loaded = False

    def extract(
        self,
        text: str,
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> ExtractionResult:
        import re
        t0 = time.perf_counter()
        entities: list[ExtractedEntity] = []
        relations: list[ExtractedRelation] = []

        # Simple rule-based mock extractor for common patterns
        # 1. Quoted terms or capitalized entities
        cap_matches = list(re.finditer(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", text))
        for m in cap_matches:
            span_text = m.group(0)
            lbl = "person"
            if any(w in span_text.lower() for w in ("inc", "corp", "company", "foundation", "university", "institute", "group", "whatsapp")):
                lbl = "organization"
            elif any(w in span_text.lower() for w in ("street", "city", "park")):
                lbl = "location"
            entities.append(ExtractedEntity(start=m.start(), end=m.end(), text=span_text, label=lbl, score=0.95))

        # 2. Years and dates
        for m in re.finditer(r"\b(?:in\s+)?(19\d{2}|20\d{2}|January|February|March|April|May|June|July|August|September|October|November|December)\b", text, re.IGNORECASE):
            entities.append(ExtractedEntity(start=m.start(), end=m.end(), text=m.group(0), label="date_or_time", score=0.9))

        # 3. Currency / quantities
        for m in re.finditer(r"\b(\$?\d+(?:\.\d+)?(?:\s*(?:USD|dollars|credits|euros|coins|points|ingots))?)\b", text):
            val_str = m.group(1)
            # Avoid pure 4-digit years matching quantity if possible
            if not (len(val_str) == 4 and val_str.isdigit() and 1900 <= int(val_str) <= 2099):
                entities.append(ExtractedEntity(start=m.start(), end=m.end(), text=val_str, label="quantity_or_money", score=0.85))

        # 4. Known relation mock patterns (e.g. 'founded', 'moved to', 'is in', Horn rules, ledgers, variables)
        for m in re.finditer(r"([A-Z][a-zA-Z0-9]+(?:\s+(?:and\s+)?[A-Z][a-zA-Z0-9]+)*)\s+(?:founded|created)\s+([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)", text):
            subj, obj = m.group(1), m.group(2)
            s_m = re.search(re.escape(subj), text)
            o_m = re.search(re.escape(obj), text)
            h_sp = (s_m.start(), s_m.end()) if s_m else None
            t_sp = (o_m.start(), o_m.end()) if o_m else None
            relations.append(ExtractedRelation(head_text=subj, tail_text=obj, relation="founded by", score=0.9, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"([A-Z][a-zA-Z0-9]+)\s+(?:moved to|went to|journeyed to|travelled to)\s+(?:the\s+)?([A-Za-z0-9]+)", text, re.IGNORECASE):
            subj, obj = m.group(1), m.group(2)
            # Anchor spans to this match (not the first textual occurrence) so repeated subjects keep their own sentence
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(2), m.end(2))
            relations.append(ExtractedRelation(head_text=subj, tail_text=obj, relation="moved to", score=0.9, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"([A-Z][a-zA-Z0-9]+)\s+is\s+located\s+in\s+([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)", text, re.IGNORECASE):
            subj, obj = m.group(1), m.group(2)
            s_m = re.search(re.escape(subj), text)
            o_m = re.search(re.escape(obj), text)
            h_sp = (s_m.start(), s_m.end()) if s_m else None
            t_sp = (o_m.start(), o_m.end()) if o_m else None
            relations.append(ExtractedRelation(head_text=subj, tail_text=obj, relation="located in", score=0.9, head_span=h_sp, tail_span=t_sp))

        # bAbI possession & drop mock actions (offline unit tests)
        for m in re.finditer(r"([A-Z][a-zA-Z0-9]+)\s+(?:picked up|took|got|grabbed)\s+(?:the\s+)?([A-Za-z0-9_]+)(?:\s+(there|here))?", text, re.IGNORECASE):
            subj, obj, deictic = m.group(1), m.group(2), m.group(3)
            s_m = re.search(re.escape(subj), text)
            o_m = re.search(re.escape(obj), text)
            h_sp = (s_m.start(), s_m.end()) if s_m else None
            t_sp = (o_m.start(), o_m.end()) if o_m else None
            entities.append(ExtractedEntity(start=s_m.start() if s_m else m.start(1), end=s_m.end() if s_m else m.end(1), text=subj, label="person", score=0.9))
            entities.append(ExtractedEntity(start=o_m.start() if o_m else m.start(2), end=o_m.end() if o_m else m.end(2), text=obj, label="physical object or item", score=0.9))
            relations.append(ExtractedRelation(head_text=subj, tail_text=obj, relation="carries", score=0.9, head_span=h_sp, tail_span=t_sp))
            if deictic:
                d_m = re.search(rf"\b{re.escape(deictic)}\b", text)
                d_sp = (d_m.start(), d_m.end()) if d_m else None
                relations.append(ExtractedRelation(head_text=obj, tail_text=deictic, relation="located in", score=0.85, head_span=t_sp, tail_span=d_sp))

        for m in re.finditer(r"([A-Z][a-zA-Z0-9]+)\s+(?:dropped|left|put down)\s+(?:the\s+)?([A-Za-z0-9_]+)(?:\s+(there|here))?", text, re.IGNORECASE):
            subj, obj, deictic = m.group(1), m.group(2), m.group(3)
            s_m = re.search(re.escape(subj), text)
            o_m = re.search(re.escape(obj), text)
            h_sp = (s_m.start(), s_m.end()) if s_m else None
            t_sp = (o_m.start(), o_m.end()) if o_m else None
            entities.append(ExtractedEntity(start=s_m.start() if s_m else m.start(1), end=s_m.end() if s_m else m.end(1), text=subj, label="person", score=0.9))
            entities.append(ExtractedEntity(start=o_m.start() if o_m else m.start(2), end=o_m.end() if o_m else m.end(2), text=obj, label="physical object or item", score=0.9))
            relations.append(ExtractedRelation(head_text=subj, tail_text=obj, relation="dropped", score=0.9, head_span=h_sp, tail_span=t_sp))
            if deictic:
                d_m = re.search(rf"\b{re.escape(deictic)}\b", text)
                d_sp = (d_m.start(), d_m.end()) if d_m else None
                relations.append(ExtractedRelation(head_text=obj, tail_text=deictic, relation="located in", score=0.85, head_span=t_sp, tail_span=d_sp))

        # 5. Horn rules mock pattern: If ... then ... or All ... are ...
        for m in re.finditer(r"if\s+(?:someone|something|[A-Za-z0-9_]+)\s+(?:is|are)\s+([^,\.]+?)\s+then\s+(?:they|it|[A-Za-z0-9_]+)\s+(?:is|are)\s+(not\s+)?([^,\.]+)", text, re.IGNORECASE):
            ant = m.group(1).strip()
            neg = m.group(2)
            conseq = m.group(3).strip()
            conseq_full = f"not {conseq}" if neg else conseq
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(3), m.end(3))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=ant, label="logical_condition_or_trait", score=0.9))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=conseq, label="logical_condition_or_trait", score=0.9))
            relations.append(ExtractedRelation(head_text=ant, tail_text=conseq_full, relation="implies rule", score=0.9, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"all\s+([^,\.]+?)\s+(?:people|things|block[s]?|items)\s+are\s+(not\s+)?([^,\.]+)", text, re.IGNORECASE):
            ant = m.group(1).strip()
            neg = m.group(2)
            conseq = m.group(3).strip()
            conseq_full = f"not {conseq}" if neg else conseq
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(3), m.end(3))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=ant, label="logical_condition_or_trait", score=0.9))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=conseq, label="logical_condition_or_trait", score=0.9))
            relations.append(ExtractedRelation(head_text=ant, tail_text=conseq_full, relation="implies rule", score=0.9, head_span=h_sp, tail_span=t_sp))

        # 6. Unary attributes / copula: Anne is furry / Bob is not quiet / Block A is clear
        if not text.strip().lower().startswith(("if ", "all ")):
            for sent_m in re.finditer(r"\b([A-Z][a-zA-Z0-9_]*|Block\s+[A-Za-z0-9_]+)\s+(?:is|was)\s+(not\s+)?([a-z]+(?:\s+[a-z]+)?)\b", text, re.IGNORECASE):
                subj = sent_m.group(1).strip()
                neg = sent_m.group(2)
                attr = sent_m.group(3).strip()
                if attr.lower() not in ("here", "there", "now", "then", "true", "false", "unknown"):
                    h_sp = (sent_m.start(1), sent_m.end(1))
                    t_sp = (sent_m.start(3), sent_m.end(3))
                    entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=subj, label="person" if "block" not in subj.lower() else "object_or_item", score=0.9))
                    entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=attr, label="adjective_or_state_attribute", score=0.9))
                    rel_name = "is not or lacks attribute" if neg else "has attribute"
                    relations.append(ExtractedRelation(head_text=subj, tail_text=attr, relation=rel_name, score=0.9, head_span=h_sp, tail_span=t_sp))

        # 7. Ledgers: Initial balance, deposit, withdraw
        for m in re.finditer(r"\b(?:account\s+)?([A-Za-z0-9_]+)\s*(?:initial balance|starting balance|starts with|began with)\s*(?:of|is|:)?\s*(\$?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?\b", text, re.IGNORECASE):
            acc = m.group(1).strip()
            val = m.group(2).strip()
            unit = (m.group(3) or "credits").strip()
            val_full = f"{val} {unit}".strip()
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(2), m.end())
            # Anti-year check
            if not (len(val.replace("$", "")) == 4 and val.replace("$", "").isdigit() and 1900 <= int(val.replace("$", "")) <= 2099 and not m.group(3)):
                entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=acc, label="financial_account_or_variable", score=0.95))
                entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=val_full, label="quantity_or_money", score=0.95))
                relations.append(ExtractedRelation(head_text=acc, tail_text=val_full, relation="initial balance", score=0.95, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"\b(?:deposit|deposited|add|added|credit|credited)\s*(\$?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?\s*(?:to|into)\s*(?:account\s+)?([A-Za-z0-9_]+)\b", text, re.IGNORECASE):
            val = m.group(1).strip()
            unit = (m.group(2) or "credits").strip()
            acc = m.group(3).strip()
            val_full = f"{val} {unit}".strip()
            h_sp = (m.start(3), m.end(3))
            t_sp = (m.start(1), m.end(2) if m.group(2) else m.end(1))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=acc, label="financial_account_or_variable", score=0.95))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=val_full, label="quantity_or_money", score=0.95))
            relations.append(ExtractedRelation(head_text=acc, tail_text=val_full, relation="deposited or added", score=0.95, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"\b(?:withdraw|withdrew|subtract|subtracted|debit|debited|spent)\s*(\$?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?\s*(?:from)\s*(?:account\s+)?([A-Za-z0-9_]+)\b", text, re.IGNORECASE):
            val = m.group(1).strip()
            unit = (m.group(2) or "credits").strip()
            acc = m.group(3).strip()
            val_full = f"{val} {unit}".strip()
            h_sp = (m.start(3), m.end(3))
            t_sp = (m.start(1), m.end(2) if m.group(2) else m.end(1))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=acc, label="financial_account_or_variable", score=0.95))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=val_full, label="quantity_or_money", score=0.95))
            relations.append(ExtractedRelation(head_text=acc, tail_text=val_full, relation="withdrew or deducted", score=0.95, head_span=h_sp, tail_span=t_sp))

        # 8. Variable & Key assignments: VAR_1 = 12345, VAR_2 = VAR_1, KEY_ADMIN = uuid
        for m in re.finditer(r"\b(VAR_\d+)\s*=\s*(\d+)\b", text, re.IGNORECASE):
            v_name, v_val = m.group(1).upper(), m.group(2)
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(2), m.end(2))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=v_name, label="financial_account_or_variable", score=0.95))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=v_val, label="quantity_or_money", score=0.95))
            relations.append(ExtractedRelation(head_text=v_name, tail_text=v_val, relation="assigned to or equals", score=0.95, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"\b(VAR_\d+)\s*=\s*(VAR_\d+)\b", text, re.IGNORECASE):
            src_v, dst_v = m.group(1).upper(), m.group(2).upper()
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(2), m.end(2))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=src_v, label="financial_account_or_variable", score=0.95))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=dst_v, label="financial_account_or_variable", score=0.95))
            relations.append(ExtractedRelation(head_text=src_v, tail_text=dst_v, relation="assigned to or equals", score=0.95, head_span=h_sp, tail_span=t_sp))

        for m in re.finditer(r"\b(KEY_[A-Za-z0-9_]+)\s*=\s*([a-f0-9\-]{8,}|[A-Za-z0-9_]{6,})\b", text, re.IGNORECASE):
            k_name, k_val = m.group(1), m.group(2)
            h_sp = (m.start(1), m.end(1))
            t_sp = (m.start(2), m.end(2))
            entities.append(ExtractedEntity(start=h_sp[0], end=h_sp[1], text=k_name, label="security_key_or_code", score=0.95))
            entities.append(ExtractedEntity(start=t_sp[0], end=t_sp[1], text=k_val, label="security_key_or_code", score=0.95))
            relations.append(ExtractedRelation(head_text=k_name, tail_text=k_val, relation="points to or requires", score=0.95, head_span=h_sp, tail_span=t_sp))

        latency = (time.perf_counter() - t0) * 1000.0
        return ExtractionResult(entities=entities, relations=relations, latency_ms=latency, backend_id=self.backend_id)


# Deterministic offline stub alias for fast unit tests
OfflineGLiNERStubAdapter = MockSpanRelationAdapter


class GLiNERRelexJointAdapter(BaseSpanRelationAdapter):
    """knowledgator/gliner-relex-large-v1.0 (Joint zero-shot NER + RE)."""

    backend_id: str = "gliner_relex_joint"

    def __init__(
        self,
        model_id: str = GLINER_MODEL_ID,
        device: str = "cuda",
    ) -> None:
        super().__init__(model_id=model_id, device=device)
        self._model = None

    def load(self) -> None:
        if self._is_loaded and self._model is not None:
            return
        from gliner import GLiNER
        import torch
        dev = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        try:
            self._model = GLiNER.from_pretrained(self.model_id).to(dev)
            if dev == "cuda":
                self._model = self._model.half()
        except Exception as e:
            # Fallback to base model if large is unavailable or OOMs
            logger.warning(f"Failed to load {self.model_id}: {e}. Falling back to knowledgator/gliner-relex-base-v1.0")
            self.model_id = "knowledgator/gliner-relex-base-v1.0"
            self._model = GLiNER.from_pretrained(self.model_id).to(dev)
            if dev == "cuda":
                self._model = self._model.half()
        self._is_loaded = True

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            del self._model
            self._model = None
        super().unload()

    def count_tokens(self, text: str) -> int:
        """Count subword tokens using the loaded GLiNER model's transformer tokenizer (without special tokens)."""
        if not text:
            return 0
        if not self._is_loaded or self._model is None:
            self.load()
        dp = getattr(self._model, "data_processor", None)
        tok = getattr(dp, "transformer_tokenizer", None) if dp is not None else None
        if tok is None:
            tok = getattr(self._model, "tokenizer", None)
        if tok is None:
            raise RuntimeError("GLiNER transformer_tokenizer is unavailable on the loaded model.")
        if hasattr(tok, "encode"):
            return len(tok.encode(text, add_special_tokens=False))
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def extract(
        self,
        text: str,
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> ExtractionResult:
        if not self._is_loaded or self._model is None:
            self.load()

        t0 = time.perf_counter()
        entities: list[ExtractedEntity] = []
        relations: list[ExtractedRelation] = []
        populate_tier_scores = relation_threshold is not None or adjacency_threshold is not None

        try:
            # Check if GLiNER model has joint relation inference
            if hasattr(self._model, "predict_relations"):
                th_kw = _threshold_kwargs(
                    self._model.predict_relations, threshold, relation_threshold, adjacency_threshold
                )
                ents, rels = self._model.predict_relations(
                    text,
                    labels=list(entity_labels),
                    relations=list(relation_labels),
                    **th_kw,
                )
                for ent in ents:
                    entities.append(
                        ExtractedEntity(
                            start=int(ent.get("start", 0)),
                            end=int(ent.get("end", 0)),
                            text=ent.get("text", ""),
                            label=ent.get("label", ""),
                            score=float(ent.get("score", 1.0)),
                        )
                    )
                for r in rels:
                    head_info = r.get("head", {})
                    tail_info = r.get("tail", {})
                    head_text = head_info.get("text", "") if isinstance(head_info, dict) else str(head_info)
                    tail_text = tail_info.get("text", "") if isinstance(tail_info, dict) else str(tail_info)

                    head_span = None
                    if isinstance(head_info, dict) and "start" in head_info and "end" in head_info:
                        head_span = (int(head_info["start"]), int(head_info["end"]))
                    elif "head_span" in r and r["head_span"]:
                        head_span = (int(r["head_span"][0]), int(r["head_span"][1]))
                    elif head_text:
                        for e in entities:
                            if e.text == head_text:
                                head_span = (e.start, e.end)
                                break

                    tail_span = None
                    if isinstance(tail_info, dict) and "start" in tail_info and "end" in tail_info:
                        tail_span = (int(tail_info["start"]), int(tail_info["end"]))
                    elif "tail_span" in r and r["tail_span"]:
                        tail_span = (int(r["tail_span"][0]), int(r["tail_span"][1]))
                    elif tail_text:
                        for e in entities:
                            if e.text == tail_text:
                                tail_span = (e.start, e.end)
                                break

                    score_val = float(r.get("score", 1.0))
                    rel_score_val = (
                        (float(r["relation_score"]) if r.get("relation_score") is not None else score_val)
                        if populate_tier_scores
                        else None
                    )
                    adj_score_val = (
                        (float(r["adjacency_score"]) if r.get("adjacency_score") is not None else score_val)
                        if populate_tier_scores
                        else None
                    )
                    relations.append(
                        ExtractedRelation(
                            head_text=head_text,
                            tail_text=tail_text,
                            relation=r.get("relation", ""),
                            score=score_val,
                            head_span=head_span,
                            tail_span=tail_span,
                            relation_score=rel_score_val,
                            adjacency_score=adj_score_val,
                        )
                    )
            elif hasattr(self._model, "predict_entities"):
                ents = self._model.predict_entities(text, list(entity_labels), threshold=threshold)
                for ent in ents:
                    entities.append(
                        ExtractedEntity(
                            start=int(ent.get("start", 0)),
                            end=int(ent.get("end", 0)),
                            text=ent.get("text", ""),
                            label=ent.get("label", ""),
                            score=float(ent.get("score", 1.0)),
                        )
                    )
        except Exception as e:
            logger.error(f"GLiNERRelexJoint extraction error: {e}")

        latency = (time.perf_counter() - t0) * 1000.0
        return ExtractionResult(entities=entities, relations=relations, latency_ms=latency, backend_id=self.backend_id)

    def extract_batch(
        self,
        texts: Sequence[str],
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> list[ExtractionResult]:
        """Extract typed entities and relations across a batch of texts on GPU."""
        if not texts:
            return []
        if not self._is_loaded or self._model is None:
            self.load()

        import torch

        populate_tier_scores = relation_threshold is not None or adjacency_threshold is not None

        # Check if the underlying model has native batch_predict_relations
        if hasattr(self._model, "batch_predict_relations"):
            t0 = time.perf_counter()
            try:
                th_kw = _threshold_kwargs(
                    self._model.batch_predict_relations, threshold, relation_threshold, adjacency_threshold
                )
                with torch.inference_mode():
                    batch_out = self._model.batch_predict_relations(
                        list(texts),
                        labels=list(entity_labels),
                        relations=list(relation_labels),
                        **th_kw,
                    )
                elapsed = (time.perf_counter() - t0) * 1000.0
                per_item_ms = elapsed / max(1, len(texts))
                results: list[ExtractionResult] = []
                for item in batch_out:
                    ents_raw, rels_raw = item if isinstance(item, (tuple, list)) and len(item) == 2 else ([], [])
                    results.append(
                        _parse_relex_item(
                            ents_raw, rels_raw, per_item_ms, self.backend_id,
                            populate_tier_scores=populate_tier_scores,
                        )
                    )
                return results
            except Exception as e:
                logger.warning(f"batch_predict_relations failed ({e}), falling back to iterative inference.")

        # Robust fallback: iterate under torch.inference_mode()
        results: list[ExtractionResult] = []
        with torch.inference_mode():
            for text in texts:
                if populate_tier_scores:
                    results.append(
                        self.extract(
                            text,
                            entity_labels,
                            relation_labels,
                            threshold=threshold,
                            relation_threshold=relation_threshold,
                            adjacency_threshold=adjacency_threshold,
                        )
                    )
                else:
                    results.append(self.extract(text, entity_labels, relation_labels, threshold=threshold))
        return results

    def extract_many(
        self,
        texts: Sequence[str],
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        batch_size: int = 1,
        threshold: float = 0.30,
        *,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
    ) -> list[ExtractionResult]:
        """Batched joint entity+relation extraction: ``model.inference(texts, ..., batch_size=batch_size)`` (the
        installed gliner has no ``batch_predict_relations``, so ``extract_batch`` runs one forward pass per text).
        Deterministic for a fixed order and batch size; a CUDA OOM raises ``IngestBatchOOMError`` (no fallback)."""
        if not texts:
            return []
        if not self._is_loaded or self._model is None:
            self.load()
        populate_tier_scores = relation_threshold is not None or adjacency_threshold is not None
        if int(batch_size) <= 1 or not hasattr(self._model, "inference"):
            if populate_tier_scores:
                return self.extract_batch(
                    texts,
                    entity_labels,
                    relation_labels,
                    threshold=threshold,
                    relation_threshold=relation_threshold,
                    adjacency_threshold=adjacency_threshold,
                )
            return self.extract_batch(texts, entity_labels, relation_labels, threshold=threshold)

        import torch

        t0 = time.perf_counter()
        th_kw = _threshold_kwargs(self._model.inference, threshold, relation_threshold, adjacency_threshold)
        try:
            with torch.inference_mode():
                ents_all, rels_all = self._model.inference(
                    list(texts),
                    list(entity_labels),
                    relations=list(relation_labels),
                    batch_size=int(batch_size),
                    return_relations=True,
                    **th_kw,
                )
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError subclasses RuntimeError
            if "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError":
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                raise IngestBatchOOMError(
                    f"CUDA out of memory in a batched GLiNER-Relex call ({len(texts)} windows, batch_size={batch_size}). "
                    f"Lower --gliner-batch (and rebuild the whole store version: a store must be built with one batch "
                    f"size). Original error: {str(e)[:200]}"
                ) from e
            raise
        per_item_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))
        return [
            _parse_relex_item(
                ents, rels, per_item_ms, self.backend_id, populate_tier_scores=populate_tier_scores
            )
            for ents, rels in zip(ents_all, rels_all)
        ]


def _threshold_kwargs(
    fn: Any,
    threshold: float,
    relation_threshold: float | None,
    adjacency_threshold: float | None,
) -> dict[str, Any]:
    """Dispatch separate relation/adjacency thresholds when accepted by ``fn``; byte-identical when both are None."""
    if relation_threshold is None and adjacency_threshold is None:
        return {"threshold": threshold}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {}
    rel_accepted = True
    adj_accepted = True
    if relation_threshold is not None:
        if "relation_threshold" in params or has_varkw:
            kw["relation_threshold"] = relation_threshold
        else:
            rel_accepted = False
    if adjacency_threshold is not None:
        if "adjacency_threshold" in params or has_varkw:
            kw["adjacency_threshold"] = adjacency_threshold
        else:
            adj_accepted = False
    if rel_accepted and adj_accepted:
        kw["threshold"] = threshold
    else:
        kw["threshold"] = min(t for t in (threshold, relation_threshold, adjacency_threshold) if t is not None)
    return kw


def _span_of(info: Any, r: dict, key: str, text: str, ents: list[ExtractedEntity]) -> tuple[int, int] | None:
    if isinstance(info, dict) and "start" in info and "end" in info:
        return (int(info["start"]), int(info["end"]))
    if f"{key}_span" in r and r[f"{key}_span"]:
        return (int(r[f"{key}_span"][0]), int(r[f"{key}_span"][1]))
    if text:
        for e in ents:
            if e.text == text:
                return (e.start, e.end)
    return None


def _parse_relex_item(
    ents_raw: Sequence[dict],
    rels_raw: Sequence[dict],
    latency_ms: float,
    backend_id: str,
    *,
    populate_tier_scores: bool = False,
) -> ExtractionResult:
    """Same parsing as ``GLiNERRelexJointAdapter.extract`` for one text's (entities, relations)."""
    ents = [
        ExtractedEntity(
            start=int(e.get("start", 0)),
            end=int(e.get("end", 0)),
            text=e.get("text", ""),
            label=e.get("label", ""),
            score=float(e.get("score", 1.0)),
        )
        for e in ents_raw
    ]
    rels: list[ExtractedRelation] = []
    for r in rels_raw:
        h_info = r.get("head", {})
        t_info = r.get("tail", {})
        h_text = h_info.get("text", "") if isinstance(h_info, dict) else str(h_info)
        t_text = t_info.get("text", "") if isinstance(t_info, dict) else str(t_info)
        score_val = float(r.get("score", 1.0))
        rel_score_val = (
            (float(r["relation_score"]) if r.get("relation_score") is not None else score_val)
            if populate_tier_scores
            else None
        )
        adj_score_val = (
            (float(r["adjacency_score"]) if r.get("adjacency_score") is not None else score_val)
            if populate_tier_scores
            else None
        )
        rels.append(
            ExtractedRelation(
                head_text=h_text,
                tail_text=t_text,
                relation=r.get("relation", ""),
                score=score_val,
                head_span=_span_of(h_info, r, "head", h_text, ents),
                tail_span=_span_of(t_info, r, "tail", t_text, ents),
                relation_score=rel_score_val,
                adjacency_score=adj_score_val,
            )
        )
    return ExtractionResult(entities=ents, relations=rels, latency_ms=latency_ms, backend_id=backend_id)


def create_span_relation_adapter(
    backend_id: str = DEFAULT_NEURAL_EXTRACTOR_BACKEND,
    device: str = "cuda",
) -> BaseSpanRelationAdapter:
    """Factory for instantiating canonical neural span and relation adapters."""
    b_id = backend_id.lower().strip()
    if b_id in ("mock", "mock_extractor", "offline", "stub", "offline_gliner_stub"):
        return MockSpanRelationAdapter(device="cpu")
    elif b_id in ("gliner_relex_joint", "relex", "gliner"):
        return GLiNERRelexJointAdapter(device=device)
    else:
        logger.warning(
            "Unknown or unsupported backend_id '%s', defaulting to GLiNERRelexJointAdapter (or mock if offline)",
            backend_id,
        )
        if b_id == "offline":
            return MockSpanRelationAdapter(device="cpu")
        return GLiNERRelexJointAdapter(device=device)
