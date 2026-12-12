"""Ingestion and neural information extraction modules for Dentate v7.1."""

from src.ingestion.ontology import (
    CORE_ENTITY_LABELS,
    RELATION_ONTOLOGY_SPEC,
    UpdatePolicy,
    build_dynamic_ontology_for_context,
    normalize_predicate,
)
from src.ingestion.reconsolidate import (
    MemoryReconsolidationEngine,
)
from src.ingestion.span_relation_models import (
    BaseSpanRelationAdapter,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    GLiNERRelexJointAdapter,
    MockSpanRelationAdapter,
    OfflineGLiNERStubAdapter,
    create_span_relation_adapter,
)
from src.ingestion.neural_ingester import (
    GLiNEROutputPostProcessor,
    NeuralSpanRelationIngester,
)

__all__ = [
    "CORE_ENTITY_LABELS",
    "RELATION_ONTOLOGY_SPEC",
    "UpdatePolicy",
    "build_dynamic_ontology_for_context",
    "normalize_predicate",
    "MemoryReconsolidationEngine",
    "BaseSpanRelationAdapter",
    "ExtractedEntity",
    "ExtractedRelation",
    "ExtractionResult",
    "GLiNERRelexJointAdapter",
    "MockSpanRelationAdapter",
    "OfflineGLiNERStubAdapter",
    "create_span_relation_adapter",
    "GLiNEROutputPostProcessor",
    "NeuralSpanRelationIngester",
]
