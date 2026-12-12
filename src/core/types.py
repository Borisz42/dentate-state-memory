"""Core types and data models for Dentate v7.0.

Provides immutable/slotted records with a single canonical 16-byte BLAKE3 CID,
multi-entity role bindings (fixing RC #10 & RC #11), first-class UnaryAttributeRecord
(fixing RC #9), and HyperPath chaining.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
from typing import Sequence
import numpy as np

ACTIVE_INFINITY: int = 2_147_483_647


def blake3_cid(text: str, prefix: str = "") -> bytes:
    """Deterministic 16-byte content/entity identifier (uses blake3 if installed, else blake2b-16)."""
    norm = f"{prefix}:{text.strip().lower()}".encode("utf-8")
    try:
        import blake3
        return blake3.blake3(norm).digest(length=16)
    except ImportError:
        return hashlib.blake2b(norm, digest_size=16).digest()


def matryoshka_project_and_quantize(
    vector: np.ndarray | Sequence[float],
    target_dim: int = 256,
    quantize_int8: bool = True,
) -> np.ndarray:
    """Slice a full embedding to Matryoshka dimension D, L2-normalize, and optionally quantize to int8."""
    arr = np.asarray(vector, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[np.newaxis, :]

    sliced = arr[:, :target_dim]
    norms = np.linalg.norm(sliced, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normalized = sliced / norms

    if quantize_int8:
        out = np.clip(np.round(normalized * 127.0), -127, 127).astype(np.int8)
    else:
        out = normalized.astype(np.float32)

    return out[0] if is_1d else out


def dequantize_int8_vector(vec: np.ndarray) -> np.ndarray:
    """Restore an int8-quantized vector to L2-normalized float32."""
    arr = np.asarray(vec, dtype=np.float32) / 127.0
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class NodeType(IntEnum):
    ENTITY = 1
    CONCEPT = 2
    QUANTITY = 3
    TIME = 4
    RULE = 5
    PASSAGE = 6


class EpistemicPolarity(IntEnum):
    TRUE = 1
    FALSE = 0
    UNCERTAIN = -1

    @classmethod
    def from_symbol(cls, sym: str) -> EpistemicPolarity:
        mapping = {
            "T": cls.TRUE,
            "TRUE": cls.TRUE,
            "1": cls.TRUE,
            "F": cls.FALSE,
            "FALSE": cls.FALSE,
            "0": cls.FALSE,
            "U": cls.UNCERTAIN,
            "UNCERTAIN": cls.UNCERTAIN,
            "-1": cls.UNCERTAIN,
        }
        return mapping.get(str(sym).upper().strip(), cls.TRUE)


class RoleType(IntEnum):
    SUBJECT = 1
    OBJECT = 2
    TARGET_LOCATION = 3
    RECIPIENT = 4
    INSTRUMENT = 5
    ANTECEDENT = 6
    CONSEQUENT = 7
    TIME = 8
    ATTRIBUTE = 9
    UNIT = 10


@dataclass(slots=True)
class NodeRecord:
    cid: bytes                              # 16-byte canonical ID (SINGLE key across all dicts!)
    name: str                               # Canonical surface name (e.g., "Andy Rubin")
    node_type: NodeType = NodeType.ENTITY
    entity_label: str = "entity"            # e.g., "person", "organization", "location", "variable"
    aliases: set[str] = field(default_factory=set)
    embedding: np.ndarray | None = None     # 256-D int8 Matryoshka vector


@dataclass(slots=True)
class UnaryAttributeRecord:
    """First-class unary property (e.g. 'Anne is furry', 'block a is clear') — fixes RC #9."""
    attr_id: int
    entity_cid: bytes
    attribute: str                          # Normalized adjective/state token, e.g. "furry", "clear"
    polarity: EpistemicPolarity = EpistemicPolarity.TRUE
    t_start: int = 0
    t_end: int = ACTIVE_INFINITY
    t_qualifier: str = ""
    provenance_id: int = 0
    confidence: float = 1.0
    qualifiers: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.t_end == ACTIVE_INFINITY

    @property
    def subject_cids(self) -> list[bytes]:
        return list(self.role_bindings.get(RoleType.SUBJECT, ()) or self.role_bindings.get(RoleType.ANTECEDENT, ()))

    @property
    def object_cids(self) -> list[bytes]:
        return list(
            self.role_bindings.get(RoleType.OBJECT, ())
            or self.role_bindings.get(RoleType.TARGET_LOCATION, ())
            or self.role_bindings.get(RoleType.RECIPIENT, ())
            or self.role_bindings.get(RoleType.CONSEQUENT, ())
        )


@dataclass(slots=True)
class HyperEdgeRecord:
    """N-ary stateful hyperedge with multi-entity role lists (fixes RC #10)."""
    edge_id: int
    predicate: str                          # Canonical relation, e.g. "located_in", "deposit", "implies_rule"
    role_bindings: dict[RoleType, list[bytes]] = field(default_factory=dict)
    polarity: EpistemicPolarity = EpistemicPolarity.TRUE
    t_start: int = 0
    t_end: int = ACTIVE_INFINITY
    t_qualifier: str = ""                   # Explicit point-in-time / session string (e.g. "2024-06-10")
    quantity_val: float | None = None       # Numeric value for ledger/quantity edges (e.g. 500.0, -30.0)
    quantity_unit: str = ""                 # Unit string (e.g. "credits", "USD", "platinum ingots")
    provenance_id: int = 0
    confidence: float = 1.0
    qualifiers: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.t_end == ACTIVE_INFINITY

    @property
    def subject_cids(self) -> list[bytes]:
        return list(self.role_bindings.get(RoleType.SUBJECT, ()) or self.role_bindings.get(RoleType.ANTECEDENT, ()))

    @property
    def object_cids(self) -> list[bytes]:
        return list(
            self.role_bindings.get(RoleType.OBJECT, ())
            or self.role_bindings.get(RoleType.TARGET_LOCATION, ())
            or self.role_bindings.get(RoleType.RECIPIENT, ())
            or self.role_bindings.get(RoleType.CONSEQUENT, ())
        )

    def get_role_cids(self, role: RoleType) -> list[bytes]:
        return list(self.role_bindings.get(role, ()))

    def get_primary_role_cid(self, role: RoleType) -> bytes | None:
        cids = self.role_bindings.get(role)
        return cids[0] if cids else None

    def all_entity_cids(self) -> list[bytes]:
        out: list[bytes] = []
        for cids in self.role_bindings.values():
            for c in cids:
                if c not in out:
                    out.append(c)
        return out


@dataclass(slots=True)
class EdgeProvenance:
    provenance_id: int
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int
    verbatim_text: str
    chunk_cid: bytes
    embedding: np.ndarray | None = None


@dataclass(slots=True)
class HyperPath:
    """First-class multi-hop path chain Pi = (e_1, e_2, ..., e_m) connecting seed -> bridge -> target."""
    path_id: str
    edges: list[HyperEdgeRecord]
    bridge_entity_cids: list[bytes] = field(default_factory=list)
    provenance_ids: list[int] = field(default_factory=list)
    fwd_wave_score: float = 0.0
    bwd_wave_score: float = 0.0
    path_coherence_score: float = 0.0
    is_temporally_monotonic: bool = True

    @property
    def all_node_cids(self) -> list[bytes]:
        """All unique entity CIDs involved across bridge nodes and hyperedges."""
        cids: list[bytes] = list(self.bridge_entity_cids)
        for e in self.edges:
            for c in e.all_entity_cids():
                if c not in cids:
                    cids.append(c)
        return cids

    def to_readable_string(self, nodes_by_cid: dict[bytes, NodeRecord] | None = None) -> str:
        """Render hyperpath as human/LLM-readable edge chain."""
        nodes = nodes_by_cid or {}
        edge_strs = [format_hyperedge_readable(e, nodes) for e in self.edges]
        return " -> ".join(edge_strs) if edge_strs else f"[Path {self.path_id}: empty]"


def format_hyperedge_readable(
    edge: HyperEdgeRecord,
    nodes_by_cid: dict[bytes, NodeRecord],
) -> str:
    """Human- and LLM-readable hyperedge string (fixes RC #11 bytes preview bug)."""
    def _names(role: RoleType) -> str:
        cids = edge.get_role_cids(role)
        if not cids:
            return ""
        return " & ".join(nodes_by_cid[c].name if c in nodes_by_cid else c.hex()[:8] for c in cids)

    subj = _names(RoleType.SUBJECT) or _names(RoleType.ANTECEDENT) or "?"
    obj = (
        _names(RoleType.OBJECT)
        or _names(RoleType.TARGET_LOCATION)
        or _names(RoleType.RECIPIENT)
        or _names(RoleType.CONSEQUENT)
        or _names(RoleType.ATTRIBUTE)
        or "?"
    )
    time_part = f" @{edge.t_qualifier}" if edge.t_qualifier else (_names(RoleType.TIME) and f" @{_names(RoleType.TIME)}" or "")
    val_part = f" [val={edge.quantity_val:g} {edge.quantity_unit}]".rstrip() if edge.quantity_val is not None else ""
    pol_part = "" if edge.polarity == EpistemicPolarity.TRUE else (" [NEGATED/FALSE]" if edge.polarity == EpistemicPolarity.FALSE else " [UNCERTAIN]")
    status = f"ACTIVE t={edge.t_start}..OPEN" if edge.is_active else f"HISTORICAL t={edge.t_start}..{edge.t_end} (SUPERSEDED)"
    return f"[{status}{time_part}]{pol_part} ({subj} -[{edge.predicate}]-> {obj}{val_part})"


def format_unary_attribute_readable(
    attr: UnaryAttributeRecord,
    nodes_by_cid: dict[bytes, NodeRecord],
) -> str:
    """Human- and LLM-readable unary attribute string."""
    name = nodes_by_cid[attr.entity_cid].name if attr.entity_cid in nodes_by_cid else attr.entity_cid.hex()[:8]
    time_part = f" @{attr.t_qualifier}" if attr.t_qualifier else ""
    pol_part = "" if attr.polarity == EpistemicPolarity.TRUE else (" [NEGATED/FALSE]" if attr.polarity == EpistemicPolarity.FALSE else " [UNCERTAIN]")
    status = f"ACTIVE t={attr.t_start}..OPEN" if attr.is_active else f"HISTORICAL t={attr.t_start}..{attr.t_end} (SUPERSEDED)"
    return f"[{status}{time_part}]{pol_part} ({name} is {attr.attribute})"


class CacheMissError(RuntimeError):
    """Raised when --require-cache is active and a sample or chunk is missing from cache."""
    pass


class ArmFallbackError(RuntimeError):
    """A retrieval arm failed or returned an empty ranking and would have been silently replaced (G10)."""
    pass

