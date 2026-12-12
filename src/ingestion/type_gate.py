"""U.1 Typed argument gate (plan09, rule E-O1).

Validates hyperedge subject/object arguments against relation domain/range sorts
derived from ``src.ingestion.ontology`` and excludes pronominal / deictic /
speaker-role / passage arguments using Universal Dependencies features only
(no language-specific word lists, G33).

Excluded edges remain in the store log but are omitted from functional slots,
closures, and certificates, emitting deterministic ``THIN`` or ``CONFLICT``
lint records.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any, Mapping, Sequence

from src.core.types import HyperEdgeRecord, NodeRecord, NodeType, RoleType
from src.ingestion.ontology import (
    CORE_ENTITY_LABELS,
    ENTITY_LABEL_TO_CANONICAL,
    normalize_predicate,
)
from src.ingestion.reconsolidate import (
    DROP_PREDICATES,
    LEDGER_ADD_PREDICATES,
    LEDGER_INIT_PREDICATES,
    LEDGER_SUB_PREDICATES,
    LOCATION_PREDICATES,
    POSSESSION_PREDICATES,
)


class EntitySort(str, Enum):
    """Canonical entity sorts resolved from ``ontology.ENTITY_LABEL_TO_CANONICAL``."""

    PERSON = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[0]]
    ANIMAL = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[1]]
    ORGANIZATION = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[2]]
    ROOM = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[3]]
    GEOGRAPHIC = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[4]]
    FACILITY = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[5]]
    OBJECT = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[6]]
    PRODUCT_OR_WORK = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[7]]
    ATTRIBUTE = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[8]]
    ACCOUNT_OR_VAR = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[9]]
    SECURITY_KEY = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[10]]
    QUANTITY = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[11]]
    DATE_TIME = ENTITY_LABEL_TO_CANONICAL[CORE_ENTITY_LABELS[12]]
    LOCATION = ENTITY_LABEL_TO_CANONICAL["location"]
    TRAIT = ENTITY_LABEL_TO_CANONICAL["logical_condition_or_trait"]
    GENERIC = "entity"


_GENERIC_SORT = EntitySort.GENERIC.value
_SPEAKER_ROLE_SORT = "speaker_role"
_PRON_POS = "PRON"
_PRON_TYPE_KEY = "PronType"
_PRONOMINAL_PRON_TYPES: frozenset[str] = frozenset({"Prs", "Dem", "Int", "Rel", "Ind", "Tot", "Neg"})

AGENTS: frozenset[str] = frozenset(
    {EntitySort.PERSON.value, EntitySort.ANIMAL.value, EntitySort.ORGANIZATION.value}
)
PLACES: frozenset[str] = frozenset(
    {EntitySort.ROOM.value, EntitySort.GEOGRAPHIC.value, EntitySort.FACILITY.value, EntitySort.LOCATION.value}
)
CONTAINERS: frozenset[str] = PLACES | frozenset({EntitySort.OBJECT.value})
MOVABLE: frozenset[str] = AGENTS | frozenset({EntitySort.OBJECT.value})
LOCATABLE: frozenset[str] = MOVABLE | PLACES | frozenset({EntitySort.PRODUCT_OR_WORK.value})
CARRIABLE: frozenset[str] = frozenset(
    {
        EntitySort.OBJECT.value,
        EntitySort.PRODUCT_OR_WORK.value,
        EntitySort.ANIMAL.value,
        EntitySort.SECURITY_KEY.value,
        EntitySort.QUANTITY.value,
    }
)


def canonical_entity_sort(label: str | None) -> str:
    """Resolve raw entity label to its canonical sort string (untyped defaults to GENERIC)."""
    if label is None:
        return _GENERIC_SORT
    norm = str(label).strip().lower()
    if not norm:
        return _GENERIC_SORT
    return ENTITY_LABEL_TO_CANONICAL.get(norm, norm)


DOMAIN_RANGE_TABLE: dict[str, tuple[frozenset[str], frozenset[str]]] = {}


def _reg(pred: str, domain: frozenset[str], range_: frozenset[str]) -> None:
    canon, _ = normalize_predicate(pred)
    DOMAIN_RANGE_TABLE[canon] = (domain, range_)
    DOMAIN_RANGE_TABLE[pred] = (domain, range_)


def _build_domain_range_table() -> None:
    _org = frozenset({EntitySort.ORGANIZATION.value})
    _person = frozenset({EntitySort.PERSON.value})
    _person_org = frozenset({EntitySort.PERSON.value, EntitySort.ORGANIZATION.value})
    _person_animal = frozenset({EntitySort.PERSON.value, EntitySort.ANIMAL.value})
    _person_org_work = frozenset(
        {EntitySort.PERSON.value, EntitySort.ORGANIZATION.value, EntitySort.PRODUCT_OR_WORK.value}
    )

    for p in LOCATION_PREDICATES:
        _reg(p, MOVABLE, CONTAINERS)
    _reg("moved_to", MOVABLE, CONTAINERS)
    _reg("located_in", LOCATABLE, CONTAINERS | _org)
    _reg("stationed_at", LOCATABLE, CONTAINERS | _org)

    for p in POSSESSION_PREDICATES:
        _reg(p, AGENTS, CARRIABLE)
    for p in DROP_PREDICATES:
        _reg(p, AGENTS, CARRIABLE)
    _reg("gave_to", AGENTS, AGENTS | CARRIABLE)

    _reg(
        "holds_role",
        _person_org,
        frozenset(
            {
                EntitySort.ATTRIBUTE.value,
                EntitySort.PRODUCT_OR_WORK.value,
                EntitySort.ORGANIZATION.value,
                EntitySort.PERSON.value,
            }
        ),
    )
    _reg("succeeded_by", _person_org_work, _person_org_work)

    _ptr_dom = frozenset(
        {
            EntitySort.ACCOUNT_OR_VAR.value,
            EntitySort.SECURITY_KEY.value,
            EntitySort.OBJECT.value,
            EntitySort.PRODUCT_OR_WORK.value,
            EntitySort.PERSON.value,
            EntitySort.ORGANIZATION.value,
        }
    )
    _reg("points_to", _ptr_dom, _ptr_dom | frozenset({EntitySort.QUANTITY.value}) | PLACES)

    _ledger_dom = frozenset(
        {EntitySort.ACCOUNT_OR_VAR.value, EntitySort.PERSON.value, EntitySort.ORGANIZATION.value}
    )
    _ledger_rng = frozenset({EntitySort.QUANTITY.value, EntitySort.ACCOUNT_OR_VAR.value})
    for p in LEDGER_INIT_PREDICATES | LEDGER_ADD_PREDICATES | LEDGER_SUB_PREDICATES:
        _reg(p, _ledger_dom, _ledger_rng)

    _reg(
        "employed_by",
        _person,
        frozenset({EntitySort.ORGANIZATION.value, EntitySort.FACILITY.value, EntitySort.PERSON.value}),
    )

    _creator_dom = frozenset(
        {EntitySort.ORGANIZATION.value, EntitySort.PRODUCT_OR_WORK.value, EntitySort.FACILITY.value}
    )
    for p in ("founded_by", "created_by", "directed_by"):
        _reg(p, _creator_dom, _person_org)

    # Registered after POSSESSION_PREDICATES so acquired keeps its institutional/asset domain/range.
    _reg(
        "acquired",
        _person_org,
        frozenset(
            {
                EntitySort.ORGANIZATION.value,
                EntitySort.PRODUCT_OR_WORK.value,
                EntitySort.OBJECT.value,
                EntitySort.FACILITY.value,
            }
        ),
    )

    _part_sort = PLACES | frozenset(
        {EntitySort.ORGANIZATION.value, EntitySort.OBJECT.value, EntitySort.PRODUCT_OR_WORK.value}
    )
    _reg("part_of", _part_sort, _part_sort)

    _birth_rng = PLACES | frozenset({EntitySort.DATE_TIME.value})
    _reg("born_in", _person_animal, _birth_rng)
    _reg("died_in", _person_animal, _birth_rng)

    _reg("graduated_from", _person, frozenset({EntitySort.ORGANIZATION.value, EntitySort.FACILITY.value}))
    _reg(
        "won_award",
        _person_org_work,
        frozenset({EntitySort.PRODUCT_OR_WORK.value, EntitySort.ATTRIBUTE.value}),
    )
    _reg("spouse", _person_animal, _person_animal)
    _reg("relative", _person_animal, _person_animal)


_build_domain_range_table()


def _is_pronominal_tokens(doc: Any) -> bool:
    content = [
        tok
        for tok in doc
        if not getattr(tok, "is_punct", False) and not getattr(tok, "is_space", False)
    ]
    if not content:
        return True
    for tok in content:
        if getattr(tok, "pos_", "") == _PRON_POS:
            continue
        morph = getattr(tok, "morph", None)
        pron_types = morph.get(_PRON_TYPE_KEY) if morph is not None else ()
        if any(pt in _PRONOMINAL_PRON_TYPES for pt in pron_types):
            continue
        return False
    return True


@lru_cache(maxsize=8192)
def _is_pronominal_default(stripped: str) -> bool:
    from src.verification.p8c import _get_nlp, _nlp_doc

    doc = _nlp_doc(_get_nlp(), stripped)
    return _is_pronominal_tokens(doc)


def is_pronominal_argument(text: str, nlp: Any | None = None) -> bool:
    """Return True iff every content token is pronominal or deictic via UD features only."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if nlp is None:
        return _is_pronominal_default(stripped)
    return _is_pronominal_tokens(nlp(stripped))


@dataclass(frozen=True)
class GateDecision:
    """Outcome of applying the U.1 typed argument gate to a single edge or event."""

    allowed: bool
    edge_id: int
    predicate: str
    reason: str | None
    lint_tag: str | None
    subject_sort: str | None = None
    object_sort: str | None = None


@dataclass(frozen=True)
class TypeGateReport:
    """Batch filtering outcome preserving input edge order and sorted lint diagnostics."""

    kept: list[HyperEdgeRecord]
    excluded: list[HyperEdgeRecord]
    decisions: dict[int, GateDecision]
    lint: list[dict[str, Any]]


def _subject_cids(edge: HyperEdgeRecord) -> list[bytes]:
    return edge.get_role_cids(RoleType.SUBJECT) or edge.get_role_cids(RoleType.ANTECEDENT)


def _object_cids(edge: HyperEdgeRecord) -> list[bytes]:
    return (
        edge.get_role_cids(RoleType.OBJECT)
        or edge.get_role_cids(RoleType.TARGET_LOCATION)
        or edge.get_role_cids(RoleType.RECIPIENT)
        or edge.get_role_cids(RoleType.CONSEQUENT)
    )


def _join_names(cids: Sequence[bytes], nodes_by_cid: Mapping[bytes, NodeRecord]) -> str:
    return " & ".join(nodes_by_cid[c].name if c in nodes_by_cid else c.hex()[:8] for c in cids)


def event_lint_record(
    edge_id: int,
    predicate: str,
    tag: str | None,
    reason: str | None,
    subject: str,
    target: str,
) -> dict[str, Any]:
    """Build a deterministic lint dictionary for a rejected event or edge."""
    return dict(
        edge_id=edge_id,
        predicate=predicate,
        tag=tag,
        reason=reason,
        subject=subject,
        object=target,
    )


def lint_record(
    edge: HyperEdgeRecord,
    decision: GateDecision,
    nodes_by_cid: Mapping[bytes, NodeRecord],
) -> dict[str, Any]:
    """Build a deterministic lint dictionary for a rejected hyperedge."""
    return event_lint_record(
        decision.edge_id,
        decision.predicate,
        decision.lint_tag,
        decision.reason,
        _join_names(_subject_cids(edge), nodes_by_cid),
        _join_names(_object_cids(edge), nodes_by_cid),
    )


def _node_is_excluded_arg(node: NodeRecord | None, sort: str, nlp: Any | None) -> bool:
    if node is None:
        return False
    if node.node_type == NodeType.PASSAGE or sort == _SPEAKER_ROLE_SORT:
        return True
    return is_pronominal_argument(node.name, nlp=nlp)


def check_edge(
    edge: HyperEdgeRecord,
    nodes_by_cid: Mapping[bytes, NodeRecord],
    nlp: Any | None = None,
) -> GateDecision:
    """Validate one hyperedge's subject/object arguments against UD PRON and domain/range rules."""
    canon_pred, _ = normalize_predicate(edge.predicate)
    s_cids = _subject_cids(edge)
    o_cids = _object_cids(edge)
    if not s_cids or not o_cids:
        return GateDecision(
            allowed=False,
            edge_id=edge.edge_id,
            predicate=canon_pred,
            reason="MISSING_ARGUMENT",
            lint_tag="THIN",
        )

    s_nodes = [nodes_by_cid.get(c) for c in s_cids]
    o_nodes = [nodes_by_cid.get(c) for c in o_cids]
    s_sorts = [canonical_entity_sort(n.entity_label if n is not None else None) for n in s_nodes]
    o_sorts = [canonical_entity_sort(n.entity_label if n is not None else None) for n in o_nodes]
    primary_s = s_sorts[0]
    primary_o = o_sorts[0]

    for node, s_sort in zip(s_nodes, s_sorts):
        if _node_is_excluded_arg(node, s_sort, nlp):
            return GateDecision(
                allowed=False,
                edge_id=edge.edge_id,
                predicate=canon_pred,
                reason="PRONOUN_SUBJECT",
                lint_tag="THIN",
                subject_sort=primary_s,
                object_sort=primary_o,
            )

    for node, o_sort in zip(o_nodes, o_sorts):
        if _node_is_excluded_arg(node, o_sort, nlp):
            return GateDecision(
                allowed=False,
                edge_id=edge.edge_id,
                predicate=canon_pred,
                reason="PRONOUN_OBJECT",
                lint_tag="THIN",
                subject_sort=primary_s,
                object_sort=primary_o,
            )

    dr = DOMAIN_RANGE_TABLE.get(canon_pred)
    if dr is not None:
        allowed_dom, allowed_rng = dr
        if any(s_sort != _GENERIC_SORT and s_sort not in allowed_dom for s_sort in s_sorts):
            return GateDecision(
                allowed=False,
                edge_id=edge.edge_id,
                predicate=canon_pred,
                reason="DOMAIN_MISMATCH",
                lint_tag="CONFLICT",
                subject_sort=primary_s,
                object_sort=primary_o,
            )
        if any(o_sort != _GENERIC_SORT and o_sort not in allowed_rng for o_sort in o_sorts):
            return GateDecision(
                allowed=False,
                edge_id=edge.edge_id,
                predicate=canon_pred,
                reason="RANGE_MISMATCH",
                lint_tag="CONFLICT",
                subject_sort=primary_s,
                object_sort=primary_o,
            )

    return GateDecision(
        allowed=True,
        edge_id=edge.edge_id,
        predicate=canon_pred,
        reason=None,
        lint_tag=None,
        subject_sort=primary_s,
        object_sort=primary_o,
    )


def filter_edges(
    edges: Sequence[HyperEdgeRecord],
    nodes_by_cid: Mapping[bytes, NodeRecord],
    nlp: Any | None = None,
) -> TypeGateReport:
    """Filter edges via ``check_edge``, preserving input order and returning sorted lint rows."""
    kept: list[HyperEdgeRecord] = []
    excluded: list[HyperEdgeRecord] = []
    decisions: dict[int, GateDecision] = {}
    lint: list[dict[str, Any]] = []
    for e in edges:
        dec = check_edge(e, nodes_by_cid, nlp=nlp)
        decisions[e.edge_id] = dec
        if dec.allowed:
            kept.append(e)
        else:
            excluded.append(e)
            lint.append(lint_record(e, dec, nodes_by_cid))
    lint.sort(key=lambda row: row["edge_id"])
    return TypeGateReport(kept=kept, excluded=excluded, decisions=decisions, lint=lint)


def check_event(
    subject: str,
    predicate: str,
    target: str,
    *,
    subject_label: str = "entity",
    target_label: str = "entity",
    edge_id: int = 0,
    nlp: Any | None = None,
) -> GateDecision:
    """Validate one timeline event dict using the same precedence as ``check_edge``."""
    canon_pred, _ = normalize_predicate(predicate)
    if not (subject or "").strip() or not (target or "").strip():
        return GateDecision(
            allowed=False,
            edge_id=edge_id,
            predicate=canon_pred,
            reason="MISSING_ARGUMENT",
            lint_tag="THIN",
        )

    s_sort = canonical_entity_sort(subject_label)
    o_sort = canonical_entity_sort(target_label)

    if s_sort == _SPEAKER_ROLE_SORT or is_pronominal_argument(subject, nlp=nlp):
        return GateDecision(
            allowed=False,
            edge_id=edge_id,
            predicate=canon_pred,
            reason="PRONOUN_SUBJECT",
            lint_tag="THIN",
            subject_sort=s_sort,
            object_sort=o_sort,
        )

    if o_sort == _SPEAKER_ROLE_SORT or is_pronominal_argument(target, nlp=nlp):
        return GateDecision(
            allowed=False,
            edge_id=edge_id,
            predicate=canon_pred,
            reason="PRONOUN_OBJECT",
            lint_tag="THIN",
            subject_sort=s_sort,
            object_sort=o_sort,
        )

    dr = DOMAIN_RANGE_TABLE.get(canon_pred)
    if dr is not None:
        allowed_dom, allowed_rng = dr
        if s_sort != _GENERIC_SORT and s_sort not in allowed_dom:
            return GateDecision(
                allowed=False,
                edge_id=edge_id,
                predicate=canon_pred,
                reason="DOMAIN_MISMATCH",
                lint_tag="CONFLICT",
                subject_sort=s_sort,
                object_sort=o_sort,
            )
        if o_sort != _GENERIC_SORT and o_sort not in allowed_rng:
            return GateDecision(
                allowed=False,
                edge_id=edge_id,
                predicate=canon_pred,
                reason="RANGE_MISMATCH",
                lint_tag="CONFLICT",
                subject_sort=s_sort,
                object_sort=o_sort,
            )

    return GateDecision(
        allowed=True,
        edge_id=edge_id,
        predicate=canon_pred,
        reason=None,
        lint_tag=None,
        subject_sort=s_sort,
        object_sort=o_sort,
    )
