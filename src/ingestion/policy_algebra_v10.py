"""Declarative Policy Algebra v10 (plan09 step 2.3, rule E-O2).

Single authoritative, declarative property specification with zero external
dependencies, deterministic JSON serialization (`spec_json`), SHA-256 digest
(`spec_sha256`), structural cardinality auditing (`audit_cardinality`), facet
slot keying (`slot_key_v10`), cycle-guarded transitive closure
(`transitive_closure`), and Tier-1/Tier-2 helpers (`edge_tier`,
`assemble_tiered_relations`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

from src.core.types import (
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    NodeType,
    RoleType,
    blake3_cid,
)
from src.ingestion.ontology import UpdatePolicy

# ---------------------------------------------------------------------------
# Internal symbolic constants (avoid raw word literals in comparisons, G33)
# ---------------------------------------------------------------------------

FUNCTIONAL_KEY_SUBJECT: str = "subject"
FUNCTIONAL_KEY_OBJECT: str = "object"

LEDGER_OP_INIT: str = "init"
LEDGER_OP_ADD: str = "add"
LEDGER_OP_SUB: str = "sub"
LEDGER_OP_TRANSFER: str = "transfer"

DEFAULT_V10_RELATION_THRESHOLD: float = 0.80
DEFAULT_V10_ADJACENCY_THRESHOLD: float = 0.55
RAW_SCORE_CACHE_FLOOR: float = 0.30

_LEGACY_VERB_TOOK: str = "took"
_LEGACY_VERB_GOT: str = "got"
LEGACY_FACETED_VERBS: frozenset[str] = frozenset((_LEGACY_VERB_TOOK, _LEGACY_VERB_GOT))


# ---------------------------------------------------------------------------
# 1.1 Four Disjoint Policy Classes
# ---------------------------------------------------------------------------


class PolicyClass(str, Enum):
    """Four disjoint update-policy classes in Policy Algebra v10."""

    FUNCTIONAL = "functional"
    LEDGER = "ledger"
    TRANSITIVE = "transitive"
    SET_VALUED = "set_valued"


def policy_class_to_update_policy(
    policy_class: PolicyClass,
    *,
    ledger_op: str | None = None,
) -> UpdatePolicy:
    """Map a v10 PolicyClass (and optional ledger_op) to legacy UpdatePolicy."""
    if policy_class is PolicyClass.FUNCTIONAL:
        return UpdatePolicy.INTERVAL_CLOSE
    if policy_class is PolicyClass.LEDGER:
        if ledger_op == LEDGER_OP_INIT:
            return UpdatePolicy.INTERVAL_CLOSE
        return UpdatePolicy.ADDITIVE_LEDGER
    return UpdatePolicy.APPEND_STATIC


# ---------------------------------------------------------------------------
# 1.2 Nine Disjoint Entity Sorts
# ---------------------------------------------------------------------------


class EntitySortV10(str, Enum):
    """Disjoint partition of 9 entity sorts for Policy Algebra v10."""

    AGENT = "agent"
    ORGANIZATION = "organization"
    LOCATION = "location"
    OBJECT = "object"
    EVENT = "event"
    QUANTITY = "quantity"
    STATE_ROLE = "state_role"
    DATE_TIME = "date_time"
    IDENTIFIER = "identifier"


ENTITY_SORT_V10_LABELS: dict[EntitySortV10, str] = {
    EntitySortV10.AGENT: "person or agent",
    EntitySortV10.ORGANIZATION: "organization or company",
    EntitySortV10.LOCATION: "location, room, or place",
    EntitySortV10.OBJECT: "physical object, item, or work",
    EntitySortV10.EVENT: "event or transaction",
    EntitySortV10.QUANTITY: "number, quantity, or money",
    EntitySortV10.STATE_ROLE: "role, title, trait, or state",
    EntitySortV10.DATE_TIME: "date or time",
    EntitySortV10.IDENTIFIER: "account, variable, key, or identifier",
}

V10_ENTITY_LABELS: list[str] = [ENTITY_SORT_V10_LABELS[s] for s in EntitySortV10]

_OLD_ENTITY_LABEL_PAIRS: tuple[tuple[str, EntitySortV10], ...] = (
    ("person", EntitySortV10.AGENT),
    ("animal or creature", EntitySortV10.AGENT),
    ("animal", EntitySortV10.AGENT),
    ("organization or company", EntitySortV10.ORGANIZATION),
    ("organization", EntitySortV10.ORGANIZATION),
    ("room or indoor space", EntitySortV10.LOCATION),
    ("room_or_indoor_space", EntitySortV10.LOCATION),
    ("city, region, or country", EntitySortV10.LOCATION),
    ("geographic_place", EntitySortV10.LOCATION),
    ("building or facility", EntitySortV10.LOCATION),
    ("facility", EntitySortV10.LOCATION),
    ("location", EntitySortV10.LOCATION),
    ("physical object or item", EntitySortV10.OBJECT),
    ("object_or_item", EntitySortV10.OBJECT),
    ("work, product, or event", EntitySortV10.OBJECT),
    ("product_or_work", EntitySortV10.OBJECT),
    ("adjective, trait, or state", EntitySortV10.STATE_ROLE),
    ("adjective_or_state_attribute", EntitySortV10.STATE_ROLE),
    ("logical_condition_or_trait", EntitySortV10.STATE_ROLE),
    ("account, variable, or identifier", EntitySortV10.IDENTIFIER),
    ("financial_account_or_variable", EntitySortV10.IDENTIFIER),
    ("security key or token", EntitySortV10.IDENTIFIER),
    ("security_key_or_code", EntitySortV10.IDENTIFIER),
    ("number, quantity, or money", EntitySortV10.QUANTITY),
    ("quantity_or_money", EntitySortV10.QUANTITY),
    ("date or time", EntitySortV10.DATE_TIME),
    ("date_or_time", EntitySortV10.DATE_TIME),
)

OLD_ENTITY_LABEL_TO_V10_SORT: dict[str, EntitySortV10] = dict(_OLD_ENTITY_LABEL_PAIRS)

_V10_SORT_LOOKUP: dict[str, EntitySortV10] = {
    **{s.value: s for s in EntitySortV10},
    **{lbl.lower(): s for s, lbl in ENTITY_SORT_V10_LABELS.items()},
    **OLD_ENTITY_LABEL_TO_V10_SORT,
}


def normalize_entity_sort_v10(label: str) -> EntitySortV10 | None:
    """Resolve any v10 sort, v10 GLiNER prompt, or legacy entity label to EntitySortV10."""
    norm = (label or "").strip().lower()
    if not norm:
        return None
    hit = _V10_SORT_LOOKUP.get(norm)
    if hit is not None:
        return hit
    norm_snake = norm.replace("-", "_").replace(" ", "_")
    return _V10_SORT_LOOKUP.get(norm_snake)


# ---------------------------------------------------------------------------
# 1.3 Twenty Relations in Four Disjoint Classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RelationSpecV10:
    """Declarative specification for a single Policy Algebra v10 relation."""

    relation_id: str
    gliner_label: str
    policy_class: PolicyClass
    domain: frozenset[EntitySortV10]
    range: frozenset[EntitySortV10]
    wikidata_pid: str | None
    faceted: bool = False
    ledger_op: str | None = None
    functional_key: str = FUNCTIONAL_KEY_SUBJECT


_V10_RELATION_SPECS: tuple[RelationSpecV10, ...] = (
    # FUNCTIONAL (6)
    RelationSpecV10(
        relation_id="located_at",
        gliner_label="located in or moved to",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.AGENT, EntitySortV10.OBJECT, EntitySortV10.ORGANIZATION}),
        range=frozenset({EntitySortV10.LOCATION}),
        wikidata_pid="P276",
    ),
    RelationSpecV10(
        relation_id="possesses",
        gliner_label="carries or holds",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.AGENT, EntitySortV10.LOCATION}),
        range=frozenset({EntitySortV10.OBJECT}),
        wikidata_pid="P1830",
        functional_key=FUNCTIONAL_KEY_OBJECT,
    ),
    RelationSpecV10(
        relation_id="assigned_value",
        gliner_label="assigned to or equals",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.IDENTIFIER}),
        range=frozenset({EntitySortV10.IDENTIFIER, EntitySortV10.QUANTITY, EntitySortV10.OBJECT}),
        wikidata_pid=None,
    ),
    RelationSpecV10(
        relation_id="holds_role",
        gliner_label="holds role or title",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.STATE_ROLE}),
        wikidata_pid="P39",
        faceted=True,
    ),
    RelationSpecV10(
        relation_id="resides_in",
        gliner_label="lives or resides in",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.LOCATION}),
        wikidata_pid="P551",
    ),
    RelationSpecV10(
        relation_id="succeeded_by",
        gliner_label="succeeded by",
        policy_class=PolicyClass.FUNCTIONAL,
        domain=frozenset({EntitySortV10.AGENT, EntitySortV10.ORGANIZATION}),
        range=frozenset({EntitySortV10.AGENT, EntitySortV10.ORGANIZATION}),
        wikidata_pid="P1366",
    ),
    # LEDGER (4)
    RelationSpecV10(
        relation_id="ledger_init",
        gliner_label="has initial balance",
        policy_class=PolicyClass.LEDGER,
        domain=frozenset({EntitySortV10.IDENTIFIER, EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.QUANTITY}),
        wikidata_pid=None,
        ledger_op=LEDGER_OP_INIT,
    ),
    RelationSpecV10(
        relation_id="ledger_credit",
        gliner_label="deposited or added",
        policy_class=PolicyClass.LEDGER,
        domain=frozenset({EntitySortV10.IDENTIFIER, EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.QUANTITY}),
        wikidata_pid=None,
        ledger_op=LEDGER_OP_ADD,
    ),
    RelationSpecV10(
        relation_id="ledger_debit",
        gliner_label="withdrew or subtracted",
        policy_class=PolicyClass.LEDGER,
        domain=frozenset({EntitySortV10.IDENTIFIER, EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.QUANTITY}),
        wikidata_pid=None,
        ledger_op=LEDGER_OP_SUB,
    ),
    RelationSpecV10(
        relation_id="ledger_transfer",
        gliner_label="transferred amount",
        policy_class=PolicyClass.LEDGER,
        domain=frozenset({EntitySortV10.IDENTIFIER, EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.QUANTITY}),
        wikidata_pid=None,
        ledger_op=LEDGER_OP_TRANSFER,
    ),
    # TRANSITIVE (4)
    RelationSpecV10(
        relation_id="part_of",
        gliner_label="part of or inside",
        policy_class=PolicyClass.TRANSITIVE,
        domain=frozenset({EntitySortV10.LOCATION, EntitySortV10.ORGANIZATION, EntitySortV10.OBJECT}),
        range=frozenset({EntitySortV10.LOCATION, EntitySortV10.ORGANIZATION, EntitySortV10.OBJECT}),
        wikidata_pid="P361",
    ),
    RelationSpecV10(
        relation_id="subclass_of",
        gliner_label="is a type of",
        policy_class=PolicyClass.TRANSITIVE,
        domain=frozenset(
            {EntitySortV10.OBJECT, EntitySortV10.STATE_ROLE, EntitySortV10.ORGANIZATION, EntitySortV10.LOCATION}
        ),
        range=frozenset(
            {EntitySortV10.OBJECT, EntitySortV10.STATE_ROLE, EntitySortV10.ORGANIZATION, EntitySortV10.LOCATION}
        ),
        wikidata_pid="P279",
    ),
    RelationSpecV10(
        relation_id="implies_rule",
        gliner_label="if condition then implies",
        policy_class=PolicyClass.TRANSITIVE,
        domain=frozenset({EntitySortV10.STATE_ROLE}),
        range=frozenset({EntitySortV10.STATE_ROLE}),
        wikidata_pid=None,
    ),
    RelationSpecV10(
        relation_id="ancestor_of",
        gliner_label="parent or ancestor of",
        policy_class=PolicyClass.TRANSITIVE,
        domain=frozenset({EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.AGENT}),
        wikidata_pid="P40",
    ),
    # SET_VALUED (6)
    RelationSpecV10(
        relation_id="employed_at",
        gliner_label="employed by or works at",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset({EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.ORGANIZATION}),
        wikidata_pid="P108",
        faceted=True,
    ),
    RelationSpecV10(
        relation_id="created_by",
        gliner_label="created, founded, or directed by",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset({EntitySortV10.OBJECT, EntitySortV10.ORGANIZATION, EntitySortV10.EVENT}),
        range=frozenset({EntitySortV10.AGENT, EntitySortV10.ORGANIZATION}),
        wikidata_pid="P170",
    ),
    RelationSpecV10(
        relation_id="has_trait",
        gliner_label="has trait or attribute",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset(
            {EntitySortV10.AGENT, EntitySortV10.OBJECT, EntitySortV10.ORGANIZATION, EntitySortV10.LOCATION}
        ),
        range=frozenset({EntitySortV10.STATE_ROLE}),
        wikidata_pid="P1552",
    ),
    RelationSpecV10(
        relation_id="related_to",
        gliner_label="spouse, partner, or family relative",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset({EntitySortV10.AGENT}),
        range=frozenset({EntitySortV10.AGENT}),
        wikidata_pid="P1038",
    ),
    RelationSpecV10(
        relation_id="participated_in",
        gliner_label="attended, won, or graduated from",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset({EntitySortV10.AGENT, EntitySortV10.ORGANIZATION}),
        range=frozenset({EntitySortV10.EVENT, EntitySortV10.ORGANIZATION, EntitySortV10.OBJECT}),
        wikidata_pid="P1344",
    ),
    RelationSpecV10(
        relation_id="occurred_at",
        gliner_label="born, died, or occurred at",
        policy_class=PolicyClass.SET_VALUED,
        domain=frozenset({EntitySortV10.AGENT, EntitySortV10.EVENT, EntitySortV10.OBJECT}),
        range=frozenset({EntitySortV10.LOCATION, EntitySortV10.DATE_TIME}),
        wikidata_pid="P276",
    ),
)

V10_RELATIONS: dict[str, RelationSpecV10] = {spec.relation_id: spec for spec in _V10_RELATION_SPECS}
V10_RELATION_LABELS: list[str] = [spec.gliner_label for spec in _V10_RELATION_SPECS]
V10_GLINER_LABEL_TO_RELATION_ID: dict[str, str] = {
    spec.gliner_label.lower(): spec.relation_id for spec in _V10_RELATION_SPECS
}


def spec_json() -> str:
    """Return deterministic canonical JSON representation of Policy Algebra v10."""
    payload = dict(
        version="v10.0",
        policy_classes=[c.value for c in PolicyClass],
        entity_sorts=[
            dict(sort=s.value, gliner_label=ENTITY_SORT_V10_LABELS[s])
            for s in EntitySortV10
        ],
        relations=[
            dict(
                relation_id=spec.relation_id,
                gliner_label=spec.gliner_label,
                policy_class=spec.policy_class.value,
                domain=sorted(s.value for s in spec.domain),
                range=sorted(s.value for s in spec.range),
                wikidata_pid=spec.wikidata_pid,
                faceted=spec.faceted,
                ledger_op=spec.ledger_op,
                functional_key=spec.functional_key,
            )
            for spec in sorted(V10_RELATIONS.values(), key=lambda r: r.relation_id)
        ],
    )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def spec_sha256() -> str:
    """Return deterministic SHA-256 hex digest of `spec_json()`."""
    return hashlib.sha256(spec_json().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1.4 Reified Event Nodes for LEDGER Edges
# ---------------------------------------------------------------------------


def make_ledger_event_node(
    doc_id: str,
    provenance_id: int,
    t_start: int,
    edge_id: int,
    relation_id: str,
) -> NodeRecord:
    """Create a deterministic reified Event node for a LEDGER edge."""
    key = f"{doc_id}:{provenance_id}:{t_start}:{edge_id}:{relation_id}"
    event_cid = blake3_cid(key, prefix="evt")
    return NodeRecord(
        cid=event_cid,
        name=f"evt:{key}",
        node_type=NodeType.ENTITY,
        entity_label=EntitySortV10.EVENT.value,
    )


def attach_ledger_event(
    edge: HyperEdgeRecord,
    *,
    doc_id: str = "",
    provenance_id: int | None = None,
    t_start: int | None = None,
    edge_id: int | None = None,
) -> NodeRecord:
    """Attach a deterministic reified Event node to a LEDGER edge in place."""
    prov = edge.provenance_id if provenance_id is None else provenance_id
    ts = edge.t_start if t_start is None else t_start
    eid = edge.edge_id if edge_id is None else edge_id
    ev_node = make_ledger_event_node(doc_id, prov, ts, eid, edge.predicate)
    edge.role_bindings[RoleType.INSTRUMENT] = [ev_node.cid]
    edge.qualifiers["event_cid"] = ev_node.cid.hex()
    return ev_node


# ---------------------------------------------------------------------------
# 1.5 Mapping from Old 49 Labels & Legacy Predicates + State Event Sig Helper
# ---------------------------------------------------------------------------

_OLD_49_LABEL_PAIRS: tuple[tuple[str, tuple[str, EpistemicPolarity]], ...] = (
    ("moved to or went to", ("located_at", EpistemicPolarity.TRUE)),
    ("moved to", ("located_at", EpistemicPolarity.TRUE)),
    ("travelled to", ("located_at", EpistemicPolarity.TRUE)),
    ("traveled to", ("located_at", EpistemicPolarity.TRUE)),
    ("went to", ("located_at", EpistemicPolarity.TRUE)),
    ("journeyed to", ("located_at", EpistemicPolarity.TRUE)),
    ("went back to", ("located_at", EpistemicPolarity.TRUE)),
    ("is located in", ("located_at", EpistemicPolarity.TRUE)),
    ("located in", ("located_at", EpistemicPolarity.TRUE)),
    ("stationed at", ("located_at", EpistemicPolarity.TRUE)),
    ("holds role", ("holds_role", EpistemicPolarity.TRUE)),
    ("succeeded by", ("succeeded_by", EpistemicPolarity.TRUE)),
    ("picked up or took", ("possesses", EpistemicPolarity.TRUE)),
    ("carries or holds", ("possesses", EpistemicPolarity.TRUE)),
    ("carries", ("possesses", EpistemicPolarity.TRUE)),
    ("took", ("possesses", EpistemicPolarity.TRUE)),
    ("got", ("possesses", EpistemicPolarity.TRUE)),
    ("dropped or left", ("possesses", EpistemicPolarity.FALSE)),
    ("dropped", ("possesses", EpistemicPolarity.FALSE)),
    ("left", ("possesses", EpistemicPolarity.FALSE)),
    ("gave or handed to", ("possesses", EpistemicPolarity.TRUE)),
    ("is assigned from or points to", ("assigned_value", EpistemicPolarity.TRUE)),
    ("assigned to or equals", ("assigned_value", EpistemicPolarity.TRUE)),
    ("assigned to", ("assigned_value", EpistemicPolarity.TRUE)),
    ("points to", ("assigned_value", EpistemicPolarity.TRUE)),
    ("has initial value or balance", ("ledger_init", EpistemicPolarity.TRUE)),
    ("initial balance", ("ledger_init", EpistemicPolarity.TRUE)),
    ("deposited or added", ("ledger_credit", EpistemicPolarity.TRUE)),
    ("withdrew or subtracted", ("ledger_debit", EpistemicPolarity.TRUE)),
    ("withdrew or deducted", ("ledger_debit", EpistemicPolarity.TRUE)),
    ("has trait or attribute", ("has_trait", EpistemicPolarity.TRUE)),
    ("has attribute", ("has_trait", EpistemicPolarity.TRUE)),
    ("is not or lacks trait", ("has_trait", EpistemicPolarity.FALSE)),
    ("is not or lacks attribute", ("has_trait", EpistemicPolarity.FALSE)),
    ("if condition then implies", ("implies_rule", EpistemicPolarity.TRUE)),
    ("implies rule", ("implies_rule", EpistemicPolarity.TRUE)),
    ("founded by", ("created_by", EpistemicPolarity.TRUE)),
    ("created by", ("created_by", EpistemicPolarity.TRUE)),
    ("acquired", ("participated_in", EpistemicPolarity.TRUE)),
    ("part of", ("part_of", EpistemicPolarity.TRUE)),
    ("employed by", ("employed_at", EpistemicPolarity.TRUE)),
    ("born in", ("occurred_at", EpistemicPolarity.TRUE)),
    ("died in", ("occurred_at", EpistemicPolarity.TRUE)),
    ("graduated from", ("participated_in", EpistemicPolarity.TRUE)),
    ("won award", ("participated_in", EpistemicPolarity.TRUE)),
    ("points to or requires", ("assigned_value", EpistemicPolarity.TRUE)),
    ("spouse or partner", ("related_to", EpistemicPolarity.TRUE)),
    ("parent or child", ("ancestor_of", EpistemicPolarity.TRUE)),
    ("directed by", ("created_by", EpistemicPolarity.TRUE)),
)

OLD_49_LABEL_TO_V10: dict[str, tuple[str, EpistemicPolarity]] = dict(_OLD_49_LABEL_PAIRS)

_OLD_PREDICATE_PAIRS: tuple[tuple[str, tuple[str, EpistemicPolarity]], ...] = (
    ("located_in", ("located_at", EpistemicPolarity.TRUE)),
    ("moved_to", ("located_at", EpistemicPolarity.TRUE)),
    ("stationed_at", ("located_at", EpistemicPolarity.TRUE)),
    ("holds_role", ("holds_role", EpistemicPolarity.TRUE)),
    ("succeeded_by", ("succeeded_by", EpistemicPolarity.TRUE)),
    ("carries", ("possesses", EpistemicPolarity.TRUE)),
    ("dropped", ("possesses", EpistemicPolarity.FALSE)),
    ("gave_to", ("possesses", EpistemicPolarity.TRUE)),
    ("initial_balance", ("ledger_init", EpistemicPolarity.TRUE)),
    ("deposit", ("ledger_credit", EpistemicPolarity.TRUE)),
    ("withdraw", ("ledger_debit", EpistemicPolarity.TRUE)),
    ("founded_by", ("created_by", EpistemicPolarity.TRUE)),
    ("created_by", ("created_by", EpistemicPolarity.TRUE)),
    ("acquired", ("participated_in", EpistemicPolarity.TRUE)),
    ("part_of", ("part_of", EpistemicPolarity.TRUE)),
    ("employed_by", ("employed_at", EpistemicPolarity.TRUE)),
    ("born_in", ("occurred_at", EpistemicPolarity.TRUE)),
    ("died_in", ("occurred_at", EpistemicPolarity.TRUE)),
    ("graduated_from", ("participated_in", EpistemicPolarity.TRUE)),
    ("won_award", ("participated_in", EpistemicPolarity.TRUE)),
    ("has_attribute", ("has_trait", EpistemicPolarity.TRUE)),
    ("lacks_attribute", ("has_trait", EpistemicPolarity.FALSE)),
    ("points_to", ("assigned_value", EpistemicPolarity.TRUE)),
    ("implies_rule", ("implies_rule", EpistemicPolarity.TRUE)),
    ("spouse", ("related_to", EpistemicPolarity.TRUE)),
    ("relative", ("ancestor_of", EpistemicPolarity.TRUE)),
    ("directed_by", ("created_by", EpistemicPolarity.TRUE)),
)

OLD_PREDICATE_TO_V10: dict[str, tuple[str, EpistemicPolarity]] = dict(_OLD_PREDICATE_PAIRS)


def normalize_predicate_v10(raw_predicate: str) -> tuple[str, PolicyClass, EpistemicPolarity]:
    """Normalize a raw relation string into ``(relation_id, PolicyClass, EpistemicPolarity)``."""
    norm = (raw_predicate or "").strip().lower()
    norm_snake = norm.replace("-", "_").replace(" ", "_")

    spec = V10_RELATIONS.get(norm) or V10_RELATIONS.get(norm_snake)
    if spec is not None:
        return spec.relation_id, spec.policy_class, EpistemicPolarity.TRUE

    gliner_rid = V10_GLINER_LABEL_TO_RELATION_ID.get(norm)
    if gliner_rid is not None:
        return gliner_rid, V10_RELATIONS[gliner_rid].policy_class, EpistemicPolarity.TRUE

    old_49 = OLD_49_LABEL_TO_V10.get(norm) or OLD_49_LABEL_TO_V10.get(norm.replace("_", " "))
    if old_49 is not None:
        rid, pol = old_49
        return rid, V10_RELATIONS[rid].policy_class, pol

    old_pred = OLD_PREDICATE_TO_V10.get(norm) or OLD_PREDICATE_TO_V10.get(norm_snake)
    if old_pred is not None:
        rid, pol = old_pred
        return rid, V10_RELATIONS[rid].policy_class, pol

    return norm_snake, PolicyClass.SET_VALUED, EpistemicPolarity.TRUE


V10_STATE_EVENT_PREDICATES: frozenset[str] = frozenset(
    {r.relation_id for r in V10_RELATIONS.values() if r.policy_class is PolicyClass.LEDGER}
    | {"assigned_value"}
)


def state_event_sig_v10(edge: HyperEdgeRecord) -> tuple[str, str, str, str] | None:
    """V10 state-event deduplication signature (includes ``event_cid`` so identical-amount ledger events never collide)."""
    if edge.predicate not in V10_STATE_EVENT_PREDICATES:
        return None
    subj_key = edge.subject_cids[0].hex() if edge.subject_cids else ""
    obj_key = edge.object_cids[0].hex() if edge.object_cids else ""
    quals = edge.qualifiers or {}
    base_sig = str(quals.get("sentence_sig") or quals.get("amount") or edge.quantity_val or "")
    event_cid = str(quals.get("event_cid") or "")
    q_sig = f"{base_sig}|{event_cid}" if event_cid else base_sig
    return (subj_key, edge.predicate, obj_key, q_sig)


# ---------------------------------------------------------------------------
# Tier Helpers (SPEC 3.2 & 3.3)
# ---------------------------------------------------------------------------


def edge_tier(edge: HyperEdgeRecord) -> int:
    """Return integer tier of an edge (1 for Tier-1 / legacy edges without 'tier', 2 for Tier-2 adjacency edges)."""
    quals = edge.qualifiers or {}
    return int(quals.get("tier", 1))


def assemble_tiered_relations(
    raw_relations: Sequence[Any],
    *,
    relation_threshold: float = DEFAULT_V10_RELATION_THRESHOLD,
    adjacency_threshold: float = DEFAULT_V10_ADJACENCY_THRESHOLD,
    build_tier2: bool = True,
) -> tuple[list[Any], list[Any]]:
    """Split raw extracted relation candidates into ``(tier1, tier2)`` on CPU without re-running GLiNER."""
    tier1: list[Any] = []
    tier2: list[Any] = []
    for rel in raw_relations:
        r_score_raw = getattr(rel, "relation_score", None)
        rel_score = float(r_score_raw) if r_score_raw is not None else float(rel.score)
        if rel_score >= relation_threshold:
            tier1.append(rel)
            continue
        if build_tier2:
            a_score_raw = getattr(rel, "adjacency_score", None)
            adj_score = float(a_score_raw) if a_score_raw is not None else float(rel.score)
            if adj_score >= adjacency_threshold:
                tier2.append(rel)
    return tier1, tier2


# ---------------------------------------------------------------------------
# Transitive Closure (SPEC 1.5)
# ---------------------------------------------------------------------------


def transitive_closure(
    edges: Sequence[HyperEdgeRecord],
    relation_id: str,
    start_cid: bytes,
) -> tuple[set[bytes], bool]:
    """Cycle-guarded traversal of active Tier-1 edges for ``relation_id`` from ``start_cid``.

    Returns ``(reached_cids, acyclic)`` where ``acyclic`` is ``False`` iff a directed cycle
    is encountered during traversal.
    """
    target_rel = normalize_predicate_v10(relation_id)[0]
    adj: dict[bytes, list[bytes]] = {}
    for edge in edges:
        if not edge.is_active or edge.polarity != EpistemicPolarity.TRUE or edge_tier(edge) != 1:
            continue
        if normalize_predicate_v10(edge.predicate)[0] != target_rel:
            continue
        for s_cid in edge.subject_cids:
            bucket = adj.setdefault(s_cid, [])
            for o_cid in edge.object_cids:
                if o_cid not in bucket:
                    bucket.append(o_cid)

    reached: set[bytes] = set()
    acyclic = True
    color: dict[bytes, int] = {}  # 1 = visiting (on stack), 2 = finished

    def _dfs(node: bytes) -> None:
        nonlocal acyclic
        color[node] = 1
        for nxt in adj.get(node, ()):
            reached.add(nxt)
            state = color.get(nxt, 0)
            if state == 1:
                acyclic = False
            elif state == 0:
                _dfs(nxt)
        color[node] = 2

    _dfs(start_cid)
    return reached, acyclic


# ---------------------------------------------------------------------------
# 2.1 Deterministic Structural Cardinality Audit & 2.2 Facet Slot Key (G33, G34)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CardinalityAuditResult:
    """Structural cardinality audit summary for a single relation."""

    relation_id: str
    declared_class: PolicyClass
    effective_class: PolicyClass
    n_subjects: int
    n_multivalued_subjects: int
    multivalued_ratio: float
    faceted_required: bool
    demoted_from_functional: bool


def slot_key_v10(edge: HyperEdgeRecord, *, faceted: bool = False) -> tuple[bytes, str, str]:
    """Return ``(key_cid, relation_id, facet)`` for a v10 hyperedge (object CID when ``functional_key=="object"``)."""
    rel_id, _, _ = normalize_predicate_v10(edge.predicate)
    spec = V10_RELATIONS.get(rel_id)
    key_cids = edge.object_cids if (spec is not None and spec.functional_key == FUNCTIONAL_KEY_OBJECT) else edge.subject_cids
    key_cid = key_cids[0] if key_cids else b""
    facet = str((edge.qualifiers or {}).get("facet") or "").strip().casefold() if faceted else ""
    return (key_cid, rel_id, facet)


def _is_group_multivalued(entries: Sequence[tuple[bytes, int, int, bool]]) -> bool:
    """True iff entries ``(obj_cid, t_start, provenance_id, is_active)`` show >=2 simultaneous or co-open objects."""
    by_t: dict[int, set[bytes]] = {}
    by_prov: dict[int, set[bytes]] = {}
    open_objs: set[bytes] = set()
    for obj_cid, t_start, prov_id, is_active in entries:
        t_set = by_t.setdefault(t_start, set())
        t_set.add(obj_cid)
        if len(t_set) >= 2:
            return True
        if prov_id != 0:
            p_set = by_prov.setdefault(prov_id, set())
            p_set.add(obj_cid)
            if len(p_set) >= 2:
                return True
        if is_active:
            open_objs.add(obj_cid)
            if len(open_objs) >= 2:
                return True
    return False


def audit_cardinality(
    edges: Sequence[HyperEdgeRecord],
    *,
    specs: Mapping[str, RelationSpecV10] = V10_RELATIONS,
    min_subjects: int = 3,
    multivalued_ratio_threshold: float = 0.25,
    facet_uniqueness_threshold: float = 0.80,
) -> dict[str, CardinalityAuditResult]:
    """Purely structural, language-neutral cardinality audit over Tier-1 TRUE edges (G33, G34)."""
    # rel_id -> subj_cid -> list[(obj_cid, t_start, prov_id, is_active, facet)]
    by_rel: dict[str, dict[bytes, list[tuple[bytes, int, int, bool, str]]]] = {}

    for edge in edges:
        if edge_tier(edge) != 1 or edge.polarity != EpistemicPolarity.TRUE:
            continue
        subj_cids = edge.subject_cids
        obj_cids = edge.object_cids
        if not subj_cids or not obj_cids:
            continue
        rel_id, _, _ = normalize_predicate_v10(edge.predicate)
        spec = specs.get(rel_id)
        if spec is not None and spec.functional_key == FUNCTIONAL_KEY_OBJECT:
            key_cid, val_cid = obj_cids[0], subj_cids[0]
        else:
            key_cid, val_cid = subj_cids[0], obj_cids[0]
        facet = str((edge.qualifiers or {}).get("facet") or "").strip().casefold()
        subj_map = by_rel.setdefault(rel_id, {})
        subj_map.setdefault(key_cid, []).append(
            (val_cid, edge.t_start, edge.provenance_id, edge.is_active, facet)
        )

    results: dict[str, CardinalityAuditResult] = {}
    for rel_id in sorted(by_rel):
        spec = specs.get(rel_id)
        declared = spec.policy_class if spec is not None else PolicyClass.SET_VALUED
        subj_map = by_rel[rel_id]
        n_subjects = len(subj_map)
        n_mv = 0
        for entries in subj_map.values():
            if _is_group_multivalued([(o, ts, pv, act) for o, ts, pv, act, _ in entries]):
                n_mv += 1
        mv_ratio = (n_mv / n_subjects) if n_subjects > 0 else 0.0

        effective = declared
        faceted_required = False
        demoted = False

        if (
            declared is PolicyClass.FUNCTIONAL
            and n_subjects >= min_subjects
            and mv_ratio >= multivalued_ratio_threshold
        ):
            facet_groups: dict[tuple[bytes, str], list[tuple[bytes, int, int, bool]]] = {}
            for s_cid, entries in subj_map.items():
                for o_cid, ts, pv, act, fct in entries:
                    if fct:
                        facet_groups.setdefault((s_cid, fct), []).append((o_cid, ts, pv, act))
            if facet_groups:
                n_single = sum(1 for grp in facet_groups.values() if not _is_group_multivalued(grp))
                single_ratio = n_single / len(facet_groups)
            else:
                single_ratio = 0.0

            if facet_groups and single_ratio >= facet_uniqueness_threshold:
                effective = PolicyClass.FUNCTIONAL
                faceted_required = True
                demoted = False
            else:
                effective = PolicyClass.SET_VALUED
                faceted_required = False
                demoted = True

        results[rel_id] = CardinalityAuditResult(
            relation_id=rel_id,
            declared_class=declared,
            effective_class=effective,
            n_subjects=n_subjects,
            n_multivalued_subjects=n_mv,
            multivalued_ratio=mv_ratio,
            faceted_required=faceted_required,
            demoted_from_functional=demoted,
        )

    return results
