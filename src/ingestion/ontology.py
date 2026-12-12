"""Formal BFO/DOLCE + Event Calculus + Wikidata Core Ontology & Dynamic Schema Augmenter.

Grounds Dentate v7.0's zero-shot neural span/relation extraction in formal Knowledge
Representation theory (Basic Formal Ontology ISO/IEC 21838-2, DOLCE, and Murray Shanahan's
Event Calculus 1999) while maintaining open-vocabulary zero-shot adaptability.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Sequence

class UpdatePolicy(str, Enum):
    """Event Calculus & Resource Calculus state transition semantics."""
    INTERVAL_CLOSE = "interval_close"       # Functional fluents: asserting F(x, y', t2) closes F(x, y, t1)
    ADDITIVE_LEDGER = "additive_ledger"     # Quantitative resource mutations: deposits/withdrawals accumulate
    APPEND_STATIC = "append_static"         # Time-invariant encyclopedic facts & Horn logic rules


# 13 Core Entity Categories (BFO / DOLCE Upper-Ontology Partition with Natural Language Bi-Encoder Phrases)
CORE_ENTITY_LABELS: list[str] = [
    "person",                               # BFO: Independent Continuant (Agent)
    "animal or creature",                   # BFO: Independent Continuant (Organism)
    "organization or company",              # BFO: Independent Continuant (Institutional Agent)
    "room or indoor space",                 # BFO: Spatial Region (Micro-Spatial / Indoor)
    "city, region, or country",             # BFO: Spatial Region (Macro-Spatial / Geographic)
    "building or facility",                 # BFO: Material Site / Structure
    "physical object or item",              # BFO: Physical Artifact / Token
    "work, product, or event",              # BFO: Information Artifact / Process
    "adjective, trait, or state",           # BFO: Quality / Unary Fluent P(x)
    "account, variable, or identifier",     # BFO: Mutable Value Container / Variable
    "security key or token",                # BFO: Symbolic Token / Secret
    "number, quantity, or money",           # BFO: Measurable Magnitude
    "date or time",                         # BFO: Temporal Region (t)
]

ENTITY_LABEL_TO_CANONICAL: dict[str, str] = {
    "person": "person",
    "animal or creature": "animal",
    "organization or company": "organization",
    "room or indoor space": "room_or_indoor_space",
    "city, region, or country": "geographic_place",
    "building or facility": "facility",
    "physical object or item": "object_or_item",
    "work, product, or event": "product_or_work",
    "adjective, trait, or state": "adjective_or_state_attribute",
    "account, variable, or identifier": "financial_account_or_variable",
    "security key or token": "security_key_or_code",
    "number, quantity, or money": "quantity_or_money",
    "date or time": "date_or_time",
    # Legacy / alias keys
    "location": "location",
    "facility": "facility",
    "organization": "organization",
    "object_or_item": "object_or_item",
    "product_or_work": "product_or_work",
    "adjective_or_state_attribute": "adjective_or_state_attribute",
    "financial_account_or_variable": "financial_account_or_variable",
    "security_key_or_code": "security_key_or_code",
    "quantity_or_money": "quantity_or_money",
    "logical_condition_or_trait": "logical_condition_or_trait",
}


def get_spatial_scale_for_label(entity_label: str) -> str:
    """Determines spatial scale: 'indoor', 'facility', or 'geographic' (Task 3.3)."""
    lbl = (entity_label or "").lower()
    if any(k in lbl for k in ("room", "indoor")):
        return "indoor"
    if any(k in lbl for k in ("facility", "building", "structure")):
        return "facility"
    if any(k in lbl for k in ("city", "region", "country", "geographic", "location", "place")):
        return "geographic"
    return "indoor"


# Core Relations Mapped to Wikidata Properties & Event Calculus Update Policies
RELATION_ONTOLOGY_SPEC: dict[str, tuple[str, UpdatePolicy, str]] = {
    # Class A: Functional State Fluents (UpdatePolicy.INTERVAL_CLOSE)
    "moved to or went to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "moved to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "travelled to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "traveled to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "went to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "journeyed to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "went back to": ("moved_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Translocation"),
    "is located in": ("located_in", UpdatePolicy.INTERVAL_CLOSE, "P131/P276"),
    "located in": ("located_in", UpdatePolicy.INTERVAL_CLOSE, "P131/P276"),
    "stationed at": ("stationed_at", UpdatePolicy.INTERVAL_CLOSE, "P937"),
    "holds role": ("holds_role", UpdatePolicy.INTERVAL_CLOSE, "P39"),
    "succeeded by": ("succeeded_by", UpdatePolicy.INTERVAL_CLOSE, "P1366"),
    "picked up or took": ("carries", UpdatePolicy.INTERVAL_CLOSE, "EC:Possession"),
    "carries or holds": ("carries", UpdatePolicy.INTERVAL_CLOSE, "EC:Possession"),
    "carries": ("carries", UpdatePolicy.INTERVAL_CLOSE, "EC:Possession"),
    "took": ("carries", UpdatePolicy.INTERVAL_CLOSE, "EC:Possession"),
    "got": ("carries", UpdatePolicy.INTERVAL_CLOSE, "EC:Possession"),
    "dropped or left": ("dropped", UpdatePolicy.INTERVAL_CLOSE, "EC:Release"),
    "dropped": ("dropped", UpdatePolicy.INTERVAL_CLOSE, "EC:Release"),
    "left": ("dropped", UpdatePolicy.INTERVAL_CLOSE, "EC:Release"),
    "gave or handed to": ("gave_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Transfer"),
    "is assigned from or points to": ("points_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Assignment"),
    "assigned to or equals": ("points_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Assignment"),
    "assigned to": ("points_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Assignment"),
    "points to": ("points_to", UpdatePolicy.INTERVAL_CLOSE, "EC:Assignment"),
    # Class B: Additive Quantitative Fluents (UpdatePolicy.ADDITIVE_LEDGER)
    "has initial value or balance": ("initial_balance", UpdatePolicy.INTERVAL_CLOSE, "EC:InitValue"),
    "initial balance": ("initial_balance", UpdatePolicy.INTERVAL_CLOSE, "EC:InitValue"),
    "deposited or added": ("deposit", UpdatePolicy.ADDITIVE_LEDGER, "EC:ResourceAdd"),
    "withdrew or subtracted": ("withdraw", UpdatePolicy.ADDITIVE_LEDGER, "EC:ResourceSub"),
    "withdrew or deducted": ("withdraw", UpdatePolicy.ADDITIVE_LEDGER, "EC:ResourceSub"),
    # Class C: Time-Invariant / Associative & Deductive (UpdatePolicy.APPEND_STATIC)
    "has trait or attribute": ("has_attribute", UpdatePolicy.APPEND_STATIC, "RDF:type/Quality"),
    "has attribute": ("has_attribute", UpdatePolicy.APPEND_STATIC, "RDF:type/Quality"),
    "is not or lacks trait": ("lacks_attribute", UpdatePolicy.APPEND_STATIC, "RDF:NegQuality"),
    "is not or lacks attribute": ("lacks_attribute", UpdatePolicy.APPEND_STATIC, "RDF:NegQuality"),
    "if condition then implies": ("implies_rule", UpdatePolicy.APPEND_STATIC, "Horn:Implication"),
    "implies rule": ("implies_rule", UpdatePolicy.APPEND_STATIC, "Horn:Implication"),
    "founded by": ("founded_by", UpdatePolicy.APPEND_STATIC, "P112"),
    "created by": ("created_by", UpdatePolicy.APPEND_STATIC, "P170/P50"),
    "acquired": ("acquired", UpdatePolicy.APPEND_STATIC, "P127/P749"),
    "part of": ("part_of", UpdatePolicy.APPEND_STATIC, "P361/P17"),
    "employed by": ("employed_by", UpdatePolicy.APPEND_STATIC, "P108"),
    "born in": ("born_in", UpdatePolicy.APPEND_STATIC, "P19"),
    "died in": ("died_in", UpdatePolicy.APPEND_STATIC, "P20"),
    "graduated from": ("graduated_from", UpdatePolicy.APPEND_STATIC, "P69"),
    "won award": ("won_award", UpdatePolicy.APPEND_STATIC, "P166"),
    "points to or requires": ("points_to", UpdatePolicy.APPEND_STATIC, "EC:Pointer"),
    "spouse or partner": ("spouse", UpdatePolicy.APPEND_STATIC, "P26"),
    "parent or child": ("relative", UpdatePolicy.APPEND_STATIC, "P22/P40"),
    "directed by": ("directed_by", UpdatePolicy.APPEND_STATIC, "P57"),
}

# Derived canonical dictionaries
CANONICAL_RELATION_LABELS: list[str] = list(RELATION_ONTOLOGY_SPEC.keys())

RELATION_TO_CANONICAL_PREDICATE: dict[str, str] = {
    surface: spec[0] for surface, spec in RELATION_ONTOLOGY_SPEC.items()
}

PREDICATE_TO_POLICY: dict[str, UpdatePolicy] = {
    spec[0]: spec[1] for spec in RELATION_ONTOLOGY_SPEC.values()
}
# Direct alias fallbacks
PREDICATE_TO_POLICY.update({
    "located_in": UpdatePolicy.INTERVAL_CLOSE,
    "moved_to": UpdatePolicy.INTERVAL_CLOSE,
    "stationed_at": UpdatePolicy.INTERVAL_CLOSE,
    "holds_role": UpdatePolicy.INTERVAL_CLOSE,
    "succeeded_by": UpdatePolicy.INTERVAL_CLOSE,
    "carries": UpdatePolicy.INTERVAL_CLOSE,
    "dropped": UpdatePolicy.INTERVAL_CLOSE,
    "gave_to": UpdatePolicy.INTERVAL_CLOSE,
    "initial_balance": UpdatePolicy.INTERVAL_CLOSE,
    "deposit": UpdatePolicy.ADDITIVE_LEDGER,
    "withdraw": UpdatePolicy.ADDITIVE_LEDGER,
    "founded_by": UpdatePolicy.APPEND_STATIC,
    "created_by": UpdatePolicy.APPEND_STATIC,
    "acquired": UpdatePolicy.APPEND_STATIC,
    "part_of": UpdatePolicy.APPEND_STATIC,
    "employed_by": UpdatePolicy.APPEND_STATIC,
    "born_in": UpdatePolicy.APPEND_STATIC,
    "died_in": UpdatePolicy.APPEND_STATIC,
    "graduated_from": UpdatePolicy.APPEND_STATIC,
    "won_award": UpdatePolicy.APPEND_STATIC,
    "has_attribute": UpdatePolicy.APPEND_STATIC,
    "lacks_attribute": UpdatePolicy.APPEND_STATIC,
    "points_to": UpdatePolicy.APPEND_STATIC,
    "implies_rule": UpdatePolicy.APPEND_STATIC,
    "spouse": UpdatePolicy.APPEND_STATIC,
    "relative": UpdatePolicy.APPEND_STATIC,
    "directed_by": UpdatePolicy.APPEND_STATIC,
})


def lemmatize_regular_verb(token: str) -> str:
    """Base form of a regular third-person-singular verb (``chases`` -> ``chase``, ``carries`` -> ``carry``).

    A general morphological rule, not a verb list: only plain alphabetic tokens are touched.
    """
    t = token.strip().lower()
    if not t.isalpha() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("sses", "shes", "ches", "xes", "zes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def normalize_predicate(raw_predicate: str) -> tuple[str, UpdatePolicy]:
    """Normalize raw predicate string to canonical identifier and UpdatePolicy."""
    norm = raw_predicate.strip().lower()
    norm_snake = norm.replace("-", "_").replace(" ", "_")

    if norm in RELATION_ONTOLOGY_SPEC:
        spec = RELATION_ONTOLOGY_SPEC[norm]
        return spec[0], spec[1]

    norm_spaced = norm.replace("_", " ")
    if norm_spaced in RELATION_ONTOLOGY_SPEC:
        spec = RELATION_ONTOLOGY_SPEC[norm_spaced]
        return spec[0], spec[1]

    if norm_snake in PREDICATE_TO_POLICY:
        return norm_snake, PREDICATE_TO_POLICY[norm_snake]

    # Check for common subphrase matches
    for surface, (canon, pol, _) in RELATION_ONTOLOGY_SPEC.items():
        if surface in norm or norm in surface:
            return canon, pol

    # Default fallback: time-invariant append
    return norm_snake, UpdatePolicy.APPEND_STATIC


def build_dynamic_ontology_for_context(
    context_text: str,
    query: str = "",
    extra_entity_labels: Sequence[str] | None = None,
    extra_relation_labels: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Build dynamic entity and relation label sets for zero-shot IE.

    Combines the core BFO/DOLCE and Event Calculus labels with any specialized
    predicates or concepts detected in the context or query.
    """
    entity_labels = list(CORE_ENTITY_LABELS)
    if extra_entity_labels:
        for lbl in extra_entity_labels:
            if lbl not in entity_labels:
                entity_labels.append(lbl)

    relation_labels = list(CANONICAL_RELATION_LABELS)
    if extra_relation_labels:
        for lbl in extra_relation_labels:
            if lbl not in relation_labels:
                relation_labels.append(lbl)

    combined = f"{context_text} {query}".lower()

    # Detect variable assignment chains (VAR_X -> VAR_Y, KEY -> TOKEN)
    if re.search(r"\b(var_[a-z0-9_]+|key[-_][a-z0-9_-]+|account|balance|deposit|withdraw|pointer|variable)\b", combined):
        if "assigned to" not in relation_labels:
            relation_labels.append("assigned to")

    return entity_labels, relation_labels
