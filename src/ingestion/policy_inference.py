"""plan08 S4 I6: infer a relation's update policy from the document's own facts (pure CPU, no LLM, G14/G19/G20).

For one ingestion unit (one document store or one pooled corpus store) every relation is observed as
``(subject, object, time)`` triples. Per subject the observations are classified as

* ``sequence``: the subject takes different objects one after the other (A, then B, never A again, never together);
* ``coexist``: different objects asserted together (same chunk / same turn / one edge with several objects) or an
  earlier object re-asserted after another one (A, B, A: A never stopped holding);
* a single object (``single``; ``repeat`` when the same pair is asserted more than once).

Relation decision: ``sequence`` -> ``INTERVAL_CLOSE``, ``coexist`` -> ``APPEND_STATIC``, no subject with two objects
and enough subjects each seen once -> ``event`` (``APPEND_STATIC``), mixed evidence -> ``APPEND_STATIC`` (nothing is
closed on a guess), too little evidence ("thin") -> ``APPEND_STATIC`` for a relation outside the core ontology and the
core policy for a core relation. Time is the event time (RB1 ``t_valid_start``) when every observation of the subject
has one, else the document order ``(t_start, char_start, edge_id)``.

The thresholds below are PROVISIONAL (set on the dev split later, not here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from src.core.types import EpistemicPolarity, HyperEdgeRecord, NodeRecord, RoleType
from src.ingestion.event_time import edge_valid_start
from src.ingestion.ontology import PREDICATE_TO_POLICY, UpdatePolicy, normalize_predicate

# --- provisional thresholds (to be tuned on dev) -------------------------------------------------------------------
MIN_SUBJECTS_MULTI = 3  # subjects with >= 2 distinct objects needed before sequence vs coexist is decided
MIN_SUBJECTS_EVENT = 5  # subjects seen with a single object each needed to call a relation an event
DOMINANCE = 0.7  # share of the multi-object subjects one pattern needs
MAX_EVIDENCE = 3

DECISION_SEQUENCE = "sequence"
DECISION_COEXIST = "coexist"
DECISION_EVENT = "event"
DECISION_MIXED = "mixed"
DECISION_THIN = "thin"
DECISIVE = (DECISION_SEQUENCE, DECISION_COEXIST, DECISION_EVENT)


@dataclass
class InferredPolicy:
    relation: str
    policy: UpdatePolicy  # the inferred policy (core policy / APPEND_STATIC when thin or mixed)
    decision: str
    confidence: float
    counts: dict[str, int] = field(default_factory=dict)
    evidence: list[int] = field(default_factory=list)  # provenance ids (<= MAX_EVIDENCE)
    evidence_edges: list[int] = field(default_factory=list)  # edge ids matching ``evidence``
    core_policy: UpdatePolicy | None = None

    @property
    def thin(self) -> bool:
        return self.decision == DECISION_THIN

    @property
    def decisive(self) -> bool:
        return self.decision in DECISIVE

    @property
    def multivalued(self) -> bool:
        """APPEND_STATIC by coexistence evidence: the subject's objects hold together, nothing is closed."""
        return self.decision == DECISION_COEXIST

    def effective_policy(self, override_core: bool = False) -> UpdatePolicy:
        """The policy to apply. A core relation keeps its core policy unless ``override_core`` and the evidence is decisive."""
        if self.core_policy is not None and not (override_core and self.decisive):
            return self.core_policy
        if self.core_policy == UpdatePolicy.ADDITIVE_LEDGER:
            return self.core_policy
        return self.policy

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "policy": self.policy.value,
            "decision": self.decision,
            "thin": self.thin,
            "confidence": round(self.confidence, 4),
            "counts": dict(self.counts),
            "evidence": list(self.evidence),
            "evidence_edges": list(self.evidence_edges),
            "core_policy": self.core_policy.value if self.core_policy is not None else None,
        }


@dataclass
class _Obs:
    obj: frozenset[bytes]
    t_start: int
    edge_id: int
    prov: int
    valid_start: int | None
    char_start: int


def _classify_subject(obs: list[_Obs]) -> tuple[str, list[_Obs]]:
    """``(kind, evidence observations)`` with kind in single / repeat / sequence / coexist for one subject's observations."""
    if all(o.valid_start is not None for o in obs):
        obs = sorted(obs, key=lambda o: (o.valid_start, o.t_start, o.edge_id))
    else:
        obs = sorted(obs, key=lambda o: (o.t_start, o.char_start, o.edge_id))
    for a in obs:  # one edge with several objects asserts them together
        if len(a.obj) > 1:
            return "coexist", [a]
    distinct = {o.obj for o in obs}
    if len(distinct) == 1:
        return ("repeat" if len(obs) > 1 else "single"), obs[:2]
    # together: different objects in the same chunk / the same turn. Skipped when every observation has its own event
    # time: a sequence narrated in one chunk is ordered by those times (the re-assertion test below still applies)
    event_ordered = all(o.valid_start is not None for o in obs) and len({o.valid_start for o in obs}) == len(obs)
    for i, a in enumerate(obs):
        if event_ordered:
            break
        for b in obs[i + 1 :]:
            if a.obj != b.obj and ((a.prov != 0 and a.prov == b.prov) or a.t_start == b.t_start):
                return "coexist", [a, b]
    # re-asserted after a change: collapse runs, an object that returns was never replaced
    runs: list[_Obs] = []
    for o in obs:
        if not runs or runs[-1].obj != o.obj:
            runs.append(o)
    seen: dict[frozenset[bytes], _Obs] = {}
    for r in runs:
        if r.obj in seen:
            return "coexist", [seen[r.obj], r]
        seen[r.obj] = r
    return "sequence", runs[:2]


def infer_policies(
    edges: Iterable[HyperEdgeRecord],
    nodes: Mapping[bytes, NodeRecord] | None = None,
    provenance: Mapping[int, Any] | None = None,
    *,
    min_subjects: int = MIN_SUBJECTS_MULTI,
    min_event_subjects: int = MIN_SUBJECTS_EVENT,
    dominance: float = DOMINANCE,
    ignore_cids: Iterable[bytes] = (),
    skip_edge_ids: Iterable[int] = (),
) -> dict[str, InferredPolicy]:
    """Infer the update policy of every relation in ``edges`` (one ingestion unit); see the module docstring.

    ``nodes`` is accepted for the unit's entity table (unused by the counts: identity is the node id); ``provenance``
    (id -> EdgeProvenance) refines the document order by character position. ``ignore_cids`` are subjects to skip
    (generic pronouns), ``skip_edge_ids`` derived edges.
    """
    ignore = set(ignore_cids)
    skip = set(skip_edge_ids)
    by_rel: dict[str, dict[bytes, list[_Obs]]] = {}
    n_edges: dict[str, int] = {}
    for e in edges:
        if e.edge_id in skip or e.polarity != EpistemicPolarity.TRUE:
            continue
        subjects = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
        objects = (
            e.get_role_cids(RoleType.OBJECT)
            or e.get_role_cids(RoleType.TARGET_LOCATION)
            or e.get_role_cids(RoleType.RECIPIENT)
            or e.get_role_cids(RoleType.CONSEQUENT)
        )
        if not subjects or not objects:
            continue
        rel, _ = normalize_predicate(e.predicate)
        prov = provenance.get(e.provenance_id) if provenance else None
        ob = _Obs(
            obj=frozenset(objects),
            t_start=e.t_start,
            edge_id=e.edge_id,
            prov=e.provenance_id,
            valid_start=edge_valid_start(e),
            char_start=int(getattr(prov, "char_start", 0) or 0),
        )
        n_edges[rel] = n_edges.get(rel, 0) + 1
        for s in subjects:
            if s not in ignore:
                by_rel.setdefault(rel, {}).setdefault(s, []).append(ob)

    out: dict[str, InferredPolicy] = {}
    for rel in sorted(by_rel):
        kinds: dict[str, int] = {"single": 0, "repeat": 0, "sequence": 0, "coexist": 0}
        ev: dict[str, list[tuple[int, list[_Obs]]]] = {"sequence": [], "coexist": [], "single": []}
        for subj in sorted(by_rel[rel]):
            obs = by_rel[rel][subj]
            kind, proof = _classify_subject(obs)
            kinds[kind] += 1
            key = "single" if kind in ("single", "repeat") else kind
            ev[key].append((len(obs), proof))
        n_subj = sum(kinds.values())
        n_multi = kinds["sequence"] + kinds["coexist"]
        core = PREDICATE_TO_POLICY.get(rel)
        decision = DECISION_THIN
        conf = 0.0
        if n_multi >= max(1, min_subjects):
            seq_share = kinds["sequence"] / n_multi
            if seq_share >= dominance:
                decision, conf = DECISION_SEQUENCE, seq_share
            elif 1.0 - seq_share >= dominance:
                decision, conf = DECISION_COEXIST, 1.0 - seq_share
            else:
                decision, conf = DECISION_MIXED, max(seq_share, 1.0 - seq_share)
            conf *= n_multi / (n_multi + max(1, min_subjects))
        elif n_multi == 0 and kinds["repeat"] == 0 and n_subj >= max(1, min_event_subjects):
            decision, conf = DECISION_EVENT, n_subj / (n_subj + max(1, min_event_subjects))

        if decision == DECISION_SEQUENCE:
            policy = UpdatePolicy.INTERVAL_CLOSE
        elif decision in (DECISION_COEXIST, DECISION_EVENT, DECISION_MIXED):
            policy = UpdatePolicy.APPEND_STATIC
        else:
            policy = core if core is not None else UpdatePolicy.APPEND_STATIC

        pool_key = {DECISION_SEQUENCE: "sequence", DECISION_COEXIST: "coexist"}.get(decision, "single")
        ranked = sorted(ev[pool_key], key=lambda x: -x[0])  # stable: subjects with the most observations first
        evidence: list[int] = []
        evidence_edges: list[int] = []
        for _, proof in ranked:
            for o in proof:
                if o.prov != 0 and o.prov not in evidence and len(evidence) < MAX_EVIDENCE:
                    evidence.append(o.prov)
                    evidence_edges.append(o.edge_id)
            if len(evidence) >= MAX_EVIDENCE:
                break
        counts = {"edges": n_edges[rel], "subjects": n_subj, "multi_object_subjects": n_multi, **kinds}
        out[rel] = InferredPolicy(
            relation=rel,
            policy=policy,
            decision=decision,
            confidence=float(conf),
            counts=counts,
            evidence=evidence,
            evidence_edges=evidence_edges,
            core_policy=core,
        )
    return out


def multivalued_relations(policies: Mapping[str, InferredPolicy]) -> set[str]:
    """Relations inferred multi-valued (APPEND_STATIC by coexistence evidence)."""
    return {r for r, p in policies.items() if p.multivalued}

