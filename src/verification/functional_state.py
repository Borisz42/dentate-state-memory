"""Functional (single-valued) attributes read from the memory's own validity intervals (plan07 S6).

An *attribute* of an entity is a ``(subject, attribute)`` slot: all hyperedges of one subject whose predicates belong
to the same fluent family (the movement predicates form one slot, every other predicate is its own slot). A slot is
**functional** (at most one active value at a time) when the memory itself shows a succession in it: some value's
interval was closed at the exact instant a *different* value of the same slot started. No word list, no suite or
domain knowledge: only ``t_start`` / ``t_end`` and the object of each edge.

For a functional slot the *current* value is the active value that started last (a functional slot cannot hold two
current values, so an older still-open interval is stale by recency); every other value the slot ever held and does
not hold now is *superseded*. Renderers show only the current value plus one explicitly marked history line; the
superseded-answer critic reads the superseded values. Nothing here reads gold or the answer key (G2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.core.types import ACTIVE_INFINITY, EpistemicPolarity, HyperEdgeRecord, NodeRecord, RoleType
from src.ingestion.ontology import UpdatePolicy, normalize_predicate
from src.ingestion.reconsolidate import (
    LEDGER_ADD_PREDICATES,
    LEDGER_INIT_PREDICATES,
    LEDGER_SUB_PREDICATES,
    LOCATION_PREDICATES,
)

_SLOT_FAMILY_OF_MOVEMENT = "location"
_NON_SLOT_PREDICATES = frozenset({"associated_with", "has_attribute", "lacks_attribute", "implies_rule"})
_LEDGER_PREDICATES = LEDGER_INIT_PREDICATES | LEDGER_ADD_PREDICATES | LEDGER_SUB_PREDICATES

LINT_CLEAN = "CLEAN"
LINT_THIN = "THIN"
LINT_CONFLICT = "CONFLICT"
THIN_MIN_CONFIDENCE = 0.5

# Movement predicates the timeline builders emit that are not (yet) in ``LOCATION_PREDICATES``'s canonical spelling.
_MOVEMENT_CANON = frozenset(LOCATION_PREDICATES) | {"located_in", "stationed_at", "moved_to"}


def attribute_family(raw_predicate: str) -> str | None:
    """Slot name of a predicate: ``"location"`` for the movement family, the canonical predicate otherwise.

    ``None`` for predicates that are not state slots (co-occurrence, ledger events, rules): they are never
    functional state and stay out of the history rendering.
    """
    canon, policy = normalize_predicate(raw_predicate)
    if canon in _NON_SLOT_PREDICATES or canon in _LEDGER_PREDICATES or policy == UpdatePolicy.ADDITIVE_LEDGER:
        return None
    if canon in _MOVEMENT_CANON:
        return _SLOT_FAMILY_OF_MOVEMENT
    return canon


def norm_value(value: str) -> str:
    """Comparison key of a value: lower-cased, leading article stripped, whitespace collapsed."""
    v = " ".join(str(value).lower().split())
    for art in ("the ", "a ", "an "):
        if v.startswith(art):
            return v[len(art) :].strip()
    return v


@dataclass(frozen=True)
class StateEvent:
    """One interval of a slot: ``value`` held on ``[t_start, t_end)`` (``t_end == ACTIVE_INFINITY`` = still open)."""

    value: str
    t_start: int
    t_end: int
    order: int = 0  # tie-break (edge id)
    qualifier: str = ""
    edge: HyperEdgeRecord | None = field(default=None, compare=False, hash=False, repr=False)
    # RB1 event clock (epoch days; None = no event time). ``t_start`` / ``t_end`` stay the document-order clock.
    valid_start: int | None = None
    valid_end: int | None = None
    prov: int | None = field(default=None, compare=False, hash=False, repr=False)  # source provenance record (None: unknown)
    # plan09 S.2 TT: transaction time = epoch day of the source session's metadata date (None = undated). Orders the events
    # of a fully dated slot; succession / current / history keep the document clock.
    t_tx: int | None = None

    @property
    def active(self) -> bool:
        return self.t_end == ACTIVE_INFINITY


def _succession(c: StateEvent, m: StateEvent) -> bool:
    """``m`` starts at the instant ``c`` ends, on ONE clock per pair (RB1: never a document time against an event time).

    Both facts carry an event time and ``c`` was closed on it: compare event times. Neither carries one: compare
    document order (the unchanged rule). Otherwise the clocks are mixed and no succession is claimed.
    """
    if c.valid_start is not None and m.valid_start is not None:
        return c.valid_end is not None and m.valid_start == c.valid_end
    if c.valid_start is None and m.valid_start is None:
        return m.t_start == c.t_end
    return False


@dataclass
class StateSlot:
    """All events of one ``(subject, attribute)`` slot, oldest first."""

    subject: str
    attribute: str
    events: list[StateEvent]
    subject_cid: bytes = b""
    conflict: bool = False
    facet: str = ""

    @property
    def functional(self) -> bool:
        """True iff a closed interval was followed, at its closing instant, by a different value of the slot."""
        for c in self.events:
            if c.active:
                continue
            for m in self.events:
                if m is c or norm_value(m.value) == norm_value(c.value):
                    continue
                if _succession(c, m):
                    return True
        return False

    def _ties(self) -> list[StateEvent]:
        """The active events that share the latest start time and hold DIFFERENT values (one per value); empty unless two
        or more such values exist."""
        act = [e for e in self.events if e.active]
        if not act:
            return []
        t_max = max(e.t_start for e in act)
        out: dict[str, StateEvent] = {}
        for e in sorted((e for e in act if e.t_start == t_max), key=lambda e: e.order):
            out.setdefault(norm_value(e.value), e)
        return list(out.values()) if len(out) >= 2 else []

    @property
    def tied_current(self) -> list[StateEvent]:
        """plan08 S1-H: the tied newest values of the slot when they come from DIFFERENT provenance records (different
        source passages: two statements with no order between them); empty otherwise. A tie inside one provenance record
        (one sentence "went to X and then Y") keeps RB2's order-based pick."""
        ties = self._ties()
        provs = {e.prov for e in ties if e.prov is not None}
        return ties if len(provs) >= 2 else []

    @property
    def same_provenance_tie(self) -> bool:
        """plan08 S1-H: a tie of newest values that is NOT flagged (same / unknown provenance: the order-based pick stays)."""
        return bool(self._ties()) and not self.tied_current

    @property
    def contradictory(self) -> bool:
        """plan08 S1-H: two or more active values with the same latest start time (no order between them): the memory
        does not say which one holds, so no single current value may be asserted for the slot."""
        return bool(self.tied_current)

    def unresolved_text(self) -> str:
        """``"A or B"``: the tied values of a contradictory slot (empty when the slot is not contradictory)."""
        return " or ".join(e.value for e in self.tied_current)

    def history_line_unresolved(self) -> str:
        """History line of a contradictory slot: only its closed values, and no ``now`` value (``""`` when none)."""
        tied = {norm_value(e.value) for e in self.tied_current}
        latest: dict[str, StateEvent] = {}
        for e in sorted(self.events, key=lambda e: (e.t_start, e.order)):
            if e.active or norm_value(e.value) in tied:
                continue
            latest[norm_value(e.value)] = e
        if not latest:
            return ""
        parts = [f"{e.value} until time {e.t_end}" for e in sorted(latest.values(), key=lambda e: (e.t_start, e.order))]
        return f"{self.subject} {self.label()}: was " + ", then ".join(parts) + f"; now unresolved ({self.unresolved_text()})"

    @property
    def current(self) -> StateEvent | None:
        """The active event that started last (``None`` when every interval is closed)."""
        act = [e for e in self.events if e.active]
        return max(act, key=lambda e: (e.t_start, e.order)) if act else None

    def at_time(self, t: int) -> StateEvent | None:
        """RB2: the event valid at clock tick ``t`` (``t_start <= t < t_end``); the latest-started one if several are."""
        hold = [e for e in self.events if e.t_start <= t < e.t_end]
        return max(hold, key=lambda e: (e.t_start, e.order)) if hold else None

    def value_before(self, t_q: int, exclude: str = "") -> StateEvent | None:
        """RB2: the latest event that started before ``t_q`` (the state asked by "before Y"). A value equal to
        ``exclude`` (the anchor itself) is skipped so the answer is the value that preceded it."""
        ex = norm_value(exclude) if exclude else None
        prior = [e for e in self.events if e.t_start < t_q and (ex is None or norm_value(e.value) != ex)]
        return max(prior, key=lambda e: (e.t_start, e.order)) if prior else None

    def value_after(self, t_q: int, exclude: str = "") -> StateEvent | None:
        """RB2: the first event that started after ``t_q`` (the state asked by "after Y"); ``exclude`` as above."""
        ex = norm_value(exclude) if exclude else None
        later = [e for e in self.events if e.t_start > t_q and (ex is None or norm_value(e.value) != ex)]
        return min(later, key=lambda e: (e.t_start, e.order)) if later else None

    def scoped_value(self, kind: str, t_q: int, anchor: str = "") -> StateEvent | None:
        """RB2: the value the question's time scope asks for (before / after / at ``t_q``)."""
        if kind == "before":
            return self.value_before(t_q, anchor)
        if kind == "after":
            return self.value_after(t_q, anchor)
        if kind == "at":
            return self.at_time(t_q)
        return None

    @property
    def current_values(self) -> list[str]:
        """Values that are valid now: the single current value of a functional slot, every open value otherwise."""
        if self.functional:
            cur = self.current
            return [cur.value] if cur else []
        return list(dict.fromkeys(e.value for e in sorted(self.events, key=lambda e: (e.t_start, e.order)) if e.active))

    @property
    def superseded(self) -> list[StateEvent]:
        """Stale events: closed ones and (functional slot) older still-open ones, minus the current value.

        A value that is also a current value (re-asserted later) is not stale. One event per value: the latest.
        """
        if not self.functional:
            return []
        cur = self.current
        cur_key = norm_value(cur.value) if cur else None
        latest: dict[str, StateEvent] = {}
        for e in sorted(self.events, key=lambda e: (e.t_start, e.order)):
            if cur is not None and e is cur:
                continue
            if cur_key is not None and norm_value(e.value) == cur_key:
                continue
            latest[norm_value(e.value)] = e
        return sorted(latest.values(), key=lambda e: (e.t_start, e.order))

    @property
    def superseded_values(self) -> list[str]:
        return [e.value for e in self.superseded]

    def label(self) -> str:
        return self.attribute.replace("_", " ")

    @property
    def lint(self) -> str:
        return slot_lint(self)

    def history_line(self) -> str:
        """Marked history, e.g. ``John location: was bedroom until time 1104, then den until time 3218; now office``."""
        parts = []
        for e in self.superseded:
            parts.append(
                f"{e.value} until time {e.t_end}" if not e.active else f"{e.value} (replaced by a later update)"
            )
        cur = self.current
        now = f"; now {cur.value}" if cur else "; no later value is recorded in the retrieved evidence"
        head = "was " + ", then ".join(parts)
        return f"{self.subject} {self.label()}: {head}{now}"


def _object_name(edge: HyperEdgeRecord, nodes: dict[bytes, NodeRecord]) -> str:
    cids = (
        edge.get_role_cids(RoleType.OBJECT)
        or edge.get_role_cids(RoleType.TARGET_LOCATION)
        or edge.get_role_cids(RoleType.RECIPIENT)
        or edge.get_role_cids(RoleType.CONSEQUENT)
    )
    if not cids:
        return ""
    return " and ".join(nodes[c].name if c in nodes else c.hex()[:8] for c in cids)


def _subject_name(edge: HyperEdgeRecord, nodes: dict[bytes, NodeRecord]) -> str:
    cids = edge.get_role_cids(RoleType.SUBJECT) or edge.get_role_cids(RoleType.ANTECEDENT)
    if not cids:
        return ""
    return " and ".join(nodes[c].name if c in nodes else c.hex()[:8] for c in cids)


def _sort_events(evs: list[StateEvent]) -> list[StateEvent]:
    """plan09 S.2: by ``(t_tx, t_start, order)`` iff every event carries a transaction time, else ``(t_start, order)``."""
    if evs and all(x.t_tx is not None for x in evs):
        return sorted(evs, key=lambda x: (x.t_tx, x.t_start, x.order))
    return sorted(evs, key=lambda x: (x.t_start, x.order))


def build_slots(
    edges: Iterable[HyperEdgeRecord],
    nodes_by_cid: dict[bytes, NodeRecord],
    *,
    typed_gate: bool = False,
    pre_closure_canon: bool = False,
    alias_table: Any | None = None,
    canon_tau: float = 0.85,
    lint_out: list[dict[str, Any]] | None = None,
    nlp: Any | None = None,
    policy_algebra_v10: bool = False,
    t_tx_of: Mapping[int, int] | None = None,
) -> list[StateSlot]:
    """Group true-polarity state edges into ``(subject, attribute)`` slots (all slots, functional or not)."""
    if pre_closure_canon:
        from src.retrieval.entity_canonicalisation import apply_alias_view

        edges_list = list(edges)
        canon_view, _ = apply_alias_view(nodes_by_cid, edges_list, alias_table=alias_table, tau=canon_tau)
        edges = canon_view.edges
        nodes_by_cid = canon_view.nodes
    if typed_gate:
        from src.ingestion import type_gate

        edges_seq = edges if isinstance(edges, Sequence) else list(edges)
        report = type_gate.filter_edges(edges_seq, nodes_by_cid, nlp=nlp)
        edges = report.kept
        if lint_out is not None:
            lint_out.extend(report.lint)
    if policy_algebra_v10:
        from src.ingestion.policy_algebra_v10 import (
            FUNCTIONAL_KEY_OBJECT,
            PolicyClass,
            V10_RELATIONS,
            edge_tier,
            normalize_predicate_v10,
            slot_key_v10,
        )

        grouped_v10: dict[tuple[bytes, str, str], list[StateEvent]] = {}
        names_v10: dict[tuple[bytes, str, str], str] = {}
        for e in edges:
            if edge_tier(e) == 2 or e.polarity != EpistemicPolarity.TRUE:
                continue
            rel_id, pcls, norm_pol = normalize_predicate_v10(e.predicate)
            if pcls is not PolicyClass.FUNCTIONAL or norm_pol != EpistemicPolarity.TRUE:
                continue
            spec = V10_RELATIONS.get(rel_id)
            faceted = bool(spec.faceted) if spec is not None else False
            is_obj_keyed = spec is not None and spec.functional_key == FUNCTIONAL_KEY_OBJECT
            s_cid, attr, facet = slot_key_v10(e, faceted=faceted)
            value = _subject_name(e, nodes_by_cid) if is_obj_keyed else _object_name(e, nodes_by_cid)
            slot_name = _object_name(e, nodes_by_cid) if is_obj_keyed else _subject_name(e, nodes_by_cid)
            if not s_cid or not value:
                continue
            key_v10 = (s_cid, attr, facet)
            names_v10[key_v10] = slot_name
            grouped_v10.setdefault(key_v10, []).append(
                StateEvent(
                    value=value,
                    t_start=e.t_start,
                    t_end=e.t_end,
                    order=e.edge_id,
                    qualifier=e.t_qualifier or "",
                    edge=e,
                    valid_start=(e.qualifiers or {}).get("t_valid_start"),
                    valid_end=(e.qualifiers or {}).get("t_valid_end"),
                    prov=e.provenance_id,
                    t_tx=None if t_tx_of is None else t_tx_of.get(e.edge_id),
                )
            )
        out_v10: list[StateSlot] = []
        for key_v10, evs in grouped_v10.items():
            sorted_evs = _sort_events(evs)
            active_ids = {ev.edge.edge_id for ev in sorted_evs if ev.active and ev.edge is not None}
            has_conflict = any(
                bool(set((ev.edge.qualifiers or {}).get("conflict_with", ())) & active_ids)
                for ev in sorted_evs
                if ev.active and ev.edge is not None
            )
            out_v10.append(
                StateSlot(
                    subject=names_v10[key_v10],
                    attribute=key_v10[1],
                    events=sorted_evs,
                    subject_cid=key_v10[0],
                    conflict=has_conflict,
                    facet=key_v10[2],
                )
            )
        return out_v10
    grouped: dict[tuple[bytes, str], list[StateEvent]] = {}
    names: dict[tuple[bytes, str], str] = {}
    for e in edges:
        if e.polarity != EpistemicPolarity.TRUE:
            continue
        attr = attribute_family(e.predicate)
        if attr is None:
            continue
        subj = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
        value = _object_name(e, nodes_by_cid)
        if not subj or not value:
            continue
        key = (subj[0], attr)
        names[key] = _subject_name(e, nodes_by_cid)
        grouped.setdefault(key, []).append(
            StateEvent(
                value=value,
                t_start=e.t_start,
                t_end=e.t_end,
                order=e.edge_id,
                qualifier=e.t_qualifier or "",
                edge=e,
                valid_start=(e.qualifiers or {}).get("t_valid_start"),
                valid_end=(e.qualifiers or {}).get("t_valid_end"),
                prov=e.provenance_id,
                t_tx=None if t_tx_of is None else t_tx_of.get(e.edge_id),
            )
        )
    out = []
    for key, evs in grouped.items():
        sorted_evs = _sort_events(evs)
        active_ids = {ev.edge.edge_id for ev in sorted_evs if ev.active and ev.edge is not None}
        has_conflict = any(
            bool(set((ev.edge.qualifiers or {}).get("conflict_with", ())) & active_ids)
            for ev in sorted_evs
            if ev.active and ev.edge is not None
        )
        out.append(
            StateSlot(
                subject=names[key],
                attribute=key[1],
                events=sorted_evs,
                subject_cid=key[0],
                conflict=has_conflict,
            )
        )
    return out


def slots_from_events(
    entity: str,
    events: Sequence[dict],
    *,
    typed_gate: bool = False,
    entity_label: str = "entity",
    lint_out: list[dict[str, Any]] | None = None,
    nlp: Any | None = None,
) -> list[StateSlot]:
    """Slots of ONE entity from timeline dicts (``predicate``, ``target``, ``t_start``, ``t_end``, ``is_active``)."""
    gate_mod = None
    if typed_gate:
        from src.ingestion import type_gate as gate_mod
    grouped: dict[str, list[StateEvent]] = {}
    for i, ev in enumerate(events):
        if gate_mod is not None:
            target_str = str(ev.get("target") or "")
            dec = gate_mod.check_event(
                entity,
                str(ev["predicate"]),
                target_str,
                subject_label=entity_label,
                target_label=str(ev.get("target_label") or gate_mod.EntitySort.GENERIC.value),
                edge_id=i,
                nlp=nlp,
            )
            if not dec.allowed:
                if lint_out is not None:
                    lint_out.append(
                        gate_mod.event_lint_record(i, dec.predicate, dec.lint_tag, dec.reason, entity, target_str)
                    )
                continue
        attr = attribute_family(str(ev["predicate"]))
        if attr is None or not ev.get("target"):
            continue
        t_end = ACTIVE_INFINITY if ev.get("is_active") else int(ev["t_end"])
        grouped.setdefault(attr, []).append(
            StateEvent(
                value=str(ev["target"]),
                t_start=int(ev["t_start"]),
                t_end=t_end,
                order=i,
                qualifier=str(ev.get("t_qualifier") or ""),
                prov=ev.get("prov"),
                t_tx=ev.get("t_tx"),
            )
        )
    return [
        StateSlot(subject=entity, attribute=a, events=_sort_events(evs))
        for a, evs in grouped.items()
    ]


def _ties_at(slot: StateSlot, t: int | None = None) -> list[StateEvent]:
    """Tied events at ``t`` (or active events when ``t is None``) across >= 2 distinct provenance records."""
    valid = [e for e in slot.events if e.active] if t is None else [e for e in slot.events if e.t_start <= t < e.t_end]
    if not valid:
        return []
    t_max = max(e.t_start for e in valid)
    out: dict[str, StateEvent] = {}
    for e in sorted((e for e in valid if e.t_start == t_max), key=lambda e: e.order):
        out.setdefault(norm_value(e.value), e)
    ties = list(out.values()) if len(out) >= 2 else []
    provs = {e.prov for e in ties if e.prov is not None}
    return ties if len(provs) >= 2 else []


def slot_conflict_values(slot: StateSlot, t: int | None = None) -> list[str]:
    """Competing values of a CONFLICT slot in ``(t_start, order)`` order."""
    ties = _ties_at(slot, t)
    if ties:
        return [e.value for e in sorted(ties, key=lambda e: (e.t_start, e.order))]
    valid = [e for e in slot.events if e.active] if t is None else [e for e in slot.events if e.t_start <= t < e.t_end]
    seen: dict[str, str] = {}
    for e in sorted(valid, key=lambda e: (e.t_start, e.order)):
        seen.setdefault(norm_value(e.value), e.value)
    return list(seen.values())


def slot_lint(slot: StateSlot, t: int | None = None) -> str:
    """plan09 S.3 slot lint at ``t`` (``None`` = now): CONFLICT, THIN, or CLEAN (first match wins)."""
    if slot.conflict or _ties_at(slot, t):
        return LINT_CONFLICT
    provs = {e.prov for e in slot.events}
    if len(provs) == 1 and next(iter(provs)) is not None:
        return LINT_THIN
    ev = slot.current if t is None else slot.at_time(t)
    if ev is not None and ev.edge is not None and ev.edge.confidence < THIN_MIN_CONFIDENCE:
        return LINT_THIN
    return LINT_CLEAN
