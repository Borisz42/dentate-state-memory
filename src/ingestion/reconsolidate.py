"""Temporal Reconsolidation & Non-Monotonic State Updates (Dentate v7.0).

Closes the loop on Event Calculus functional state fluents (UpdatePolicy.INTERVAL_CLOSE)
and quantitative resource ledgers (UpdatePolicy.ADDITIVE_LEDGER), eliminating state
contradiction leakage while preserving chronological transaction streams.
"""

from __future__ import annotations

import re
import time
from typing import Any, Mapping, Sequence

from src.core.graph_store import SQLiteHyperGraphStore
from src.core.types import (
    ACTIVE_INFINITY,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    RoleType,
    UnaryAttributeRecord,
    blake3_cid,
)
from src.ingestion.event_time import (
    edge_valid_end,
    edge_valid_start,
    qualifiers_differ,
    set_edge_valid,
)
from src.ingestion.ontology import (
    PREDICATE_TO_POLICY,
    UpdatePolicy,
    get_spatial_scale_for_label,
    normalize_predicate,
)
from src.ingestion.policy_inference import InferredPolicy, infer_policies, multivalued_relations

# Spatial and possession predicates that act as functional fluents
LOCATION_PREDICATES: set[str] = {
    "located_in",
    "stationed_at",
    "be_in",
    "move",
    "moved_to",
    "travelled_to",
    "traveled_to",
    "went_to",
    "journeyed_to",
    "went_back_to",
    "relocate",
    "transfer",
}

POSSESSION_PREDICATES: set[str] = {
    "carries",
    "holds",
    "possess",
    "pick_up",
    "carrying",
    "holding",
    "acquired",
    "took",
    "got",
}

DROP_PREDICATES: set[str] = {
    "drop",
    "dropped",
    "leave",
    "left",
    "put_down",
    "release",
}

LEDGER_INIT_PREDICATES: set[str] = {
    "initial_balance",
    "set_balance",
    "reset_to",
}

LEDGER_ADD_PREDICATES: set[str] = {
    "deposit",
    "add",
    "credit",
}

LEDGER_SUB_PREDICATES: set[str] = {
    "withdraw",
    "subtract",
    "debit",
}

_GENERIC_PRONOUN_TOKENS: set[str] = {
    "he", "she", "it", "i", "we", "they", "you", "him", "her", "them", "us", "here", "there", "session", "user"
}
_GENERIC_PRONOUN_CIDS: set[bytes] = {
    blake3_cid(tok) for tok in _GENERIC_PRONOUN_TOKENS
}

# Task 2.3 Guard 3 relations (flag off; I6 replaces them by inferred multi-valued relations)
_GUARD3_RELATIONS: tuple[str, ...] = ("employed_by", "holds_role", "part_of", "created_by", "directed_by")

_DEICTIC_LOCATION_TOKENS: set[str] = {"there", "here"}
_DEICTIC_LOCATION_CIDS: set[bytes] = {
    blake3_cid(tok) for tok in _DEICTIC_LOCATION_TOKENS
}


def name_tokens(name: str) -> frozenset[str]:
    """Lower-cased word tokens of a node name (no word list, no stemming)."""
    return frozenset(re.findall(r"\w+", (name or "").lower()))


def is_container_reference(subject_name: str, container_name: str) -> bool:
    """RB6: ``subject_name`` is a collective reference built on ``container_name`` (e.g. 'contents of box A' on 'box A').

    Purely structural: every token of the container's name occurs in the subject's name and the subject adds at least two
    further tokens (so a one-word article or adjective variant of a node's own name is not a collective reference).
    """
    ts, tc = name_tokens(subject_name), name_tokens(container_name)
    return bool(tc) and tc < ts and len(ts - tc) >= 2


_RULE_COUNT_KEYS: tuple[str, ...] = (
    "container_move_fired",
    "container_move_members_rebound",
    "container_move_ambiguous",
    "short_ref_bound",
    "short_ref_ambiguous",
)


def _edge_fact_sig(e: HyperEdgeRecord) -> tuple:
    """Identity of a fact regardless of edge id: predicate, role bindings and start time."""
    roles = e.role_bindings or {}
    return (
        e.predicate,
        tuple(sorted((str(getattr(r, "value", r)), tuple(sorted(c))) for r, c in roles.items())),
        e.t_start,
    )


class MemoryReconsolidationEngine:
    """Closes superseded fluent intervals [t_start, t_end) on non-monotonic state changes."""

    def __init__(
        self,
        policy: UpdatePolicy = UpdatePolicy.INTERVAL_CLOSE,
        separate_additive_ledgers: bool = True,
        event_time_closure: bool = False,
        infer_multivalued: bool = False,
        infer_core_policies: bool = False,
        container_moves: bool = False,
        resolve_short_refs: bool = False,
        typed_gate: bool = False,
        pre_closure_canon: bool = False,
        canon_tau: float = 0.85,
        modality_gate: Any | None = None,
        contradiction_gate_tau: float | None = None,
        nli_encoder: Any | None = None,
        contradiction_gate_relations: frozenset[str] | set[str] | Sequence[str] | None = None,
        policy_algebra_v10: bool = False,
    ) -> None:
        self.policy = policy
        self.policy_algebra_v10 = bool(policy_algebra_v10)
        # plan08 S4 RB6 (flags off: unchanged). container_moves: a move whose subject node is a collective reference to
        # container X (see ``is_container_reference``) rebinds every active located_in(s, X) to the destination (dual of
        # the carrier rule). resolve_short_refs: a node whose name tokens are a proper subset of exactly one active node's
        # tokens (same entity label) is bound to that node; zero or several candidates leave it unbound.
        self.container_moves = bool(container_moves)
        self.resolve_short_refs = bool(resolve_short_refs)
        self.typed_gate = bool(typed_gate)
        self.pre_closure_canon = bool(pre_closure_canon)
        self.canon_tau = float(canon_tau)
        self.modality_gate = modality_gate
        self.contradiction_gate_tau: float | None = (
            float(contradiction_gate_tau) if contradiction_gate_tau is not None else None
        )
        self.nli_encoder = nli_encoder
        self.contradiction_gate_relations: frozenset[str] | None = (
            frozenset(contradiction_gate_relations) if contradiction_gate_relations is not None else None
        )
        self.last_gate_lint: list[dict[str, Any]] = []
        self.last_gate_excluded_ids: set[int] = set()
        self.last_alias_table: Any = None
        self._last_view_nodes: dict[bytes, NodeRecord] | None = None
        self.rule_counts: dict[str, int] = {k: 0 for k in _RULE_COUNT_KEYS}
        # plan08 S4 I6 (flags off: unchanged). infer_multivalued: Guard 3 skips the closure for relations the unit's own
        # facts show to hold several objects together, instead of the fixed relation tuple. infer_core_policies: a core
        # relation whose evidence is decisive and disagrees with its core policy uses the inferred policy.
        self.infer_multivalued = bool(infer_multivalued)
        self.infer_core_policies = bool(infer_core_policies)
        self.provenance: Any = None  # optional id -> EdgeProvenance for the inference's document order
        self._multivalued: set[str] = set()
        self._inferred: dict[str, InferredPolicy] = {}
        self.last_inferred_policies: dict[str, InferredPolicy] = {}
        # RB1: close by event time (t_valid_*) when both facts carry one, else by document order (flag off: unchanged)
        self.event_time_closure = bool(event_time_closure)
        self.separate_additive_ledgers = separate_additive_ledgers
        self._active_edges_by_subj_pred: dict[tuple[bytes, str], list[int]] = {}
        self._active_edges_by_obj_pred: dict[tuple[bytes, str], list[int]] = {}
        self._active_attrs_by_entity_name: dict[tuple[bytes, str], int] = {}
        self._loc_edges_by_subj: dict[bytes, list[int]] = {}
        self._loc_index_edges_ref: list[HyperEdgeRecord] | None = None
        self._loc_index_len: int = 0
        self._v10_active_by_subj_rel: dict[tuple[bytes, str], list[int]] = {}
        self._v10_active_by_obj_rel: dict[tuple[bytes, str], list[int]] = {}
        self._v10_active_ledger_by_subj: dict[bytes, list[int]] = {}
        self._v10_index_edges_ref: list[HyperEdgeRecord] | None = None
        self._v10_index_len: int = 0
        self.last_derived_edges: list[HyperEdgeRecord] = []
        self._next_derived_edge_id: int | None = None
        self.last_reconsolidate_sec: float = 0.0

    def _qualifiers_differ(self, new_q: str, old_q: str) -> bool:
        """True when both qualifiers are set and denote different times (event times when RB1 closure is on)."""
        if not (new_q and old_q):
            return False
        if self.event_time_closure:
            return qualifiers_differ(new_q, old_q)
        return new_q.strip().lower() != old_q.strip().lower()

    @staticmethod
    def _event_time_order(new_edge: HyperEdgeRecord, old: HyperEdgeRecord) -> str | None:
        """``forward`` / ``retro`` / ``flashback`` by event time, ``None`` when either fact has no event time."""
        vn, vo = edge_valid_start(new_edge), edge_valid_start(old)
        if vn is None or vo is None:
            return None
        if vn > vo:
            return "forward"
        return "retro" if vn == vo else "flashback"

    def reset_indices(self) -> None:
        """Reset internal active fluent index structures."""
        self._active_edges_by_subj_pred.clear()
        self._active_edges_by_obj_pred.clear()
        self._active_attrs_by_entity_name.clear()
        self._loc_edges_by_subj.clear()
        self._loc_index_edges_ref = None
        self._loc_index_len = 0
        self._v10_active_by_subj_rel.clear()
        self._v10_active_by_obj_rel.clear()
        self._v10_active_ledger_by_subj.clear()
        self._v10_index_edges_ref = None
        self._v10_index_len = 0
        self.last_derived_edges.clear()
        self._next_derived_edge_id = None
        self._input_edge_sigs = set()
        self.last_gate_lint.clear()
        self.last_gate_excluded_ids.clear()
        self.last_alias_table = None
        self._last_view_nodes = None
        for k in self.rule_counts:
            self.rule_counts[k] = 0

    def _alloc_derived_edge_id(self, existing_edges: list[HyperEdgeRecord]) -> int:
        if self._next_derived_edge_id is not None:
            eid = self._next_derived_edge_id
            self._next_derived_edge_id += 1
            return eid
        return len(existing_edges) + 1

    def _rebuild_indices(self, existing_edges: list[HyperEdgeRecord]) -> None:
        """Populate active fluent indices from an existing list of hyperedges."""
        self._active_edges_by_subj_pred.clear()
        self._active_edges_by_obj_pred.clear()
        self._loc_edges_by_subj.clear()
        v10_edge_tier = None
        if self.policy_algebra_v10:
            from src.ingestion.policy_algebra_v10 import edge_tier as v10_edge_tier
        for idx, e in enumerate(existing_edges):
            if v10_edge_tier is not None and v10_edge_tier(e) == 2:
                continue  # U.2: Tier-2 edges never enter active reconsolidation indices
            if self.typed_gate and e.edge_id in self.last_gate_excluded_ids:
                continue  # U.1: gated edges stay in the log but never enter the active indices
            c_pred, e_policy = normalize_predicate(e.predicate)
            if (
                self.modality_gate is not None
                and e.polarity != EpistemicPolarity.TRUE
                and e_policy is UpdatePolicy.INTERVAL_CLOSE
            ):
                continue  # U.1b: non-TRUE Tier-1 edges stay in the log but never enter active indices
            if c_pred in LOCATION_PREDICATES:
                for s in dict.fromkeys(e.get_role_cids(RoleType.SUBJECT) or ()):
                    self._loc_edges_by_subj.setdefault(s, []).append(idx)
            if not e.is_active:
                continue
            s_cids = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
            o_cids = (
                e.get_role_cids(RoleType.OBJECT)
                or e.get_role_cids(RoleType.TARGET_LOCATION)
                or e.get_role_cids(RoleType.RECIPIENT)
                or e.get_role_cids(RoleType.CONSEQUENT)
            )
            for s in s_cids:
                self._active_edges_by_subj_pred.setdefault((s, c_pred), []).append(idx)
            for o in o_cids:
                self._active_edges_by_obj_pred.setdefault((o, c_pred), []).append(idx)
        self._loc_index_edges_ref = existing_edges
        self._loc_index_len = len(existing_edges)

    def _rebuild_attr_indices(self, existing_attrs: list[UnaryAttributeRecord]) -> None:
        """Populate active attribute indices from an existing list of unary attributes."""
        self._active_attrs_by_entity_name.clear()
        for idx, a in enumerate(existing_attrs):
            if not a.is_active:
                continue
            norm_attr = a.attribute.strip().lower()
            self._active_attrs_by_entity_name[(a.entity_cid, norm_attr)] = idx

    def _resolve_subject_active_location(
        self,
        subj_cid: bytes,
        turn_t: int,
        existing_edges: list[HyperEdgeRecord],
    ) -> bytes | None:
        """Find the subject's most recent active location fluent at turn turn_t."""
        candidates: list[HyperEdgeRecord] = []
        for p in LOCATION_PREDICATES:
            for idx in self._active_edges_by_subj_pred.get((subj_cid, p), []):
                if idx < len(existing_edges):
                    cand = existing_edges[idx]
                    if cand.is_active and cand.t_start <= turn_t < cand.t_end:
                        candidates.append(cand)
        if not candidates:
            if self._loc_index_edges_ref is existing_edges and self._loc_index_len == len(existing_edges):
                best: HyperEdgeRecord | None = None
                for idx in self._loc_edges_by_subj.get(subj_cid, ()):
                    e = existing_edges[idx]
                    if e.t_start <= turn_t:
                        if best is None or (e.t_start, e.edge_id) > (best.t_start, best.edge_id):
                            best = e
                if best is not None:
                    candidates.append(best)
            else:
                all_loc_edges = [
                    e for e in existing_edges
                    if e.t_start <= turn_t
                    and not (self.typed_gate and e.edge_id in self.last_gate_excluded_ids)
                    and any(s == subj_cid for s in (e.get_role_cids(RoleType.SUBJECT) or []))
                    and normalize_predicate(e.predicate)[0] in LOCATION_PREDICATES
                ]
                if all_loc_edges:
                    all_loc_edges.sort(key=lambda e: (e.t_start, e.edge_id), reverse=True)
                    candidates.append(all_loc_edges[0])

        if not candidates:
            return None

        candidates.sort(key=lambda e: (e.t_start, e.edge_id), reverse=True)
        for cand in candidates:
            loc_cids = cand.get_role_cids(RoleType.OBJECT) or cand.get_role_cids(RoleType.TARGET_LOCATION)
            for loc in loc_cids:
                if loc not in _DEICTIC_LOCATION_CIDS and loc not in _GENERIC_PRONOUN_CIDS:
                    return loc
        return None

    def _is_active_located_in(self, obj_cid: bytes, loc_cid: bytes, existing_edges: list[HyperEdgeRecord]) -> bool:
        """Check if obj_cid currently has an active located_in edge pointing to loc_cid."""
        for p in LOCATION_PREDICATES:
            for idx in self._active_edges_by_subj_pred.get((obj_cid, p), []):
                if idx < len(existing_edges):
                    cand = existing_edges[idx]
                    if cand.is_active:
                        cand_locs = cand.get_role_cids(RoleType.OBJECT) or cand.get_role_cids(RoleType.TARGET_LOCATION)
                        if loc_cid in cand_locs:
                            return True
        return False

    @staticmethod
    def _is_replayed_assertion(new_edge: HyperEdgeRecord, old: HyperEdgeRecord, old_canon_pred: str) -> bool:
        """True iff ``new_edge`` re-asserts ``old`` verbatim: same predicate family, quantity, and source chunk.

        The same chunk ingested again (a second pass over the same document) produces such edges at a later clock
        time. They carry no new information and must not close the intervals that followed the original assertion.
        """
        return (
            old_canon_pred in LEDGER_INIT_PREDICATES
            and old.quantity_val is not None
            and new_edge.quantity_val == old.quantity_val
            and new_edge.provenance_id != 0
            and new_edge.provenance_id == old.provenance_id
        )

    def _edge_sentence_for(
        self,
        edge: HyperEdgeRecord,
        nodes_by_cid: Mapping[bytes, NodeRecord] | None = None,
    ) -> str:
        """Resolve an edge's source sentence from self.provenance via event_time.edge_sentence."""
        prov_map = self.provenance
        if not isinstance(prov_map, Mapping):
            return ""
        prov = prov_map.get(edge.provenance_id)
        if prov is None:
            return ""
        verbatim = getattr(prov, "verbatim_text", "") or ""
        if not verbatim.strip():
            return ""
        names: list[str] = []
        if nodes_by_cid:
            cids = (
                (edge.get_role_cids(RoleType.SUBJECT) or edge.get_role_cids(RoleType.ANTECEDENT))
                + (
                    edge.get_role_cids(RoleType.OBJECT)
                    or edge.get_role_cids(RoleType.TARGET_LOCATION)
                    or edge.get_role_cids(RoleType.RECIPIENT)
                    or edge.get_role_cids(RoleType.CONSEQUENT)
                )
            )
            for c in cids:
                node = nodes_by_cid.get(c)
                if node is not None and node.name:
                    names.append(node.name)
        from src.ingestion.event_time import edge_sentence

        return edge_sentence(verbatim, names).strip()

    def _resolve_nli_encoder(self) -> Any:
        if self.nli_encoder is not None:
            return self.nli_encoder
        if self.modality_gate is not None and getattr(self.modality_gate, "encoder", None) is not None:
            return self.modality_gate.encoder
        from src.ingestion.nli_encoder import NLIEncoder

        self.nli_encoder = NLIEncoder()
        return self.nli_encoder

    def _commit_retraction_edge(
        self,
        new_edge: HyperEdgeRecord,
        existing_edges: list[HyperEdgeRecord],
        canon_pred: str,
        new_subj_cids: list[bytes],
        new_obj_cids: list[bytes],
    ) -> list[HyperEdgeRecord]:
        """U.1b close-without-replacement mode for EpistemicPolarity.FALSE edges."""
        if canon_pred in LOCATION_PREDICATES:
            pred_family: set[str] | frozenset[str] = LOCATION_PREDICATES
        elif canon_pred in POSSESSION_PREDICATES:
            pred_family = POSSESSION_PREDICATES
        else:
            pred_family = {canon_pred}

        cand_indices: set[int] = set()
        for s in new_subj_cids:
            for p in pred_family:
                cand_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))

        for idx in sorted(cand_indices):
            if idx >= len(existing_edges):
                continue
            old = existing_edges[idx]
            if not old.is_active or old.polarity != EpistemicPolarity.TRUE:
                continue
            if old.t_start == new_edge.t_start:
                continue
            old_subj_cids = old.get_role_cids(RoleType.SUBJECT) or old.get_role_cids(RoleType.ANTECEDENT)
            if any(s in _GENERIC_PRONOUN_CIDS for s in new_subj_cids) or any(s in _GENERIC_PRONOUN_CIDS for s in old_subj_cids):
                continue
            if not any(s in old_subj_cids for s in new_subj_cids):
                continue
            old_obj_cids = (
                old.get_role_cids(RoleType.OBJECT)
                or old.get_role_cids(RoleType.TARGET_LOCATION)
                or old.get_role_cids(RoleType.RECIPIENT)
                or old.get_role_cids(RoleType.CONSEQUENT)
            )
            if new_obj_cids and not any(o in old_obj_cids for o in new_obj_cids):
                continue
            old.t_end = max(old.t_start + 1, new_edge.t_start)
            old_canon, _ = normalize_predicate(old.predicate)
            for s in old_subj_cids:
                lst = self._active_edges_by_subj_pred.get((s, old_canon))
                if lst and idx in lst:
                    lst.remove(idx)
            for o in old_obj_cids:
                lst = self._active_edges_by_obj_pred.get((o, old_canon))
                if lst and idx in lst:
                    lst.remove(idx)

        existing_edges.append(new_edge)
        if self._loc_index_edges_ref is existing_edges:
            self._loc_index_len = len(existing_edges)
        return existing_edges

    def _v10_index_add(
        self,
        idx: int,
        edge: HyperEdgeRecord,
        rel_id: str,
        pcls: Any,
        eff_pol: EpistemicPolarity,
    ) -> None:
        from src.ingestion.policy_algebra_v10 import PolicyClass

        if pcls is PolicyClass.LEDGER:
            for s in dict.fromkeys(edge.subject_cids):
                self._v10_active_ledger_by_subj.setdefault(s, []).append(idx)
                if eff_pol == EpistemicPolarity.TRUE:
                    self._v10_active_by_subj_rel.setdefault((s, rel_id), []).append(idx)
        elif eff_pol == EpistemicPolarity.TRUE:
            if pcls is PolicyClass.FUNCTIONAL or pcls is PolicyClass.SET_VALUED:
                for s in dict.fromkeys(edge.subject_cids):
                    self._v10_active_by_subj_rel.setdefault((s, rel_id), []).append(idx)
            if pcls is PolicyClass.FUNCTIONAL:
                for o in dict.fromkeys(edge.object_cids):
                    self._v10_active_by_obj_rel.setdefault((o, rel_id), []).append(idx)

    def _v10_index_remove(
        self,
        idx: int,
        edge: HyperEdgeRecord,
        rel_id: str,
        pcls: Any,
    ) -> None:
        from src.ingestion.policy_algebra_v10 import PolicyClass

        for s in dict.fromkeys(edge.subject_cids):
            key = (s, rel_id)
            lst = self._v10_active_by_subj_rel.get(key)
            if lst and idx in lst:
                lst.remove(idx)
                if not lst:
                    del self._v10_active_by_subj_rel[key]
        if pcls is PolicyClass.FUNCTIONAL:
            for o in dict.fromkeys(edge.object_cids):
                okey = (o, rel_id)
                lst = self._v10_active_by_obj_rel.get(okey)
                if lst and idx in lst:
                    lst.remove(idx)
                    if not lst:
                        del self._v10_active_by_obj_rel[okey]
        elif pcls is PolicyClass.LEDGER:
            for s in dict.fromkeys(edge.subject_cids):
                lst = self._v10_active_ledger_by_subj.get(s)
                if lst and idx in lst:
                    lst.remove(idx)
                    if not lst:
                        del self._v10_active_ledger_by_subj[s]

    def _rebuild_v10_indices(self, existing_edges: list[HyperEdgeRecord]) -> None:
        from src.ingestion.policy_algebra_v10 import edge_tier, normalize_predicate_v10

        self._v10_active_by_subj_rel.clear()
        self._v10_active_by_obj_rel.clear()
        self._v10_active_ledger_by_subj.clear()
        for idx, e in enumerate(existing_edges):
            if not e.is_active or edge_tier(e) != 1:
                continue
            e_rel_id, e_pcls, e_norm_pol = normalize_predicate_v10(e.predicate)
            e_eff_pol = (
                EpistemicPolarity.FALSE
                if (e.polarity == EpistemicPolarity.FALSE or e_norm_pol == EpistemicPolarity.FALSE)
                else e.polarity
            )
            self._v10_index_add(idx, e, e_rel_id, e_pcls, e_eff_pol)
        self._v10_index_edges_ref = existing_edges
        self._v10_index_len = len(existing_edges)

    def _commit_edge_v10(
        self,
        new_edge: HyperEdgeRecord,
        existing_edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        is_derived: bool = False,
    ) -> list[HyperEdgeRecord]:
        """Policy Algebra v10 closure dispatch (SPEC 1.5, 2.2, 3.3). Active only when policy_algebra_v10=True."""
        from src.ingestion.policy_algebra_v10 import (
            FUNCTIONAL_KEY_OBJECT,
            LEDGER_OP_INIT,
            PolicyClass,
            V10_RELATIONS,
            edge_tier,
            normalize_predicate_v10,
        )

        if self.policy == UpdatePolicy.APPEND_STATIC:
            existing_edges.append(new_edge)
            return existing_edges

        if self._v10_index_edges_ref is not existing_edges or self._v10_index_len != len(existing_edges):
            if existing_edges:
                self._rebuild_v10_indices(existing_edges)
            else:
                self._v10_active_by_subj_rel.clear()
                self._v10_active_by_obj_rel.clear()
                self._v10_active_ledger_by_subj.clear()
                self._v10_index_edges_ref = existing_edges
                self._v10_index_len = 0

        # Tier-2 edges never participate in interval closure or active indices
        if edge_tier(new_edge) == 2:
            existing_edges.append(new_edge)
            if self._loc_index_edges_ref is existing_edges:
                self._loc_index_len = len(existing_edges)
            self._v10_index_len = len(existing_edges)
            return existing_edges

        rel_id, pcls, norm_pol = normalize_predicate_v10(new_edge.predicate)
        eff_pol = (
            EpistemicPolarity.FALSE
            if (new_edge.polarity == EpistemicPolarity.FALSE or norm_pol == EpistemicPolarity.FALSE)
            else new_edge.polarity
        )
        spec = V10_RELATIONS.get(rel_id)
        faceted = bool(spec.faceted) if spec is not None else False
        func_key = spec.functional_key if spec is not None else ""
        ledger_op = spec.ledger_op if spec is not None else None

        new_subj_cids = new_edge.subject_cids
        new_obj_cids = new_edge.object_cids
        new_facet = str((new_edge.qualifiers or {}).get("facet") or "").strip().casefold() if faceted else ""

        if pcls is PolicyClass.TRANSITIVE:
            existing_edges.append(new_edge)
            if self._loc_index_edges_ref is existing_edges:
                self._loc_index_len = len(existing_edges)
            self._v10_index_len = len(existing_edges)
            return existing_edges

        if pcls is PolicyClass.SET_VALUED:
            if eff_pol == EpistemicPolarity.FALSE and new_subj_cids and new_obj_cids:
                cand_indices: set[int] = set()
                for s in new_subj_cids:
                    cand_indices.update(self._v10_active_by_subj_rel.get((s, rel_id), ()))
                for idx in sorted(cand_indices):
                    if idx >= len(existing_edges):
                        continue
                    old = existing_edges[idx]
                    if not old.is_active or edge_tier(old) != 1 or old.polarity != EpistemicPolarity.TRUE:
                        continue
                    if old.t_start == new_edge.t_start:
                        continue
                    old_rel_id, old_pcls, _ = normalize_predicate_v10(old.predicate)
                    if old_rel_id != rel_id:
                        continue
                    if faceted:
                        old_facet = str((old.qualifiers or {}).get("facet") or "").strip().casefold()
                        if old_facet != new_facet:
                            continue
                    if any(s in old.subject_cids for s in new_subj_cids) and any(
                        o in old.object_cids for o in new_obj_cids
                    ):
                        old.t_end = max(old.t_start + 1, new_edge.t_start)
                        self._v10_index_remove(idx, old, old_rel_id, old_pcls)
            new_idx = len(existing_edges)
            existing_edges.append(new_edge)
            if new_edge.is_active:
                self._v10_index_add(new_idx, new_edge, rel_id, pcls, eff_pol)
            if self._loc_index_edges_ref is existing_edges:
                self._loc_index_len = len(existing_edges)
            self._v10_index_len = len(existing_edges)
            return existing_edges

        if pcls is PolicyClass.LEDGER:
            if ledger_op == LEDGER_OP_INIT and eff_pol == EpistemicPolarity.TRUE and new_subj_cids:
                cand_init: set[int] = set()
                for s in new_subj_cids:
                    cand_init.update(self._v10_active_by_subj_rel.get((s, rel_id), ()))
                is_replay = any(
                    idx < len(existing_edges)
                    and existing_edges[idx].is_active
                    and edge_tier(existing_edges[idx]) == 1
                    and normalize_predicate_v10(existing_edges[idx].predicate)[0] == rel_id
                    and any(s in existing_edges[idx].subject_cids for s in new_subj_cids)
                    and existing_edges[idx].quantity_val is not None
                    and new_edge.quantity_val == existing_edges[idx].quantity_val
                    and new_edge.provenance_id != 0
                    and new_edge.provenance_id == existing_edges[idx].provenance_id
                    for idx in cand_init
                )
                if not is_replay:
                    cand_ledger: set[int] = set()
                    for s in new_subj_cids:
                        cand_ledger.update(self._v10_active_ledger_by_subj.get(s, ()))
                    for idx in sorted(cand_ledger):
                        if idx >= len(existing_edges):
                            continue
                        old = existing_edges[idx]
                        if not old.is_active or edge_tier(old) != 1 or old.t_start == new_edge.t_start:
                            continue
                        old_rel_id, old_pcls, _ = normalize_predicate_v10(old.predicate)
                        if old_pcls is PolicyClass.LEDGER and any(s in old.subject_cids for s in new_subj_cids):
                            old.t_end = max(old.t_start + 1, new_edge.t_start)
                            self._v10_index_remove(idx, old, old_rel_id, old_pcls)
            new_idx = len(existing_edges)
            existing_edges.append(new_edge)
            if new_edge.is_active:
                self._v10_index_add(new_idx, new_edge, rel_id, pcls, eff_pol)
            if self._loc_index_edges_ref is existing_edges:
                self._loc_index_len = len(existing_edges)
            self._v10_index_len = len(existing_edges)
            return existing_edges

        # PolicyClass.FUNCTIONAL
        if eff_pol == EpistemicPolarity.FALSE:
            cand_indices = set()
            for s in new_subj_cids:
                cand_indices.update(self._v10_active_by_subj_rel.get((s, rel_id), ()))
            for idx in sorted(cand_indices):
                if idx >= len(existing_edges):
                    continue
                old = existing_edges[idx]
                if not old.is_active or edge_tier(old) != 1 or old.polarity != EpistemicPolarity.TRUE:
                    continue
                if old.t_start == new_edge.t_start:
                    continue
                old_rel_id, old_pcls, _ = normalize_predicate_v10(old.predicate)
                if old_rel_id != rel_id:
                    continue
                if faceted:
                    old_facet = str((old.qualifiers or {}).get("facet") or "").strip().casefold()
                    if old_facet != new_facet:
                        continue
                old_subj_cids = old.subject_cids
                old_obj_cids = old.object_cids
                if any(s in old_subj_cids for s in new_subj_cids) and (
                    not new_obj_cids or any(o in old_obj_cids for o in new_obj_cids)
                ):
                    old.t_end = max(old.t_start + 1, new_edge.t_start)
                    self._v10_index_remove(idx, old, old_rel_id, old_pcls)
        elif eff_pol == EpistemicPolarity.TRUE:
            cand_indices = set()
            if func_key == FUNCTIONAL_KEY_OBJECT:
                for o in new_obj_cids:
                    cand_indices.update(self._v10_active_by_obj_rel.get((o, rel_id), ()))
            else:
                for s in new_subj_cids:
                    cand_indices.update(self._v10_active_by_subj_rel.get((s, rel_id), ()))
            for idx in sorted(cand_indices):
                if idx >= len(existing_edges):
                    continue
                old = existing_edges[idx]
                if not old.is_active or edge_tier(old) != 1 or old.polarity != EpistemicPolarity.TRUE:
                    continue
                if old.t_start == new_edge.t_start:
                    continue
                old_rel_id, old_pcls, _ = normalize_predicate_v10(old.predicate)
                if old_rel_id != rel_id:
                    continue
                old_subj_cids = old.subject_cids
                old_obj_cids = old.object_cids
                if any(s in _GENERIC_PRONOUN_CIDS for s in new_subj_cids) or any(
                    s in _GENERIC_PRONOUN_CIDS for s in old_subj_cids
                ):
                    continue
                if faceted:
                    old_facet = str((old.qualifiers or {}).get("facet") or "").strip().casefold()
                    if old_facet != new_facet:
                        continue
                if func_key == FUNCTIONAL_KEY_OBJECT:
                    if new_obj_cids and any(o in old_obj_cids for o in new_obj_cids) and set(new_subj_cids) != set(old_subj_cids):
                        old.t_end = max(old.t_start + 1, new_edge.t_start)
                        self._v10_index_remove(idx, old, old_rel_id, old_pcls)
                else:
                    if any(s in old_subj_cids for s in new_subj_cids) and set(new_obj_cids) != set(old_obj_cids) and len(new_obj_cids) > 0:
                        old.t_end = max(old.t_start + 1, new_edge.t_start)
                        self._v10_index_remove(idx, old, old_rel_id, old_pcls)

        new_idx = len(existing_edges)
        existing_edges.append(new_edge)
        if new_edge.is_active:
            self._v10_index_add(new_idx, new_edge, rel_id, pcls, eff_pol)
        if self._loc_index_edges_ref is existing_edges:
            self._loc_index_len = len(existing_edges)
        self._v10_index_len = len(existing_edges)
        return existing_edges

    def commit_edge(
        self,
        new_edge: HyperEdgeRecord,
        existing_edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        is_derived: bool = False,
    ) -> list[HyperEdgeRecord]:
        """Commit new_edge and close validity intervals of superseded active edges in place in O(1) amortized time."""
        if is_derived and getattr(self, "_input_edge_sigs", None) and _edge_fact_sig(new_edge) in self._input_edge_sigs:
            # the batch already holds this fact (a store pass re-reading an earlier pass's derived edge): it is
            # committed in its own turn, so deriving it again would only duplicate it under a fresh id
            return existing_edges
        if self.policy_algebra_v10:
            return self._commit_edge_v10(new_edge, existing_edges, nodes_by_cid=nodes_by_cid, is_derived=is_derived)
        if self.policy == UpdatePolicy.APPEND_STATIC:
            existing_edges.append(new_edge)
            return existing_edges

        if self.typed_gate and not is_derived and nodes_by_cid is not None:
            from src.ingestion import type_gate

            dec = type_gate.check_edge(new_edge, nodes_by_cid)
            if not dec.allowed:
                existing_edges.append(new_edge)
                if self._loc_index_edges_ref is existing_edges:
                    self._loc_index_len = len(existing_edges)
                self.last_gate_excluded_ids.add(new_edge.edge_id)
                self.last_gate_lint.append(type_gate.lint_record(new_edge, dec, nodes_by_cid))
                return existing_edges

        # Lazily rebuild index if existing edges provided but index is empty
        if existing_edges and not self._active_edges_by_subj_pred:
            self._rebuild_indices(existing_edges)

        canon_pred, edge_policy = normalize_predicate(new_edge.predicate)
        new_subj_cids = new_edge.get_role_cids(RoleType.SUBJECT) or new_edge.get_role_cids(RoleType.ANTECEDENT)
        new_obj_cids = (
            new_edge.get_role_cids(RoleType.OBJECT)
            or new_edge.get_role_cids(RoleType.TARGET_LOCATION)
            or new_edge.get_role_cids(RoleType.RECIPIENT)
            or new_edge.get_role_cids(RoleType.CONSEQUENT)
        )

        # U.1b modality gate: non-TRUE Tier-1 edges never enter Tier-1 active state or trigger propagation
        if (
            self.modality_gate is not None
            and not is_derived
            and new_edge.polarity != EpistemicPolarity.TRUE
            and edge_policy is UpdatePolicy.INTERVAL_CLOSE
        ):
            if new_edge.polarity == EpistemicPolarity.FALSE:
                return self._commit_retraction_edge(
                    new_edge, existing_edges, canon_pred, new_subj_cids, new_obj_cids
                )
            existing_edges.append(new_edge)
            if self._loc_index_edges_ref is existing_edges:
                self._loc_index_len = len(existing_edges)
            return existing_edges

        # Task 4.1.1: Discourse Location Coreference ("there" / "here" / implicit location in drop)
        if not is_derived and new_subj_cids and canon_pred in (LOCATION_PREDICATES | DROP_PREDICATES | POSSESSION_PREDICATES):
            s_cid = new_subj_cids[0]
            obj_or_tgt = (
                new_edge.get_role_cids(RoleType.TARGET_LOCATION)
                or new_edge.get_role_cids(RoleType.OBJECT)
            )
            has_deictic = any(c in _DEICTIC_LOCATION_CIDS for c in obj_or_tgt)
            if not has_deictic and nodes_by_cid:
                for c in obj_or_tgt:
                    if c in nodes_by_cid and nodes_by_cid[c].name.strip().lower() in _DEICTIC_LOCATION_TOKENS:
                        has_deictic = True
                        break

            is_implicit_drop = (canon_pred in DROP_PREDICATES and not new_edge.get_role_cids(RoleType.TARGET_LOCATION))

            if has_deictic or is_implicit_drop:
                resolved_loc = self._resolve_subject_active_location(s_cid, new_edge.t_start, existing_edges)
                if resolved_loc is not None:
                    if has_deictic:
                        for role in (RoleType.OBJECT, RoleType.TARGET_LOCATION):
                            if role in new_edge.role_bindings:
                                new_edge.role_bindings[role] = [
                                    resolved_loc if (c in _DEICTIC_LOCATION_CIDS or (nodes_by_cid and c in nodes_by_cid and nodes_by_cid[c].name.strip().lower() in _DEICTIC_LOCATION_TOKENS)) else c
                                    for c in new_edge.role_bindings[role]
                                ]
                    if is_implicit_drop and RoleType.TARGET_LOCATION not in new_edge.role_bindings:
                        new_edge.role_bindings[RoleType.TARGET_LOCATION] = [resolved_loc]

                    new_obj_cids = (
                        new_edge.get_role_cids(RoleType.OBJECT)
                        or new_edge.get_role_cids(RoleType.TARGET_LOCATION)
                        or new_edge.get_role_cids(RoleType.RECIPIENT)
                        or new_edge.get_role_cids(RoleType.CONSEQUENT)
                    )

        if self.infer_core_policies:
            inferred = self._inferred.get(canon_pred)
            if inferred is not None:
                edge_policy = inferred.effective_policy(True)

        # O(1) candidate lookup
        candidate_indices: set[int] = set()

        if canon_pred in LOCATION_PREDICATES:
            for s in new_subj_cids:
                for p in LOCATION_PREDICATES:
                    candidate_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))
        elif canon_pred in DROP_PREDICATES:
            for s in new_subj_cids:
                for p in POSSESSION_PREDICATES:
                    candidate_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))
        elif canon_pred in POSSESSION_PREDICATES:
            for s in new_subj_cids:
                for p in POSSESSION_PREDICATES:
                    candidate_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))
            for o in new_obj_cids:
                for p in POSSESSION_PREDICATES:
                    candidate_indices.update(self._active_edges_by_obj_pred.get((o, p), ()))
        elif canon_pred in LEDGER_INIT_PREDICATES:
            for s in new_subj_cids:
                for p in (LEDGER_INIT_PREDICATES | LEDGER_ADD_PREDICATES | LEDGER_SUB_PREDICATES):
                    candidate_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))
        elif canon_pred in LEDGER_ADD_PREDICATES or canon_pred in LEDGER_SUB_PREDICATES:
            if not self.separate_additive_ledgers:
                for s in new_subj_cids:
                    for p in (LEDGER_ADD_PREDICATES | LEDGER_SUB_PREDICATES):
                        candidate_indices.update(self._active_edges_by_subj_pred.get((s, p), ()))
        elif not self.infer_multivalued and canon_pred in _GUARD3_RELATIONS:
            for s in new_subj_cids:
                candidate_indices.update(self._active_edges_by_subj_pred.get((s, canon_pred), ()))
        elif edge_policy == UpdatePolicy.INTERVAL_CLOSE:
            for s in new_subj_cids:
                candidate_indices.update(self._active_edges_by_subj_pred.get((s, canon_pred), ()))

        superseded_indices: list[int] = []

        # A verbatim re-extraction of an opening/reset statement (same account, value and source chunk as one still in
        # force) is a replay of that statement: it closes nothing, neither the statement itself nor what followed it.
        if canon_pred in LEDGER_INIT_PREDICATES and any(
            idx < len(existing_edges)
            and existing_edges[idx].is_active
            and any(sc in existing_edges[idx].get_role_cids(RoleType.SUBJECT) for sc in new_subj_cids)
            and self._is_replayed_assertion(new_edge, existing_edges[idx], normalize_predicate(existing_edges[idx].predicate)[0])
            for idx in candidate_indices
        ):
            candidate_indices = set()

        for idx in sorted(candidate_indices):
            if idx >= len(existing_edges):
                continue
            old = existing_edges[idx]
            if not old.is_active:
                continue

            # Task 2.3 Guard 1: Never close old_edge if old.t_start == new_edge.t_start
            # (co-turn facts extracted from the same sentence/turn are simultaneous, not sequential state transitions)
            if old.t_start == new_edge.t_start:
                continue

            old_canon_pred, old_policy = normalize_predicate(old.predicate)
            old_subj_cids = old.get_role_cids(RoleType.SUBJECT) or old.get_role_cids(RoleType.ANTECEDENT)
            old_obj_cids = (
                old.get_role_cids(RoleType.OBJECT)
                or old.get_role_cids(RoleType.TARGET_LOCATION)
                or old.get_role_cids(RoleType.RECIPIENT)
                or old.get_role_cids(RoleType.CONSEQUENT)
            )

            # Task 2.3 Guard 2: Never close old_edge if subject is a generic pronoun/noun
            if any(s in _GENERIC_PRONOUN_CIDS for s in new_subj_cids) or any(s in _GENERIC_PRONOUN_CIDS for s in old_subj_cids):
                continue

            # U.1d scope check: when contradiction_gate_tau is active and covers this relation,
            # the NLI contradiction gate supersedes Guard 3 for INTERVAL_CLOSE relations.
            u1d_in_scope = (
                self.contradiction_gate_tau is not None
                and not is_derived
                and (
                    self.contradiction_gate_relations is None
                    or canon_pred in self.contradiction_gate_relations
                    or old_canon_pred in self.contradiction_gate_relations
                )
            )

            # Task 2.3 Guard 3: Multi-valued static/encyclopedic predicates (roles, employers, creators)
            # Never close old_edge if canon_pred in ("employed_by", "holds_role", "part_of", "created_by", "directed_by")
            # unless new_edge.t_qualifier explicitly differs from old.t_qualifier
            # (I6: with infer_multivalued the relations are the ones the unit's own facts show to coexist)
            guard3_relations = self._multivalued if self.infer_multivalued else _GUARD3_RELATIONS
            if not u1d_in_scope and (canon_pred in guard3_relations or old_canon_pred in guard3_relations):
                if not self._qualifiers_differ(new_edge.t_qualifier, old.t_qualifier):
                    continue

            is_superseded = False
            u1d_eligible = False

            # Case 1: Location translocation (same subject moved to a different location)
            if (
                canon_pred in LOCATION_PREDICATES
                and old_canon_pred in LOCATION_PREDICATES
                and new_edge.polarity == EpistemicPolarity.TRUE
            ):
                # If subject overlaps and destination differs
                subj_overlap = any(s in old_subj_cids for s in new_subj_cids)
                if subj_overlap:
                    dest_differs = set(new_obj_cids) != set(old_obj_cids)
                    if dest_differs and len(new_obj_cids) > 0:
                        # Guard 1 (DV-MH #2): Multi-Granularity Geographic Containment
                        # Bergen is located in Hordaland, and Bergen is located in Norway
                        is_static_geo = False
                        if nodes_by_cid:
                            for s_cid in new_subj_cids:
                                s_node = nodes_by_cid.get(s_cid)
                                if s_node and s_node.entity_label in ("location", "facility", "organization", "work", "event"):
                                    is_static_geo = True
                                    break
                        if is_static_geo:
                            # Do not close old unless contrasting temporal qualifier
                            if not self._qualifiers_differ(new_edge.t_qualifier, old.t_qualifier):
                                continue

                        # Guard 2: Scale-Typed Spatial Reconsolidation (Task 3.3)
                        old_node = nodes_by_cid.get(old_obj_cids[0]) if (nodes_by_cid and old_obj_cids) else None
                        new_node = nodes_by_cid.get(new_obj_cids[0]) if (nodes_by_cid and new_obj_cids) else None

                        old_scale = get_spatial_scale_for_label(old_node.entity_label if old_node else "room_or_indoor_space")
                        new_scale = get_spatial_scale_for_label(new_node.entity_label if new_node else "room_or_indoor_space")

                        # Closes active spatial fluents of the same spatial scale (indoor -> indoor, geographic -> geographic)
                        if old_scale == new_scale:
                            is_superseded = True
                            u1d_eligible = True
                        elif old_scale == "indoor" and new_scale == "geographic":
                            # A room does not stop being inside the city / region that is asserted next; a move to
                            # another room, building or facility (a different place of comparable scale) does close it.
                            continue
                        else:
                            is_superseded = True
                            u1d_eligible = True

            # Case 2: Possession change / drop
            elif canon_pred in DROP_PREDICATES and old_canon_pred in POSSESSION_PREDICATES:
                # Subject dropped object: closes carries(subject, object)
                subj_overlap = any(s in old_subj_cids for s in new_subj_cids)
                obj_overlap = any(o in old_obj_cids for o in new_obj_cids)
                if subj_overlap and obj_overlap:
                    is_superseded = True

            elif (
                canon_pred in POSSESSION_PREDICATES
                and old_canon_pred in POSSESSION_PREDICATES
                and new_edge.polarity == EpistemicPolarity.TRUE
            ):
                # Object now carried by someone else, or subject carries different mutually exclusive item
                obj_overlap = any(o in old_obj_cids for o in new_obj_cids) if new_obj_cids and old_obj_cids else False
                if obj_overlap:
                    # Item transferred to a different carrier
                    if set(new_subj_cids) != set(old_subj_cids):
                        is_superseded = True
                        u1d_eligible = True

            # Case 3: Initial Balance / Reset closes earlier transactions for the same account
            elif canon_pred in LEDGER_INIT_PREDICATES:
                account_overlap = any(s in old_subj_cids for s in new_subj_cids)
                if account_overlap:
                    # An explicit balance reset supersedes previous ledger state (replays are filtered above)
                    is_superseded = True

            # Case 4: Additive / Subtractive ledger entries
            elif canon_pred in LEDGER_ADD_PREDICATES or canon_pred in LEDGER_SUB_PREDICATES:
                if not self.separate_additive_ledgers:
                    account_overlap = any(s in old_subj_cids for s in new_subj_cids)
                    if account_overlap and (old_canon_pred in LEDGER_ADD_PREDICATES or old_canon_pred in LEDGER_SUB_PREDICATES):
                        is_superseded = True

            # Case 5: General Functional State Fluent (INTERVAL_CLOSE policy, same predicate, same subject, new object)
            elif (
                edge_policy == UpdatePolicy.INTERVAL_CLOSE
                and old_canon_pred == canon_pred
                and new_edge.polarity == EpistemicPolarity.TRUE
            ):
                subj_overlap = any(s in old_subj_cids for s in new_subj_cids)
                if subj_overlap and set(new_obj_cids) != set(old_obj_cids) and len(new_obj_cids) > 0:
                    is_superseded = True
                    u1d_eligible = True

            if is_superseded and u1d_in_scope and u1d_eligible:
                old_sent = self._edge_sentence_for(old, nodes_by_cid)
                new_sent = self._edge_sentence_for(new_edge, nodes_by_cid)
                if not old_sent or not new_sent:
                    p_contra = 0.0
                else:
                    p_contra = float(self._resolve_nli_encoder().score_contradiction(old_sent, new_sent))
                assert self.contradiction_gate_tau is not None
                if p_contra < self.contradiction_gate_tau:
                    old_cw = set(old.qualifiers.get("conflict_with", ()))
                    old_cw.add(new_edge.edge_id)
                    old.qualifiers["conflict_with"] = sorted(old_cw)
                    new_cw = set(new_edge.qualifiers.get("conflict_with", ()))
                    new_cw.add(old.edge_id)
                    new_edge.qualifiers["conflict_with"] = sorted(new_cw)
                    new_edge.qualifiers.setdefault("contradiction_scores", {})[str(old.edge_id)] = round(
                        float(p_contra), 6
                    )
                    is_superseded = False

            if is_superseded:
                superseded_indices.append(idx)

        # Close intervals on superseded edges and update indices
        flashback_end: int | None = None
        for idx in superseded_indices:
            old = existing_edges[idx]
            if self.event_time_closure:
                order = self._event_time_order(new_edge, old)
                if order == "flashback":
                    # the later statement is about an earlier time: the older-in-event-time fact it reports is
                    # history (closed at the other fact's event start); the later-in-event-time fact stays active
                    # nearest later event start among all such olds
                    vo = edge_valid_start(old)
                    flashback_end = vo if flashback_end is None else min(flashback_end, vo)
                    set_edge_valid(
                        new_edge, edge_valid_start(new_edge), flashback_end, (new_edge.qualifiers or {}).get("t_valid_gran")
                    )
                    new_edge.t_end = new_edge.t_start + 1
                    continue
                if order is not None:  # forward succession or retroactive correction (same event time, later wins)
                    set_edge_valid(
                        old, edge_valid_start(old), edge_valid_start(new_edge), (old.qualifiers or {}).get("t_valid_gran")
                    )
            close_time = max(old.t_start + 1, new_edge.t_start)
            old.t_end = close_time
            old_canon, _ = normalize_predicate(old.predicate)
            old_subjs = old.get_role_cids(RoleType.SUBJECT) or old.get_role_cids(RoleType.ANTECEDENT)
            old_objs = (
                old.get_role_cids(RoleType.OBJECT)
                or old.get_role_cids(RoleType.TARGET_LOCATION)
                or old.get_role_cids(RoleType.RECIPIENT)
                or old.get_role_cids(RoleType.CONSEQUENT)
            )
            for s in old_subjs:
                lst = self._active_edges_by_subj_pred.get((s, old_canon))
                if lst and idx in lst:
                    lst.remove(idx)
            for o in old_objs:
                lst = self._active_edges_by_obj_pred.get((o, old_canon))
                if lst and idx in lst:
                    lst.remove(idx)

        new_idx = len(existing_edges)
        if self._loc_index_edges_ref is None and new_idx == 0:
            self._loc_index_edges_ref = existing_edges
            self._loc_index_len = 0
        existing_edges.append(new_edge)
        if self._loc_index_edges_ref is existing_edges and self._loc_index_len == new_idx:
            if canon_pred in LOCATION_PREDICATES:
                for s in dict.fromkeys(new_edge.get_role_cids(RoleType.SUBJECT) or ()):
                    self._loc_edges_by_subj.setdefault(s, []).append(new_idx)
            self._loc_index_len = new_idx + 1
        else:
            self._loc_index_edges_ref = None
        if is_derived:
            self.last_derived_edges.append(new_edge)
        if new_edge.is_active:
            for s in new_subj_cids:
                self._active_edges_by_subj_pred.setdefault((s, canon_pred), []).append(new_idx)
            for o in new_obj_cids:
                self._active_edges_by_obj_pred.setdefault((o, canon_pred), []).append(new_idx)

        # Task 4.1.2: Transitive Carrier-Object State Join
        if not is_derived and new_subj_cids:
            s_cid = new_subj_cids[0]
            if s_cid not in _GENERIC_PRONOUN_CIDS:
                # Case A: Person moves to Location -> propagate located_in(Carried_Object, Location)
                if canon_pred in LOCATION_PREDICATES and new_obj_cids:
                    dest_loc_cid = new_obj_cids[0]
                    if dest_loc_cid not in _GENERIC_PRONOUN_CIDS and dest_loc_cid not in _DEICTIC_LOCATION_CIDS:
                        carried_objs: set[bytes] = set()
                        for p in POSSESSION_PREDICATES:
                            for idx in self._active_edges_by_subj_pred.get((s_cid, p), []):
                                if idx < len(existing_edges):
                                    poss_edge = existing_edges[idx]
                                    if poss_edge.is_active:
                                        for o in poss_edge.get_role_cids(RoleType.OBJECT):
                                            if o != s_cid and o not in _GENERIC_PRONOUN_CIDS and o not in _DEICTIC_LOCATION_CIDS:
                                                carried_objs.add(o)
                        for obj_cid in carried_objs:
                            if not self._is_active_located_in(obj_cid, dest_loc_cid, existing_edges):
                                derived_edge = HyperEdgeRecord(
                                    edge_id=self._alloc_derived_edge_id(existing_edges),
                                    predicate="located_in",
                                    role_bindings={RoleType.SUBJECT: [obj_cid], RoleType.OBJECT: [dest_loc_cid]},
                                    polarity=EpistemicPolarity.TRUE,
                                    t_start=new_edge.t_start,
                                    t_end=ACTIVE_INFINITY,
                                    confidence=new_edge.confidence,
                                    provenance_id=new_edge.provenance_id,
                                )
                                self.commit_edge(derived_edge, existing_edges, nodes_by_cid=nodes_by_cid, is_derived=True)

                # Case B: Person picks up Object -> propagate located_in(Object, Person_Location)
                elif canon_pred in POSSESSION_PREDICATES and new_obj_cids:
                    loc_cid = self._resolve_subject_active_location(s_cid, new_edge.t_start, existing_edges)
                    if loc_cid is not None and loc_cid not in _DEICTIC_LOCATION_CIDS and loc_cid not in _GENERIC_PRONOUN_CIDS:
                        for obj_cid in new_obj_cids:
                            if obj_cid != s_cid and obj_cid not in _GENERIC_PRONOUN_CIDS and obj_cid not in _DEICTIC_LOCATION_CIDS:
                                if not self._is_active_located_in(obj_cid, loc_cid, existing_edges):
                                    derived_edge = HyperEdgeRecord(
                                        edge_id=self._alloc_derived_edge_id(existing_edges),
                                        predicate="located_in",
                                        role_bindings={RoleType.SUBJECT: [obj_cid], RoleType.OBJECT: [loc_cid]},
                                        polarity=EpistemicPolarity.TRUE,
                                        t_start=new_edge.t_start,
                                        t_end=ACTIVE_INFINITY,
                                        confidence=new_edge.confidence,
                                        provenance_id=new_edge.provenance_id,
                                    )
                                    self.commit_edge(derived_edge, existing_edges, nodes_by_cid=nodes_by_cid, is_derived=True)

                # Case C: Person drops Object -> close carries(Person, Object), ensure located_in(Object, Drop_Location)
                elif canon_pred in DROP_PREDICATES and new_obj_cids:
                    drop_loc = None
                    tgt_cids = new_edge.get_role_cids(RoleType.TARGET_LOCATION)
                    if tgt_cids:
                        drop_loc = tgt_cids[0]
                    if not drop_loc:
                        drop_loc = self._resolve_subject_active_location(s_cid, new_edge.t_start, existing_edges)
                    if drop_loc is not None and drop_loc not in _DEICTIC_LOCATION_CIDS and drop_loc not in _GENERIC_PRONOUN_CIDS:
                        for obj_cid in new_obj_cids:
                            if obj_cid != s_cid and obj_cid not in _GENERIC_PRONOUN_CIDS and obj_cid not in _DEICTIC_LOCATION_CIDS:
                                if not self._is_active_located_in(obj_cid, drop_loc, existing_edges):
                                    derived_edge = HyperEdgeRecord(
                                        edge_id=self._alloc_derived_edge_id(existing_edges),
                                        predicate="located_in",
                                        role_bindings={RoleType.SUBJECT: [obj_cid], RoleType.OBJECT: [drop_loc]},
                                        polarity=EpistemicPolarity.TRUE,
                                        t_start=new_edge.t_start,
                                        t_end=ACTIVE_INFINITY,
                                        confidence=new_edge.confidence,
                                        provenance_id=new_edge.provenance_id,
                                    )
                                    self.commit_edge(derived_edge, existing_edges, nodes_by_cid=nodes_by_cid, is_derived=True)

        if self.container_moves and not is_derived and nodes_by_cid and canon_pred in LOCATION_PREDICATES:
            self._apply_container_move(new_edge, new_idx, new_subj_cids, new_obj_cids, existing_edges, nodes_by_cid)

        return existing_edges

    def _apply_container_move(
        self,
        new_edge: HyperEdgeRecord,
        new_idx: int,
        subj_cids: list[bytes],
        obj_cids: list[bytes],
        existing_edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord],
    ) -> None:
        """RB6: 'contents of X moved to Y' rebinds every active located_in(s, X) to Y and closes the old interval."""
        if not subj_cids or not obj_cids or new_edge.polarity != EpistemicPolarity.TRUE:
            return
        s_cid, dest = subj_cids[0], obj_cids[0]
        if s_cid in _GENERIC_PRONOUN_CIDS or dest in _GENERIC_PRONOUN_CIDS or dest in _DEICTIC_LOCATION_CIDS:
            return
        s_node = nodes_by_cid.get(s_cid)
        if s_node is None or s_node.entity_label.strip().lower() == "person":
            return
        if len(name_tokens(s_node.name)) < 3:
            return
        # a collective phrase is a fresh node: it has no earlier location of its own
        for i in self._loc_edges_by_subj.get(s_cid, ()):
            if i != new_idx:
                return
        found: dict[bytes, list[int]] = {}
        for (o_cid, p), idxs in self._active_edges_by_obj_pred.items():
            if p != "located_in" or o_cid == dest or o_cid == s_cid or not idxs:
                continue
            o_node = nodes_by_cid.get(o_cid)
            if o_node is not None and is_container_reference(s_node.name, o_node.name):
                found.setdefault(o_cid, []).extend(idxs)
        if not found:
            return
        if len(found) > 1:
            self.rule_counts["container_move_ambiguous"] += 1
            return
        container = next(iter(found))
        rebound = 0
        for i in sorted(set(found[container])):
            if i >= len(existing_edges):
                continue
            old = existing_edges[i]
            if not old.is_active or old.t_start >= new_edge.t_start:
                continue
            members = [
                m for m in dict.fromkeys(old.get_role_cids(RoleType.SUBJECT))
                if m not in (s_cid, container, dest) and m not in _GENERIC_PRONOUN_CIDS
                and not self._is_active_located_in(m, dest, existing_edges)
            ]
            if not members:
                continue
            old.t_end = max(old.t_start + 1, new_edge.t_start)
            for oc in old.get_role_cids(RoleType.OBJECT):
                lst = self._active_edges_by_obj_pred.get((oc, "located_in"))
                if lst and i in lst:
                    lst.remove(i)
            for sc in old.get_role_cids(RoleType.SUBJECT):
                lst = self._active_edges_by_subj_pred.get((sc, "located_in"))
                if lst and i in lst:
                    lst.remove(i)
            for m in members:
                derived_edge = HyperEdgeRecord(
                    edge_id=self._alloc_derived_edge_id(existing_edges),
                    predicate="located_in",
                    role_bindings={RoleType.SUBJECT: [m], RoleType.OBJECT: [dest]},
                    polarity=EpistemicPolarity.TRUE,
                    t_start=new_edge.t_start,
                    t_end=ACTIVE_INFINITY,
                    confidence=new_edge.confidence,
                    provenance_id=new_edge.provenance_id,
                )
                self.commit_edge(derived_edge, existing_edges, nodes_by_cid=nodes_by_cid, is_derived=True)
                rebound += 1
        if rebound:
            self.rule_counts["container_move_fired"] += 1
            self.rule_counts["container_move_members_rebound"] += rebound

    def _bind_short_references(
        self, edges: Sequence[HyperEdgeRecord], nodes_by_cid: dict[bytes, NodeRecord] | None
    ) -> None:
        """RB6: rebind a short node reference to the one active node whose name properly contains it (in place)."""
        if not nodes_by_cid:
            return
        active: set[bytes] = set()
        for e in edges:
            if e.is_active:
                for cids in e.role_bindings.values():
                    active.update(cids)
        by_token: dict[str, set[bytes]] = {}
        toks: dict[bytes, frozenset[str]] = {}
        for c in active:
            n = nodes_by_cid.get(c)
            if n is None or c in _GENERIC_PRONOUN_CIDS or c in _DEICTIC_LOCATION_CIDS:
                continue
            t = name_tokens(n.name)
            if not t:
                continue
            toks[c] = t
            for w in t:
                by_token.setdefault(w, set()).add(c)
        remap: dict[bytes, bytes] = {}
        for a, ta in toks.items():
            cand = set.intersection(*(by_token[w] for w in ta))
            label = nodes_by_cid[a].entity_label
            cand = {b for b in cand if b != a and ta < toks[b] and nodes_by_cid[b].entity_label == label}
            if len(cand) == 1:
                remap[a] = next(iter(cand))
                self.rule_counts["short_ref_bound"] += 1
            elif len(cand) > 1:
                self.rule_counts["short_ref_ambiguous"] += 1
        if not remap:
            return
        for e in edges:
            for role, cids in e.role_bindings.items():
                if any(c in remap for c in cids):
                    e.role_bindings[role] = [remap.get(c, c) for c in cids]

    def commit_unary_attribute(
        self,
        new_attr: UnaryAttributeRecord,
        existing_attrs: list[UnaryAttributeRecord],
    ) -> list[UnaryAttributeRecord]:
        """Commit new unary attribute and close contradictory active unary attributes in O(1)."""
        if self.policy == UpdatePolicy.APPEND_STATIC:
            existing_attrs.append(new_attr)
            return existing_attrs

        if existing_attrs and not self._active_attrs_by_entity_name:
            self._rebuild_attr_indices(existing_attrs)

        norm_attr = new_attr.attribute.strip().lower()
        key = (new_attr.entity_cid, norm_attr)

        if key in self._active_attrs_by_entity_name:
            old_idx = self._active_attrs_by_entity_name[key]
            if old_idx < len(existing_attrs):
                old = existing_attrs[old_idx]
                if old.is_active and old.polarity != new_attr.polarity:
                    old.t_end = max(old.t_start + 1, new_attr.t_start)
                    del self._active_attrs_by_entity_name[key]

        new_idx = len(existing_attrs)
        existing_attrs.append(new_attr)
        if new_attr.is_active:
            self._active_attrs_by_entity_name[key] = new_idx
        return existing_attrs

    def reconsolidate_all(
        self,
        edges: Sequence[HyperEdgeRecord],
        unary_attrs: Sequence[UnaryAttributeRecord] | None = None,
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        next_edge_id: int | None = None,
    ) -> tuple[list[HyperEdgeRecord], list[UnaryAttributeRecord]]:
        """Reconsolidate a list of edges and unary attributes in chronological order.

        Derived edges are numbered from ``next_edge_id``; when it is None, from the batch's highest edge id + 1, so a
        derived edge never reuses a real edge's id (the old ``len(existing_edges) + 1`` fallback collided with ids of
        edges not yet committed and the store's INSERT OR REPLACE then dropped facts; code review 2026-12-03)."""
        self.reset_indices()
        min_safe_id = max((e.edge_id for e in edges), default=0) + 1
        next_edge_id = min_safe_id if next_edge_id is None else max(next_edge_id, min_safe_id)
        self._next_derived_edge_id = next_edge_id
        if self.pre_closure_canon and nodes_by_cid:
            from src.retrieval.entity_canonicalisation import apply_alias_view, build_alias_table

            alias_table = build_alias_table(nodes_by_cid, tau=self.canon_tau)
            self.last_alias_table = alias_table
            canon_view, _ = apply_alias_view(
                nodes_by_cid, list(edges), unary_attrs, alias_table=alias_table, tau=self.canon_tau
            )
            nodes_by_cid = canon_view.nodes
            edges = canon_view.edges
            if unary_attrs is not None:
                unary_attrs = canon_view.attrs
        self._last_view_nodes = nodes_by_cid
        if self.infer_multivalued or self.infer_core_policies:
            self._inferred = infer_policies(edges, nodes_by_cid, self.provenance, ignore_cids=_GENERIC_PRONOUN_CIDS)
            self._multivalued = multivalued_relations(self._inferred)
            self.last_inferred_policies = self._inferred
        # Sort chronologically by (t_start, edge_id) to guarantee monotonic state transitions (RC #2 fix)
        if self.resolve_short_refs:
            self._bind_short_references(edges, nodes_by_cid)
        self._input_edge_sigs = {_edge_fact_sig(e) for e in edges}
        sorted_edges = sorted(edges, key=lambda e: (e.t_start, e.edge_id))
        committed_edges: list[HyperEdgeRecord] = []
        for e in sorted_edges:
            self.commit_edge(e, committed_edges, nodes_by_cid=nodes_by_cid)
        if self.last_gate_lint:
            self.last_gate_lint.sort(key=lambda row: row["edge_id"])

        committed_attrs: list[UnaryAttributeRecord] = []
        if unary_attrs:
            sorted_attrs = sorted(unary_attrs, key=lambda a: (a.t_start, a.attr_id))
            for a in sorted_attrs:
                self.commit_unary_attribute(a, committed_attrs)

        return committed_edges, committed_attrs

    def reconsolidate_view(
        self,
        edges: Sequence[HyperEdgeRecord],
        nodes_by_cid: Mapping[bytes, NodeRecord],
        unary_attrs: Sequence[UnaryAttributeRecord] | None = None,
    ) -> tuple[list[HyperEdgeRecord], dict[bytes, NodeRecord], list[UnaryAttributeRecord]]:
        """Read-only in-memory reconsolidation view; never mutates inputs or any SQLite store."""
        import copy

        copied_edges = copy.deepcopy(list(edges))
        for e in copied_edges:
            e.t_end = ACTIVE_INFINITY
        copied_attrs: list[UnaryAttributeRecord] | None = None
        if unary_attrs is not None:
            copied_attrs = copy.deepcopy(list(unary_attrs))
            for a in copied_attrs:
                a.t_end = ACTIVE_INFINITY
        nodes_copy = dict(nodes_by_cid)
        committed_edges, committed_attrs = self.reconsolidate_all(
            copied_edges,
            copied_attrs,
            nodes_by_cid=nodes_copy,
            next_edge_id=max((e.edge_id for e in copied_edges), default=0) + 1,
        )
        view_nodes = self._last_view_nodes if self._last_view_nodes is not None else nodes_copy
        return committed_edges, view_nodes, committed_attrs

    def _apply_store_updates(
        self,
        store: SQLiteHyperGraphStore,
        new_derived_edges: list[HyperEdgeRecord],
        edge_updates: list[tuple[int, int]],
        attr_updates: list[tuple[int, int]],
        *,
        mark_derived: bool = False,
    ) -> None:
        """Persist reconsolidation diffs to ``store`` in one transaction when supported."""
        if mark_derived and new_derived_edges:
            if hasattr(store, "ensure_incremental_schema"):
                store.ensure_incremental_schema()
            if hasattr(store, "insert_edges_batch"):
                store.insert_edges_batch(new_derived_edges)
            else:
                for de in new_derived_edges:
                    store.insert_hyperedge(de)
            if hasattr(store, "mark_derived_edges"):
                store.mark_derived_edges([de.edge_id for de in new_derived_edges])
            new_derived_edges = []

        if hasattr(store, "apply_reconsolidation_updates"):
            store.apply_reconsolidation_updates(
                new_derived_edges,
                edge_updates,
                attr_updates,
                build_indexes=not getattr(store, "_indexes_built", True),
            )
            return

        if new_derived_edges:
            if hasattr(store, "insert_edges_batch"):
                store.insert_edges_batch(new_derived_edges)
            else:
                for de in new_derived_edges:
                    store.insert_hyperedge(de)
        if hasattr(store, "update_hyperedge_intervals_batch"):
            store.update_hyperedge_intervals_batch(edge_updates)
        else:
            for t_end, edge_id in edge_updates:
                store.update_hyperedge_interval(edge_id, t_end)
        if hasattr(store, "update_unary_intervals_batch"):
            store.update_unary_intervals_batch(attr_updates)
        else:
            for t_end, attr_id in attr_updates:
                store.update_unary_interval(attr_id, t_end)

    def _reconsolidate_store_in_place(
        self,
        store: SQLiteHyperGraphStore,
        all_edges: list[HyperEdgeRecord],
        all_attrs: list[UnaryAttributeRecord],
        nodes_by_cid: dict[bytes, NodeRecord],
        *,
        mark_derived: bool = False,
        next_edge_id: int | None = None,
    ) -> None:
        orig_edge_t_end = {e.edge_id: e.t_end for e in all_edges}
        orig_attr_t_end = {a.attr_id: a.t_end for a in all_attrs}
        orig_valid_end = {e.edge_id: edge_valid_end(e) for e in all_edges} if self.event_time_closure else {}

        t0 = time.perf_counter()
        committed_edges, committed_attrs = self.reconsolidate_all(
            all_edges, all_attrs, nodes_by_cid=nodes_by_cid, next_edge_id=next_edge_id
        )
        self.last_reconsolidate_sec = time.perf_counter() - t0
        if self.event_time_closure and hasattr(store, "update_hyperedge_valid_times_batch"):
            valid_updates = [
                (edge_valid_start(e), edge_valid_end(e), (e.qualifiers or {}).get("t_valid_gran"), e.edge_id)
                for e in committed_edges
                if e.edge_id in orig_valid_end and edge_valid_end(e) != orig_valid_end[e.edge_id]
            ]
            store.update_hyperedge_valid_times_batch(valid_updates)

        new_derived_edges = [e for e in committed_edges if e.edge_id not in orig_edge_t_end]
        edge_updates = [
            (edge.t_end, edge.edge_id)
            for edge in committed_edges
            if not edge.is_active
            and edge.edge_id in orig_edge_t_end
            and edge.t_end != orig_edge_t_end[edge.edge_id]
        ]
        attr_updates = [
            (attr.t_end, attr.attr_id)
            for attr in committed_attrs
            if not attr.is_active
            and attr.attr_id in orig_attr_t_end
            and attr.t_end != orig_attr_t_end[attr.attr_id]
        ]
        self._apply_store_updates(
            store, new_derived_edges, edge_updates, attr_updates, mark_derived=mark_derived
        )

    def reconsolidate_graph_store(
        self, store: SQLiteHyperGraphStore, incremental: bool = False, fresh_derived_ids: bool = False
    ) -> None:
        """Reconsolidate an existing SQLiteHyperGraphStore in-place.

        ``fresh_derived_ids`` explicitly passes ``max(edge_id) + 1``; when False (default), ``next_edge_id=None``
        still defaults to ``max(edge_id) + 1`` inside ``reconsolidate_all`` so derived ids never collide.
        """
        if incremental:
            self._reconsolidate_graph_store_incremental(store)
            return

        all_edges = store.get_all_edges()
        all_attrs = store.get_all_unary_attributes()
        raw_nodes = store.get_all_nodes()
        nodes_by_cid = raw_nodes if isinstance(raw_nodes, dict) else {n.cid: n for n in raw_nodes}
        self._reconsolidate_store_in_place(
            store,
            all_edges,
            all_attrs,
            nodes_by_cid,
            mark_derived=False,
            next_edge_id=(max((e.edge_id for e in all_edges), default=0) + 1) if fresh_derived_ids else None,
        )

    def _reconsolidate_graph_store_incremental(self, store: SQLiteHyperGraphStore) -> None:
        """Incremental-aware store reconsolidation: ignore edges/attrs from removed chunks and recompute derived edges."""
        all_edges = store.get_all_edges()
        all_attrs = store.get_all_unary_attributes()
        raw_nodes = store.get_all_nodes()
        nodes_by_cid = raw_nodes if isinstance(raw_nodes, dict) else {n.cid: n for n in raw_nodes}

        removed_prov_ids = store.get_removed_provenance_ids() if hasattr(store, "get_removed_provenance_ids") else set()
        derived_edge_ids = store.get_derived_edge_ids() if hasattr(store, "get_derived_edge_ids") else set()

        if not removed_prov_ids and not derived_edge_ids:
            self._reconsolidate_store_in_place(store, all_edges, all_attrs, nodes_by_cid, mark_derived=True)
            return

        base_edges = [
            e for e in all_edges
            if e.provenance_id not in removed_prov_ids and e.edge_id not in derived_edge_ids
        ]
        old_derived = [
            e for e in all_edges
            if e.provenance_id not in removed_prov_ids and e.edge_id in derived_edge_ids
        ]
        base_attrs = [a for a in all_attrs if a.provenance_id not in removed_prov_ids]

        orig_edge_t_end = {e.edge_id: e.t_end for e in base_edges}
        orig_attr_t_end = {a.attr_id: a.t_end for a in base_attrs}
        for e in base_edges:
            e.t_end = ACTIVE_INFINITY
        for a in base_attrs:
            a.t_end = ACTIVE_INFINITY

        max_edge_id = max((e.edge_id for e in all_edges), default=0)
        t0 = time.perf_counter()
        self.reconsolidate_all(
            base_edges, base_attrs, nodes_by_cid=nodes_by_cid, next_edge_id=max_edge_id + 1
        )
        self.last_reconsolidate_sec = time.perf_counter() - t0

        def _derived_sig(e: HyperEdgeRecord) -> tuple[Any, ...]:
            roles = tuple((int(r), tuple(cids)) for r, cids in sorted(e.role_bindings.items()))
            return (e.predicate, roles, e.provenance_id, e.t_start)

        old_by_sig: dict[tuple[Any, ...], list[HyperEdgeRecord]] = {}
        for oe in old_derived:
            old_by_sig.setdefault(_derived_sig(oe), []).append(oe)

        matched_old_ids: set[int] = set()
        new_derived_to_insert: list[HyperEdgeRecord] = []
        edge_updates: list[tuple[int, int]] = []

        for e in base_edges:
            if e.t_end != orig_edge_t_end[e.edge_id]:
                edge_updates.append((e.t_end, e.edge_id))

        for nd in self.last_derived_edges:
            bucket = old_by_sig.get(_derived_sig(nd))
            if bucket:
                oe = bucket.pop(0)
                matched_old_ids.add(oe.edge_id)
                if nd.t_end != oe.t_end:
                    edge_updates.append((nd.t_end, oe.edge_id))
            else:
                new_derived_to_insert.append(nd)

        edit_t = store.max_clock_t() + 1 if hasattr(store, "max_clock_t") else 1
        for oe in old_derived:
            if oe.edge_id not in matched_old_ids and oe.is_active:
                edge_updates.append((edit_t, oe.edge_id))

        if new_derived_to_insert:
            if hasattr(store, "ensure_incremental_schema"):
                store.ensure_incremental_schema()
            store.insert_edges_batch(new_derived_to_insert)
            if hasattr(store, "mark_derived_edges"):
                store.mark_derived_edges([de.edge_id for de in new_derived_to_insert])

        if edge_updates:
            store.update_hyperedge_intervals_batch(edge_updates)

        attr_updates = [
            (a.t_end, a.attr_id) for a in base_attrs if a.t_end != orig_attr_t_end[a.attr_id]
        ]
        if attr_updates:
            store.update_unary_intervals_batch(attr_updates)
