"""Natural-Language Memory Renderer for Dentate v7.3 (DV-MH #4).

Converts retrieved symbolic HyperPaths, temporal state histories, and Modulo
derivations into fluent, natural English prose so reader LLMs (especially smaller
1.7B-4B backbones) comprehend retrieved multi-hop facts without machine-bracket noise.

Supports three configurable modes:
- "symbolic_brackets": v7.2 legacy format with [ACTIVE t=..OPEN] brackets and 150-char snippets.
- "natural_narrative": Pure English narrative without brackets or truncated snippets.
- "hybrid_grounded": Natural English narrative with [Passage k] cross-references and relation-drilldown cues.
"""

from __future__ import annotations

from datetime import date as _date
import hashlib
import logging
import re
from typing import Any, Sequence

from src.core.types import (
    ACTIVE_INFINITY,
    EpistemicPolarity,
    HyperEdgeRecord,
    HyperPath,
    NodeRecord,
    NodeType,
    RoleType,
    UnaryAttributeRecord,
)
from src.retrieval.entropy_router import CandidateHyperPathBranch
from src.ingestion.event_time import edge_sentence
from src.ingestion.ontology import normalize_predicate
from src.ingestion.policy_algebra_v10 import edge_tier
from src.verification.functional_state import attribute_family, build_slots, norm_value
from src.verification.question_parse import QP_HEADER, QP_MARKER

logger = logging.getLogger("dentate.pipeline.memory_renderer")

# Predicate-to-Natural-Phrase mapping (DV-MH #4)
_PREDICATE_NL_TEMPLATES: dict[str, str] = {
    "born_in": "{subj} was born in {obj}",
    "died_in": "{subj} died in {obj}",
    "located_in": "{subj} is located in {obj}",
    "moved_to": "{subj} moved to {obj}",
    "journeyed_to": "{subj} journeyed to {obj}",
    "went_to": "{subj} went to {obj}",
    "went_back_to": "{subj} went back to {obj}",
    "travelled_to": "{subj} travelled to {obj}",
    "traveled_to": "{subj} traveled to {obj}",
    "directed_by": "{subj} was directed by {obj}",
    "created_by": "{subj} was created by {obj}",
    "written_by": "{subj} was written by {obj}",
    "author_of": "{subj} is the author of {obj}",
    "married_to": "{subj} is the spouse of {obj}",
    "spouse": "{subj} is the spouse of {obj}",
    "child_of": "{subj} is the child of {obj}",
    "parent": "{subj} is the parent of {obj}",
    "parent_of": "{subj} is the parent of {obj}",
    "relative": "{subj} is a family relative of {obj}",
    "family_relative": "{subj} is a family relative of {obj}",
    "employed_by": "{subj} worked at / was managed by {obj}",
    "holds_role": "{subj} holds the role of {obj}",
    "founded_in": "{subj} was founded in {obj}",
    "founder_of": "{subj} is the founder of {obj}",
    "associated_with": "{subj} is connected in the text to {obj}",
    "has_attribute": "{subj} is {obj}",
    "lacks_attribute": "{subj} is not {obj}",
    "points_to": "{subj} points to {obj}",
    "deposited": "{subj} deposited {obj}",
    "withdrew": "{subj} withdrew {obj}",
    "transferred_to": "{subj} transferred to {obj}",
    "transferred_from": "{subj} transferred from {obj}",
    "opened_with": "{subj} opened with {obj}",
    "adjusted_by": "{subj} was adjusted by {obj}",
    "initial_balance": "{subj} has initial balance of {obj}",
    "part_of": "{subj} is part of {obj}",
    "headquartered_in": "{subj} is headquartered in {obj}",
    "capital_of": "{subj} is the capital of {obj}",
}

V10_PREDICATE_NL_TEMPLATES: dict[str, str] = {
    "located_at": "{subj} is located at {obj}",
    "possesses": "{subj} possesses {obj}",
    "assigned_value": "{subj} is assigned to {obj}",
    "holds_role": "{subj} holds the role of {obj}",
    "resides_in": "{subj} resides in {obj}",
    "succeeded_by": "{subj} was succeeded by {obj}",
    "ledger_init": "{subj} has initial balance of {obj}",
    "ledger_credit": "{subj} deposited {obj}",
    "ledger_debit": "{subj} withdrew {obj}",
    "ledger_transfer": "{subj} transferred {obj}",
    "part_of": "{subj} is part of {obj}",
    "subclass_of": "{subj} is a type of {obj}",
    "implies_rule": "if {subj} then {obj}",
    "ancestor_of": "{subj} is an ancestor of {obj}",
    "employed_at": "{subj} is employed at {obj}",
    "created_by": "{subj} was created by {obj}",
    "has_trait": "{subj} has trait {obj}",
    "related_to": "{subj} is related to {obj}",
    "participated_in": "{subj} participated in {obj}",
    "occurred_at": "{subj} occurred at {obj}",
}

_TRANSLOCATION_PREDICATES: set[str] = {
    "moved_to",
    "journeyed_to",
    "went_to",
    "went_back_to",
    "travelled_to",
    "traveled_to",
}

_V10_TRANSLOCATION_PREDICATES: frozenset[str] = frozenset({"located_at"})


_S1H_KEYS = ("dropped_duplicate", "dropped_cooc_only", "dropped_off_entity", "merged_timeline_lines", "contradictory_slots",
             "ties_same_prov_kept", "ties_cross_prov_flagged")
_S1H_POINTER_RE = re.compile(r"\s*\((?:see|check) Passage[^)]*\)")
_S1H_CHAIN_PREFIX_RE = re.compile(r"^-\s*Fact Chain\s+\d+:\s*")


def s1h_new_trace() -> dict[str, int]:
    """plan08 S1-H: the zeroed counter dict of ``lever_trace["S1H"]``."""
    return {k: 0 for k in _S1H_KEYS}


def _is_cooc_edge(e: HyperEdgeRecord) -> bool:
    """A co-occurrence (``associated_with`` family) link: structural, by the canonical predicate only."""
    return e.predicate == "associated_with" or normalize_predicate(e.predicate)[0] == "associated_with"


# plan09 S.2 TT: the "elapsed / order" view (constants fixed a priori, never tuned).
TT_VIEW_HEADER = "Elapsed / order (from the source session dates):"
TT_MAX_PAIRS = 3
TT_MAX_NOW = 3
TT_MAX_EVENTS = 64
TT_SENT_MAX_CHARS = 300
_TT_EPOCH_ORDINAL = _date(1970, 1, 1).toordinal()


def _tt_iso(day: int) -> str:
    return _date.fromordinal(day + _TT_EPOCH_ORDINAL).isoformat()


def _tt_unit(k: int) -> str:
    return "day" if k == 1 else "days"


def _tt_view(
    branches: Sequence[CandidateHyperPathBranch],
    nodes: dict[bytes, NodeRecord],
    t_tx: Any,
    t_now: int | None,
    render_edge: Any,
) -> tuple[str, dict[str, int]]:
    """plan09 S.2: ``(block text or "", trace)``. Pure function of the branches, their provenance texts, ``t_tx`` and ``t_now``."""
    events: list[HyperEdgeRecord] = []
    seen: set[int] = set()
    for b in branches:
        for e in (b.path.edges if b.path else []):
            if e.edge_id in seen or edge_tier(e) == 2 or _is_cooc_edge(e) or e.polarity != EpistemicPolarity.TRUE:
                continue
            if e.edge_id not in t_tx:
                continue
            seen.add(e.edge_id)
            events.append(e)
    events = events[:TT_MAX_EVENTS]
    trace = dict(dated_edges=len(events), pairs=0, now_lines=0, future_skipped=0, view=0)

    def key(e: HyperEdgeRecord) -> tuple[int, int, int]:
        return (t_tx[e.edge_id], e.t_start, e.edge_id)

    text_of: dict[int, str] = {}

    def sentence(e: HyperEdgeRecord) -> str:
        eid = e.edge_id
        if eid not in text_of:
            pid = e.provenance_id
            txt = ""
            for b in branches:
                ids = list(b.provenance_ids or [])
                texts = list(b.provenance_texts or [])
                if pid in ids and ids.index(pid) < len(texts):
                    txt = texts[ids.index(pid)] or ""
                    break
            if txt:
                names = [nodes[c].name for c in e.all_entity_cids() if c in nodes]
                sent = " ".join(edge_sentence(txt, names).split())
            else:
                sent = ""
            if not sent:
                sent = render_edge(e, nodes)
            if len(sent) > TT_SENT_MAX_CHARS:
                sent = sent[:TT_SENT_MAX_CHARS] + "..."
            text_of[eid] = sent
        return text_of[eid]

    pair_lines: list[str] = []
    used: set[frozenset[int]] = set()
    cids = [set(e.all_entity_cids()) for e in events]
    for i in range(len(events)):
        if len(pair_lines) >= TT_MAX_PAIRS:
            break
        for j in range(i + 1, len(events)):
            if len(pair_lines) >= TT_MAX_PAIRS:
                break
            a, c = events[i], events[j]
            if a.provenance_id == c.provenance_id or not (cids[i] & cids[j]):
                continue
            pk = frozenset((a.provenance_id, c.provenance_id))
            if pk in used:
                continue
            used.add(pk)
            first, second = (a, c) if key(a) <= key(c) else (c, a)
            k = t_tx[second.edge_id] - t_tx[first.edge_id]
            pair_lines.append(
                f'- First (session date {_tt_iso(t_tx[first.edge_id])}): "{sentence(first)}" | '
                f'Then (session date {_tt_iso(t_tx[second.edge_id])}, {k} {_tt_unit(k)} later): "{sentence(second)}"'
            )
    now_lines: list[str] = []
    if t_now is not None:
        picked: list[HyperEdgeRecord] = []
        seen_prov: set[int] = set()
        for e in events:
            if e.provenance_id in seen_prov:
                continue
            seen_prov.add(e.provenance_id)
            if t_tx[e.edge_id] > t_now:
                trace["future_skipped"] += 1
                continue
            if len(picked) < TT_MAX_NOW:
                picked.append(e)
        for e in sorted(picked, key=key):
            k = t_now - t_tx[e.edge_id]
            now_lines.append(
                f'- Session date {_tt_iso(t_tx[e.edge_id])}, {k} {_tt_unit(k)} before the current date '
                f'{_tt_iso(t_now)}: "{sentence(e)}"'
            )
    trace["pairs"] = len(pair_lines)
    trace["now_lines"] = len(now_lines)
    lines = pair_lines + now_lines
    if not lines:
        return "", trace
    trace["view"] = 1
    return "\n".join([TT_VIEW_HEADER] + lines), trace


def _s1h_line_key(line: str) -> str:
    """Normalised comparison key of a rendered chain / state line: chain number, passage pointers, case, spacing and
    the final period are ignored."""
    t = _S1H_POINTER_RE.sub("", _S1H_CHAIN_PREFIX_RE.sub("- ", line))
    return " ".join(t.lower().split()).rstrip(". ")


def _stop_tokens() -> frozenset[str]:
    from src.verification.p8c import _stopwords  # the stop list P8-C uses

    return _stopwords()


def _s1h_seed_names(query: str, derivation: str, nodes: dict[bytes, NodeRecord]) -> tuple[set[str], set[str]]:
    """``(question seed names, derivation entity names)``. A question seed is an entity-like store node (entity node type
    with a label) whose whole name (>= 3 chars, not a single stop word) occurs word-bounded in the question."""
    q = " ".join((query or "").lower().split())
    stop = _stop_tokens()
    seeds: set[str] = set()
    for n in nodes.values():
        if n.node_type != NodeType.ENTITY or not (n.entity_label or "").strip():
            continue
        nm = norm_value(n.name)
        if len(nm) < 3 or nm in stop or nm not in q:
            continue
        if re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", q):
            seeds.add(nm)
    ders: set[str] = set()
    for ln in (derivation or "").splitlines():
        if ln.startswith("Entity:"):
            nm = norm_value(ln.split(":", 1)[1])
            if nm:
                ders.add(nm)
    return seeds, ders


def _s1h_unseeded(branches: Sequence[CandidateHyperPathBranch], nodes: dict[bytes, NodeRecord], query: str,
                  derivation: str) -> set[int]:
    """ids of the branches in a connected component (of the node graph of ALL the branches) that holds no seed. Empty when
    no seed is a node of any branch (nothing to anchor the judgement: drop nothing)."""
    parent: dict[bytes, bytes] = {}

    def find(x: bytes) -> bytes:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cids_of: dict[int, list[bytes]] = {}
    for b in branches:
        cs = [c for e in (b.path.edges if b.path else []) for c in e.all_entity_cids()]
        cids_of[id(b)] = cs
        for c in cs:
            parent.setdefault(c, c)
        for c in cs[1:]:
            parent[find(c)] = find(cs[0])
    seeds, ders = _s1h_seed_names(query, derivation, nodes)
    seeded: set[bytes] = set()
    for c in parent:
        n = nodes.get(c)
        if n is None:
            continue
        nm = norm_value(n.name)
        if nm in seeds or nm in ders:
            seeded.add(find(c))
    if not seeded:
        return set()
    return {id(b) for b in branches if cids_of[id(b)] and find(cids_of[id(b)][0]) not in seeded}


class MemoryRenderer:
    """Configurable renderer for Stream 1 evidence memory."""

    def __init__(self, render_mode: str = "hybrid_grounded") -> None:
        mode = (render_mode or "hybrid_grounded").lower().strip()
        if mode in ("natural", "narrative", "natural_narrative"):
            self.render_mode = "natural_narrative"
        elif mode in ("symbolic", "brackets", "symbolic_brackets"):
            self.render_mode = "symbolic_brackets"
        else:
            self.render_mode = "hybrid_grounded"

    def render_stream1(
        self,
        selected_branches: Sequence[CandidateHyperPathBranch],
        symbolic_derivation: str = "",
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        chunk_id_to_passage_idx: dict[int, int] | None = None,
        time_scope: Any = None,
        s1h: dict[str, Any] | None = None,
        tt: dict[str, Any] | None = None,
        s3: dict[str, Any] | None = None,
        control_mode: str = "none",
        all_edges: Sequence[HyperEdgeRecord] | None = None,
        query: str = "",
    ) -> str:
        """Render complete Stream 1 prompt block according to active render_mode (``time_scope``: RB2 shared parse).

        ``s1h`` (plan08 S1-H, ``None`` = off, byte-identical): ``{"query": question text, "trace": counter dict}``; junk fact
        chains are dropped (duplicates, co-occurrence-only, no shared entity with the question / derivation), identical
        history lines merge and a contradictory slot renders "Unresolved: A or B". The counters are written to ``trace``."""
        nodes = nodes_by_cid or {}
        if control_mode in ("render_matched", "binary_flag"):
            return self._render_stream1_control(
                selected_branches=selected_branches,
                nodes=nodes,
                control_mode=control_mode,
                all_edges=all_edges,
                query=query or (s1h or {}).get("query", ""),
                s3=s3,
            )
        p_map = chunk_id_to_passage_idx or {}
        s1h_tr: dict[str, int] | None = None
        if s1h is not None:
            s1h_tr = s1h_new_trace()

        if s3 is not None:
            out_s3 = self._render_stream1_s3(
                selected_branches,
                symbolic_derivation,
                nodes,
                p_map,
                s1h_tr,
                s3,
                query=(s1h or {}).get("query", ""),
            )
            if s1h is not None and s1h_tr is not None:
                s1h["trace"] = s1h_tr
            return out_s3

        if self.render_mode == "symbolic_brackets":
            return self._render_stream1_symbolic(selected_branches, symbolic_derivation, nodes_by_cid=nodes)

        # Mode 2 ("natural_narrative") or Mode 3 ("hybrid_grounded")
        parts: list[str] = []

        # 1. Symbolic Derivation Block
        if symbolic_derivation and symbolic_derivation.strip():
            derivation_text = self._rewrite_symbolic_derivation_nl(symbolic_derivation)
            if derivation_text:
                parts.append(derivation_text)

        # 2. Fact Chains / State Updates
        # Filter out Tier-2 adjacency edges and purely associative co-occurrence paths
        if s1h_tr is None:
            informative_branches = [
                b for b in selected_branches
                if not getattr(b.path, "edges", None)
                or any(edge_tier(e) != 2 and e.predicate != "associated_with" for e in b.path.edges)
            ]
        else:  # S1-H: the same filter by the canonical predicate family, counted
            informative_branches = []
            for b in selected_branches:
                es = getattr(b.path, "edges", None)
                if not es or any(edge_tier(e) != 2 and not _is_cooc_edge(e) for e in es):
                    informative_branches.append(b)
                else:
                    s1h_tr["dropped_cooc_only"] += 1
        # 1b. Functional (single-valued) attributes: current value only, superseded values in one marked history line
        fs_kw: dict[str, Any] = {} if s1h_tr is None else {"s1h": s1h_tr}
        if time_scope is not None and getattr(time_scope, "active", False):
            state_block, covered = self._render_functional_state(informative_branches, nodes, time_scope=time_scope, **fs_kw)
        else:
            state_block, covered = self._render_functional_state(informative_branches, nodes, **fs_kw)
        if state_block and not (QP_HEADER in (symbolic_derivation or "") and QP_MARKER in symbolic_derivation):  # QP answered: the asked value, not current + history
            parts.append(state_block)
        if tt is not None:  # plan09 S.2 TT: one extra block (order / elapsed days of linked events); none when no line
            tt_block, tt["trace"] = _tt_view(
                informative_branches, nodes, tt.get("t_tx") or {}, getattr(time_scope, "t_now", None), self.render_edge_nl
            )
            if tt_block:
                parts.append(tt_block)
        informative_branches = [b for b in informative_branches if id(b) not in covered]
        if informative_branches and s1h_tr is not None:
            unseeded = _s1h_unseeded(informative_branches, nodes, (s1h or {}).get("query", ""), symbolic_derivation or "")
            branch_lines = ["Candidate Evidence Facts:"]
            seen_keys: set[str] = set()
            for branch in informative_branches:
                if id(branch) in unseeded:  # its connected component holds no question / derivation entity
                    s1h_tr["dropped_off_entity"] += 1
                    continue
                line = self.render_branch(
                    branch=branch, nodes_by_cid=nodes, chunk_id_to_passage_idx=p_map, branch_idx=len(branch_lines),
                )
                if not line:
                    continue
                key = _s1h_line_key(line)
                if key in seen_keys:
                    s1h_tr["dropped_duplicate"] += 1
                    continue
                seen_keys.add(key)
                branch_lines.append(line)
            if len(branch_lines) > 1:
                parts.append("\n".join(branch_lines))
        elif informative_branches:
            branch_lines: list[str] = ["Candidate Evidence Facts:"]
            for idx, branch in enumerate(informative_branches, 1):
                line = self.render_branch(
                    branch=branch,
                    nodes_by_cid=nodes,
                    chunk_id_to_passage_idx=p_map,
                    branch_idx=idx,
                )
                if line:
                    branch_lines.append(line)
            if len(branch_lines) > 1:
                parts.append("\n".join(branch_lines))
        if s1h is not None and s1h_tr is not None:
            s1h["trace"] = s1h_tr  # the last render's counts (a render is deterministic in the branches, not in the passages)

        return "\n\n".join(parts) if parts else "[No verified symbolic derivation; reason directly from the source passages in Stream 2]"

    def _render_functional_state(
        self,
        branches: Sequence[CandidateHyperPathBranch],
        nodes: dict[bytes, NodeRecord],
        time_scope: Any = None,
        s1h: dict[str, int] | None = None,
    ) -> tuple[str, set[int]]:
        """Current state of every functional attribute plus one marked history line (plan07 S6, detected -> rendered).

        A ``(subject, attribute)`` slot is functional when the edges' own intervals show a succession
        (``functional_state``). Branches made only of edges of such slots are replaced by this block, so a stale
        value is never printed as if it were current; it appears only in the history line ("was X until t; now Y").
        Returns ``(block_text, ids of the covered branches)``; ``("", set())`` when no slot is functional.
        """
        edges = [e for b in branches if b.path for e in b.path.edges if edge_tier(e) != 2]
        slots = [s for s in build_slots(edges, nodes) if s.functional]
        if not slots:
            return "", set()
        keys = {(s.subject_cid, s.attribute) for s in slots}

        def slot_key(e: HyperEdgeRecord) -> tuple[bytes, str | None]:
            subj = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
            return (subj[0] if subj else b"", attribute_family(e.predicate))

        covered = {
            id(b) for b in branches
            if b.path and b.path.edges and all(slot_key(e) in keys for e in b.path.edges)
        }
        current = [s for s in slots if s.current is not None and s.current.edge is not None]
        lines: list[str] = []
        scoped_ev = []
        scoped_ids: set[int] = set()
        if time_scope is not None and time_scope.active and time_scope.subject:
            # RB2: for the asked entity the value valid at t_q replaces the current value (the history line stays)
            subj_l = time_scope.subject.strip().lower()
            for s in slots:
                if s.subject.strip().lower() != subj_l:
                    continue
                ev = s.scoped_value(time_scope.kind, time_scope.t_q, time_scope.anchor)
                if ev is not None and ev.edge is not None:
                    scoped_ev.append(ev)
                    scoped_ids.add(id(s))
        if scoped_ev:
            what = f"{time_scope.operator} {time_scope.anchor}".strip() if time_scope.operator else time_scope.kind
            lines.append(f"State valid at the asked time ({what}; not the current state):")
            for ev in scoped_ev:
                lines.append(f"- {self.render_edge_nl(ev.edge, nodes)} (state at query time).")  # type: ignore[arg-type]
        current = [s for s in current if id(s) not in scoped_ids]
        if s1h is not None:  # S1-H: a slot whose newest values tie asserts none ("Unresolved: A or B")
            unresolved = [s for s in slots if s.contradictory and id(s) not in scoped_ids]
            current = [s for s in current if not s.contradictory]
            s1h["contradictory_slots"] += len(unresolved)
            s1h["ties_cross_prov_flagged"] += len(unresolved)
            s1h["ties_same_prov_kept"] += sum(1 for s in slots if s.same_provenance_tie)
        if current or (s1h is not None and unresolved):
            lines.append("Current State (latest value of each single-valued attribute):")
            for s in current:
                lines.append(f"- {self.render_edge_nl(s.current.edge, nodes)} (latest state).")  # type: ignore[union-attr]
            if s1h is not None:
                for s in unresolved:
                    lines.append(f"- {s.subject} {s.label()}: Unresolved: {s.unresolved_text()}.")
        if s1h is not None:
            hist = [(s.history_line_unresolved() if s.contradictory else s.history_line()) for s in slots
                    if s.contradictory or s.superseded]
            hist = [h for h in hist if h]
            merged = list(dict.fromkeys(hist))
            s1h["merged_timeline_lines"] += len(hist) - len(merged)
            hist = merged
        else:
            hist = [s.history_line() for s in slots if s.superseded]
        if hist:
            lines.append("History (superseded values, context only; NOT the current state):")
            lines.extend(f"- {h}." for h in hist)
        return "\n".join(lines), covered

    def _render_stream1_s3(
        self,
        selected_branches: Sequence[CandidateHyperPathBranch],
        symbolic_derivation: str,
        nodes: dict[bytes, NodeRecord],
        p_map: dict[int, int],
        s1h_tr: dict[str, int] | None,
        s3: dict[str, Any],
        query: str = "",
    ) -> str:
        """plan09 S.3 Stream 1 rendering: certified/authoritative views + optional candidate section."""
        from src.verification.p8k import (
            S3_CANDIDATE_HEADER,
            S3_CERTIFIED_HEADER,
            S3_NO_RECORD,
            S3_NO_RECORD_STATUS,
            S3_SRC_DERIV,
            S3_UNRESOLVED,
            S3_UNRESOLVED_STATUS,
            is_rendered_authoritative,
            s3_rendered_views,
        )

        variant = s3["variant"]
        views = list(s3_rendered_views(s3.get("views") or (), symbolic_derivation))

        def _fmt(v: Any) -> str:
            if v.source == S3_SRC_DERIV:
                return f"- {v.subject}: {v.value}." if v.subject else f"- {v.value}."
            lbl = v.attribute.replace("_", " ")
            if v.status == S3_NO_RECORD_STATUS:
                t_str = str(v.t) if v.t is not None else "now"
                return f"- {v.subject} {lbl}: {S3_NO_RECORD} {t_str}."
            if v.status == S3_UNRESOLVED_STATUS:
                return f"- {v.subject} {lbl}: {S3_UNRESOLVED} ({' | '.join(v.values)})."
            return f"- {v.subject} {lbl}: {v.value}."

        auth_views = [v for v in views if is_rendered_authoritative(v)]
        cand_views = [v for v in views if not is_rendered_authoritative(v)]
        parts: list[str] = []
        if auth_views:
            parts.append("\n".join([S3_CERTIFIED_HEADER, *(_fmt(v) for v in auth_views)]))

        if variant == "a":
            if cand_views:
                parts.append("\n".join([S3_CANDIDATE_HEADER, *(_fmt(v) for v in cand_views)]))
            if s1h_tr is None:
                informative_branches = [
                    b for b in selected_branches
                    if not getattr(b.path, "edges", None)
                    or any(edge_tier(e) != 2 and e.predicate != "associated_with" for e in b.path.edges)
                ]
            else:
                informative_branches = []
                for b in selected_branches:
                    es = getattr(b.path, "edges", None)
                    if not es or any(edge_tier(e) != 2 and not _is_cooc_edge(e) for e in es):
                        informative_branches.append(b)
                    else:
                        s1h_tr["dropped_cooc_only"] += 1
            edges = [e for b in informative_branches if b.path for e in b.path.edges if edge_tier(e) != 2]
            slots = [s for s in build_slots(edges, nodes) if s.functional]
            keys = {(s.subject_cid, s.attribute) for s in slots}

            def _slot_key(e: HyperEdgeRecord) -> tuple[bytes, str | None]:
                subj = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
                return (subj[0] if subj else b"", attribute_family(e.predicate))

            covered = {
                id(b) for b in informative_branches
                if b.path and b.path.edges and all(_slot_key(e) in keys for e in b.path.edges)
            }
            rem = [b for b in informative_branches if id(b) not in covered]
            if rem and s1h_tr is not None:
                unseeded = _s1h_unseeded(rem, nodes, query, symbolic_derivation or "")
                branch_lines = ["Candidate Evidence Facts:"]
                seen_keys: set[str] = set()
                for branch in rem:
                    if id(branch) in unseeded:
                        s1h_tr["dropped_off_entity"] += 1
                        continue
                    line = self.render_branch(
                        branch=branch, nodes_by_cid=nodes, chunk_id_to_passage_idx=p_map, branch_idx=len(branch_lines),
                    )
                    if not line:
                        continue
                    key = _s1h_line_key(line)
                    if key in seen_keys:
                        s1h_tr["dropped_duplicate"] += 1
                        continue
                    seen_keys.add(key)
                    branch_lines.append(line)
                if len(branch_lines) > 1:
                    parts.append("\n".join(branch_lines))
            elif rem:
                branch_lines = ["Candidate Evidence Facts:"]
                for idx, branch in enumerate(rem, 1):
                    line = self.render_branch(
                        branch=branch, nodes_by_cid=nodes, chunk_id_to_passage_idx=p_map, branch_idx=idx,
                    )
                    if line:
                        branch_lines.append(line)
                if len(branch_lines) > 1:
                    parts.append("\n".join(branch_lines))

        return "\n\n".join(parts)

    def _render_stream1_symbolic(
        self,
        selected_branches: Sequence[CandidateHyperPathBranch],
        symbolic_derivation: str = "",
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
    ) -> str:
        """Legacy v7.2 bracket formatting with 150-char snippets for ablation comparison."""
        parts: list[str] = []
        if symbolic_derivation and symbolic_derivation.strip():
            parts.append(symbolic_derivation.strip())

        informative_branches = [
            b for b in selected_branches
            if not getattr(b.path, "edges", None)
            or any(edge_tier(e) != 2 and e.predicate != "associated_with" for e in b.path.edges)
        ]
        if informative_branches:
            nodes = nodes_by_cid or {}
            branch_lines: list[str] = ["Candidate Evidence HyperPaths:"]
            for b in informative_branches:
                edges = getattr(b.path, "edges", None) or []
                if any(edge_tier(e) == 2 for e in edges):
                    from src.core.types import format_hyperedge_readable

                    tier1_edges = [e for e in edges if edge_tier(e) != 2]
                    s_parts: list[str] = []
                    formatted_edges = " ; ".join(format_hyperedge_readable(e, nodes) for e in tier1_edges)
                    if formatted_edges:
                        s_parts.append(f"Relations: {formatted_edges}")
                    if b.formatted_unary_attributes:
                        s_parts.append(f"Properties: {b.formatted_unary_attributes}")
                    if b.provenance_texts:
                        p_snippet = b.provenance_texts[0][:150].strip()
                        s_parts.append(f"Passage: {p_snippet}")
                    summary = " | ".join(s_parts) if s_parts else "[No text available]"
                else:
                    summary = b.get_summary_text(max_chars_per_prov=150)
                branch_lines.append(f"[{b.label_token}] {summary}")
            parts.append("\n".join(branch_lines))

        return "\n\n".join(parts) if parts else "[No verified symbolic derivation; reason directly from the source passages in Stream 2]"

    def render_branch(
        self,
        branch: CandidateHyperPathBranch,
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
        chunk_id_to_passage_idx: dict[int, int] | None = None,
        branch_idx: int = 1,
    ) -> str:
        """Render a single candidate branch into natural language."""
        nodes = nodes_by_cid or {}
        p_map = chunk_id_to_passage_idx or {}
        edges = [e for e in (branch.path.edges if branch.path else []) if edge_tier(e) != 2]

        if not edges:
            return ""

        # Determine if this branch is a temporal state update or static multi-hop chain
        is_state_update = (
            branch.has_state_transition
            or any(not e.is_active for e in edges)
            or any(e.predicate in _TRANSLOCATION_PREDICATES or e.predicate in _V10_TRANSLOCATION_PREDICATES for e in edges)
        )

        if is_state_update:
            core_text = self._render_state_update_chain(edges, nodes)
        else:
            core_text = self._render_static_multihop_chain(edges, nodes, branch_idx)

        # Mode 3 ("hybrid_grounded"): add passage pointers and drilldown cues
        if self.render_mode == "hybrid_grounded":
            prov_ids = branch.provenance_ids or []
            p_nums = sorted({p_map[pid] for pid in prov_ids if pid in p_map})
            if p_nums:
                p_refs = ", ".join(f"Passage {n}" for n in p_nums)
                pointer_str = f" (see {p_refs})"
                core_text = core_text.rstrip(".") + pointer_str + "."

                # Coarse relation drilldown cue (e.g. "relative")
                has_coarse_rel = any(e.predicate in ("relative", "family_relative") for e in edges)
                if has_coarse_rel:
                    primary_p = f"Passage {p_nums[0]}"
                    core_text = core_text.rstrip(".") + f" (check {primary_p} for the exact family relation)."

        return core_text

    def _render_static_multihop_chain(
        self,
        edges: list[HyperEdgeRecord],
        nodes: dict[bytes, NodeRecord],
        branch_idx: int = 1,
    ) -> str:
        """Join static active edges into a fluent multi-hop sentence chain."""
        edge_phrases: list[str] = [self.render_edge_nl(e, nodes) for e in edges]
        if not edge_phrases:
            return ""

        if len(edge_phrases) == 1:
            fact_phrase = edge_phrases[0]
        elif len(edge_phrases) == 2:
            fact_phrase = f"{edge_phrases[0]}, and {edge_phrases[1]}"
        else:
            fact_phrase = ", and ".join(edge_phrases)

        # Capitalize first letter and ensure clean terminal period
        fact_phrase = fact_phrase.strip()
        if fact_phrase and not fact_phrase[0].isupper():
            fact_phrase = fact_phrase[0].upper() + fact_phrase[1:]
        if not fact_phrase.endswith("."):
            fact_phrase += "."

        return f"- Fact Chain {branch_idx}: {fact_phrase}"

    def _render_state_update_chain(
        self,
        edges: list[HyperEdgeRecord],
        nodes: dict[bytes, NodeRecord],
    ) -> str:
        """Render chronological state transitions in plain English (Mary was earlier in X, now in Y)."""
        # Find primary subject
        subj_name = "The subject"
        for e in edges:
            s_cids = e.get_role_cids(RoleType.SUBJECT)
            if s_cids and s_cids[0] in nodes:
                subj_name = nodes[s_cids[0]].name
                break

        superseded_locations: list[str] = []
        active_locations: list[str] = []

        for e in edges:
            obj_name = self._get_object_name(e, nodes)
            if not obj_name:
                continue
            if not e.is_active:
                if obj_name not in superseded_locations:
                    superseded_locations.append(obj_name)
            else:
                if obj_name not in active_locations:
                    active_locations.append(obj_name)

        # Clean location naming (strip leading 'the ' if present)
        def _clean_loc(loc: str) -> str:
            loc = loc.strip()
            if loc.lower().startswith("the "):
                return loc[4:].strip()
            return loc

        if superseded_locations and active_locations:
            earlier_str = _clean_loc(superseded_locations[-1])
            curr_str = _clean_loc(active_locations[-1])
            return f"- State Update: {subj_name} was earlier in the {earlier_str} (outdated), and is currently in the {curr_str} (latest state)."

        if superseded_locations and not active_locations:
            earlier_str = _clean_loc(superseded_locations[-1])
            return f"- State Update: {subj_name} was earlier in the {earlier_str} (outdated)."

        if active_locations:
            curr_str = _clean_loc(active_locations[-1])
            return f"- State Update: {subj_name} moved to the {curr_str} (latest state)."

        # Fallback to standard chain if locations were not resolved
        edge_phrases = [self.render_edge_nl(e, nodes) for e in edges]
        return f"- State Update: {', and '.join(edge_phrases)}."

    def render_edge_nl(
        self,
        edge: HyperEdgeRecord,
        nodes_by_cid: dict[bytes, NodeRecord] | None = None,
    ) -> str:
        """Render a single hyperedge as a fluent English clause without machine brackets."""
        nodes = nodes_by_cid or {}

        subj = self._get_subject_name(edge, nodes) or "Something"
        obj = self._get_object_name(edge, nodes) or "something"

        pred = edge.predicate
        tmpl = _PREDICATE_NL_TEMPLATES.get(pred) or V10_PREDICATE_NL_TEMPLATES.get(pred)
        if tmpl:
            text = tmpl.format(subj=subj, obj=obj)
        else:
            # Fallback: "{subj} {p.replace('_', ' ')} {obj}"
            p_clean = pred.replace("_", " ")
            text = f"{subj} {p_clean} {obj}"

        # Quantity values (e.g. monetary transactions)
        if edge.quantity_val is not None:
            unit = f" {edge.quantity_unit}" if edge.quantity_unit else ""
            text += f" [amount: {edge.quantity_val:g}{unit}]"

        # Explicit temporal qualifier
        if edge.t_qualifier:
            text += f" in {edge.t_qualifier}"

        # Polarity
        if edge.polarity == EpistemicPolarity.FALSE and "not" not in text.lower():
            text += " (negated/false)"

        return text

    def _get_subject_name(
        self,
        edge: HyperEdgeRecord,
        nodes: dict[bytes, NodeRecord],
    ) -> str:
        cids = edge.get_role_cids(RoleType.SUBJECT) or edge.get_role_cids(RoleType.ANTECEDENT)
        if not cids:
            return ""
        return " and ".join(nodes[c].name if c in nodes else c.hex()[:8] for c in cids)

    def _get_object_name(
        self,
        edge: HyperEdgeRecord,
        nodes: dict[bytes, NodeRecord],
    ) -> str:
        cids = (
            edge.get_role_cids(RoleType.OBJECT)
            or edge.get_role_cids(RoleType.TARGET_LOCATION)
            or edge.get_role_cids(RoleType.RECIPIENT)
            or edge.get_role_cids(RoleType.CONSEQUENT)
            or edge.get_role_cids(RoleType.ATTRIBUTE)
        )
        if not cids:
            return ""
        return " and ".join(nodes[c].name if c in nodes else c.hex()[:8] for c in cids)

    def _rewrite_symbolic_derivation_nl(self, raw_derivation: str) -> str:
        """Rewrite raw Modulo derivation tags into natural English."""
        lines = [line.strip() for line in raw_derivation.strip().splitlines() if line.strip()]
        rewritten: list[str] = []

        for line in lines:
            # Replace machine headers
            if line.startswith("[VERIFIED SYMBOLIC DERIVATION") or line.startswith("[SYMBOLIC VERIFICATION"):
                rewritten.append("Verified Answer from Exact Calculation / Logic:")
                continue

            # Replace verification value tags
            clean_line = line
            clean_line = re.sub(r"^=\s*Verified Final Balance:\s*", "Verified Final Balance: ", clean_line)
            clean_line = re.sub(r"^=\s*Evaluated Ground Truth:\s*", "Verified Ground Truth: ", clean_line)
            clean_line = re.sub(r"^=\s*Verified Current Active State:\s*", "Verified Current State: ", clean_line)
            clean_line = re.sub(r"^=\s*Verified Symbolic Plan:\s*", "Verified Plan: ", clean_line)

            rewritten.append(clean_line)

        return "\n".join(rewritten)

    def _collect_control_edges(
        self,
        selected_branches: Sequence[CandidateHyperPathBranch],
        nodes: dict[bytes, NodeRecord],
        all_edges: Sequence[HyperEdgeRecord] | None,
        query: str,
    ) -> list[HyperEdgeRecord]:
        """Collect Tier-1 non-cooccurrence edges for S.8a/S.8b controls."""
        collected: list[HyperEdgeRecord] = []
        seen: set[int] = set()
        for b in selected_branches:
            for e in (b.path.edges if getattr(b, "path", None) else ()):
                if edge_tier(e) == 2 or _is_cooc_edge(e) or e.edge_id in seen:
                    continue
                seen.add(e.edge_id)
                collected.append(e)
        if collected:
            return collected

        t1_by_id: dict[int, HyperEdgeRecord] = {}
        for e in (all_edges or ()):
            if edge_tier(e) != 2 and not _is_cooc_edge(e) and e.edge_id not in t1_by_id:
                t1_by_id[e.edge_id] = e
        t1_sorted = [t1_by_id[eid] for eid in sorted(t1_by_id)]
        if not t1_sorted:
            return []

        q_low = (query or "").strip().lower()
        if q_low and nodes:
            seed_cids: set[bytes] = set()
            for cid, node in nodes.items():
                name = (getattr(node, "name", "") or "").strip().lower()
                if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", q_low):
                    seed_cids.add(cid)
            if seed_cids:
                seeded = [e for e in t1_sorted if any(cid in seed_cids for cid in e.all_entity_cids())]
                if seeded:
                    return seeded[:64]
        return t1_sorted[:64]

    def _render_stream1_control(
        self,
        selected_branches: Sequence[CandidateHyperPathBranch],
        nodes: dict[bytes, NodeRecord],
        control_mode: str,
        all_edges: Sequence[HyperEdgeRecord] | None = None,
        query: str = "",
        s3: dict[str, Any] | None = None,
    ) -> str:
        """S.8a (``render_matched``) and S.8b (``binary_flag``) Stream 1 controls."""
        if control_mode not in ("render_matched", "binary_flag"):
            raise ValueError(f"unknown control_mode {control_mode!r}")
        edges = self._collect_control_edges(selected_branches, nodes, all_edges, query)
        if not edges:
            return "[No verified symbolic derivation; reason directly from the source passages in Stream 2]"

        if control_mode == "render_matched":
            if s3 is not None:
                from src.verification.p8k import S3_CERTIFIED_HEADER

                lines = [S3_CERTIFIED_HEADER]
                for e in edges:
                    subj = self._get_subject_name(e, nodes) or "Something"
                    obj = self._get_object_name(e, nodes) or "something"
                    pred_label = e.predicate.replace("_", " ")
                    lines.append(f"- {subj} {pred_label}: {obj}.")
                return "\n".join(lines)
            lines = ["Current State (latest value of each single-valued attribute):"]
            for e in edges:
                lines.append(f"- {self.render_edge_nl(e, nodes)} (latest state).")
            return "\n".join(lines)

        def _binary_sort_key(e: HyperEdgeRecord) -> str:
            subj = self._get_subject_name(e, nodes)
            obj = self._get_object_name(e, nodes)
            return hashlib.sha256(f"{e.predicate}|{subj}|{obj}|{e.edge_id}".encode("utf-8")).hexdigest()

        lines = ["Memory Facts:"]
        for e in sorted(edges, key=_binary_sort_key):
            phrase = self.render_edge_nl(e, nodes)
            if e.t_end == ACTIVE_INFINITY:
                lines.append(f"- {phrase}.")
            else:
                lines.append(f"- {phrase} (no longer valid).")
        return "\n".join(lines)
