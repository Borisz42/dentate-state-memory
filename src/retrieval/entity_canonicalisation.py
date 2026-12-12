"""plan07 S5 / L4: entity canonicalisation at retrieval time (alias / coreference clusters over entity nodes).

Ingestion is unchanged and no store is modified: the merge is a node-merge map (union-find) computed from the nodes the
store already holds and applied to the in-memory graph (nodes, hyperedge roles, unary attributes) before the PPR sees
it, so every mention of an entity shares ONE node. A mention that the extractor left on its own node ("Gates") then
carries the connectivity of the full name ("Bill Gates"). Provenance spans are untouched (packed text stays verbatim).

THE MERGE RULE (one rule, generic; no suite, task or domain word, G14). Names are lower-cased and split into
alphanumeric tokens; the *head* is the last token. Two entity nodes are merged iff their labels are compatible (equal,
or one is the generic ``entity``), the head token has >= 3 characters and is not a number, and

  (S) string rule: the shorter token sequence is a SUFFIX of the longer ("Gates" < "Bill Gates"; "Microsoft Corp" <
      "the Microsoft Corp"), or the sequences are identical. Ambiguity guard: if a short name is a suffix of two longer
      names that are not suffix-comparable with each other ("Bill Gates" vs "Melinda Gates"), the short name is
      ambiguous and is merged with neither; or
  (E) embedding rule, only when BOTH nodes carry a stored embedding: same head token AND cosine >= tau AND the tokens
      before the head are prefix-compatible position by position, aligned from the head ("b" ~ "bill", "bill" !~
      "melinda"). The stores written so far carry no node embeddings, so (E) is inactive on them and L4 is
      string-only; the embedder is never called here.

Clusters are the connected components of these pairwise merges (union-find). The canonical node of a cluster is the one
with the longest token sequence (ties: smallest cid); the other names become its aliases. The merge map is part of the
prepared-graph cache key (``Canonicalisation.signature``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from src.core.types import HyperEdgeRecord, NodeRecord, NodeType, UnaryAttributeRecord

GENERIC_LABEL = "entity"
MIN_HEAD_CHARS = 3
MAX_EMBED_BLOCK = 256  # (E) compares pairs inside one head-token block only; larger blocks are skipped
_TOKEN = re.compile(r"[^\W_]+")


def name_tokens(name: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(name.lower()))


def _labels_compatible(a: str, b: str) -> bool:
    return a == b or a == GENERIC_LABEL or b == GENERIC_LABEL


def _head_ok(tok: tuple[str, ...]) -> bool:
    return bool(tok) and len(tok[-1]) >= MIN_HEAD_CHARS and not tok[-1].isdigit()


def _prefix_compatible(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    for x, y in zip(reversed(a[:-1]), reversed(b[:-1])):
        if not (x.startswith(y) or y.startswith(x)):
            return False
    return True


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[bytes, bytes] = {}

    def find(self, x: bytes) -> bytes:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: bytes, b: bytes) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _embedding_unit(node: NodeRecord) -> np.ndarray | None:
    if node.embedding is None or len(node.embedding) == 0:
        return None
    v = np.asarray(node.embedding, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else None


def build_merge_map(nodes: Mapping[bytes, NodeRecord], tau: float = 0.85) -> dict[bytes, bytes]:
    """``{member cid: canonical cid}`` for every node that is merged into another (identity entries are omitted)."""
    cands = [
        (cid, name_tokens(n.name), n)
        for cid, n in nodes.items()
        if n.node_type == NodeType.ENTITY and _head_ok(name_tokens(n.name))
    ]
    uf = _UnionFind()
    by_tokens: dict[tuple[str, ...], list[tuple[bytes, NodeRecord]]] = {}
    for cid, tok, n in cands:
        by_tokens.setdefault(tok, []).append((cid, n))

    # identical normalised names ("Gates" / "gates." / "GATES"): label-compatible ones merge
    for group in by_tokens.values():
        for cid, n in group[1:]:
            if _labels_compatible(group[0][1].entity_label, n.entity_label):
                uf.union(group[0][0], cid)

    # (S) suffix rule with the ambiguity guard
    longer_of: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for tok in by_tokens:
        for k in range(1, len(tok)):
            suf = tok[k:]
            if suf in by_tokens:
                longer_of.setdefault(suf, set()).add(tok)
    for short, longs in longer_of.items():
        rep_s = by_tokens[short][0]
        longs_ok = [lg for lg in longs if _labels_compatible(rep_s[1].entity_label, by_tokens[lg][0][1].entity_label)]
        if not longs_ok:
            continue
        comparable = all(a[-len(b):] == b or b[-len(a):] == a for a in longs_ok for b in longs_ok)
        if not comparable:
            continue  # ambiguous short name: merged with none of them
        for lg in longs_ok:
            uf.union(rep_s[0], by_tokens[lg][0][0])

    # (E) embedding rule, inside head-token blocks, only for nodes that carry an embedding
    blocks: dict[str, list[tuple[bytes, tuple[str, ...], NodeRecord, np.ndarray]]] = {}
    for cid, tok, n in cands:
        u = _embedding_unit(n)
        if u is not None:
            blocks.setdefault(tok[-1], []).append((cid, tok, n, u))
    for block in blocks.values():
        if len(block) < 2 or len(block) > MAX_EMBED_BLOCK:
            continue
        for i in range(len(block)):
            for j in range(i + 1, len(block)):
                ci, ti, ni, ui = block[i]
                cj, tj, nj, uj = block[j]
                if ui.shape != uj.shape or not _labels_compatible(ni.entity_label, nj.entity_label):
                    continue
                if _prefix_compatible(ti, tj) and float(ui @ uj) >= tau:
                    uf.union(ci, cj)

    clusters: dict[bytes, list[bytes]] = {}
    for cid in list(uf.parent):
        clusters.setdefault(uf.find(cid), []).append(cid)
    merge: dict[bytes, bytes] = {}
    for members in clusters.values():
        if len(members) < 2:
            continue
        canon = min(members, key=lambda c: (-len(name_tokens(nodes[c].name)), -len(nodes[c].name), c))
        for c in members:
            if c != canon:
                merge[c] = canon
    return merge


def merge_signature(merge: Mapping[bytes, bytes], tau: float) -> tuple[Any, ...]:
    """Hashable identity of a merge map (part of the prepared-graph and proposition-index cache keys)."""
    h = hashlib.blake2b(digest_size=8)
    for m in sorted(merge):
        h.update(m + merge[m])
    return ("L4", float(tau), len(merge), h.hexdigest())


def _map_roles(e: HyperEdgeRecord, merge: Mapping[bytes, bytes]) -> HyperEdgeRecord:
    if not any(c in merge for cids in e.role_bindings.values() for c in cids):
        return e
    roles: dict[Any, list[bytes]] = {}
    for role, cids in e.role_bindings.items():
        out: list[bytes] = []
        for c in cids:
            c = merge.get(c, c)
            if c not in out:
                out.append(c)
        roles[role] = out
    return dataclasses.replace(e, role_bindings=roles)


@dataclass
class Canonicalisation:
    """The merged graph view plus what the merge did (for the lever trace)."""

    nodes: dict[bytes, NodeRecord]
    edges: list[HyperEdgeRecord]
    attrs: list[UnaryAttributeRecord]
    merge: dict[bytes, bytes]
    tau: float
    signature: tuple[Any, ...] = ()
    examples: list[tuple[str, str]] = field(default_factory=list)

    def trace(self) -> dict[str, Any]:
        return {
            "tau": self.tau, "n_merged_nodes": len(self.merge), "n_clusters": len(set(self.merge.values())),
            "examples": self.examples[:3], "embedding_rule": "needs_stored_node_embeddings",
        }


def canonicalise(
    nodes: Mapping[bytes, NodeRecord],
    edges: Sequence[HyperEdgeRecord],
    attrs: Sequence[UnaryAttributeRecord] | None,
    tau: float = 0.85,
) -> Canonicalisation:
    """Apply the merge map to a copy of the in-memory graph. With an empty map the INPUT objects are returned unchanged
    (same dict / list objects), so nothing downstream is invalidated."""
    merge = build_merge_map(nodes, tau)
    sig = merge_signature(merge, tau)
    if not merge:
        return Canonicalisation(nodes, edges, attrs, {}, tau, sig)  # type: ignore[arg-type]
    new_nodes: dict[bytes, NodeRecord] = {c: n for c, n in nodes.items() if c not in merge}
    aliases: dict[bytes, set[str]] = {}
    for m, canon in merge.items():
        aliases.setdefault(canon, set()).update({nodes[m].name, *nodes[m].aliases})
    for canon, extra in aliases.items():
        n = new_nodes[canon]
        new_nodes[canon] = dataclasses.replace(n, aliases=set(n.aliases) | (extra - {n.name}))
    new_edges = [_map_roles(e, merge) for e in edges]
    new_attrs = [
        dataclasses.replace(a, entity_cid=merge[a.entity_cid]) if a.entity_cid in merge else a for a in (attrs or [])
    ]
    ex = [(nodes[m].name, nodes[c].name) for m, c in sorted(merge.items(), key=lambda kv: nodes[kv[0]].name)]
    return Canonicalisation(new_nodes, new_edges, new_attrs, merge, tau, sig, ex)


# --------------------------------------------------------------------------- U.1c reversible append-only alias view


@dataclass(frozen=True)
class AliasEntry:
    """Single immutable alias -> canonical node mapping entry."""

    alias_cid: bytes
    canonical_cid: bytes
    alias_name: str
    canonical_name: str


class AliasTable:
    """Reversible, append-only alias side-table for pre-closure canonicalisation (U.1c)."""

    def __init__(self) -> None:
        self.entries: list[AliasEntry] = []
        self.merge_map: dict[bytes, bytes] = {}
        self.reverse_map: dict[bytes, list[bytes]] = {}

    def append(
        self,
        alias_cid: bytes,
        canonical_cid: bytes,
        alias_name: str,
        canonical_name: str,
    ) -> None:
        if alias_cid == canonical_cid:
            return
        existing = self.merge_map.get(alias_cid)
        if existing is not None:
            if existing == canonical_cid:
                return
            raise ValueError(
                f"AliasTable is append-only: {alias_cid.hex()} already maps to "
                f"{existing.hex()}, cannot remap to {canonical_cid.hex()}"
            )
        self.entries.append(AliasEntry(alias_cid, canonical_cid, alias_name, canonical_name))
        self.merge_map[alias_cid] = canonical_cid
        rev = self.reverse_map.setdefault(canonical_cid, [])
        rev.append(alias_cid)
        rev.sort()

    def resolve(self, cid: bytes) -> bytes:
        return self.merge_map.get(cid, cid)

    def aliases_of(self, canonical_cid: bytes) -> list[bytes]:
        return list(self.reverse_map.get(canonical_cid, ()))

    def to_dict(self) -> dict[str, Any]:
        ordered = sorted(self.entries, key=lambda e: e.alias_cid)
        return dict(
            entries=[
                {
                    "alias_cid": e.alias_cid.hex(),
                    "canonical_cid": e.canonical_cid.hex(),
                    "alias_name": e.alias_name,
                    "canonical_name": e.canonical_name,
                }
                for e in ordered
            ]
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AliasTable:
        tbl = cls()
        for row in data.get("entries", ()):
            tbl.append(
                bytes.fromhex(row["alias_cid"]),
                bytes.fromhex(row["canonical_cid"]),
                str(row["alias_name"]),
                str(row["canonical_name"]),
            )
        return tbl


def build_alias_table(nodes: Mapping[bytes, NodeRecord], tau: float = 0.85) -> AliasTable:
    """Build a deterministic append-only ``AliasTable`` using L4's ``build_merge_map``."""
    merge = build_merge_map(nodes, tau=tau)
    tbl = AliasTable()
    for alias_cid, canon_cid in sorted(merge.items(), key=lambda kv: kv[0]):
        tbl.append(alias_cid, canon_cid, nodes[alias_cid].name, nodes[canon_cid].name)
    return tbl


def apply_alias_view(
    nodes: Mapping[bytes, NodeRecord],
    edges: Sequence[HyperEdgeRecord],
    attrs: Sequence[UnaryAttributeRecord] | None = None,
    *,
    alias_table: AliasTable | None = None,
    tau: float = 0.85,
) -> tuple[Canonicalisation, AliasTable]:
    """Pure read-only canonicalisation view backed by an ``AliasTable`` (never mutates inputs)."""
    tbl = alias_table if alias_table is not None else build_alias_table(nodes, tau=tau)
    merge = dict(tbl.merge_map)
    sig = merge_signature(merge, tau)
    if not merge:
        return Canonicalisation(nodes, edges, attrs, {}, tau, sig), tbl  # type: ignore[arg-type]

    new_nodes: dict[bytes, NodeRecord] = {c: n for c, n in nodes.items() if c not in merge}
    aliases: dict[bytes, set[str]] = {}
    alias_labels: dict[bytes, set[str]] = {}
    for m, canon in merge.items():
        if m in nodes and canon in new_nodes:
            aliases.setdefault(canon, set()).update({nodes[m].name, *nodes[m].aliases})
            lbl = nodes[m].entity_label
            if lbl and lbl != GENERIC_LABEL:
                alias_labels.setdefault(canon, set()).add(lbl)
    for canon, extra in aliases.items():
        n = new_nodes[canon]
        promoted_label = n.entity_label
        if promoted_label == GENERIC_LABEL and len(alias_labels.get(canon, ())) == 1:
            promoted_label = next(iter(alias_labels[canon]))
        new_nodes[canon] = dataclasses.replace(
            n,
            entity_label=promoted_label,
            aliases=set(n.aliases) | (extra - {n.name}),
        )
    new_edges = [_map_roles(e, merge) for e in edges]
    new_attrs = [
        dataclasses.replace(a, entity_cid=merge[a.entity_cid]) if a.entity_cid in merge else a
        for a in (attrs or [])
    ]
    ex = [
        (nodes[m].name, nodes[c].name)
        for m, c in sorted(merge.items(), key=lambda kv: nodes[kv[0]].name if kv[0] in nodes else kv[0].hex())
        if m in nodes and c in nodes
    ]
    return Canonicalisation(new_nodes, new_edges, new_attrs, merge, tau, sig, ex), tbl
