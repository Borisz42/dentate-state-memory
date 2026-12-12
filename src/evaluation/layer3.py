"""Layer-3 store harness (plan09 step 2.1, rule E-L3): pure, report-only metrics over dev stores.

Spec: output/v9_runs/EXP-57/layer3/SPEC.md. No model, no network, no GPU. The only I/O is ``load_store_readonly`` and
``sha256_file``. Matching is structural (NFKC, casefold, punctuation to space, one leading-token tolerance); no word
lists. Boxes RA3 numbers come from ``scripts/plan08_ra3_boxes.py`` (stage_score) and are not reimplemented here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.core.types import EpistemicPolarity

BUCKETS = ("correct", "ingestion", "policy", "retrieval_budget", "reader", "unattributed")
GROUPS = ("state_synthetic", "state_natural", "controls", "other")

_STATE_SYNTHETIC = frozenset({"babilong_qa1", "babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16", "ruler_vt"})
_NATURAL_TYPES = frozenset({"knowledge-update", "temporal-reasoning"})
_CONTROL_SUITES = frozenset({"ruler_niah_multikey_3", "musique", "2wikimultihopqa", "hotpotqa"})
_SUFFIX_CORPUS = "_corpus"


# --------------------------------------------------------------------------------------------------------------
# conventions
# --------------------------------------------------------------------------------------------------------------


def norm(s: str) -> str:
    """NFKC, casefold, every Unicode punctuation character to a space, whitespace collapsed."""
    t = unicodedata.normalize("NFKC", s or "").casefold()
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return " ".join(t.split())


def value_match(pred: str, gold: str) -> bool:
    """Equal token lists, or equal after dropping one leading token on the longer side."""
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return False
    if p == g:
        return True
    if len(p) == len(g) + 1 and p[1:] == g:
        return True
    return len(g) == len(p) + 1 and g[1:] == p


def rate(num: int, den: int) -> dict[str, Any]:
    return {"num": num, "den": den, "value": round(num / den, 4) if den else None}


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def label_for(suite: str) -> str:
    return "proxy" if suite.startswith("longmemeval") else "gold"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dev_filter(ids: Iterable[str], dev_ids: Iterable[str]) -> list[str]:
    return sorted(set(ids) & set(dev_ids))


def load_store_readonly(path: str | Path) -> tuple[list[Any], dict[bytes, Any]]:
    """Edges and nodes of a store opened with ``mode=ro`` (never switches the file to WAL, creates no sibling file)."""
    from src.core.graph_store import SQLiteHyperGraphStore

    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        reader = SQLiteHyperGraphStore.__new__(SQLiteHyperGraphStore)  # row decoding only, no __init__ (no PRAGMA)
        reader.conn = conn
        edges = reader.get_all_edges()
        nodes = reader.get_all_nodes()
    finally:
        conn.close()
    return edges, nodes


def load_store_with_provenance_readonly(path: str | Path) -> tuple[list[Any], dict[bytes, Any], dict[int, Any]]:
    """Edges, nodes, and provenance of a store opened with ``mode=ro`` (never switches the file to WAL)."""
    from src.core.graph_store import SQLiteHyperGraphStore

    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        reader = SQLiteHyperGraphStore.__new__(SQLiteHyperGraphStore)  # row decoding only, no __init__ (no PRAGMA)
        reader.conn = conn
        edges = reader.get_all_edges()
        nodes = reader.get_all_nodes()
        prov = reader.get_all_provenance()
    finally:
        conn.close()
    return edges, nodes, prov


# --------------------------------------------------------------------------------------------------------------
# slot linking and item metrics
# --------------------------------------------------------------------------------------------------------------


def _contains_run(hay: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return n > 0 and any(hay[i : i + n] == needle for i in range(len(hay) - n + 1))


def link_slot(slots: Sequence[Any], question: str, attribute: str | None = None) -> Any | None:
    cands = [s for s in slots if attribute is None or s.attribute == attribute]
    q_tokens = norm(question).split()
    q_flat = "".join(q_tokens)
    hits = []
    for s in cands:
        subj = norm(s.subject)
        if subj and _contains_run(q_tokens, subj.split()):
            hits.append(s)
    if not hits:
        for s in cands:
            flat = "".join(norm(s.subject).split())
            if flat and flat in q_flat:
                hits.append(s)
    if not hits:
        return None
    return min(hits, key=lambda s: (-len(norm(s.subject)), -len(s.events), s.subject, s.attribute))


def store_abstains(slot: Any | None) -> bool:
    return slot is None or slot.current_values == [] or bool(slot.contradictory)


def r_cur_item(slot: Any | None, gold_current: str) -> bool:
    if slot is None or slot.contradictory:
        return False
    distinct = {norm(v) for v in slot.current_values}
    if len(distinct) != 1:
        return False
    return value_match(slot.current_values[0], gold_current)


def r_stale_item(slot: Any | None, gold_current: str, gold_stale: Sequence[str]) -> bool | None:
    if not gold_stale:
        return None
    if slot is None:
        return False
    for v in slot.current_values:
        if any(value_match(v, g) for g in gold_stale) and not value_match(v, gold_current):
            return True
    return False


def value_at_item(slot: Any | None, t: int, gold_value: str) -> bool:
    if slot is None:
        return False
    ev = slot.at_time(t)
    return ev is not None and value_match(ev.value, gold_value)


def closure_f1(pred: Iterable[str], gold: Iterable[str]) -> float:
    p = {x for x in (norm(v) for v in pred) if x}
    g = {x for x in (norm(v) for v in gold) if x}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    ov = len(p & g)
    if ov == 0:
        return 0.0
    prec, rec = ov / len(p), ov / len(g)
    return round(2 * prec * rec / (prec + rec), 4)


def closure_set(edges: Iterable[Any], nodes: Mapping[bytes, Any], anchor: str) -> set[str]:
    adj: dict[bytes, set[bytes]] = defaultdict(set)
    for e in edges:
        if e.polarity != EpistemicPolarity.TRUE:
            continue
        cids = list(dict.fromkeys(e.all_entity_cids()))
        for c in cids:
            adj[c].update(x for x in cids if x != c)
    key = norm(anchor)
    starts = [c for c, n in nodes.items() if norm(n.name) == key]
    if not key or not starts:
        return set()
    seen = set(starts)
    stack = list(starts)
    while stack:
        cur = stack.pop()
        for nb in adj.get(cur, ()):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return {nodes[c].name for c in seen if c in nodes and c not in set(starts)}


def vt_anchor(question: str) -> str | None:
    runs = re.findall(r"\d+", question or "")
    return runs[-1] if runs else None


def ledger_em(pred: float | None, gold: float, tol: float = 0.01) -> bool:
    return pred is not None and abs(pred - gold) <= tol


def abstention_f1(pairs: Iterable[tuple[bool, bool]]) -> dict[str, Any]:
    tp = fp = fn = 0
    for gold_abstain, store_abstain in pairs:
        if gold_abstain and store_abstain:
            tp += 1
        elif store_abstain:
            fp += 1
        elif gold_abstain:
            fn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None,
    }


def spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# --------------------------------------------------------------------------------------------------------------
# FSR
# --------------------------------------------------------------------------------------------------------------


def t5_records(pair_rows: Iterable[Mapping[str, Any]], label_rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    scores = {r["id"]: r["score"] for r in label_rows}
    out = []
    for p in pair_rows:
        if p["id"] not in scores:
            continue
        kind = p["kind"]
        if kind not in ("closed", "coopen"):
            raise ValueError(f"unknown pair kind {kind!r} for {p['id']}")
        out.append({"id": p["id"], "closed": kind == "closed", "genuine": scores[p["id"]] == 2})
    return sorted(out, key=lambda r: r["id"])


def fsr(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    uniq: dict[str, tuple[bool, bool]] = {}
    for r in records:
        c, g = r["closed"], r["genuine"]
        if not isinstance(c, bool) or not isinstance(g, bool):
            raise ValueError(f"closed/genuine must be bool: {r!r}")
        prev = uniq.setdefault(r["id"], (c, g))
        if prev != (c, g):
            raise ValueError(f"conflicting duplicate id {r['id']}")
    n = len(uniq)
    n_closed = sum(1 for c, _ in uniq.values() if c)
    n_genuine = sum(1 for _, g in uniq.values() if g)
    false_sup = sum(1 for c, g in uniq.values() if c and not g)
    good_closed = sum(1 for c, g in uniq.values() if c and g)
    return {
        "n": n,
        "n_closed": n_closed,
        "n_genuine": n_genuine,
        "false_supersessions": false_sup,
        "fsr": round(false_sup / n, 4) if n else None,
        "closure_precision": round(good_closed / n_closed, 4) if n_closed else None,
    }


# --------------------------------------------------------------------------------------------------------------
# topology
# --------------------------------------------------------------------------------------------------------------


def topology(hyperedges: Iterable[Sequence[Any]]) -> dict[str, Any]:
    adj: dict[Any, set[Any]] = defaultdict(set)
    for he in hyperedges:
        nodes = list(dict.fromkeys(he))
        for i, a in enumerate(nodes):
            for b in nodes[i + 1 :]:
                adj[a].add(b)
                adj[b].add(a)
    verts = [v for v, nb in adj.items() if nb]
    v_n = len(verts)
    e_n = sum(len(adj[v]) for v in verts) // 2
    if v_n == 0:
        return {"V": 0, "E": 0, "avg_degree": 0.0, "clustering": 0.0}
    coefs = []
    for v in verts:
        nb = adj[v]
        d = len(nb)
        if d < 2:
            coefs.append(0.0)
            continue
        links = sum(len(adj[a] & nb) for a in nb) // 2
        coefs.append(2 * links / (d * (d - 1)))
    return {
        "V": v_n,
        "E": e_n,
        "avg_degree": round(2 * e_n / v_n, 4),
        "clustering": round(math.fsum(coefs) / v_n, 4),
    }


def topology_tiers(edges_with_tier: Iterable[tuple[Sequence[Any], int]]) -> dict[str, Any]:
    rows = [(tuple(n), t) for n, t in edges_with_tier]
    return {
        "tier1": topology(n for n, t in rows if t == 1),
        "tier1_tier2": topology(n for n, t in rows if t in (1, 2)),
        "tier2_present": any(t == 2 for _, t in rows),
    }


# --------------------------------------------------------------------------------------------------------------
# 4-bucket decomposition
# --------------------------------------------------------------------------------------------------------------


def bucket(in_log: bool, policy_ok: bool, value_in_context: bool | None, reader_correct: bool | None) -> str:
    if reader_correct is True:
        return "correct"
    if not in_log:
        return "ingestion"
    if value_in_context is True:
        return "reader"
    if not policy_ok:
        return "policy"
    if reader_correct is None:
        return "unattributed"
    return "retrieval_budget"


def bucket_table(buckets: Iterable[str]) -> dict[str, Any]:
    counts = {b: 0 for b in BUCKETS}
    for b in buckets:
        counts[b] += 1
    n = sum(counts.values())
    return {"n": n, "counts": counts, "shares": {b: (round(c / n, 4) if n else None) for b, c in counts.items()}}


# --------------------------------------------------------------------------------------------------------------
# row groups and aggregation
# --------------------------------------------------------------------------------------------------------------


def row_group(suite: str, question_type: str | None = None) -> str:
    if suite in _STATE_SYNTHETIC:
        return "state_synthetic"
    if suite == "longmemeval_s":
        return "state_natural" if question_type in _NATURAL_TYPES else "controls"
    if suite.startswith("structmemeval"):
        return "state_natural"
    base = suite[: -len(_SUFFIX_CORPUS)] if suite.endswith(_SUFFIX_CORPUS) else suite
    if base in _CONTROL_SUITES:
        return "controls"
    return "other"


def _metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    proxy_items = sum(1 for it in items if label_for(it["suite"]) == "proxy")

    def flags(key: str) -> list[bool]:
        return [bool(it[key]) for it in items if it.get(key) is not None]

    def r(key: str) -> dict[str, Any]:
        f = flags(key)
        return rate(sum(f), len(f))

    probes = [bool(x) for it in items for x in (it.get("value_at") or [])]
    f1s = [float(it["closure_f1"]) for it in items if it.get("closure_f1") is not None]
    pairs = [(bool(it["abstain"][0]), bool(it["abstain"][1])) for it in items if it.get("abstain") is not None]
    total = math.fsum(f1s)
    return {
        "n_items": len(items),
        "label": "proxy" if proxy_items else "gold",
        "proxy_items": proxy_items,
        "r_cur": r("r_cur"),
        "r_stale": r("r_stale"),
        "value_at": rate(sum(probes), len(probes)),
        "closure_f1": {
            "num": round(total, 4),
            "den": len(f1s),
            "value": round(total / len(f1s), 4) if f1s else None,
        },
        "ledger_em": r("ledger_em"),
        "abstention_f1": abstention_f1(pairs),
        "buckets": bucket_table(it["bucket"] for it in items if it.get("bucket") is not None),
    }


def aggregate(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for it in items:
        by_suite[it["suite"]].append(it)
        by_group[row_group(it["suite"], it.get("question_type"))].append(it)
    return {
        "per_suite": {k: _metrics(v) for k, v in sorted(by_suite.items())},
        "per_group": {k: _metrics(v) for k, v in sorted(by_group.items())},
    }
