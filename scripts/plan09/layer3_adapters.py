"""Per-suite gold adapters for the Layer-3 store harness (plan09 step 2.1, rule E-L3).

Spec: output/v9_runs/EXP-57/layer3/SPEC.md (§4).
CPU only, no model, no network. Stores are opened read-only via ``layer3.load_store_with_provenance_readonly``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from scripts import plan08_t5
from src.core.types import EpistemicPolarity
from src.evaluation import layer3 as L3
from src.evaluation.store_naming import store_path
from src.verification.functional_state import build_slots

STRUCTMEMEVAL_STATUS = "no v9 store"

_BABILONG_STATE_SUITES = frozenset({"babilong_qa1", "babilong_qa2", "babilong_qa3"})
_BABILONG_BUCKET_SUITES = frozenset({"babilong_qa15", "babilong_qa16"})


def load_samples_by_id(
    suite: str,
    want_ids: Iterable[str],
    benchmarks_dir: Path | None = None,
    dev_ext_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Stream plan07_benchmarks and plan08_dev_ext jsonl files, keeping only ``want_ids``."""
    from src.core.paths import data_path

    want = set(want_ids)
    if not want:
        return {}
    b_dir = Path(benchmarks_dir) if benchmarks_dir is not None else data_path("plan07_benchmarks")
    e_dir = Path(dev_ext_dir) if dev_ext_dir is not None else data_path("plan08_dev_ext")
    out: dict[str, dict[str, Any]] = {}
    for folder in (b_dir, e_dir):
        p = folder / f"{suite}.jsonl"
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = row.get("sample_id")
                if sid in want and sid not in out:
                    out[sid] = row
                    if len(out) == len(want):
                        return out
    return out


# --------------------------------------------------------------------------- span helpers


def _find_fact_spans(context_text: str, facts: Sequence[str]) -> list[tuple[str, tuple[int, int] | None]]:
    """Locate each fact string sequentially in ``context_text``; returns ``(fact, (start, end) | None)``."""
    out: list[tuple[str, tuple[int, int] | None]] = []
    cursor = 0
    for f in facts:
        if not f:
            out.append((f, None))
            continue
        idx = context_text.find(f, cursor)
        if idx < 0:
            idx = context_text.find(f)
        if idx >= 0:
            span = (idx, idx + len(f))
            cursor = idx + len(f)
            out.append((f, span))
        else:
            out.append((f, None))
    return out


def _covering_edges(edges: Sequence[Any], prov: Mapping[int, Any], span: tuple[int, int]) -> list[Any]:
    hits = []
    for e in edges:
        if e.polarity != EpistemicPolarity.TRUE:
            continue
        p = prov.get(e.provenance_id)
        if p is None:
            continue
        if L3.spans_overlap((p.char_start, p.char_end), span):
            hits.append(e)
    return sorted(hits, key=lambda x: (x.t_start, x.edge_id))


def _all_spans_in_log(
    edges: Sequence[Any],
    prov: Mapping[int, Any],
    context_text: str,
    facts: Sequence[str],
) -> bool:
    if not facts:
        return len(edges) > 0
    for _f, span in _find_fact_spans(context_text, facts):
        if span is None or not _covering_edges(edges, prov, span):
            return False
    return True


# --------------------------------------------------------------------------- BABILong


def _babi_inserted_facts(sample: Mapping[str, Any]) -> list[str]:
    meta = sample.get("metadata") or {}
    facts = list(meta.get("inserted_facts") or [])
    if facts:
        return [str(x) for x in facts if str(x).strip()]
    from src.evaluation.plan07_suites.babilong import resolve_release_supporting_facts

    return resolve_release_supporting_facts(sample)


def _babi_actor_history(inserted_facts: Sequence[str]) -> dict[str, list[tuple[str, str]]]:
    """Map normed first token (subject) -> list of ``(last_token_value, raw_fact)`` in insertion order."""
    hist: dict[str, list[tuple[str, str]]] = {}
    for f in inserted_facts:
        toks = L3.norm(f).split()
        if len(toks) < 2:
            continue
        hist.setdefault(toks[0], []).append((toks[-1], f))
    return hist


def _babi_query_actor(query: str, hist: Mapping[str, list[tuple[str, str]]]) -> str | None:
    q_toks = set(L3.norm(query).split())
    for actor in sorted(hist):
        if actor in q_toks:
            return actor
    return None


def eval_babilong_item(
    suite: str,
    sample: Mapping[str, Any],
    edges: Sequence[Any],
    nodes: Mapping[bytes, Any],
    prov: Mapping[int, Any],
) -> dict[str, Any]:
    """Evaluate one BABILong dev item (qa1-3 gold slots/value_at; qa15-16 buckets only)."""
    sid = str(sample["sample_id"])
    qt = sample.get("question_type")
    ctx = str(sample.get("context_text") or "")
    query = str(sample.get("query") or "")
    gold = str(sample.get("ground_truth") or "")

    from src.evaluation.plan07_suites.babilong import resolve_release_supporting_facts

    supp = list(sample.get("supporting_facts") or [])
    if not supp:
        supp = resolve_release_supporting_facts(sample)
    in_log = _all_spans_in_log(edges, prov, ctx, supp) if supp else (len(edges) > 0)

    if suite in _BABILONG_BUCKET_SUITES:
        b = L3.bucket(in_log, True, None, None)
        return {
            "suite": suite,
            "sample_id": sid,
            "question_type": qt,
            "r_cur": None,
            "r_stale": None,
            "value_at": [],
            "bucket": b,
        }

    slots = build_slots(edges, dict(nodes))
    slot = (L3.link_slot(slots, query, attribute="location") or L3.link_slot(slots, query)) if suite == "babilong_qa1" else L3.link_slot(slots, query)
    r_cur = L3.r_cur_item(slot, gold)
    r_stale: bool | None = None
    value_at: list[bool] = []

    if suite == "babilong_qa1":
        inserted = _babi_inserted_facts(sample)
        hist = _babi_actor_history(inserted)
        actor = _babi_query_actor(query, hist)
        if actor is not None and len(hist[actor]) >= 1:
            actor_facts = hist[actor]
            earlier = actor_facts[:-1]
            gold_stale = [val for val, _raw in earlier if not L3.value_match(val, gold)]
            r_stale = L3.r_stale_item(slot, gold, gold_stale)
            fact_spans = dict(_find_fact_spans(ctx, [raw for _val, raw in earlier]))
            slot_edge_ids = {ev.edge.edge_id for ev in slot.events if ev.edge is not None} if slot is not None else set()
            for val, raw in earlier:
                span = fact_spans.get(raw)
                if span is None or slot is None:
                    value_at.append(False)
                    continue
                cov = _covering_edges(edges, prov, span)
                if not cov:
                    value_at.append(False)
                    continue
                slot_cov = [e for e in cov if e.edge_id in slot_edge_ids] or cov
                value_at.append(L3.value_at_item(slot, slot_cov[0].t_start, val))

    b = L3.bucket(in_log, bool(r_cur), None, None)
    return {
        "suite": suite,
        "sample_id": sid,
        "question_type": qt,
        "r_cur": r_cur,
        "r_stale": r_stale,
        "value_at": value_at,
        "bucket": b,
    }


def babi_fsr_records_for_store(
    suite: str,
    sample: Mapping[str, Any],
    edges: Sequence[Any],
    nodes: Mapping[bytes, Any],
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Build gold-labelled FSR records from ``plan08_t5.find_pairs`` on one BABILong dev store."""
    inserted = _babi_inserted_facts(sample)
    hist = _babi_actor_history(inserted)
    closed_pairs, coopen_pairs, _stats = plan08_t5.find_pairs(edges, seed=seed)
    edge_by_id = {e.edge_id: e for e in edges}
    sid = str(sample["sample_id"])

    def _is_genuine(a_id: int, b_id: int) -> bool:
        ea, eb = edge_by_id.get(a_id), edge_by_id.get(b_id)
        if ea is None or eb is None:
            return False
        subjs_a = {L3.norm(nodes[c].name) for c in ea.subject_cids if c in nodes}
        subjs_b = {L3.norm(nodes[c].name) for c in eb.subject_cids if c in nodes}
        common = subjs_a & subjs_b
        objs_a = [nodes[c].name for c in ea.object_cids if c in nodes]
        objs_b = [nodes[c].name for c in eb.object_cids if c in nodes]
        for s in common:
            seq = [val for val, _raw in hist.get(s, ())]
            for i in range(len(seq) - 1):
                if any(L3.value_match(oa, seq[i]) for oa in objs_a) and any(
                    L3.value_match(ob, seq[i + 1]) for ob in objs_b
                ):
                    return True
        return False

    records: list[dict[str, Any]] = []
    for is_closed, pairs in ((True, closed_pairs), (False, coopen_pairs)):
        for a_id, b_id in pairs:
            records.append(
                {
                    "id": f"babi:{suite}:{sid}:{a_id}:{b_id}",
                    "closed": is_closed,
                    "genuine": _is_genuine(a_id, b_id),
                }
            )
    return records


# --------------------------------------------------------------------------- RULER VT


def eval_ruler_vt_item(
    sample: Mapping[str, Any],
    edges: Sequence[Any],
    nodes: Mapping[bytes, Any],
    prov: Mapping[int, Any],
) -> dict[str, Any]:
    """Evaluate one RULER VT dev item via ``closure_f1(closure_set(..., vt_anchor(q)), target_list)``."""
    sid = str(sample["sample_id"])
    qt = sample.get("question_type")
    ctx = str(sample.get("context_text") or "")
    query = str(sample.get("query") or "")
    targets = list(sample.get("ground_truth_aliases") or [])
    if not targets and sample.get("ground_truth"):
        targets = [str(sample["ground_truth"])]

    anchor = L3.vt_anchor(query)
    pred = L3.closure_set(edges, nodes, anchor) if anchor else set()
    f1 = L3.closure_f1(pred, targets)

    supp = list(sample.get("supporting_facts") or [])
    in_log = _all_spans_in_log(edges, prov, ctx, supp) if supp else (len(edges) > 0)
    b = L3.bucket(in_log, f1 >= 1.0 - 1e-9, None, None)
    return {
        "suite": "ruler_vt",
        "sample_id": sid,
        "question_type": qt,
        "closure_f1": f1,
        "bucket": b,
    }


# --------------------------------------------------------------------------- LongMemEval_S


def eval_longmemeval_item(
    suite: str,
    sample: Mapping[str, Any],
    edges: Sequence[Any],
    nodes: Mapping[bytes, Any],
    prov: Mapping[int, Any],
) -> dict[str, Any]:
    """Evaluate one LongMemEval_S dev item (proxy r_cur on non-abs KU+TR, abstention_f1, proxy buckets)."""
    sid = str(sample["sample_id"])
    qt = sample.get("question_type")
    ctx = str(sample.get("context_text") or "")
    query = str(sample.get("query") or "")
    gold = str(sample.get("ground_truth") or "")
    meta = sample.get("metadata") or {}
    qid = str(meta.get("question_id") or sid)
    gold_abstain = qid.endswith("_abs") or bool(meta.get("is_abstention"))

    slots = build_slots(edges, dict(nodes))
    slot = L3.link_slot(slots, query)
    store_abstain = L3.store_abstains(slot)

    is_ku_tr = qt in ("knowledge-update", "temporal-reasoning")
    r_cur: bool | None = None
    if is_ku_tr and not gold_abstain:
        r_cur = L3.r_cur_item(slot, gold)

    b: str | None = None
    if is_ku_tr and not gold_abstain:
        supp = list(sample.get("supporting_facts") or [])
        in_log = any(_covering_edges(edges, prov, sp) for _f, sp in _find_fact_spans(ctx, supp) if sp is not None)
        b = L3.bucket(in_log, bool(r_cur), None, None)

    return {
        "suite": suite,
        "sample_id": sid,
        "question_type": qt,
        "r_cur": r_cur,
        "abstain": [gold_abstain, store_abstain],
        "bucket": b,
    }


# --------------------------------------------------------------------------- StructMemEval (gold, extra row S.7)


def eval_structmemeval_item(
    sample: Mapping[str, Any],
    edges: Sequence[Any],
    nodes: Mapping[bytes, Any],
    prov: Mapping[int, Any],
) -> dict[str, Any]:
    """Evaluate one StructMemEval dev item against the gold of ``structmemeval.layer3_gold`` (step 1.16 mapping).

    state  -> ``r_cur`` (linked slot's current value vs the reference answer);
    tree   -> ``closure_f1`` (closure of the first person intersected with the other named persons vs the gold set;
              questions that name one person only score 1.0 when the closure is non-empty exactly when the gold says related);
    ledger -> ``ledger_em`` is None: a store holds no settlement amount, so only the gold alternatives are recorded
              (``gold_alternatives``); the item counts in n_items but in no ledger_em rate.
    Not wired into ``collect_dev_items_and_babi_fsr`` (``STRUCTMEMEVAL_STATUS`` stays until the v9 dev stores exist).
    """
    from src.evaluation.plan07_suites.structmemeval import layer3_gold

    suite = str(sample.get("suite") or "")
    sid = str(sample["sample_id"])
    gold = layer3_gold(sample)
    out: dict[str, Any] = {"suite": suite, "sample_id": sid, "question_type": sample.get("question_type")}
    if gold["metric"] == "r_cur":
        slot = L3.link_slot(build_slots(edges, dict(nodes)), str(sample.get("query") or ""))
        out["r_cur"] = L3.r_cur_item(slot, gold["gold"])
        out["abstain"] = [False, L3.store_abstains(slot)]
    elif gold["metric"] == "closure_F1":
        anchor = gold["anchor"]
        pred = L3.closure_set(edges, nodes, anchor) if anchor else set()
        if gold["targets"]:
            targets = {L3.norm(t) for t in gold["targets"]}
            pred_t = {p for p in pred if L3.norm(p) in targets}
            out["closure_f1"] = L3.closure_f1(pred_t, targets if gold["related"] else set())
        else:
            out["closure_f1"] = 1.0 if bool(pred) == bool(gold["related"]) else 0.0
    else:
        out["ledger_em"] = None
        out["gold_alternatives"] = [[list(t) for t in alt] for alt in gold["alternatives"]]
    return out


# --------------------------------------------------------------------------- batch driver


def collect_dev_items_and_babi_fsr(
    stores_root: Path,
    dev_by_suite: Mapping[str, Sequence[str]],
    *,
    limit: int | None = None,
    suites: Sequence[str] | None = None,
    benchmarks_dir: Path | None = None,
    dev_ext_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run all per-suite gold adapters over available v9 dev stores (read-only).

    Returns ``(items, babi_fsr_records, meta)``.
    """
    items: list[dict[str, Any]] = []
    babi_fsr: list[dict[str, Any]] = []
    missing_samples: dict[str, int] = {}
    missing_stores: dict[str, int] = {}

    target_suites = sorted(dev_by_suite)
    if suites:
        allow = set(suites)
        target_suites = [s for s in target_suites if s in allow]

    for suite in target_suites:
        is_babi_state = suite in _BABILONG_STATE_SUITES
        is_babi_bucket = suite in _BABILONG_BUCKET_SUITES
        is_vt = suite == "ruler_vt"
        is_lme = suite == "longmemeval_s"
        if not (is_babi_state or is_babi_bucket or is_vt or is_lme):
            continue

        ids = L3.dev_filter(dev_by_suite[suite], dev_by_suite[suite])
        if limit is not None:
            ids = ids[:limit]
        samples = load_samples_by_id(suite, ids, benchmarks_dir=benchmarks_dir, dev_ext_dir=dev_ext_dir)
        for sid in ids:
            sp = store_path(stores_root, suite, sid)
            if not sp.is_file():
                missing_stores[suite] = missing_stores.get(suite, 0) + 1
                continue
            sample = samples.get(sid)
            if sample is None:
                missing_samples[suite] = missing_samples.get(suite, 0) + 1
                continue
            edges, nodes, prov = L3.load_store_with_provenance_readonly(sp)
            if is_babi_state or is_babi_bucket:
                items.append(eval_babilong_item(suite, sample, edges, nodes, prov))
                if is_babi_state:
                    babi_fsr.extend(babi_fsr_records_for_store(suite, sample, edges, nodes))
            elif is_vt:
                items.append(eval_ruler_vt_item(sample, edges, nodes, prov))
            elif is_lme:
                items.append(eval_longmemeval_item(suite, sample, edges, nodes, prov))

    meta = {
        "structmemeval": STRUCTMEMEVAL_STATUS,
        "missing_stores": missing_stores,
        "missing_samples": missing_samples,
    }
    return items, babi_fsr, meta
