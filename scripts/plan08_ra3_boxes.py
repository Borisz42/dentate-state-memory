"""plan08 S4 RA3 / E14: boxes loader + CPU Stream 1 state check, per variant x numops, RB6 off vs on. Diagnostic only.

Plan (plans/plan08.md): "Loader for the boxes data (GPL-3.0; base, AltForms, AmbiRef, MoveContents, NumOps); CPU-only
Stream 1 state check (no Reader). E14: Stream 1 state accuracy per variant before and after RB6. No lever is chosen on RA3
alone. Boxes NumOps must not trigger the ledger policy."

Per variant: 40 seeded dev sample_ids; every row of those ids (all numops present); contexts (the sentence minus the final
probe clause) stratified by numops and capped at 300 per variant. Each context is ingested with the v9 settings (extractor
gliner_relex_v9_0, chunk 384 / overlap 64 / batch token budget 512), once per arm: ``off`` = reconsolidation with the RB6
flags off, ``on`` = ``container_moves`` + ``resolve_short_refs``. The probe box is rendered by the engine's own
``MemoryRenderer`` (Stream 1, no Reader) and state accuracy is exact set equality of the objects Stream 1 states for the box
with the gold set (an empty box states nothing).

DATA TERMS: the boxes data is read from the gitignored ``external/boxes`` folder at run time. Selection files hold row
indices and hashes only; the report holds aggregates and at most 3 short failure examples.

Stages (resumable; outputs under output/v8_runs/EXP-44/ra3/):
  select   selection.json (row indices, no text)
  build    GPU/CPU heavy (GLiNER; the orchestrator runs it): ingest every selected context for --arm off|on|both
  score    ra3_result.json (accuracy per variant x numops x arm, failure breakdown, ledger applicability)
  report   ra3_report.md

Usage: python -m scripts.plan08_ra3_boxes <stage> [options]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.paths import data_path, external_path, guard_write
from src.evaluation.plan07_suites import boxes as bx  # noqa: E402

EXP = "EXP-44"
SEED = 20261116
N_SAMPLE_IDS = 40
CONTEXT_CAP = 300
ARMS: tuple[str, ...] = ("off", "on")
CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS, BATCH_TOKEN_BUDGET = 384, 64, 512  # plan08 v9 ingestion settings
GLINER_BATCH = 4
MAX_EXAMPLES = 3
DEFAULT_OUT = ROOT / "output" / "v8_runs" / EXP / "ra3"
DEFAULT_STORES = data_path("cache", "stores_ra3")
DEFAULT_BOXES_ROOT = external_path("boxes", "boxes-dataset-v1")


# --------------------------------------------------------------------------- selection


def ctx_id(context_text: str) -> str:
    return hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:16]


def select_variant(items: Sequence[bx.BoxesItem], variant: str, seed: int = SEED, n_ids: int = N_SAMPLE_IDS,
                   cap: int = CONTEXT_CAP) -> dict[str, Any]:
    """Seeded selection: ``n_ids`` sample_ids; their contexts stratified by numops, at most ``cap`` contexts in all.
    Records row indices (no text). Deterministic for a given file, seed and variant."""
    rng = random.Random(f"{seed}:{variant}")
    ids = sorted({i.sample_id for i in items})
    chosen_ids = sorted(rng.sample(ids, min(n_ids, len(ids))))
    keep = set(chosen_ids)
    by_numops: dict[int, dict[str, list[bx.BoxesItem]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        if it.sample_id in keep:
            by_numops[it.numops][ctx_id(it.context_text)].append(it)
    levels = sorted(by_numops)
    quota = {n: cap // len(levels) + (1 if k < cap % len(levels) else 0) for k, n in enumerate(levels)} if levels else {}
    rows: list[int] = []
    contexts: dict[int, int] = {}
    for n in levels:
        cids = sorted(by_numops[n])
        picked = sorted(rng.sample(cids, min(quota[n], len(cids))))
        contexts[n] = len(picked)
        for c in picked:
            rows.extend(it.row_index for it in by_numops[n][c])
    return {"variant": variant, "seed": seed, "sample_ids": chosen_ids, "n_contexts_by_numops": contexts,
            "n_contexts": sum(contexts.values()), "rows": sorted(rows)}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Paths:
    def __init__(self, boxes_root: Path | str = DEFAULT_BOXES_ROOT, out_dir: Path | str = DEFAULT_OUT,
                 stores_dir: Path | str = DEFAULT_STORES) -> None:
        self.boxes_root = Path(boxes_root)
        self.out = Path(out_dir)
        self.stores = Path(stores_dir)

    @property
    def selection(self) -> Path:
        return self.out / "selection.json"

    @property
    def build_log(self) -> Path:
        return self.out / "build_log.jsonl"

    @property
    def result(self) -> Path:
        return self.out / "ra3_result.json"

    @property
    def report(self) -> Path:
        return self.out / "ra3_report.md"

    @property
    def delta_cache(self) -> Path:
        return self.stores / "delta_cache.sqlite"  # shared by both arms: the second arm re-uses the extraction

    def store(self, arm: str, extractor_id: str, variant: str, cid: str) -> Path:
        return self.stores / arm / extractor_id / variant / f"{cid}.sqlite"


def stage_select(paths: Paths, variants: Sequence[str] = bx.VARIANTS) -> dict[str, Any]:
    sel: dict[str, Any] = {"seed": SEED, "n_sample_ids": N_SAMPLE_IDS, "context_cap": CONTEXT_CAP, "variants": {}}
    for v in variants:
        p = bx.dev_path(paths.boxes_root, v)
        items = bx.load_variant(paths.boxes_root, v)
        s = select_variant(items, v)
        s["file_sha256"] = file_sha256(p)
        sel["variants"][v] = s
    paths.out.mkdir(parents=True, exist_ok=True)
    paths.selection.write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def load_selection(paths: Paths) -> dict[str, Any]:
    return json.loads(paths.selection.read_text(encoding="utf-8"))


def selected_items(paths: Paths, sel: Mapping[str, Any], variant: str) -> list[bx.BoxesItem]:
    p = bx.dev_path(paths.boxes_root, variant)
    s = sel["variants"][variant]
    if file_sha256(p) != s["file_sha256"]:
        raise RuntimeError(f"{p} changed since the selection was made")
    want = set(s["rows"])
    return [it for it in bx.iter_items(p, variant) if it.row_index in want]


def unique_contexts(items: Iterable[bx.BoxesItem]) -> dict[str, str]:
    return {ctx_id(it.context_text): it.context_text for it in items}


# --------------------------------------------------------------------------- Stream 1 state of one box


def _is_box_like(name: str) -> bool:
    return "box" in re.findall(r"\w+", name.lower())


def box_node_cids(nodes: Mapping[bytes, Any], box_id: int) -> set[bytes]:
    """Nodes whose name is exactly 'box <k>' (case-insensitive, any punctuation)."""
    want = ["box", str(box_id)]
    return {c for c, n in nodes.items() if re.findall(r"\w+", n.name.lower()) == want}


def stream1_state(edges: Sequence[Any], nodes: Mapping[bytes, Any], box_id: int) -> tuple[bool, frozenset[str], str]:
    """(box found, objects Stream 1 states for the box, rendered text). Every edge touching the box node is made a
    branch and rendered by the engine's ``MemoryRenderer``; an active edge counts as stated when a line with both its endpoint names is
    in the Stream 1 text outside the marked history block (superseded values are context only). The object is the other
    endpoint; endpoints that are themselves boxes (a container reference) are not contents."""
    from src.core.types import HyperPath
    from src.pipeline.memory_renderer import MemoryRenderer
    from src.retrieval.entropy_router import CandidateHyperPathBranch

    boxes = box_node_cids(nodes, box_id)
    if not boxes:
        return False, frozenset(), ""
    touching = [e for e in edges if boxes & set(e.all_entity_cids())]
    branches = [
        CandidateHyperPathBranch(
            branch_id=f"b{i}", label_token=str(i), path=HyperPath(path_id=f"p{i}", edges=[e]),
            formatted_hyperedges="", formatted_unary_attributes="", provenance_texts=[], provenance_ids=[],
            has_state_transition=not e.is_active,
        )
        for i, e in enumerate(touching)
    ]
    renderer = MemoryRenderer("natural_narrative")
    text = renderer.render_stream1(branches, "", dict(nodes), {})
    current = text.split("History (superseded", 1)[0]
    stated: set[str] = set()
    lines = [ln.lower() for ln in current.splitlines()]
    for e in touching:
        if not e.is_active:
            continue
        subj, obj = set(e.subject_cids), set(e.object_cids)
        mine = boxes & subj or boxes & obj
        others = obj if boxes & subj else subj if boxes & obj else set()
        box_names = [nodes[c].name.lower() for c in mine if c in nodes]
        for c in others:
            node = nodes.get(c)
            if node is None or _is_box_like(node.name):
                continue
            # the renderer re-cases and re-words clauses, so a clause is matched by both endpoint names in one line
            if any(node.name.lower() in ln and any(b in ln for b in box_names) for ln in lines):
                stated.add(bx.norm_object(node.name))
    stated.discard("")
    return True, frozenset(stated), text


def score_item(gold: frozenset[str], found: bool, stated: frozenset[str]) -> dict[str, Any]:
    """Set equality plus the failure kinds: box not found, missing object(s), extra object(s)."""
    if not found:
        return {"correct": False, "box_not_found": True, "missing": sorted(gold), "extra": []}
    missing, extra = sorted(gold - stated), sorted(stated - gold)
    return {"correct": not missing and not extra, "box_not_found": False, "missing": missing, "extra": extra}


# --------------------------------------------------------------------------- build


def recon_for(arm: str) -> Any:
    from src.ingestion.ontology import UpdatePolicy
    from src.ingestion.reconsolidate import MemoryReconsolidationEngine

    on = arm == "on"
    return MemoryReconsolidationEngine(policy=UpdatePolicy.INTERVAL_CLOSE, container_moves=on, resolve_short_refs=on)


def extractor_id() -> str:
    import scripts.ingest_all as ia

    return ia.resolve_extractor_id(None, False, [], chunk_size_tokens=CHUNK_SIZE_TOKENS,
                                   batch_token_budget=BATCH_TOKEN_BUDGET)


def make_ingester(adapter: Any) -> Any:
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester

    return NeuralSpanRelationIngester(
        adapter=adapter, batch_size=GLINER_BATCH, chunk_size_tokens=CHUNK_SIZE_TOKENS,
        chunk_overlap_tokens=CHUNK_OVERLAP_TOKENS, batch_token_budget=BATCH_TOKEN_BUDGET,
    )


def build_context(ingester: Any, text: str, doc_id: str, store_path: Path, delta_path: Path, arm: str, eid: str) -> dict[str, Any]:
    """Ingest one context (the calls of ``scripts/ingest_all``: ingest with the reconsolidator, then reconsolidate)."""
    from src.core.graph_store import SQLiteHyperGraphStore

    guard_write(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    partial = store_path.with_name(store_path.name + ".partial")
    for stale in (partial, *(partial.with_name(partial.name + s) for s in ("-wal", "-shm"))):
        if stale.exists():
            stale.unlink()
    recon = recon_for(arm)
    store = SQLiteHyperGraphStore(partial, delta_cache_path=delta_path)
    t0 = time.perf_counter()
    ingester.ingest_document(doc_id=doc_id, context_text=text, query="", store=store, reconsolidator=recon,
                             extractor_id=eid)
    recon.reconsolidate_graph_store(store)
    n_nodes, n_edges = len(store.get_all_nodes()), len(store.get_all_edges())
    store.close()
    os.replace(partial, store_path)
    return {"n_nodes": n_nodes, "n_edges": n_edges, "seconds": round(time.perf_counter() - t0, 3),
            "rule_counts": dict(recon.rule_counts)}


def _store_ok(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def stage_build(paths: Paths, adapter: Any, arms: Sequence[str] = ARMS, variants: Sequence[str] | None = None,
                limit: int | None = None) -> list[dict[str, Any]]:
    sel = load_selection(paths)
    eid = extractor_id()
    ingester = make_ingester(adapter)
    done: set[tuple[str, str, str]] = set()
    if paths.build_log.exists():
        for line in paths.build_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["variant"], r["ctx"]))
    new: list[dict[str, Any]] = []
    paths.out.mkdir(parents=True, exist_ok=True)
    for v in variants or list(sel["variants"]):
        ctxs = unique_contexts(selected_items(paths, sel, v))
        for k, (cid, text) in enumerate(sorted(ctxs.items())):
            if limit is not None and k >= limit:
                break
            for arm in arms:
                sp = paths.store(arm, eid, v, cid)
                if (arm, v, cid) in done and _store_ok(sp):
                    continue
                rec = build_context(ingester, text, f"{v}_{cid}", sp, paths.delta_cache, arm, eid)
                rec = {"arm": arm, "variant": v, "ctx": cid, "extractor_id": eid, **rec}
                with paths.build_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                new.append(rec)
                print(f"[build] {arm} {v} {cid}: {rec['n_edges']} edges, {rec['seconds']}s", flush=True)
    return new


# --------------------------------------------------------------------------- score


def _open_store(path: Path) -> Any:
    from src.core.graph_store import SQLiteHyperGraphStore

    return SQLiteHyperGraphStore(path)


def stage_score(paths: Paths, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    from src.verification.modulo_critics import QuantitativeLedgerCritic

    sel = load_selection(paths)
    eid = extractor_id()
    critic = QuantitativeLedgerCritic()
    result: dict[str, Any] = {"seed": sel["seed"], "extractor_id": eid, "arms": list(arms), "cells": [],
                              "ledger": {}, "examples": []}
    ledger: dict[str, dict[str, Any]] = {}
    for v in sel["variants"]:
        items = selected_items(paths, sel, v)
        cells: dict[tuple[int, str], Counter] = defaultdict(Counter)
        led = ledger.setdefault(v, {"n_contexts": 0, "applicable": 0, "triggers": []})
        cache: dict[tuple[str, str], tuple[Any, Any] | None] = {}
        for arm in arms:
            for cid in unique_contexts(items):
                sp = paths.store(arm, eid, v, cid)
                if not _store_ok(sp):
                    cache[(arm, cid)] = None
                    continue
                st = _open_store(sp)
                try:
                    edges, nodes = st.get_all_edges(), st.get_all_nodes()
                finally:
                    st.close()
                cache[(arm, cid)] = (edges, nodes)
                if arm == arms[0]:
                    led["n_contexts"] += 1
                    # the ledger critic is consulted without a query: applicability comes from the edges only
                    active = [e for e in edges if e.is_active]
                    if critic.is_applicable("", active, nodes):
                        led["applicable"] += 1
                        led["triggers"].append({"ctx": cid, "predicates": sorted({e.predicate for e in active
                                                                                  if e.quantity_val is not None})})
        for arm in arms:
            for it in items:
                got = cache.get((arm, ctx_id(it.context_text)))
                c = cells[(it.numops, arm)]
                if got is None:
                    c["not_built"] += 1
                    continue
                edges, nodes = got
                found, stated, _text = stream1_state(edges, nodes, it.box_id)
                r = score_item(it.gold, found, stated)
                c["n"] += 1
                c["correct"] += int(r["correct"])
                c["box_not_found"] += int(r["box_not_found"])
                c["has_missing"] += int(bool(r["missing"]) and not r["box_not_found"])
                c["has_extra"] += int(bool(r["extra"]))
                if not r["correct"] and len(result["examples"]) < MAX_EXAMPLES and arm == arms[-1]:
                    result["examples"].append({"variant": v, "numops": it.numops, "arm": arm, "gold": sorted(it.gold),
                                               "stated": sorted(stated), "box_found": found})
        for (numops, arm), c in sorted(cells.items()):
            n = c["n"]
            result["cells"].append({
                "variant": v, "numops": numops, "arm": arm, "n": n, "not_built": c["not_built"],
                "accuracy": round(c["correct"] / n, 4) if n else None, "correct": c["correct"],
                "box_not_found": c["box_not_found"], "missing_object": c["has_missing"], "extra_object": c["has_extra"],
            })
    result["ledger"] = ledger
    paths.out.mkdir(parents=True, exist_ok=True)
    paths.result.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def render_report(result: Mapping[str, Any]) -> str:
    lines = ["# RA3 / E14: boxes Stream 1 state accuracy (diagnostic, dev only)", "",
             f"Extractor {result['extractor_id']}; arms: off = RB6 flags off, on = container moves + short references. "
             "Accuracy = the objects Stream 1 states for the probe box equal the gold set. No lever is chosen on RA3 alone.", ""]
    by_var: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for c in result["cells"]:
        by_var[c["variant"]].append(c)
    for v, cells in by_var.items():
        lines += [f"## {v}", "", "| numops | arm | n | accuracy % | box not found | missing object | extra object |",
                  "|---|---|---|---|---|---|---|"]
        for c in cells:
            lines.append(f"| {c['numops']} | {c['arm']} | {c['n']} | {_pct(c['accuracy'])} | {c['box_not_found']} | "
                         f"{c['missing_object']} | {c['extra_object']} |")
        tot: dict[str, Counter] = defaultdict(Counter)
        for c in cells:
            tot[c["arm"]]["n"] += c["n"]
            tot[c["arm"]]["correct"] += c["correct"]
        lines += ["", "Pooled: " + "; ".join(f"{a} {_pct(t['correct'] / t['n'] if t['n'] else None)} % (n={t['n']})"
                                             for a, t in sorted(tot.items())), ""]
    lines += ["## Ledger policy on boxes contexts", ""]
    for v, led in result["ledger"].items():
        lines.append(f"- {v}: QuantitativeLedgerCritic applicable on {led['applicable']} of {led['n_contexts']} contexts"
                     + (f" (triggers: {led['triggers'][:3]})" if led["applicable"] else ""))
    if result["examples"]:
        lines += ["", "## Failure examples (<= 3, short)", ""]
        for e in result["examples"]:
            lines.append(f"- {e['variant']} numops {e['numops']} arm {e['arm']}: gold {e['gold']}, stated {e['stated']}, "
                         f"box found {e['box_found']}")
    return "\n".join(lines) + "\n"


def stage_report(paths: Paths) -> str:
    text = render_report(json.loads(paths.result.read_text(encoding="utf-8")))
    paths.report.write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("select", "build", "score", "report"))
    ap.add_argument("--boxes-root", default=str(DEFAULT_BOXES_ROOT), help="folder holding the extracted boxes-dataset-v1 (read-only)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stores-dir", default=str(DEFAULT_STORES))
    ap.add_argument("--arm", choices=("off", "on", "both"), default="both")
    ap.add_argument("--variants", default=None, help="comma list (default: all five)")
    ap.add_argument("--limit", type=int, default=None, help="build: first N contexts per variant (smoke runs)")
    ap.add_argument("--offline", action="store_true", help="build with the mock adapter (no GLiNER); smoke only")
    a = ap.parse_args(argv)
    paths = Paths(a.boxes_root, a.out, a.stores_dir)
    variants = a.variants.split(",") if a.variants else None
    arms = ARMS if a.arm == "both" else (a.arm,)
    if a.stage == "select":
        sel = stage_select(paths, variants or bx.VARIANTS)
        for v, s in sel["variants"].items():
            print(f"{v}: {len(s['sample_ids'])} ids, {s['n_contexts']} contexts, {len(s['rows'])} rows")
    elif a.stage == "build":
        if a.offline:
            from src.ingestion.span_relation_models import MockSpanRelationAdapter

            adapter = MockSpanRelationAdapter()
        else:
            from src.ingestion.span_relation_models import GLiNERRelexJointAdapter

            adapter = GLiNERRelexJointAdapter()
            adapter.load()
        try:
            stage_build(paths, adapter, arms, variants, a.limit)
        finally:
            adapter.unload()
    elif a.stage == "score":
        r = stage_score(paths, arms)
        print(f"scored {len(r['cells'])} cells -> {paths.result}")
    else:
        print(stage_report(paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
