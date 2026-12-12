"""plan08 S1 J-V: build dev-only validation items for the three judge protocols validated now.

triple_support:        GLiNER-Relex triples from plan07 v8_3 dev stores (NarrativeQA, LongMemEval_S, corpus suites) with
                       the source sentence (the sentence of the provenance chunk that mentions most of the triple's names).
evidence_sufficiency:  question + packed context from the plan07 dev run (EXP-39 dev_main_lfm, several arms, R1-R4 dev).
longmemeval_yesno:     LongMemEval_S dev answers of the plan07 C4 run (base LLM) with the official question type.

Only dev ids from data/splits/plan07_dev_test.json are used (G16). Output: agy_runs/<date>_judge_jv_items/<protocol>.jsonl
plus anchors_<protocol>.jsonl. Usage: python -m scripts.judge.build_jv_items [--n 60] [--seed 20261115]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.core.paths import data_path  # noqa: E402
SPLIT = data_path("splits", "plan07_dev_test.json")
STORES = data_path("cache", "stores", "gliner_relex_v8_3")
BENCH = data_path("plan07_benchmarks")
DEV_RUN = ROOT / "output" / "benchmark_runs" / "run_20261114_114307_dev_main_lfm" / "sample_traces_full.jsonl"
C4_RUN = ROOT / "output" / "benchmark_runs" / "run_20261111_031508_c4" / "sample_traces.jsonl"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _dev_ids() -> dict[str, set[str]]:
    d = json.loads(SPLIT.read_text(encoding="utf-8"))
    return {s: set(v["dev"]) for s, v in d["suites"].items()}


def _rows(suite: str) -> dict[str, dict]:
    out = {}
    with open(BENCH / f"{suite}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["sample_id"]] = r
    return out


def best_sentence(text: str, names: list[str], limit: int | None = 600) -> str:
    """The sentence of ``text`` that mentions most of ``names`` (ties: the shorter), cut to ``limit`` characters
    (``None``: uncut). Shared with scripts/plan08_e1_labels.py."""
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    if not sents:
        return text.strip() if limit is None else text.strip()[:limit]
    low = [n.lower() for n in names if n]
    best = max(sents, key=lambda s: (sum(n in s.lower() for n in low), -len(s)))
    return best if limit is None else best[:limit]


_best_sentence = best_sentence


def edge_triple(e, nodes: dict, prov: dict, limit: int | None = 600) -> dict | None:
    """``{"triple": [subject, predicate, object], "sentence": source sentence, "provenance_id": id}`` of one edge, or
    ``None`` when it has no provenance text or no subject / object name. Shared with scripts/plan08_e1_labels.py."""
    from src.core.types import RoleType

    p = prov.get(e.provenance_id)
    if p is None or not p.verbatim_text.strip():
        return None
    subj = [nodes[c].name for c in (e.get_role_cids(RoleType.SUBJECT) or []) if c in nodes]
    obj = [nodes[c].name for c in (e.get_role_cids(RoleType.OBJECT) or []) if c in nodes]
    if not subj or not obj:
        return None
    sent = best_sentence(p.verbatim_text, subj + obj, limit)
    return {"triple": [subj[0], e.predicate, obj[0]], "sentence": sent, "provenance_id": e.provenance_id}


def _triples_from_store(path: Path, rng: random.Random, k: int) -> list[dict]:
    from src.core.graph_store import SQLiteHyperGraphStore

    st = SQLiteHyperGraphStore(db_path=str(path), delta_cache_path=None)
    nodes, edges, prov = st.get_all_nodes(), st.get_all_edges(), st.get_all_provenance()
    rng.shuffle(edges)
    out = []
    for e in edges:
        t = edge_triple(e, nodes, prov)
        if t is None:
            continue
        out.append({"triple": t["triple"], "sentence": t["sentence"]})
        if len(out) >= k:
            break
    return out


def build_triples(n: int, rng: random.Random, dev: dict[str, set[str]]) -> list[dict]:
    items: list[dict] = []
    per = max(1, n // 3)
    for suite in ("narrativeqa", "longmemeval_s"):
        ids = sorted(dev[suite])
        rng.shuffle(ids)
        got = []
        for sid in ids:
            p = STORES / suite / f"{urllib.parse.quote(sid, safe='')}.sqlite"
            if not p.exists():
                continue
            for t in _triples_from_store(p, rng, 2):
                got.append({**t, "id": f"{suite}:{sid}:{len(got)}", "arm": f"core_{suite}"})
            if len(got) >= per:
                break
        items += got[:per]
    corpus_dirs = sorted((STORES / "corpus").glob("*_corpus"))
    got = []
    for d in corpus_dirs:
        dbs = sorted(d.glob("*.sqlite"))
        if not dbs:
            continue
        for t in _triples_from_store(dbs[0], rng, max(1, (n - len(items)) // max(1, len(corpus_dirs)))):
            got.append({**t, "id": f"{d.name}:{len(got)}", "arm": "core_corpus"})
    return items + got[: n - len(items)]


def build_sufficiency(n: int, rng: random.Random, dev: dict[str, set[str]]) -> list[dict]:
    cand = []
    queries: dict[tuple[str, str], str] = {}
    with open(DEV_RUN, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            s, sid, arm = r.get("suite"), r.get("sample_id"), r.get("arm_id")
            if sid not in dev.get(s, set()) or arm not in ("dentate_v7", "hybrid_rag", "dense_rag", "base_llm"):
                continue
            chunks = (r.get("metadata") or {}).get("retrieved_chunks") or []
            if not chunks:
                continue
            cand.append((s, sid, arm, chunks))
    rng.shuffle(cand)
    by_suite: dict[str, list] = {}
    for c in cand:
        by_suite.setdefault(c[0], []).append(c)
    rows_cache: dict[str, dict] = {}
    items, i = [], 0
    suites = sorted(by_suite)
    while len(items) < n and any(by_suite.values()):
        s = suites[i % len(suites)]
        i += 1
        if not by_suite[s]:
            continue
        s, sid, arm, chunks = by_suite[s].pop()
        rows_cache.setdefault(s, _rows(s))
        q = rows_cache[s][sid]["query"]
        ctx = "\n\n".join(chunks)
        if len(ctx) > 6000:
            ctx = ctx[:6000] + " …"
        items.append({"id": f"{s}:{sid}:{arm}", "arm": arm, "question": q, "context": ctx})
    return items


def build_lme(n: int, rng: random.Random, dev: dict[str, set[str]]) -> list[dict]:
    rows = _rows("longmemeval_s")
    cand = []
    with open(C4_RUN, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("suite") != "longmemeval_s" or r.get("sample_id") not in dev["longmemeval_s"]:
                continue
            src = rows[r["sample_id"]]
            qtype = src.get("question_type") or (src.get("metadata") or {}).get("question_type")
            cand.append({"id": f"{r['sample_id']}:{r.get('backbone')}", "arm": str(r.get("backbone")),
                         "question_type": qtype, "abstention": r["sample_id"].endswith("_abs"),
                         "question": r["query"], "answer": str(r["ground_truth"]), "response": str(r.get("prediction") or "")})
    rng.shuffle(cand)
    return cand[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--out", default=str(ROOT / "agy_runs" / "20261115_judge_jv_items"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _dev_ids()
    for name, fn in (("triple_support", build_triples), ("evidence_sufficiency", build_sufficiency),
                     ("longmemeval_yesno", build_lme)):
        rng = random.Random(f"{a.seed}:{name}")
        items = fn(a.n + 3, rng, dev)
        anchors, main_items = items[:3], items[3:]
        for x in anchors:
            x["arm"] = "anchor"
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in main_items), encoding="utf-8")
        (out / f"anchors_{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in anchors), encoding="utf-8")
        print(name, len(main_items), "items +", len(anchors), "anchors")


if __name__ == "__main__":
    main()
