"""Plan07 multi-hop QA suites (MuSiQue, 2WikiMultihopQA, HotpotQA) from the HippoRAG 2 data files.

Metric: official HotpotQA normalisation (lower -> remove punctuation -> remove a/an/the -> whitespace fix),
identical to external/HippoRAG/src/hipporag/utils/eval_utils.py::normalize_answer and the SQuAD-style one used by the
MuSiQue / 2Wiki evaluators. F1 is token-level (collections.Counter overlap) as in HippoRAG QAF1Score. For HotpotQA
the official script's yes/no/noanswer special case is applied (score 0 if either side is one of those and they differ).
EM/F1 are max over the answer + aliases.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

SUITES = ("musique", "2wikimultihopqa", "hotpotqa")
OFFICIAL_METRIC = "EM/F1 (HotpotQA official normalisation)"
N_TOTAL = 125


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    punc = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in punc)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _em(pred: str, gold: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def _f1(pred: str, gold: str, yesno_rule: bool) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if yesno_rule:
        special = {"yes", "no", "noanswer"}
        if (p in special or g in special) and p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def score_multihop(prediction: str, sample: Any) -> dict[str, float]:
    """Max over ground_truth + aliases. `sample` is a BenchmarkSample or a dict."""
    if isinstance(sample, dict):
        get = lambda k, d=None: sample.get(k, d)  # noqa: E731
    else:
        get = lambda k, d=None: getattr(sample, k, d)  # noqa: E731
    golds = [get("ground_truth", "")] + list(get("ground_truth_aliases", []) or [])
    golds = list(dict.fromkeys(str(g) for g in golds if str(g).strip() != "")) or [""]
    yn = get("suite") == "hotpotqa"
    return {
        "em": max(_em(prediction, g) for g in golds),
        "f1": max(_f1(prediction, g, yn) for g in golds),
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _block(title: str, text: str) -> str:
    return f"[{title}]\n{text}"


def convert_row(
    suite: str,
    row: dict[str, Any],
    index: int,
    source_file: str,
    source_sha256: str,
    hipporag_commit: str,
    corpus_file: str,
    corpus_sha256: str,
) -> dict[str, Any]:
    """Convert one HippoRAG-2 dataset row to a BenchmarkSample-compatible dict."""
    gold_triples: list[dict[str, str]] = []
    aliases: list[str] = []
    meta: dict[str, Any] = {}
    if suite == "musique":
        sid = row["id"]
        paras = row["paragraphs"]
        blocks = [_block(p["title"], p["paragraph_text"]) for p in paras]
        passages = [{"title": p["title"], "is_gold": bool(p.get("is_supporting"))} for p in paras]
        facts = [p["paragraph_text"] for p in paras if p.get("is_supporting")]
        gold_titles = [[p["title"], None] for p in paras if p.get("is_supporting")]
        decomp = row.get("question_decomposition", [])
        for hop in decomp:
            q = hop.get("question", "")
            if ">>" in q:
                parts = q.split(">>")
                gold_triples.append(
                    {
                        "subject": parts[0].strip(),
                        "relation": parts[1].strip(),
                        "object": str(hop.get("answer", "")).strip(),
                    }
                )
        aliases = list(row.get("answer_aliases", []) or [])
        qtype = sid.split("__")[0]  # official hop-structure id prefix: 2hop / 3hop1 / 3hop2 / 4hop1 ...
        hops = len(decomp) or 2
        meta["question_decomposition"] = decomp
        meta["answerable"] = row.get("answerable")
    else:
        sid = row["_id"]
        ctx = row["context"]
        title_sents = {t: s for t, s in ctx}
        blocks = [_block(t, " ".join(x.strip() for x in s)) for t, s in ctx]
        sf = [(t, int(i)) for t, i in row["supporting_facts"]]
        gold_set = {t for t, _ in sf}
        passages = [{"title": t, "is_gold": t in gold_set} for t, _ in ctx]
        facts = [title_sents[t][i].strip() for t, i in sf if t in title_sents and i < len(title_sents[t])]
        gold_titles = [[t, i] for t, i in sf]
        qtype = row.get("type", "general")
        if suite == "2wikimultihopqa":
            for ev in row.get("evidences", []) or []:
                if len(ev) >= 3:
                    gold_triples.append({"subject": str(ev[0]), "relation": str(ev[1]), "object": str(ev[2])})
            hops = len(gold_triples) or 2
        else:
            hops = 2
            meta["level"] = row.get("level")
    answer = str(row["answer"]).strip()
    meta.update(
        {
            "source_file": source_file,
            "source_sha256": source_sha256,
            "hipporag_commit": hipporag_commit,
            "official_metric": OFFICIAL_METRIC,
            "source_doc_id": sid,
            "file_order_index": index,
            "passages": passages,
            "gold_evidence": gold_titles,
            "retrieval_corpus_file": corpus_file,
            "retrieval_corpus_sha256": corpus_sha256,
            "setting": "HippoRAG2 1000-question subset; per-question context = official distractor/candidate passages",
        }
    )
    return {
        "suite": suite,
        "sample_id": str(sid),
        "context_text": "\n\n".join(blocks),
        "query": row["question"],
        "ground_truth": answer,
        "ground_truth_aliases": [answer] + [a for a in aliases if a != answer],
        "context_length_tokens": 0,
        "needle_depth_pct": -1.0,
        "hop_count": hops,
        "hf_dataset_id": "",
        "hf_split": "",
        "metadata": meta,
        "supporting_facts": facts,
        "gold_triples": gold_triples,
        "question_type": qtype,
    }


def build_suite(
    suite: str, repo_root: Path, hipporag_commit: str, n: int = N_TOTAL, offset: int = 0
) -> tuple[list[dict], dict]:
    d = _hippo_dir(repo_root)
    src, corp = d / f"{suite}.json", d / f"{suite}_corpus.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    ssha, csha = _sha256(src), _sha256(corp)
    rel = lambda p: repo_rel(p, repo_root)  # noqa: E731
    rows = [
        convert_row(suite, r, i, rel(src), ssha, hipporag_commit, rel(corp), csha)
        for i, r in enumerate(data[offset : offset + n], start=offset)
    ]
    selection = (
        f"first {n} in file order (0-{n - 1}); no split assigned (see data/splits/plan07_dev_test.json)"
        if offset == 0
        else f"slice [{offset}:{offset + len(rows)}) in file order"
    )
    prov = {
        "suite": suite,
        "source_file": rel(src),
        "source_sha256": ssha,
        "corpus_file": rel(corp),
        "corpus_sha256": csha,
        "hipporag_commit": hipporag_commit,
        "n_rows": len(rows),
        "n_source_rows": len(data),
        "selection": selection,
        "official_metric": OFFICIAL_METRIC,
    }
    return rows, prov


def _ws(t: str) -> str:
    return " ".join(str(t).split())


def gold_passages(suite: str, row: dict[str, Any]) -> list[tuple[str, str]]:
    """(title, text) of the gold passages of a raw HippoRAG-2 row, text as in the shared corpus."""
    if suite == "musique":
        return [(p["title"], p["paragraph_text"]) for p in row["paragraphs"] if p.get("is_supporting")]
    gold = {t for t, _ in row["supporting_facts"]}
    return [(t, " ".join(x.strip() for x in s)) for t, s in row["context"] if t in gold]


def build_corpus_suite(
    suite: str,
    repo_root: Path,
    rows: list[dict],
    raw: list[dict],
    out_dir: Path,
    token_counter,
    corpus_jsonl: Path | None = None,
    corpus_info: dict | None = None,
) -> tuple[list[dict], dict, list]:
    """Write the shared corpus once and return (<suite>_corpus rows, corpus info, unmatched gold passages)."""
    index: dict[tuple[str, str], str] = {}
    by_title: dict[str, list[str]] = {}
    if corpus_jsonl is None:
        src = _hippo_dir(repo_root) / f"{suite}_corpus.json"
        corpus = json.loads(src.read_text(encoding="utf-8"))
        cdir = out_dir / "corpora"
        guard_write(cdir)
        cdir.mkdir(parents=True, exist_ok=True)
        cpath = cdir / f"{suite}_corpus.jsonl"
        lines, n_tok = [], 0
        for i, p in enumerate(corpus):
            pid = f"{suite}-{i}"
            lines.append(json.dumps({"id": pid, "title": p["title"], "text": p["text"]}, ensure_ascii=False))
            index.setdefault((p["title"], _ws(p["text"])), pid)
            by_title.setdefault(p["title"], []).append(pid)
            n_tok += token_counter(p["title"] + "\n" + p["text"])
        with open(cpath, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        info = {
            "corpus_file": repo_rel(cpath, repo_root),
            "sha256": _sha256(cpath),
            "n_passages": len(corpus),
            "n_tokens": n_tok,
        }
    else:
        cpath = Path(corpus_jsonl)
        n_passages, n_tok = 0, 0
        with open(cpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                p = json.loads(line)
                pid = p["id"]
                index.setdefault((p["title"], _ws(p["text"])), pid)
                by_title.setdefault(p["title"], []).append(pid)
                n_passages += 1
                if corpus_info is None:
                    n_tok += token_counter(p["title"] + "\n" + p["text"])
        if corpus_info is not None:
            info = dict(corpus_info)
        else:
            try:
                rel_c = repo_rel(cpath, repo_root)
            except ValueError:
                rel_c = cpath.as_posix()
            info = {
                "corpus_file": rel_c,
                "sha256": _sha256(cpath),
                "n_passages": n_passages,
                "n_tokens": n_tok,
            }
    out, unmatched = [], []
    for r, rr in zip(rows, raw):
        ids = []
        for t, x in gold_passages(suite, rr):
            pid = index.get((t, _ws(x)))
            if pid is None and len(by_title.get(t, [])) == 1:  # sentence-split artefacts: unique-title fallback
                pid = by_title[t][0]
            if pid is None:
                unmatched.append((r["sample_id"], t))
            else:
                ids.append(pid)
        c = json.loads(json.dumps(r))
        c["suite"] = f"{suite}_corpus"
        c["context_text"] = ""
        c["context_length_tokens"] = 0
        c["metadata"]["context_ref"] = dict(info)
        c["metadata"]["gold_passage_ids"] = ids
        c["metadata"]["setting"] = "HippoRAG2 shared-corpus retrieval; no per-question context"
        out.append(c)
    return out, info, unmatched


_CORPUS_INDEX_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


from src.core.paths import external_path, guard_write, repo_rel, resolve_repo_rel  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _hippo_dir(repo_root: Path) -> Path:
    """HippoRAG dataset dir: follows DENTATE_EXTERNAL_ROOT when repo_root is the default checkout; an explicit
    other repo_root keeps its own external/ tree."""
    if Path(repo_root).resolve() == _REPO_ROOT:
        return external_path("HippoRAG", "reproduce", "dataset")
    return Path(repo_root) / "external/HippoRAG/reproduce/dataset"



def _load_corpus_passage_lookup(corpus_file: str | Path) -> dict[str, Any] | None:
    p = Path(corpus_file)
    if not p.is_absolute():
        p = resolve_repo_rel(p)
    if not p.exists():
        return None
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    if key not in _CORPUS_INDEX_CACHE:
        passages: list[tuple[str, str, str]] = []
        by_id: dict[str, tuple[int, str, str]] = {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                pid = str(obj["id"])
                title = str(obj.get("title", ""))
                text = str(obj["text"])
                unit = f"{title}\n{text}" if title else text
                idx = len(passages)
                passages.append((pid, title, unit))
                by_id[pid] = (idx, title, unit)
        _CORPUS_INDEX_CACHE[key] = {
            "passages": passages,
            "by_id": by_id,
            "dentate_chunk_pids": None,
        }
    return _CORPUS_INDEX_CACHE[key]


def _dentate_chunk_passage_ids(cinfo: dict[str, Any]) -> list[str]:
    """Map Dentate's ``sorted(retr.passage_info)`` chunk indices -> corpus passage IDs."""
    cached = cinfo.get("dentate_chunk_pids")
    if cached is not None:
        return cached
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester
    from src.ingestion.span_relation_models import MockSpanRelationAdapter

    ing = NeuralSpanRelationIngester(
        adapter=MockSpanRelationAdapter(device="cpu"),
        chunk_size_words=150,
        chunk_overlap_words=30,
    )
    chunk_pids: list[str] = []
    for pid, _title, unit in cinfo["passages"]:
        for _s, _e, c_text in ing.chunk_text(unit):
            if c_text.strip():
                chunk_pids.append(pid)
    cinfo["dentate_chunk_pids"] = chunk_pids
    return chunk_pids


def packed_corpus_passage_ids(
    corpus_file: str | Path | None,
    md: dict[str, Any],
    *,
    arm_id: str | None = None,
) -> set[str] | None:
    """Convert an arm's packed positions / retrieved chunks into corpus passage IDs."""
    raw_pids = md.get("packed_passage_ids")
    if raw_pids is None:
        raw_pids = md.get("retrieved_passage_ids")
    if raw_pids is not None:
        return {str(x).strip() for x in raw_pids}

    cinfo = _load_corpus_passage_lookup(corpus_file) if corpus_file else None
    if cinfo is None:
        return None
    passages: list[tuple[str, str, str]] = cinfo["passages"]
    rs = str(md.get("retrieval_source") or "")
    arm = str(arm_id or md.get("arm_id") or "")

    if (
        (rs == "full_context" and not md.get("truncated") and not md.get("truncated_by_design"))
        or (rs == "window_head_tail" and not md.get("truncated_by_design") and not md.get("truncated"))
    ):
        return {pid for pid, _title, _unit in passages}

    pos_raw = md.get("packed_positions")
    if (rs.startswith("dentate_") or rs == "oracle_gold") and md.get("retrieved_chunks") is not None:
        # plan09 A.1 (d): arm-local positions index the arm's own passage_info, not the mock-chunker rebuild below;
        # fall through to the normalised-text match on the packed chunks.
        pos_raw = None
    if pos_raw is not None and not (rs in {"full_context", "window_head_tail"} and not pos_raw):
        if arm == "dentate" or rs == "dentate_wavefront_yen":
            chunk_pids = _dentate_chunk_passage_ids(cinfo)
            return {chunk_pids[int(pos)] for pos in pos_raw if 0 <= int(pos) < len(chunk_pids)}
        return {passages[int(pos)][0] for pos in pos_raw if 0 <= int(pos) < len(passages)}

    if md.get("retrieved_chunks") is not None:
        from src.evaluation.metrics import normalize_ws_lower

        raw_chunks = list(md.get("retrieved_chunks") or [])
        if not raw_chunks and rs in {"full_context", "window_head_tail"}:
            return None
        norm_chunks = [normalize_ws_lower(c) for c in raw_chunks if normalize_ws_lower(c)]
        if not norm_chunks:
            return set()
        matched: set[str] = set()
        for pid, title, unit in passages:
            nu = normalize_ws_lower(unit)
            nt = normalize_ws_lower(title)
            for nc in norm_chunks:
                nc_stripped = re.sub(r"^\s*\[([^\]]+)\]\s*", r"\1 ", nc).strip()
                if nc == nu or nc_stripped == nu or nc in nu or (nt and nc.startswith(nt) and nu in nc):
                    matched.add(pid)
                    break
        return matched

    return None


def gold_presence_multihop(
    sample: Any,
    md: dict[str, Any],
    facts_triples_fn: Any,
    *,
    arm_id: str | None = None,
) -> tuple[bool | None, bool | None]:
    """Return ``(any_gold, all_gold)`` for multihop (``gold_passage_ids`` on corpus suites, facts/triples fallback)."""
    if isinstance(sample, dict):
        meta = dict(sample.get("metadata") or {})
        facts = list(sample.get("supporting_facts") or [])
        triples = list(sample.get("gold_triples") or [])
    else:
        meta = dict(getattr(sample, "metadata", None) or {})
        facts = list(getattr(sample, "supporting_facts", None) or [])
        triples = list(getattr(sample, "gold_triples", None) or [])
    gold_pids = [str(x).strip() for x in (meta.get("gold_passage_ids") or []) if str(x).strip()]
    if gold_pids:
        cref = meta.get("context_ref") or {}
        cfile = cref.get("corpus_file") if isinstance(cref, dict) else None
        packed_pids = packed_corpus_passage_ids(cfile, md, arm_id=arm_id)
        if packed_pids is not None:
            hits = [gid in packed_pids for gid in gold_pids]
            return any(hits), all(hits)
        fallback_recall = md.get("golden_recall_at_b")
        if fallback_recall is not None:
            rec = float(fallback_recall)
            return rec > 0.0, rec >= 1.0 - 1e-9
        return None, None
    return facts_triples_fn(facts, triples)
