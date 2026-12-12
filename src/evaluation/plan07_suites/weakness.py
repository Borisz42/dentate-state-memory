"""Plan07 weakness-row suites (EXP-35): NarrativeQA (W2), InfiniteBench En.QA / En.MC (W2), LongBench v2 (W3 candidate).

Sources (pinned HF revisions, data/raw/<source>/):
  deepmind/narrativeqa            2e643e7363944af1c33a652d1c87320d0871c4e4
                                  (test split parquet, full story document.text)
  xinrongzhang2022/InfiniteBench  90f0394333616266d9fe85824ceaf505093cbaa5
                                  (longbook_qa_eng.jsonl, longbook_choice_eng.jsonl)
  THUDM/LongBench-v2              2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9  (data.json)

Metrics
  narrativeqa    primary ROUGE-L F1 (max over the 2 reference answers), secondary token F1 (SQuAD normalisation).
                 `rouge-score` is NOT installed in this environment, so ROUGE-L is vendored: it follows rouge-score's
                 default tokenizer (lowercase, non-[a-z0-9] -> space, no stemming) and its LCS F-measure
                 (P = lcs/len(pred), R = lcs/len(ref), F = 2PR/(P+R)); only the LCS DP is our own code.
                 (Official NarrativeQA = BLEU-1/4, METEOR, ROUGE-L; ROUGE-L / F1 are what the long-context
                 benchmarks InfiniteBench / HELMET / LongBench report for it.)
  infbench_en_qa token F1 with the SQuAD-style normalisation used by InfiniteBench's qa_f1_score
                 (lower, strip punctuation, drop a/an/the, whitespace fix), max over references. The InfiniteBench
                 scoring code lives in the GitHub repo, not in the pinned HF dataset repo, so it is re-implemented here
                 rather than vendored.
  infbench_en_mc / longbench_v2  exact option match (A/B/C/D). Chance = 25%.
                 The prediction is parsed to a letter by `extract_choice`; ground_truth is the gold letter.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from src.core.paths import guard_write

SUITES = ("narrativeqa", "infbench_en_qa", "infbench_en_mc", "longbench_v2")
N_PER_SUITE = 125
MAX_PER_DOC = 3
# Test-only NarrativeQA addendum (docs/plan07_test_addenda.md): the doc-grouped dev draw left n_test = 99 < 100.
NQA_ADDENDUM_MIN_TEST = 100
NQA_ADDENDUM_TAG = "plan07_nqa_test_addendum_v1"
NQA_ADDENDUM_ASSIGNMENT = "test (addendum; not in data/splits/plan07_dev_test.json)"
NQA_ADDENDUM_RULE = (
    "Continue the original selection past where it stopped: NarrativeQA test split at the pinned revision, shards "
    "in order, rows in file order, the first MAX_PER_DOC=3 questions of each document in file order "
    "(question_index_in_doc counts that document's rows in file order across shards); every document whose "
    "source_doc_id is already in narrativeqa.jsonl is skipped entirely; whole documents only; stop after the first "
    "document that brings (split test ids + addendum rows) to >= NQA_ADDENDUM_MIN_TEST=100."
)
OPTIONS = "ABCD"

REVISIONS = {
    "narrativeqa": ("deepmind/narrativeqa", "2e643e7363944af1c33a652d1c87320d0871c4e4"),
    "infbench": ("xinrongzhang2022/InfiniteBench", "90f0394333616266d9fe85824ceaf505093cbaa5"),
    "longbench_v2": ("THUDM/LongBench-v2", "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"),
}
OFFICIAL_METRIC = {
    "narrativeqa": "ROUGE-L F (max over 2 refs; vendored LCS) primary, token F1 secondary",
    "infbench_en_qa": "token F1 (InfiniteBench qa_f1 normalisation; re-implemented)",
    "infbench_en_mc": "exact option match (letter), chance 25%",
    "longbench_v2": "exact option match (letter), chance 25%",
}
CHANCE = {"infbench_en_mc": 0.25, "longbench_v2": 0.25}

# ----------------------------------------------------------------------------- metrics


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    punc = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in punc)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r)


def _rouge_tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split()


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f(pred: str, gold: str) -> float:
    pt, gt = _rouge_tokens(pred), _rouge_tokens(gold)
    if not pt or not gt:
        return 0.0
    lcs = _lcs_len(pt, gt)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(pt), lcs / len(gt)
    return 2 * p * r / (p + r)


def extract_choice(pred: str, options: list[str] | None = None) -> str | None:
    """Parse a free-form prediction to a letter A-D (or None)."""
    t = str(pred).strip()
    m = re.match(r"^[\(\[\*]*([ABCD])(?:[\)\]\.\:\*,]|\s|$)", t)
    if m:
        return m.group(1)
    m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*[\(\[\*]*([ABCD])\b", t, flags=re.I)
    if m:
        return m.group(1).upper()
    if options:
        n = normalize_answer(t)
        hits = [OPTIONS[i] for i, o in enumerate(options) if n and normalize_answer(o) == n]
        if len(hits) == 1:
            return hits[0]
    return None


def _get(sample: Any, k: str, d: Any = None) -> Any:
    return sample.get(k, d) if isinstance(sample, dict) else getattr(sample, k, d)


def score_weakness(prediction: str, sample: Any) -> dict[str, float]:
    """Score one prediction. narrativeqa -> rouge_l (primary) + f1; infbench_en_qa -> f1;
    infbench_en_mc / longbench_v2 -> em (exact letter match)."""
    suite = _get(sample, "suite")
    golds = [_get(sample, "ground_truth", "")] + list(_get(sample, "ground_truth_aliases", []) or [])
    golds = list(dict.fromkeys(str(g) for g in golds if str(g).strip())) or [""]
    if suite in ("infbench_en_mc", "longbench_v2"):
        opts = (_get(sample, "metadata", {}) or {}).get("options")
        return {"em": 1.0 if extract_choice(prediction, opts) == str(_get(sample, "ground_truth")).strip() else 0.0}
    if suite == "narrativeqa":
        return {
            "rouge_l": max(rouge_l_f(prediction, g) for g in golds),
            "f1": max(token_f1(prediction, g) for g in golds),
        }
    return {"f1": max(token_f1(prediction, g) for g in golds)}


def primary_metric(suite: str) -> str:
    return {"narrativeqa": "rouge_l", "infbench_en_qa": "f1"}.get(suite, "em")


# ----------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def select_per_doc(items: list[Any], doc_of: Callable[[Any], str], n: int, max_per_doc: int) -> list[Any]:
    """File-order selection: take at most `max_per_doc` items per document, stop after `n`."""
    seen: Counter = Counter()
    out = []
    for it in items:
        d = doc_of(it)
        if seen[d] >= max_per_doc:
            continue
        seen[d] += 1
        out.append(it)
        if len(out) >= n:
            break
    return out


def mc_query(question: str, options: list[str]) -> str:
    opts = "\n".join(f"{OPTIONS[i]}. {o}" for i, o in enumerate(options))
    return f"{question.strip()}\n\n{opts}\n\nAnswer with the letter of the correct option only."


def _base(
    suite: str,
    sid: str,
    context: str,
    query: str,
    gt: str,
    aliases: list[str],
    n_tok: int,
    hf_id: str,
    hf_split: str,
    meta: dict,
) -> dict[str, Any]:
    return {
        "suite": suite,
        "sample_id": sid,
        "context_text": context,
        "query": query,
        "ground_truth": gt,
        "ground_truth_aliases": aliases,
        "context_length_tokens": n_tok,
        "needle_depth_pct": -1.0,
        "hop_count": 1,
        "hf_dataset_id": hf_id,
        "hf_split": hf_split,
        "metadata": meta,
        "supporting_facts": [],
        "gold_triples": [],
        "question_type": meta.get("question_type", "general"),
    }


# ----------------------------------------------------------------------------- converters


def convert_narrativeqa(
    row: dict[str, Any],
    q_index: int,
    shard: str,
    shard_sha: str,
    count_tokens: Callable[[str], int],
    _cache: dict[str, int] | None = None,
) -> dict[str, Any]:
    doc = row["document"]
    answers = [a["text"].strip() for a in row["answers"]]
    text = doc["text"]
    if _cache is not None:
        if doc["id"] not in _cache:
            _cache[doc["id"]] = count_tokens(text)
        n_tok = _cache[doc["id"]]
    else:
        n_tok = count_tokens(text)
    meta = {
        "source_doc_id": doc["id"],
        "doc_kind": doc.get("kind"),
        "doc_url": doc.get("url"),
        "doc_word_count": doc.get("word_count"),
        "question_index_in_doc": q_index,
        "source_file": shard,
        "source_sha256": shard_sha,
        "official_metric": OFFICIAL_METRIC["narrativeqa"],
        "reference_answers": answers,
        "question_type": "narrative",
    }
    return _base(
        "narrativeqa",
        f"{doc['id']}:{q_index}",
        text,
        row["question"]["text"].strip(),
        answers[0],
        list(dict.fromkeys(answers)),
        n_tok,
        REVISIONS["narrativeqa"][0],
        "test",
        meta,
    )


def convert_infbench_qa(
    row: dict[str, Any],
    index: int,
    source_file: str,
    source_sha: str,
    count_tokens: Callable[[str], int],
    _cache: dict[str, int] | None = None,
) -> dict[str, Any]:
    ctx = row["context"]
    did = doc_hash(ctx)
    answers = [str(a).strip() for a in row["answer"]]
    n_tok = _tok(ctx, did, count_tokens, _cache)
    meta = {
        "source_doc_id": did,
        "file_order_index": index,
        "source_file": source_file,
        "source_sha256": source_sha,
        "official_metric": OFFICIAL_METRIC["infbench_en_qa"],
        "question_type": "narrative",
    }
    return _base(
        "infbench_en_qa",
        f"infbench_en_qa-{row['id']}",
        ctx,
        row["input"].strip(),
        answers[0],
        list(dict.fromkeys(answers)),
        n_tok,
        REVISIONS["infbench"][0],
        "longbook_qa_eng",
        meta,
    )


def _tok(ctx: str, did: str, count_tokens: Callable[[str], int], cache: dict[str, int] | None) -> int:
    if cache is None:
        return count_tokens(ctx)
    if did not in cache:
        cache[did] = count_tokens(ctx)
    return cache[did]


def convert_infbench_mc(
    row: dict[str, Any],
    index: int,
    source_file: str,
    source_sha: str,
    count_tokens: Callable[[str], int],
    _cache: dict[str, int] | None = None,
) -> dict[str, Any]:
    ctx = row["context"]
    did = doc_hash(ctx)
    options = [str(o) for o in row["options"]]
    gold_text = str(row["answer"][0])
    letter = OPTIONS[options.index(gold_text)]
    n_tok = _tok(ctx, did, count_tokens, _cache)
    meta = {
        "source_doc_id": did,
        "file_order_index": index,
        "source_file": source_file,
        "source_sha256": source_sha,
        "official_metric": OFFICIAL_METRIC["infbench_en_mc"],
        "chance": 0.25,
        "options": options,
        "gold_option_text": gold_text,
        "raw_question": row["input"].strip(),
        "question_type": "narrative",
    }
    return _base(
        "infbench_en_mc",
        f"infbench_en_mc-{row['id']}",
        ctx,
        mc_query(row["input"], options),
        letter,
        [letter],
        n_tok,
        REVISIONS["infbench"][0],
        "longbook_choice_eng",
        meta,
    )


def convert_longbench_v2(
    row: dict[str, Any],
    index: int,
    source_file: str,
    source_sha: str,
    count_tokens: Callable[[str], int],
    _cache: dict[str, int] | None = None,
) -> dict[str, Any]:
    ctx = row["context"]
    did = doc_hash(ctx)
    options = [str(row[f"choice_{c}"]) for c in OPTIONS]
    letter = str(row["answer"]).strip()
    n_tok = _tok(ctx, did, count_tokens, _cache)
    meta = {
        "source_doc_id": did,
        "file_order_index": index,
        "source_file": source_file,
        "source_sha256": source_sha,
        "official_metric": OFFICIAL_METRIC["longbench_v2"],
        "chance": 0.25,
        "options": options,
        "difficulty": row.get("difficulty"),
        "length": row.get("length"),
        "domain": row.get("domain"),
        "sub_domain": row.get("sub_domain"),
        "raw_question": row["question"].strip(),
        "question_type": row.get("domain", "general"),
    }
    return _base(
        "longbench_v2",
        str(row["_id"]),
        ctx,
        mc_query(row["question"], options),
        letter,
        [letter],
        n_tok,
        REVISIONS["longbench_v2"][0],
        "train",
        meta,
    )


# ----------------------------------------------------------------------------- stats / io


def length_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Token-length distribution of context_text (unique context per row, not de-duplicated by document)."""
    import statistics

    toks = sorted(r["context_length_tokens"] for r in rows)
    if not toks:
        return {}
    q = lambda p: toks[min(len(toks) - 1, int(p * (len(toks) - 1) + 0.5))]  # noqa: E731
    return {
        "n": len(toks),
        "min": toks[0],
        "p25": q(0.25),
        "median": statistics.median(toks),
        "p75": q(0.75),
        "p90": q(0.9),
        "max": toks[-1],
        "mean": round(statistics.mean(toks), 1),
        "frac_le_262144": round(sum(t <= 262144 for t in toks) / len(toks), 4),
        "frac_le_57344": round(sum(t <= 57344 for t in toks) / len(toks), 4),
        "frac_gt_262144": round(sum(t > 262144 for t in toks) / len(toks), 4),
        "frac_gt_57344": round(sum(t > 57344 for t in toks) / len(toks), 4),
    }


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> str:
    guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)
