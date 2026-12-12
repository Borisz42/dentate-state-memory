"""Plan07 LongMemEval suites (S = long-context, oracle = sanity check).

Source: github.com/xiaowu0162/LongMemEval @ 9e0b455f, data xiaowu0162/longmemeval-cleaned @ 98d7416c.

Metric: the official judge (evaluate_qa.py, GPT-4o, yes/no prompt) is NOT available here. Primary metric is exact
match after answer normalisation. The official repo applies NO string normalisation anywhere (evaluate_qa.py is purely
LLM-judged), so the SQuAD/HotpotQA-style normalisation is used (lower -> strip punctuation -> drop a/an/the ->
whitespace fix), identical to multihop.normalize_answer.
Abstention (evaluate_qa.get_anscheck_prompt(abstention=True), selected by '_abs' in question_id): the official
criterion is that the model correctly identifies the question as unanswerable (information incomplete, or other
information given but not the asked one). Offline this is approximated by a phrase list; an abstention question
scores 1 iff the prediction abstains. For answerable questions an abstention never matches the gold under EM.
Caveat: single-session-preference gold is a rubric, so EM is ~0 by construction for that type.

History rendering follows src/generation/run_generation.py::prepare_prompt for retriever "orig-session" with
history_format "nl": sessions stably sorted by date string, each
"\\n### Session {i}:\\nSession Date: {date}\\nSession Content:\\n{sess}\\n"
with sess = "\\n\\n{role}: {content}" per turn.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path
from typing import Any

from src.core.paths import REPO_ROOT, data_path, repo_rel

OFFICIAL_METRIC = "EM + official normalisation; official LLM judge (GPT-4o) not available"
LME_COMMIT = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
HF_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
TYPE_ORDER = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
)

_ABSTAIN_PATTERNS = [
    r"\bnot (?:enough|sufficient) information\b",
    r"\binsufficient information\b",
    r"\binformation is incomplete\b",
    r"\bno information\b",
    r"\bunanswerable\b",
    r"\bcannot be answered\b",
    r"\bcan ?not answer\b",
    r"\bcan't answer\b",
    r"\bnot mentioned\b",
    r"\bnever mentioned\b",
    r"\bwasn't mentioned\b",
    r"\bwas not mentioned\b",
    r"\bdid not (?:mention|say|specify|provide|discuss)\b",
    r"\bdidn't (?:mention|say|specify|provide|discuss)\b",
    r"\bno (?:record|mention|data)\b",
    r"\bnot (?:specified|provided|stated|available)\b",
    r"\b(?:do not|don't|doesn't|does not) (?:have|know|contain)\b",
    r"\bunable to (?:determine|find|answer)\b",
    r"\bcannot (?:determine|find|be determined)\b",
    r"\bcan't (?:determine|find)\b",
    r"\bnot clear\b",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    punc = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in punc)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_abstention_id(question_id: str) -> bool:
    return "_abs" in str(question_id)  # same test as evaluate_qa.py


# The shared Reader contract (src/core/reasoning_schemas.py) asks for the bare answer "unknown" when the evidence does
# not contain the answer; that whole answer is an abstention (plan08 S7, EXP-47: before this, correct "unknown"
# abstentions on `_abs` questions scored 0 for every arm). Only the whole normalised answer counts, so a substantive
# answer that contains the word (e.g. "an unknown caller") is not an abstention.
_ABSTAIN_WHOLE = frozenset({"unknown"})


def is_abstention_prediction(prediction: str) -> bool:
    return normalize_answer(prediction) in _ABSTAIN_WHOLE or bool(_ABSTAIN_RE.search(str(prediction)))


def score_longmemeval(prediction: str, sample: Any) -> dict[str, float]:
    """Return {"em": 0/1, "abstained": 0/1}. `sample` is a BenchmarkSample or a dict."""
    if isinstance(sample, dict):
        get = lambda k, d=None: sample.get(k, d)  # noqa: E731
    else:
        get = lambda k, d=None: getattr(sample, k, d)  # noqa: E731
    meta = get("metadata", {}) or {}
    qid = str(meta.get("question_id", get("sample_id", "")))
    abstained = is_abstention_prediction(prediction)
    if is_abstention_id(qid):
        return {"em": 1.0 if abstained else 0.0, "abstained": 1.0 if abstained else 0.0}
    golds = [get("ground_truth", "")] + list(get("ground_truth_aliases", []) or [])
    golds = list(dict.fromkeys(str(g) for g in golds if str(g).strip())) or [""]
    p = normalize_answer(prediction)
    return {"em": 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0, "abstained": 1.0 if abstained else 0.0}


def render_history(entry: dict[str, Any]) -> str:
    """Full-history 'nl' rendering (run_generation.py::prepare_prompt, orig-session, useronly=False)."""
    chunks = list(zip(entry["haystack_dates"], entry["haystack_sessions"]))
    chunks.sort(key=lambda x: x[0])  # stable, as in the official code
    out = ""
    for i, (date, sess) in enumerate(chunks):
        s = "".join("\n\n{}: {}".format(t["role"], t["content"].strip()) for t in sess)
        out += "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(i + 1, date, s)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def convert_row(suite: str, entry: dict[str, Any], index: int, source_file: str, source_sha256: str) -> dict[str, Any]:
    qid = entry["question_id"]
    facts = []
    for sess in entry["haystack_sessions"]:
        for t in sess:
            if t.get("has_answer"):
                facts.append("{}: {}".format(t["role"], t["content"].strip()))
    answer = str(entry["answer"]).strip()
    return {
        "suite": suite,
        "sample_id": str(qid),
        "context_text": render_history(entry),
        "query": entry["question"],
        "ground_truth": answer,
        "ground_truth_aliases": [answer],
        "context_length_tokens": 0,
        "needle_depth_pct": -1.0,
        "hop_count": 1,
        "hf_dataset_id": "",
        "hf_split": "",
        "supporting_facts": facts,
        "gold_triples": [],
        "question_type": entry["question_type"],
        "metadata": {
            "question_id": qid,
            "answer_session_ids": list(entry.get("answer_session_ids", [])),
            "haystack_session_ids": list(entry["haystack_session_ids"]),
            "n_haystack_sessions": len(entry["haystack_sessions"]),
            "question_date": entry.get("question_date", ""),
            "is_abstention": is_abstention_id(qid),
            "revision": HF_REVISION,
            "longmemeval_commit": LME_COMMIT,
            "official_metric": OFFICIAL_METRIC,
            "source_file": source_file,
            "source_sha256": source_sha256,
            "source_doc_id": qid,
            "file_order_index": index,
            "history_format": "orig-session, nl, full history, sorted by session date",
        },
    }


def stratified_order(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin over TYPE_ORDER, preserving file order within a type."""
    by: dict[str, list] = {t: [] for t in TYPE_ORDER}
    for e in entries:
        by.setdefault(e["question_type"], []).append(e)
    queues = list(by.values())
    out, i = [], 0
    while any(i < len(q) for q in queues):
        out += [q[i] for q in queues if i < len(q)]
        i += 1
    return out


def build_suite(suite: str, repo_root: Path, n: int | None = None) -> tuple[list[dict], dict]:
    fname = "longmemeval_s_cleaned.json" if suite == "longmemeval_s" else "longmemeval_oracle.json"
    src = (data_path("raw", "longmemeval") if Path(repo_root).resolve() == REPO_ROOT else repo_root / "data/raw/longmemeval") / fname
    data = json.loads(src.read_text(encoding="utf-8"))
    sha = _sha256(src)
    rel = repo_rel(src, repo_root)
    if suite == "longmemeval_oracle":
        data = stratified_order(data)[: (n or 25)]
    rows = [convert_row(suite, e, i, rel, sha) for i, e in enumerate(data)]
    prov = {
        "suite": suite,
        "source_file": rel,
        "source_sha256": sha,
        "revision": HF_REVISION,
        "longmemeval_commit": LME_COMMIT,
        "n_rows": len(rows),
        "official_metric": OFFICIAL_METRIC,
        "selection": "all 500 in file order"
        if suite == "longmemeval_s"
        else "first 25 of a round-robin type-stratified order (sanity check only)",
    }
    return rows, prov


def extract_gold_targets(sample: Any) -> tuple[list[str], list[str]]:
    """Return ``(has_answer_turns, answer_session_ids)`` for LongMemEval, empty on abstention rows."""
    if isinstance(sample, dict):
        sid = str(sample.get("sample_id", ""))
        facts = list(sample.get("supporting_facts") or [])
        meta = dict(sample.get("metadata") or {})
    else:
        sid = str(getattr(sample, "sample_id", ""))
        facts = list(getattr(sample, "supporting_facts", None) or [])
        meta = dict(getattr(sample, "metadata", None) or {})
    if meta.get("is_abstention") or is_abstention_id(sid):
        return [], []
    turn_facts = [str(x).strip() for x in facts if str(x).strip()]
    if not turn_facts and meta.get("haystack_sessions"):
        for sess in meta["haystack_sessions"]:
            for turn in sess or []:
                if turn.get("has_answer") and str(turn.get("content", "")).strip():
                    turn_facts.append(f"{turn['role']}: {str(turn['content']).strip()}")
    answer_sids = [str(x).strip() for x in (meta.get("answer_session_ids") or []) if str(x).strip()]
    return turn_facts, answer_sids


from src.evaluation.lme_dates import (
    _PREFIXED_SESSION_HEADER_RE,
    _SESSION_HEADER_RE,
    chunk_session_dates,
    date_for_span,
    format_question_line,
    has_structured_timestamps,
    prefix_session_date,
    sample_haystack_dates,
    sample_question_date,
    session_char_ranges,
    session_ranges_for_sample,
)


def gold_presence_longmemeval(
    sample: Any,
    md: dict[str, Any],
    packed_spans: list[tuple[int, int]] | None,
    fallback_recall: float | None = None,
) -> tuple[bool | None, bool | None]:
    """Return ``(any_gold, all_gold)`` for LongMemEval at session/turn span level."""
    from src.evaluation.metrics import NormalizedTextIndex, merge_char_spans, span_in_union

    turn_facts, answer_sids = extract_gold_targets(sample)
    if not turn_facts and not answer_sids:
        return None, None
    if packed_spans is None:
        if fallback_recall is not None:
            rec = float(fallback_recall)
            return rec > 0.0, rec >= 1.0 - 1e-9
        return None, None

    if isinstance(sample, dict):
        ctx = str(sample.get("context_text") or "")
        meta = dict(sample.get("metadata") or {})
    else:
        ctx = str(getattr(sample, "context_text", "") or "")
        meta = dict(getattr(sample, "metadata", None) or {})
    raw = ctx.strip()
    if not raw:
        return None, None

    union = merge_char_spans(raw, packed_spans)
    ranges = session_char_ranges(raw)
    dates = meta.get("haystack_dates")
    sessions = meta.get("haystack_sessions")
    hsids = meta.get("haystack_session_ids")

    # If full haystack metadata is present, map answer_session_ids directly to their date-sorted session ranges.
    if (
        answer_sids
        and isinstance(dates, list)
        and isinstance(sessions, list)
        and isinstance(hsids, list)
        and len(dates) == len(sessions) == len(hsids) == len(ranges)
    ):
        sorted_meta = sorted(zip(dates, hsids, sessions), key=lambda x: x[0])
        sid_to_entry = {str(sid).strip(): (rng, sess) for rng, (_d, sid, sess) in zip(ranges, sorted_meta)}
        any_cov = False
        all_cov = True
        for asid in dict.fromkeys(answer_sids):
            entry = sid_to_entry.get(asid)
            if entry is None:
                all_cov = False
                continue
            (s_start, s_end, _, _), sess = entry
            sess_text = raw[s_start:s_end]
            sess_index = NormalizedTextIndex(sess_text)
            lead_ws = len(sess_text) - len(sess_text.lstrip())
            has_turns = [f"{t['role']}: {str(t.get('content', '')).strip()}" for t in (sess or []) if t.get("has_answer")]
            if has_turns:
                cursor: dict[str, int] = {}
                for tf in has_turns:
                    local_span = sess_index.find_span(tf, cursor)
                    global_span = (s_start + lead_ws + local_span[0], s_start + lead_ws + local_span[1]) if local_span else None
                    cov = span_in_union(global_span, union)
                    any_cov = any_cov or cov
                    all_cov = all_cov and cov
            else:
                cov = span_in_union((s_start, s_end), union)
                any_cov = any_cov or cov
                all_cov = all_cov and cov
        return any_cov, all_cov

    if not turn_facts:
        return None, None

    index = NormalizedTextIndex(raw)
    cursor = {}
    located = [index.find_span(tf, cursor) for tf in turn_facts]
    turn_covs = [span_in_union(sp, union) for sp in located]
    any_cov = any(turn_covs)
    all_located = all(sp is not None for sp in located)
    all_cov = all_located and all(turn_covs)
    if ranges and answer_sids:
        matched_sessions: set[int] = set()
        for sp in located:
            if sp is None:
                continue
            for idx_r, (s_start, s_end, _, _) in enumerate(ranges):
                if s_start <= sp[0] and sp[1] <= s_end:
                    matched_sessions.add(idx_r)
                    break
        all_cov = all_cov and (len(matched_sessions) >= len(set(answer_sids)))
    return any_cov, all_cov
