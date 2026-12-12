"""Official BABILong suites (plan07 S3 / EXP-35, findings R1/R2/R4, guard G12).

* Release suites (qa1/qa2/qa3 at 8k..128k, qa1 scaling 4k..1M) are read unchanged from HF
  ``RMT-team/babilong`` at a pinned revision (first N samples of each file, file order).
* qa15/qa16 exist in the release only at 0k. They are generated with the official generator
  (github.com/booydar/babilong, ``babilong/babilong_utils.py`` classes ``TaskDataset``,
  ``SentenceSampler``, ``NoiseInjectionDataset``, used exactly as ``data/create_tasks.py`` does),
  with these adaptations (all recorded in the provenance json):
    - the RNG is seeded (create_tasks.py is unseeded);
    - the PG19 test haystack is read from the 100 official PG19 test files
      (``storage.googleapis.com/deepmind-gutenberg/test/*.txt``, sorted, as the HF ``pg19`` script
      does) because ``datasets`` >= 4 cannot run the dataset script;
    - tokenizer: tiktoken ``gpt2`` BPE (identical vocabulary/merges to the HF ``gpt2`` tokenizer the
      generator uses) behind a tiny adapter, with HF's ``clean_up_tokenization`` applied on decode.
* Metric: ``compare_answers`` / ``TASK_LABELS`` vendored verbatim from babilong/metrics.py.
Rows carry no split field (the split script owns it); ``metadata.source_doc_id`` is unique per row.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from typing import Any
from src.core.paths import data_path, external_path, guard_write

REPO_ROOT = Path(__file__).resolve().parents[3]
BABILONG_DIR = external_path("babilong")
BABILONG_URL = "https://github.com/booydar/babilong"
HF_REPO = "RMT-team/babilong"
HF_REVISION = "ee0d588794c7ac098062ee0d247c733d62e94fe2"
RAW_DIR = data_path("raw", "babilong")
DEFAULT_SEED = 42
# bAbI split holding the released data: create_tasks.py line 44 reads `_train.txt`, but every released
# qa1/qa2/qa3 row matches a story of the `_test.txt` file (125/125 each) and none of the train file
# (see annotate_release_rows).
BABI_SPLIT = "test"
OFFICIAL_METRIC = "babilong.metrics.compare_answers(target, output, question, TASK_LABELS[task])"

LENGTH_LABELS = ["0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M", "10M"]
LENGTH_TOKENS = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000, 512000, 1_000_000, 10_000_000]
HOPS = {"qa1": 1, "qa2": 2, "qa3": 3}

# suite -> (task, [length configs], samples per length)
RELEASE_SUITES = {
    "babilong_qa1": ("qa1", ["8k", "16k", "32k", "64k", "128k"], 25),
    "babilong_qa2": ("qa2", ["8k", "16k", "32k", "64k", "128k"], 25),
    "babilong_qa3": ("qa3", ["8k", "16k", "32k", "64k", "128k"], 25),
    "babilong_qa1_scaling": ("qa1", ["4k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M"], 40),
}
# Descriptive 10M scale test (plan07 S5 "10M decision"): first N samples of the official 10M file, streamed.
# NOT in data/splits/plan07_dev_test.json; never used for tuning (retrieval-only, n = 5).
SUITE_10M = "babilong_qa1_10m"
N_10M = 5
GENERATED_SUITES = {
    "babilong_qa15": ("qa15", "qa15_basic-deduction", ["8k", "16k", "32k", "64k", "128k"], 25),
    "babilong_qa16": ("qa16", "qa16_basic-induction", ["8k", "16k", "32k", "64k", "128k"], 25),
}

# --------------------------------------------------------------------------------------
# Official metric: verbatim copy of babilong/metrics.py (github.com/booydar/babilong;
# commit recorded in provenance files).
# --------------------------------------------------------------------------------------
TASK_LABELS = {
    "qa1": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa2": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa3": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa4": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa5": ["Bill", "Fred", "Jeff", "Mary", "apple", "football", "milk"],
    "qa6": ["no", "yes"],
    "qa7": ["none", "one", "three", "two"],
    "qa8": ["apple", "football", "milk", "nothing"],
    "qa9": ["no", "yes"],
    "qa10": ["maybe", "no", "yes"],
    "qa11": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa12": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa13": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa14": ["bedroom", "cinema", "kitchen", "office", "park", "school"],
    "qa15": ["cat", "mouse", "sheep", "wolf"],
    "qa16": ["gray", "green", "white", "yellow"],
    "qa17": ["no", "yes"],
    "qa18": ["no", "yes"],
    "qa19": ["e,e", "e,n", "e,s", "n,e", "n,n", "n,w", "s,e", "s,s", "s,w", "w,n", "w,s", "w,w"],
    "qa20": ["bedroom", "bored", "garden", "hungry", "kitchen", "thirsty", "tired"],
}


def preprocess_output(output):
    output = output.lower()
    # take only the first sentence from output
    output = output.split(".")[0]
    # filter responses when model tries to generate examples
    output = output.split("<context>")[0]
    output = output.split("<example>")[0]
    output = output.split("Question")[0]
    return output


def compare_answers(target, output, question, task_labels):
    output = preprocess_output(output)
    target = target.lower()
    task_labels = {label.lower() for label in task_labels}

    # extract labels that were mentioned in the question
    labels_in_question = {label for label in task_labels if label in question.lower()}
    # extract labels that were mentioned in the model output
    labels_in_output = {label for label in task_labels if label in output}
    # filter labels in the output to exclude mentioned in the question
    # mentions in questions are never targets
    labels_in_output = labels_in_output - labels_in_question

    # check if the target is the only prediction
    if "," in target and len(target) > 3:
        # if target contains multiple subtargets in qa8
        subtargets = target.split(",")
        num_subtargets = len(subtargets)
        if all([t in labels_in_output for t in subtargets]) and len(labels_in_output) == num_subtargets:
            return True
    else:
        if target in labels_in_output and len(labels_in_output) == 1:
            return True

    return False


def _lemma_forms(label: str) -> set[str]:
    """Return ``label`` and its regular English singular/plural inflections."""
    w = label.lower().strip()
    forms = {w}
    if not w or not w.isalpha():
        return forms
    if len(w) > 1 and w.endswith("y") and w[-2] not in "aeiou":
        forms.add(w[:-1] + "ies")
    if w.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(w + "es")
    else:
        forms.add(w + "s")
    if len(w) > 3 and w.endswith("ies"):
        forms.add(w[:-3] + "y")
    elif len(w) > 3 and w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh")):
        forms.add(w[:-2])
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        forms.add(w[:-1])
    return forms


def _has_lemma(label: str, text: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text) is not None for form in _lemma_forms(label))


def compare_answers_lemma(target, output, question, task_labels):
    """Plural/singular-tolerant whole-word variant of ``compare_answers``."""
    output = preprocess_output(output)
    target = target.lower()
    q_lower = question.lower()
    task_labels = {label.lower() for label in task_labels}

    labels_in_question = {label for label in task_labels if _has_lemma(label, q_lower)}
    labels_in_output = {label for label in task_labels if _has_lemma(label, output)} - labels_in_question

    def _matched_in_output(t: str) -> bool:
        t_forms = _lemma_forms(t)
        return any(bool(t_forms & _lemma_forms(lbl)) for lbl in labels_in_output)

    if "," in target and len(target) > 3:
        subtargets = target.split(",")
        return all(_matched_in_output(t) for t in subtargets) and len(labels_in_output) == len(subtargets)
    return _matched_in_output(target) and len(labels_in_output) == 1


def _babilong_fields(sample: Any) -> tuple[str, str, str]:
    if isinstance(sample, dict):
        get = sample.get
    else:

        def get(k, d=None):
            return getattr(sample, k, d)

    meta = get("metadata", {}) or {}
    task = meta.get("babilong_task") or get("question_type")
    return get("ground_truth"), get("query") or "", task


def score_babilong(prediction: str, sample: Any) -> float:
    """Official BABILong score (1.0 / 0.0) of one prediction against a sample dict/BenchmarkSample."""
    target, query, task = _babilong_fields(sample)
    return 1.0 if compare_answers(target, prediction or "", query, TASK_LABELS[task]) else 0.0


def score_babilong_lemma(prediction: str, sample: Any) -> float:
    """Plural/singular-tolerant whole-word BABILong score (1.0 / 0.0) for ``scores_all['babilong_lemma']``."""
    target, query, task = _babilong_fields(sample)
    return 1.0 if compare_answers_lemma(target, prediction or "", query, TASK_LABELS[task]) else 0.0


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generator_commit() -> str:
    r = subprocess.run(
        ["git", "-C", str(BABILONG_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return r.stdout.strip()


def _count_tokens(text: str) -> int:
    from src.evaluation.budget import TokenBudgeter

    return TokenBudgeter.count_tokens(text)


# --------------------------------------------------------------------------------------
# Release rows
# --------------------------------------------------------------------------------------
def release_path(task: str, length: str, raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / "release" / "data" / task / f"{length}.json"


def download_release(task: str, length: str, raw_dir: Path = RAW_DIR) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            HF_REPO,
            f"data/{task}/{length}.json",
            repo_type="dataset",
            revision=HF_REVISION,
            local_dir=str(Path(raw_dir) / "release"),
        )
    )


def convert_release_row(
    raw: dict, suite: str, task: str, length: str, index: int, count_tokens=None, commit: str = HF_REVISION
) -> dict:
    """One RMT-team/babilong row ({input, question, target}) -> BenchmarkSample dict."""
    count_tokens = count_tokens or _count_tokens
    sid = f"{suite}_{task}_{length}_{index:03d}"
    return {
        "suite": suite,
        "sample_id": sid,
        "context_text": raw["input"],
        "query": raw["question"],
        "ground_truth": raw["target"],
        "ground_truth_aliases": [],
        "context_length_tokens": count_tokens(raw["input"]),
        "needle_depth_pct": -1.0,
        "hop_count": HOPS.get(task, 1),
        "hf_dataset_id": HF_REPO,
        "hf_split": "",
        "metadata": {
            "babilong_task": task,
            "length_config": length,
            "target_length_tokens": LENGTH_TOKENS[LENGTH_LABELS.index(length)],
            "index_in_file": index,
            "origin": "release",
            "revision": commit,
            "seed": None,
            "official_metric": OFFICIAL_METRIC,
            "task_labels": TASK_LABELS[task],
            "source_doc_id": sid,
            "token_count_scope": "context_text (TokenBudgeter cl100k_base; release lengths are gpt2 tokens)",
        },
        "supporting_facts": [],  # not provided by the release (input/question/target only)
        "gold_triples": [],
        "question_type": task,
    }


# --------------------------------------------------------------------------------------
# Gold-evidence recovery for release rows (evaluation-only annotation from the official bAbI source)
# --------------------------------------------------------------------------------------
BABI_TASK_NAMES = {
    "qa1": "qa1_single-supporting-fact",
    "qa2": "qa2_two-supporting-facts",
    "qa3": "qa3_three-supporting-facts",
}


def parse_babi_questions(path: Path) -> list[dict]:
    """One entry per question (as TaskDataset slices them): facts = all non-question lines of the story
    before the question, in order; refs = the official supporting line ids."""
    out, story, story_idx = [], [], -1
    for line in Path(path).read_text().split("\n"):
        if not line.strip():
            continue
        num_s, text = line.split(" ", 1)
        num = int(num_s)
        if num == 1:
            story, story_idx = [], story_idx + 1
        if "	" in text:
            q, ans, refs = text.split("	")
            ids = [int(x) for x in refs.split()]
            by_id = {n: t for n, t in story}
            out.append(
                {
                    "story_index": story_idx,
                    "question_line": num,
                    "question": q,
                    "answer": ans,
                    "facts": [t for _, t in story],
                    "support": [by_id[i] for i in ids if i in by_id],
                }
            )
        else:
            story.append((num, text))
    return out


def match_babi_story(context: str, question: str, answer: str, cands: list[dict], _pos_cache: dict | None = None):
    """Return (status, entry). A candidate matches when question+answer are equal and all its facts occur in
    the context in order; the candidate(s) with the most facts win (subset stories are rejected).
    status: 'unique' (all winners textually identical in facts/support), 'ambiguous', 'none'."""
    def first_after(sent: str, start: int) -> int:
        return context.find(sent, start)

    winners, best = [], -1
    for c in cands:
        if c["question"] != question or c["answer"] != answer:
            continue
        if len(c["facts"]) < best:
            continue
        pos, ok = 0, True
        for f in c["facts"]:
            i = first_after(f, pos)
            if i < 0:
                ok = False
                break
            pos = i + len(f)
        if not ok:
            continue
        if len(c["facts"]) > best:
            winners, best = [], len(c["facts"])
        winners.append(c)
    if not winners:
        return "none", None
    sig = {(tuple(w["facts"]), tuple(w["support"])) for w in winners}
    return ("unique" if len(sig) == 1 else "ambiguous"), winners[0]


_BABI_PARSED_CACHE: dict[tuple[str, int, int], list[dict]] = {}


def _cached_babi_questions(path: Path) -> list[dict]:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _BABI_PARSED_CACHE:
        _BABI_PARSED_CACHE[key] = parse_babi_questions(path)
    return _BABI_PARSED_CACHE[key]


def annotate_release_rows(rows: list[dict], task: str, split: str = "train", raw_dir: Path = RAW_DIR) -> dict:
    """Fill supporting_facts / metadata.inserted_facts / metadata.babi_story_ref in place. Returns match stats."""
    path = babi_task_path(BABI_TASK_NAMES[task], split, raw_dir)
    cands = _cached_babi_questions(path)
    by_q: dict = {}
    for c in cands:
        by_q.setdefault((c["question"], c["answer"]), []).append(c)
    stats = {"n": len(rows), "unique": 0, "ambiguous": 0, "none": 0, "bAbI_file": path.name}
    for r in rows:
        st, c = match_babi_story(
            r["context_text"], r["query"], r["ground_truth"], by_q.get((r["query"], r["ground_truth"]), [])
        )
        stats[st] += 1
        if st == "unique":
            r["supporting_facts"] = list(c["support"])
            r["metadata"]["inserted_facts"] = list(c["facts"])
            r["metadata"]["babi_story_ref"] = {
                "file": path.name,
                "split": split,
                "story_index": c["story_index"],
                "question_line": c["question_line"],
            }
        else:
            r["metadata"]["babi_story_ref"] = None
    stats["match_rate"] = round(stats["unique"] / max(1, len(rows)), 4)
    return stats


def resolve_release_supporting_facts(
    sample: Any,
    *,
    raw_dir: Path | None = None,
    split: str = BABI_SPLIT,
) -> list[str]:
    """Return supporting_facts for a BABILong sample, computing release bAbI annotations at load/scoring time."""
    if raw_dir is None:
        raw_dir = RAW_DIR
    if isinstance(sample, dict):
        existing = sample.get("supporting_facts") or []
        meta = sample.get("metadata") or {}
        ctx, query, gt = sample.get("context_text", ""), sample.get("query", ""), sample.get("ground_truth", "")
    else:
        existing = getattr(sample, "supporting_facts", None) or []
        meta = getattr(sample, "metadata", None) or {}
        ctx = getattr(sample, "context_text", "")
        query = getattr(sample, "query", "")
        gt = getattr(sample, "ground_truth", "")
    facts = [str(x) for x in existing if str(x).strip()]
    if facts:
        return facts
    task = meta.get("babilong_task")
    if task not in BABI_TASK_NAMES or meta.get("origin") == "generator":
        return []
    path = babi_task_path(BABI_TASK_NAMES[task], split, raw_dir)
    if not path.exists():
        return []
    row = {
        "context_text": ctx,
        "query": query,
        "ground_truth": gt,
        "supporting_facts": [],
        "metadata": dict(meta),
    }
    annotate_release_rows([row], task, split, raw_dir)
    return [str(x) for x in row["supporting_facts"] if str(x).strip()]


# --------------------------------------------------------------------------------------
# Official generator, driven as data/create_tasks.py does
# --------------------------------------------------------------------------------------
class Gpt2Adapter:
    """Minimal HF-tokenizer interface used by babilong_utils, backed by tiktoken gpt2 BPE."""

    _CLEAN = [
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ,", ","),
        (" ' ", "'"),
        (" n't", "n't"),
        (" 'm", "'m"),
        (" 's", "'s"),
        (" 've", "'ve"),
        (" 're", "'re"),
    ]

    def __init__(self) -> None:
        import tiktoken

        self._enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._enc.encode_ordinary(text)

    def __call__(self, text, add_special_tokens: bool = False) -> dict:
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        return {"input_ids": [self.encode(t) for t in text]}

    def decode(self, tokens) -> str:
        out = self._enc.decode([int(t) for t in tokens])
        for a, b in self._CLEAN:  # transformers.PreTrainedTokenizerBase.clean_up_tokenization
            out = out.replace(a, b)
        return out


def _load_official_utils():
    import pandas as pd

    # official code is pinned to pandas 2.2 (object-dtype strings, None for missing); keep that semantics on pandas 3
    try:
        pd.set_option("future.infer_string", False)
    except Exception:
        pass
    spec = importlib.util.spec_from_file_location(
        "babilong_official_utils", BABILONG_DIR / "babilong" / "babilong_utils.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_pg19_test(raw_dir: Path = RAW_DIR) -> list[dict]:
    """PG19 test split as ``load_dataset('pg19')['test']`` yields it: sorted files, ``text`` field."""
    base = Path(raw_dir) / "pg19"
    names = sorted((base / "test_files.txt").read_text().split())
    return [{"text": (base / n).read_text(encoding="utf-8")} for n in names]


def babi_task_path(task_name: str, split: str = "train", raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / "babi" / "tasks_1-20_v1-2" / "en-10k" / f"{task_name}_{split}.txt"


def generate_raw(
    task_name: str,
    length: str,
    n: int,
    seed: int,
    raw_dir: Path = RAW_DIR,
    _cache: dict | None = None,
    babi_split: str = BABI_SPLIT,
    offset: int = 0,
) -> list[dict]:
    """create_tasks.py's per-(task, length) body. Returns dicts with input/question/target plus
    facts / references (inserted bAbI sentences) / fact_positions."""
    import numpy as np

    U = _load_official_utils()
    tok = Gpt2Adapter()
    message_length = LENGTH_TOKENS[LENGTH_LABELS.index(length)] - 300  # "take prompt length into account"
    noise_dataset = (_cache or {}).get("pg19") or load_pg19_test(raw_dir)
    task_path = babi_task_path(task_name, babi_split, raw_dir)
    task_dataset = (
        U.TaskDataset(str(task_path), max_n_facts=message_length // 8)
        if message_length > 0
        else U.TaskDataset(str(task_path))
    )
    sampler = U.SentenceSampler(noise_dataset, tokenizer=tok, shuffle=True, random_seed=seed)
    ds = U.NoiseInjectionDataset(
        task_dataset=task_dataset, noise_sampler=sampler, tokenizer=tok, sample_size=message_length, random_seed=seed
    )
    inds = list(range(len(ds)))
    np.random.RandomState(seed).shuffle(inds)
    out = []
    for i in inds[offset : offset + n]:
        s = ds[i]
        out.append(
            {
                "input": tok.decode(s["input_tokens"]).strip(),
                "question": s["question"],
                "target": tok.decode(s["target_tokens"]),
                "facts": [str(x) for x in s["facts"]],
                "references": [str(x) for x in s["references"]],
                "fact_positions": [int(x) for x in s["fact_positions"]],
                "task_sample_index": int(i),
            }
        )
    return out


def convert_generated_row(
    raw: dict, suite: str, task: str, length: str, index: int, seed: int, count_tokens=None, commit: str | None = None
) -> dict:
    count_tokens = count_tokens or _count_tokens
    sid = f"{suite}_{task}_{length}_{index:03d}"
    return {
        "suite": suite,
        "sample_id": sid,
        "context_text": raw["input"],
        "query": raw["question"],
        "ground_truth": raw["target"],
        "ground_truth_aliases": [],
        "context_length_tokens": count_tokens(raw["input"]),
        "needle_depth_pct": -1.0,
        "hop_count": HOPS.get(task, 1),
        "hf_dataset_id": "",
        "hf_split": "",
        "metadata": {
            "babilong_task": task,
            "length_config": length,
            "target_length_tokens": LENGTH_TOKENS[LENGTH_LABELS.index(length)],
            "index_in_file": index,
            "origin": "official_generator",
            "revision": commit or generator_commit(),
            "seed": seed,
            "official_metric": OFFICIAL_METRIC,
            "task_labels": TASK_LABELS[task],
            "inserted_facts": raw.get("facts", []),
            "fact_positions": raw.get("fact_positions", []),
            "babi_task_sample_index": raw.get("task_sample_index"),
            "source_doc_id": sid,
            "token_count_scope": "context_text (TokenBudgeter cl100k_base; generator lengths are gpt2 tokens)",
        },
        "supporting_facts": list(
            raw.get("references", [])
        ),  # bAbI supporting facts (all inserted: metadata.inserted_facts)
        "gold_triples": [],
        "question_type": task,
    }


def gen_seed(base_seed: int, task: str, length: str) -> int:
    return base_seed + 1000 * int(task[2:]) + LENGTH_LABELS.index(length)


# --------------------------------------------------------------------------------------
# Suite builders
# --------------------------------------------------------------------------------------
def _write(rows: list[dict], prov: dict, suite: str, lengths: list[str], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    guard_write(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"{suite}.jsonl"
    with open(jl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    means, counts = {}, {}
    for L in lengths:
        ls = [r["context_length_tokens"] for r in rows if r["metadata"]["length_config"] == L]
        means[L] = round(sum(ls) / max(1, len(ls)), 1)
        counts[L] = len(ls)
    prov.update(
        {
            "suite": suite,
            "lengths": lengths,
            "n_total": len(rows),
            "n_by_length": counts,
            "official_metric": OFFICIAL_METRIC,
            "sha256_jsonl": _sha256(jl),
            "mean_tokens_by_length": means,
            "tokens_counted_with": "TokenBudgeter.count_tokens (tiktoken cl100k_base) on context_text",
        }
    )
    with open(out_dir / f"{suite}.provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    return prov


def build_release_suite(
    suite: str,
    raw_dir: Path = RAW_DIR,
    out_dir: Path | None = None,
    offset: int = 0,
    n: int | None = None,
) -> dict:
    task, lengths, default_n = RELEASE_SUITES[suite]
    n_take = default_n if n is None else n
    out_dir = out_dir or data_path("plan07_benchmarks")
    rows, files = [], {}
    for L in lengths:
        p = release_path(task, L, raw_dir)
        if not p.exists():
            p = download_release(task, L, raw_dir)
        files[f"data/{task}/{L}.json"] = _sha256(p)
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for i, raw in enumerate(data[offset : offset + n_take], start=offset):
            rows.append(convert_release_row(raw, suite, task, L, i))
        del data
    babi_stats = annotate_release_rows(rows, task, BABI_SPLIT, raw_dir)
    selection = (
        "first n samples of each file, file order"
        if offset == 0 and n is None
        else f"samples [{offset}:{offset + n_take}) of each file, file order"
    )
    prov = {
        "source": f"huggingface.co/datasets/{HF_REPO}",
        "revision": HF_REVISION,
        "origin": "release",
        "task": task,
        "configs": lengths,
        "n_per_length": n_take,
        "selection": selection,
        "source_file_sha256": files,
        "task_labels": TASK_LABELS[task],
        "metric_source": f"{BABILONG_URL} babilong/metrics.py (vendored verbatim)",
        "evaluation_commit": generator_commit(),
        "gold_evidence_match": babi_stats,
    }
    if offset != 0:
        prov["offset"] = offset
    return _write(rows, prov, suite, lengths, out_dir)


def build_generated_suite(
    suite: str,
    seed: int = DEFAULT_SEED,
    raw_dir: Path = RAW_DIR,
    out_dir: Path | None = None,
    lengths: list[str] | None = None,
    n: int | None = None,
    start_index: int = 0,
) -> dict:
    task, task_name, default_lengths, default_n = GENERATED_SUITES[suite]
    lengths = lengths or default_lengths
    n = n or default_n
    out_dir = out_dir or data_path("plan07_benchmarks")
    commit = generator_commit()
    cache = {"pg19": load_pg19_test(raw_dir)}
    rows, seeds = [], {}
    for L in lengths:
        s = gen_seed(seed, task, L)
        seeds[L] = s
        for i, raw in enumerate(generate_raw(task_name, L, n, s, raw_dir, cache), start=start_index):
            rows.append(convert_generated_row(raw, suite, task, L, i, s, commit=commit))
    pg = Path(raw_dir) / "pg19"
    prov = {
        "source": f"{BABILONG_URL} (official generator, babilong/babilong_utils.py + data/create_tasks.py logic)",
        "generator_commit": commit,
        "origin": "official_generator",
        "task": task,
        "bAbI_task_file": f"{task_name}_{BABI_SPLIT}.txt (en-10k)",
        "bAbI_split_note": "official create_tasks.py line 44 reads _train.txt, but the released data matches "
        "_test.txt (125/125 stories for qa1-3, 0/250 for qa2/qa3 vs train); _test used to reproduce the release",
        "bAbI_zip": "external/babilong/data/tasks_1-20_v1-2.zip",
        "configs": lengths,
        "n_per_length": n,
        "seed_base": seed,
        "seeds_by_length": seeds,
        "task_labels": TASK_LABELS[task],
        "haystack": "PG19 test split (100 books), storage.googleapis.com/deepmind-gutenberg/test, sorted file order",
        "pg19_test_files_sha256": _sha256(pg / "test_files.txt"),
        "adaptations": [
            "seeded RNG (create_tasks.py is unseeded)",
            "PG19 read from the official GCS test files",
            "tokenizer tiktoken gpt2 BPE (same vocab/merges as HF gpt2) + HF clean_up_tokenization on decode",
            "n=first n of the shuffled sample indices, per create_tasks.py",
        ],
        "metric_source": f"{BABILONG_URL} babilong/metrics.py (vendored verbatim)",
    }
    return _write(rows, prov, suite, lengths, out_dir)


# --------------------------------------------------------------------------------------
# babilong_qa1_10m: streamed release file (~4 GB, JSON array of {input, question, target}, ~40 MB per sample)
# --------------------------------------------------------------------------------------
_OUT_OF_STRING = re.compile(r'["{}\[\]]')
_IN_STRING = re.compile(r'["\\]')


def iter_json_array(path: Path | str, limit: int | None = None, chunk_chars: int = 1 << 22):
    """Yield the elements (JSON objects) of a top-level JSON array one at a time, reading ``chunk_chars`` at a time.

    Memory is bounded by one element plus one chunk, never the file; nothing further is read once ``limit`` elements
    were yielded. Elements must be objects (the release layout). No third-party parser is needed."""
    n = 0
    with open(path, encoding="utf-8") as f:
        buf, i, start = "", 0, 0  # buf: unconsumed text; i: scan position; start: object start in buf
        depth, in_str, skip_next, started = 0, False, False, False
        while limit is None or n < limit:
            chunk = f.read(chunk_chars)
            if not chunk:
                break
            buf += chunk
            while True:
                if depth == 0:
                    while i < len(buf) and buf[i] in " \t\r\n,":
                        i += 1
                    if i >= len(buf):
                        break
                    c = buf[i]
                    if not started:
                        if c != "[":
                            raise ValueError(f"{path}: not a JSON array (starts with {c!r})")
                        started = True
                        i += 1
                    elif c == "]":
                        return
                    elif c == "{":
                        start, depth, i = i, 1, i + 1
                    else:
                        raise ValueError(f"{path}: array element is not an object (at {c!r})")
                    continue
                if skip_next:
                    if i >= len(buf):
                        break
                    skip_next, i = False, i + 1
                    continue
                m = (_IN_STRING if in_str else _OUT_OF_STRING).search(buf, i)
                if m is None:
                    i = len(buf)
                    break
                ch, i = m.group(), m.end()
                if in_str:
                    if ch == "\\":
                        skip_next = True
                    else:
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch in "{[":
                    depth += 1
                else:
                    depth -= 1
                    if depth == 0:
                        obj = json.loads(buf[start:i])
                        buf, i = buf[i:], 0
                        yield obj
                        n += 1
                        if limit is not None and n >= limit:
                            return
        if depth != 0 or not started:
            raise ValueError(f"{path}: truncated JSON array (incomplete element or no array)")


def count_tokens_chunked(text: str, chunk_chars: int = 1 << 20, count=None) -> int:
    """cl100k token count of a very long text in bounded memory: the text is cut into ~``chunk_chars`` pieces, each
    cut placed before a space so the pre-tokenizer sees the same word boundaries (the count can differ from a single
    pass by a handful of tokens at most at the cuts; recorded in the provenance)."""
    count = count or _count_tokens
    if len(text) <= chunk_chars:
        return count(text)
    total, pos, n = 0, 0, len(text)
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            cut = text.rfind(" ", pos + chunk_chars // 2, end)
            end = cut if cut > pos else end
        total += count(text[pos:end])
        pos = end
    return total


def build_10m_suite(
    raw_dir: Path = RAW_DIR,
    out_dir: Path | None = None,
    n: int = N_10M,
    path: Path | None = None,
    count_tokens=None,
    annotate: bool = True,
    check_sha: bool = True,
) -> dict:
    """``babilong_qa1_10m``: the first ``n`` samples of ``data/qa1/10M.json`` (file order, no cleaning), streamed.

    Same row schema as ``babilong_qa1_scaling`` (``convert_release_row``); token counts via
    :func:`count_tokens_chunked`. Raises if the file is missing or a huggingface ``.incomplete`` marker exists."""
    suite, task, length = SUITE_10M, "qa1", "10M"
    out_dir = Path(out_dir) if out_dir else data_path("plan07_benchmarks")
    p = Path(path) if path else release_path(task, length, raw_dir)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (download data/{task}/{length}.json from {HF_REPO} @ {HF_REVISION})")
    if path is None:
        inc = list((Path(raw_dir) / "release" / ".cache" / "huggingface" / "download").rglob("10M.json*.incomplete"))
        if inc:
            raise RuntimeError(f"download still in progress: {inc[0]}")
    count_tokens = count_tokens or count_tokens_chunked
    rows = [
        convert_release_row(raw, suite, task, length, i, count_tokens=count_tokens)
        for i, raw in enumerate(iter_json_array(p, limit=n))
    ]
    if len(rows) < n:
        raise ValueError(f"{p} holds only {len(rows)} samples (< {n})")
    babi_stats = annotate_release_rows(rows, task, BABI_SPLIT, raw_dir) if annotate else None
    file_sha = _sha256(p)
    prov = {
        "source": f"huggingface.co/datasets/{HF_REPO}",
        "revision": HF_REVISION,
        "origin": "release",
        "task": task,
        "configs": [length],
        "n_per_length": n,
        "selection": "first n samples of the file, file order (streamed; the file is never loaded whole), no cleaning",
        "source_file_sha256": {f"data/{task}/{length}.json": file_sha},
        "source_file_bytes": p.stat().st_size,
        "task_labels": TASK_LABELS[task],
        "metric_source": f"{BABILONG_URL} babilong/metrics.py (vendored verbatim)",
        "evaluation_commit": generator_commit(),
        "gold_evidence_match": babi_stats,
        "token_count_method": "count_tokens_chunked: cl100k_base on ~1M-char pieces cut before a space "
        "(memory-bounded; may differ from a single-pass count by a few tokens)",
        "split_membership": "OUTSIDE data/splits/plan07_dev_test.json (no dev/test assignment); descriptive 10M scale "
        "test (retrieval-only, n = 5, plan07 S5 10M decision); never used for tuning or selection",
    }
    hf_dl = Path(raw_dir) / "release" / ".cache" / "huggingface" / "download"
    hf_meta = hf_dl / "data" / task / f"{length}.json.metadata"
    if hf_meta.exists():
        parts = hf_meta.read_text().split()
        if len(parts) >= 2:
            prov["hf_download_etag"] = parts[1]
            if check_sha and len(parts[1]) == 64 and parts[1] != file_sha:
                raise ValueError(f"sha256 of {p} ({file_sha}) differs from the HF etag {parts[1]}: partial download?")
    return _write(rows, prov, suite, [length], out_dir)
