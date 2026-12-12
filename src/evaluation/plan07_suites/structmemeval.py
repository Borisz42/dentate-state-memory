"""plan09 step 1.16 / S.7: StructMemEval loader, scorer and dev/test split (measurement only, G22).

Source: github.com/yandex-research/StructMemEval (arXiv 2602.11243, Apache-2.0, licence checked in EXP-51), cloned
read-only to ``external/StructMemEval`` (not tracked in git; the clone commit is recorded in
``docs/baselines/structmemeval_loader.md`` and in every row's metadata when known).

Suites (one per plan category) and the source directories they read (``benchmark/data/<dir>``):

    structmemeval_tree    tree_based/{big_bench,small_bench}              22 cases, many queries each, 250 msgs
    structmemeval_state   state_machine_location/{big_bench,small_bench}  56 cases, 1 query each, 18-58 msgs
    structmemeval_ledger  accounting                                      15 cases, 1 query each, 50 msgs
    (recommendations/ is out of scope.)

A *case* is one JSON file; its key is ``<dir>/<bench>/<case_id>`` (``<dir>/<case_id>`` for accounting) because case ids
repeat between big_bench and small_bench. A *sample* is one (case, query): context_text is the rendered conversation
(all sessions, in file order, with session ids; the data carries no timestamps, so no dates are rendered), query is the
question, ground_truth the first reference answer, ground_truth_aliases all reference answers.

Layer-3 gold mapping (documentation only; no Dentate scoring here, that is step 2.1 / E-L3):

    category        suite                  Layer-3 metric   gold used at Layer 3
    --------------  ---------------------  ---------------  -----------------------------------------------------
    State Tracking  structmemeval_state    r_cur            reference answer at query time (the current location /
                                                            state value; the single query asks for the value now)
    Ledgers/Counts  structmemeval_ledger   ledger_EM        reference settlement (any of the listed alternatives),
                                                            compared as a set of (payer, payee, amount) transactions
    Tree Structures structmemeval_tree     closure_F1       reference answer as the closure / structure gold
                                                            (relation yes/no plus the path or members in its text)

The mapping is also stored per row as ``metadata["layer3_metric"]``.

Scoring: ``score_structmemeval`` returns {"em", "contains"} (+ "settlement_set_match" for ledgers). ``em`` is the primary
metric: SQuAD-style normalised exact match against any reference answer; for ledgers, em is 1 when the predicted set of
transactions equals one reference set (amounts within 0.01). ``contains`` is 1 when a normalised reference is a token
substring of the normalised prediction. ``judge_payload`` builds the (question, reference, prediction) record for the
G24 judge; this module never calls a judge.

Split: by case, stratified per category, seeded 20261123, floor(n/2) dev and the rest test (accounting: 7 / 8); written once
by ``make_split`` to ``data/splits/plan09_structmemeval_split.json`` (refuses to overwrite) with a content sha256.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from src.core.paths import external_path
from src.evaluation.plan07_suites.longmemeval import normalize_answer

SEED = 20261123
SPLIT_NAME = "plan09_structmemeval_split.json"
CLONE_URL = "https://github.com/yandex-research/StructMemEval"

# suite -> (category, source dir, bench subdirs ("" = files directly in the dir), Layer-3 metric)
STRUCTMEMEVAL_SUITES: dict[str, dict[str, Any]] = {
    "structmemeval_tree": {
        "category": "tree", "dir": "tree_based", "benches": ("big_bench", "small_bench"), "layer3_metric": "closure_F1",
    },
    "structmemeval_state": {
        "category": "state", "dir": "state_machine_location", "benches": ("big_bench", "small_bench"),
        "layer3_metric": "r_cur",
    },
    "structmemeval_ledger": {
        "category": "ledger", "dir": "accounting", "benches": ("",), "layer3_metric": "ledger_EM",
    },
}
for _s in STRUCTMEMEVAL_SUITES.values():
    _s["metric"] = "em"
    _s["row"] = "W1" if _s["category"] != "state" else "W3"


def is_structmemeval_suite(name: str) -> bool:
    return name in STRUCTMEMEVAL_SUITES


def data_root(root: Path | None = None) -> Path:
    return Path(root) if root is not None else external_path("StructMemEval", "benchmark", "data")


def clone_commit(root: Path | None = None) -> str:
    """HEAD commit of the clone read from .git (no subprocess); '' when unavailable."""
    base = data_root(root).parents[1] / ".git"
    try:
        head = (base / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1]
            f = base / ref
            if f.exists():
                return f.read_text(encoding="utf-8").strip()
            for line in (base / "packed-refs").read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0]
            return ""
        return head
    except OSError:
        return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def case_key(suite: str, bench: str, case_id: str) -> str:
    d = STRUCTMEMEVAL_SUITES[suite]["dir"]
    return f"{d}/{bench}/{case_id}" if bench else f"{d}/{case_id}"


def list_case_files(suite: str, root: Path | None = None) -> list[tuple[str, Path]]:
    """(bench, path) for every case file of the suite, in sorted (deterministic) order."""
    spec = STRUCTMEMEVAL_SUITES[suite]
    base = data_root(root) / spec["dir"]
    out: list[tuple[str, Path]] = []
    for bench in spec["benches"]:
        d = base / bench if bench else base
        out += [(bench, p) for p in sorted(d.glob("*.json"))]
    return out


def render_sessions(case: dict[str, Any]) -> str:
    out = []
    for i, sess in enumerate(case["sessions"], 1):
        body = "".join("\n\n{}: {}".format(m["role"], str(m["content"]).strip()) for m in sess["messages"])
        out.append("\n### Session {} ({}):\nSession Content:\n{}\n".format(i, sess.get("session_id", i), body))
    return "".join(out)


def _aliases(ref: Any) -> list[str]:
    items = ref if isinstance(ref, list) else [ref]
    out = [str(r["text"] if isinstance(r, dict) else r).strip() for r in items]
    return list(dict.fromkeys(a for a in out if a))


def convert_case(
    suite: str, bench: str, case: dict[str, Any], index: int, source_file: str, source_sha256: str, commit: str = ""
) -> list[dict[str, Any]]:
    spec = STRUCTMEMEVAL_SUITES[suite]
    ck = case_key(suite, bench, case["case_id"])
    ctx = render_sessions(case)
    n_msgs = sum(len(s["messages"]) for s in case["sessions"])
    rows = []
    for qi, q in enumerate(case["queries"]):
        aliases = _aliases(q["reference_answer"])
        rows.append(
            {
                "suite": suite,
                "sample_id": f"{ck}#q{qi}",
                "context_text": ctx,
                "query": q["question"],
                "ground_truth": aliases[0] if aliases else "",
                "ground_truth_aliases": aliases,
                "context_length_tokens": 0,
                "needle_depth_pct": -1.0,
                "hop_count": 1,
                "hf_dataset_id": "",
                "hf_split": "",
                "supporting_facts": [],
                "gold_triples": [],
                "question_type": spec["category"],
                "metadata": {
                    "category": spec["category"],
                    "case_id": case["case_id"],
                    "case_key": ck,
                    "bench": bench,
                    "query_index": qi,
                    "n_queries": len(case["queries"]),
                    "n_sessions": len(case["sessions"]),
                    "n_messages": n_msgs,
                    "session_ids": [s.get("session_id", "") for s in case["sessions"]],
                    "layer3_metric": spec["layer3_metric"],
                    "source_file": source_file,
                    "source_sha256": source_sha256,
                    "file_order_index": index,
                    "structmemeval_commit": commit,
                    "official_metric": "normalised EM / contains; official LLM judge via G24 hook",
                },
            }
        )
    return rows


def build_suite(suite: str, root: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if suite not in STRUCTMEMEVAL_SUITES:
        raise KeyError(f"Unknown StructMemEval suite {suite!r}")
    commit = clone_commit(root)
    rows: list[dict[str, Any]] = []
    for i, (bench, p) in enumerate(list_case_files(suite, root)):
        case = json.loads(p.read_text(encoding="utf-8"))
        rows += convert_case(suite, bench, case, i, p.name, _sha256_file(p), commit)
    prov = {
        "suite": suite,
        "source": CLONE_URL,
        "structmemeval_commit": commit,
        "n_cases": len({r["metadata"]["case_key"] for r in rows}),
        "n_rows": len(rows),
        "selection": "all cases, all queries, sorted file order",
    }
    return rows, prov


def write_suite_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


# --------------------------------------------------------------------------------------------------------- scoring

_PAYS_RE = re.compile(r"\[?([A-Z][\w'-]*)\]?\s+pays\s+\[?(-?\d+(?:[.,]\d+)?)\]?\s*(?:[A-Za-z€$]{0,3})\s*to\s+\[?([A-Z][\w'-]*)\]?")
_ARROW_RE = re.compile(r"([A-Z][\w'-]*)\s*(?:->|→)\s*([A-Z][\w'-]*)\s*[:=]?\s*(-?\d+(?:[.,]\d+)?)")


def parse_transactions(text: str) -> list[tuple[str, str, float]]:
    """Transactions as sorted (payer, payee, amount) from 'A -> B : 12.5 EUR' or 'A pays 12.5 to B' text."""
    out = [(a.lower(), b.lower(), float(x.replace(",", "."))) for a, b, x in _ARROW_RE.findall(text)]
    out += [(a.lower(), b.lower(), float(x.replace(",", "."))) for a, x, b in _PAYS_RE.findall(text)]
    return sorted(set(out))


def _same_settlement(a: list[tuple[str, str, float]], b: list[tuple[str, str, float]], tol: float = 0.01) -> bool:
    if not a or len(a) != len(b):
        return False
    return all(x[0] == y[0] and x[1] == y[1] and abs(x[2] - y[2]) <= tol + 1e-9 for x, y in zip(a, b))


def _get(sample: Any, key: str, default: Any = None) -> Any:
    return sample.get(key, default) if isinstance(sample, dict) else getattr(sample, key, default)


def score_structmemeval(prediction: str, sample: Any) -> dict[str, float]:
    golds = [_get(sample, "ground_truth", "")] + list(_get(sample, "ground_truth_aliases", []) or [])
    golds = list(dict.fromkeys(str(g) for g in golds if str(g).strip())) or [""]
    p = normalize_answer(prediction)
    em = 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0
    contains = 1.0 if any(normalize_answer(g) and f" {normalize_answer(g)} " in f" {p} " for g in golds) else 0.0
    out = {"em": em, "contains": max(em, contains)}
    if (_get(sample, "metadata", {}) or {}).get("category") == "ledger":
        pt = parse_transactions(str(prediction))
        sm = 1.0 if any(_same_settlement(pt, parse_transactions(g)) for g in golds) else 0.0
        out["settlement_set_match"] = sm
        out["em"] = max(em, sm)
        out["contains"] = max(out["contains"], sm)
    return out


def judge_payload(prediction: str, sample: Any) -> dict[str, Any]:
    """Hook for the G24 judge: the record a judge call needs. No call is made here."""
    return {
        "suite": _get(sample, "suite", ""),
        "sample_id": _get(sample, "sample_id", ""),
        "question": _get(sample, "query", ""),
        "reference_answers": list(_get(sample, "ground_truth_aliases", []) or [_get(sample, "ground_truth", "")]),
        "prediction": str(prediction),
    }


# ----------------------------------------------------------------------------------------------------------- split


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def split_cases(case_keys: dict[str, list[str]], seed: int = SEED) -> dict[str, dict[str, list[str]]]:
    """Per category: sort keys, seeded shuffle, first floor(n/2) dev, rest test. Deterministic and disjoint."""
    out: dict[str, dict[str, list[str]]] = {}
    for cat in sorted(case_keys):
        keys = sorted(set(case_keys[cat]))
        random.Random(f"{seed}:{cat}").shuffle(keys)
        n_dev = len(keys) // 2
        out[cat] = {"dev": sorted(keys[:n_dev]), "test": sorted(keys[n_dev:])}
    return out


def split_content_sha256(doc: dict[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def make_split(root: Path | None, out_path: Path) -> dict[str, Any]:
    """Write the split ONCE (refuses to overwrite, no force). Returns the document."""
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; the split is decided before any run and never rewritten")
    keys: dict[str, list[str]] = {}
    for suite, spec in STRUCTMEMEVAL_SUITES.items():
        keys[spec["category"]] = [
            case_key(suite, b, json.loads(p.read_text(encoding="utf-8"))["case_id"]) for b, p in list_case_files(suite, root)
        ]
    doc = {
        "name": "plan09_structmemeval_split",
        "seed": SEED,
        "unit": "case (one JSON file), stratified per category, floor(n/2) dev, rest test",
        "structmemeval_commit": clone_commit(root),
        "counts": {c: {"n_cases": len(v), "dev": len(split_cases(keys)[c]["dev"]), "test": len(split_cases(keys)[c]["test"])}
                   for c, v in keys.items()},
        "categories": split_cases(keys),
    }
    doc["content_sha256"] = split_content_sha256(doc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return doc


def load_split(path: Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if split_content_sha256(doc) != doc.get("content_sha256"):
        raise ValueError(f"{path}: content_sha256 mismatch (split was edited)")
    return doc


def split_sample_ids(rows: list[dict[str, Any]], doc: dict[str, Any], part: str) -> list[str]:
    """sample_ids of ``rows`` whose case is in the dev/test part of the split."""
    if part not in ("dev", "test"):
        raise ValueError(part)
    keep = {k for c in doc["categories"].values() for k in c[part]}
    return [r["sample_id"] for r in rows if r["metadata"]["case_key"] in keep]


# ------------------------------------------------------------------------------------- dev serving, category scores
# plan09 step 3.7 prerequisites (S.7, extra row): the registry serves the suites; dev scenarios only (G16).

SPLIT_DOC_PATH_PARTS = ("splits", SPLIT_NAME)


def default_split_path() -> Path:
    from src.core.paths import data_path

    return data_path(*SPLIT_DOC_PATH_PARTS)


def category_of(suite: str) -> str:
    return STRUCTMEMEVAL_SUITES[suite]["category"]


def dev_case_keys(doc: dict[str, Any], category: str | None = None) -> set[str]:
    cats = doc["categories"] if category is None else {category: doc["categories"][category]}
    return {k for c in cats.values() for k in c["dev"]}


def dev_sample_ids_for_suite(suite: str, rows: list[dict[str, Any]], doc: dict[str, Any] | None = None) -> list[str]:
    """sample_ids (file order) of ``rows`` whose case is a dev scenario of the suite's category. Test cases are never
    returned. ``doc`` defaults to the verified split file (content_sha256 checked by ``load_split``)."""
    doc = doc if doc is not None else load_split(default_split_path())
    keep = dev_case_keys(doc, category_of(suite))
    return [r["sample_id"] for r in rows if r["metadata"]["case_key"] in keep]


def selected_dev_ids(
    suite: str, items: list[tuple[str, int | None]], rows: list[dict[str, Any]], doc: dict[str, Any] | None = None
) -> list[str]:
    """Counterpart of ``scripts/ingest_all.selected_ids`` for the extra row: the ``dev:N`` items give the first N
    dev sample ids in file order (N None = all); ``dev_ext`` items add nothing; a ``test`` item is refused (test
    scenarios are opened only at plan09 step 4.2)."""
    ids = dev_sample_ids_for_suite(suite, rows, doc)
    out: list[str] = []
    seen: set[str] = set()
    for which, n in items:
        if which == "dev_ext":
            continue
        if which != "dev":
            raise ValueError(f"{suite}: only dev scenarios can be selected before plan09 step 4.2 (got {which!r})")
        for sid in ids if n is None else ids[:n]:
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out


def load_suite_rows(suite: str, path: Path | None = None) -> list[dict[str, Any]]:
    """All rows of the suite jsonl (``data/plan07_benchmarks/<suite>.jsonl``, written by build_structmemeval.py)."""
    from src.core.paths import data_path

    p = Path(path) if path is not None else data_path("plan07_benchmarks", f"{suite}.jsonl")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_dev_rows(suite: str, doc: dict[str, Any] | None = None, path: Path | None = None) -> list[dict[str, Any]]:
    """Dev rows of the suite (split by scenario, hashed split file); test rows are filtered out before return."""
    rows = load_suite_rows(suite, path)
    keep = set(dev_sample_ids_for_suite(suite, rows, doc))
    return [r for r in rows if r["sample_id"] in keep]


def score_by_category(scored: list[tuple[Any, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Mean of every metric per category (tree / state / ledger) over ``(sample, score_structmemeval(...))`` pairs,
    plus ``n``. Categories are read from the sample metadata (else from the suite name)."""
    acc: dict[str, list[dict[str, float]]] = {}
    for sample, sc in scored:
        meta = _get(sample, "metadata", {}) or {}
        cat = meta.get("category") or (category_of(_get(sample, "suite", "")) if _get(sample, "suite", "") in STRUCTMEMEVAL_SUITES else "")
        acc.setdefault(str(cat), []).append(sc)
    out: dict[str, dict[str, float]] = {}
    for cat, lst in sorted(acc.items()):
        keys = sorted({k for s in lst for k in s})
        out[cat] = {k: sum(s.get(k, 0.0) for s in lst) / len(lst) for k in keys if all(k in s for s in lst)}
        out[cat]["n"] = float(len(lst))
    return out


# ------------------------------------------------------------------------------------------- Layer-3 gold (gold only)

_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


_NAME_STOP = {"Is", "Are", "It", "Does", "Do", "Has", "Have", "Was", "Were", "Did", "Can", "Could", "Would", "Should"}


def _tree_names(question: str) -> list[str]:
    """Person names (two or more capitalised words) in order of appearance, deduplicated; a leading question word
    ('Are Ann Lee ...') is dropped from the match."""
    names = []
    for m in _NAME_RE.finditer(question):
        words = m.group(1).split()
        while words and words[0] in _NAME_STOP:
            words = words[1:]
        if len(words) >= 2:
            names.append(" ".join(words))
    return list(dict.fromkeys(names))


def _tree_related(reference: str) -> bool:
    """True when the reference says the persons are linked: 'Yes ...', or 'No ...' that calls the (negated) claim false."""
    t = reference.strip().lower()
    if t.startswith("yes"):
        return True
    return t.startswith("no") and ("false" in t)


def layer3_gold(sample: Any) -> dict[str, Any]:
    """Layer-3 gold of one sample (documentation mapping of the module docstring made executable; no store access).

    state:  {"metric": "r_cur", "gold": reference answer}
    ledger: {"metric": "ledger_EM", "alternatives": [[(payer, payee, amount), ...], ...]}  (any one alternative is right)
    tree:   {"metric": "closure_F1", "anchor": first person, "targets": other persons named in the question,
             "related": whether the reference says they are linked}; the closure gold is {targets} when related, else {}.
    """
    cat = (_get(sample, "metadata", {}) or {}).get("category") or _get(sample, "question_type", "")
    golds = [str(g) for g in (_get(sample, "ground_truth_aliases", []) or [_get(sample, "ground_truth", "")]) if str(g).strip()]
    if cat == "state":
        return {"metric": "r_cur", "gold": golds[0] if golds else ""}
    if cat == "ledger":
        return {"metric": "ledger_EM", "alternatives": [parse_transactions(g) for g in golds]}
    if cat == "tree":
        names = _tree_names(str(_get(sample, "query", "")))
        related = _tree_related(golds[0]) if golds else False
        return {
            "metric": "closure_F1",
            "anchor": names[0] if names else "",
            "targets": names[1:],
            "related": related,
            "gold_set": names[1:] if related else [],
        }
    raise ValueError(f"unknown StructMemEval category {cat!r}")
