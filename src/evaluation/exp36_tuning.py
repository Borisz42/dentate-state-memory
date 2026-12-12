"""plan07 S4 task 3 (EXP-36): dev-split tuning of Dense RAG and Hybrid RAG (BM25 + dense, RRF k = 60).

PRE-REGISTERED (written before any tuning run; the same text is copied into the output json / md)
------------------------------------------------------------------------------------------------
Hyper-parameters (G16: **dev split only**, ``data/splits/plan07_dev_test.json``): chunk size in {128, 256, 512} tokens
and k, per budget B in {1024, 4096, 16384} (S7: 4096 main, 1024 / 16384 the budget curve), for each arm. One chosen
``(chunk_tokens, k)`` per arm per budget (not per suite).

Selection metric ``gold_fact_recall_in_packed_context``. For a dev sample, the arm ranks the chunks, keeps the top k and
packs them with the arms' own ``pack_first_fit_exact(TokenBudgeter(B), ranking[:k])`` (rank-order first fit, exact
cl100k count, never above B; documents shown in document order). A gold supporting fact counts as *covered* when its
text (whitespace / case normalised, ``[Title]`` prefix removed) occurs verbatim in the packed context (inside one
packed passage, or across passages that are neighbours in the document). Sample recall = covered / gold facts; suite
score = mean over the suite's dev samples; the configuration's score = **macro average over suites, each suite equal
weight**. No Reader call is made (recall, not Reader accuracy: cheap, and no tuning to Reader noise).

Gold evidence per suite is ``BenchmarkSample.supporting_facts`` (RULER needles / variable-assignment lines, BABILong
supporting sentences, corpus-suite supporting paragraphs). A suite without usable gold evidence (no dev sample with a
supporting fact, or none of its facts occurs in its own source text) is excluded from the macro and listed.
The legacy ``compute_golden_recall_at_b`` (word-share >= 50% over the whole packed text) is not used for selection:
a BABILong sentence shares most of its words with every other sentence about the same person, so it cannot tell a
retrieved fact from a retrieved distractor.

Candidate k for chunk size c and budget B: every integer ``1 <= k <= k_max`` with
``k_max = (B - fixed) // (c + PASSAGE_OVERHEAD_TOKENS)`` (the packer's own constants, ``tuned_retrieval.k_max``).

Tie rule: configurations whose macro score is within 0.5 percentage points of the best are tied; among them take the
smaller chunk, then the smaller k.

Corpus suites (``*_corpus``): the chunk unit is the corpus passage (fixed); only k is tuned there. Their score does not
depend on the chunk size, but they enter the macro of every ``(c, k)`` through k, so the chosen k serves both.

Chunk size conversion: the shared chunker works in words; ``tuned_retrieval.chunk_words_for_document`` converts the
token target with each document's own words-per-token ratio (overlap 20%). The measured mean cl100k tokens per chunk is
written next to the result (dry run).

Nothing here loads or unloads a model. ``run_tuning`` needs an embedder client (cached embeddings); ``dry_run_plan``
needs none.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from src.core.embedding_query import format_embedding_query
from src.evaluation import exp35_c4 as c4
from src.evaluation.budget import PASSAGE_OVERHEAD_TOKENS, TokenBudgeter, pack_first_fit_exact
from src.evaluation.corpus_store import PLAN07_EXTRACTOR_ID, CorpusStore, corpus_ref_of
from src.evaluation.tuned_retrieval import (
    CHUNK_TOKENS_GRID,
    TUNED_ARMS,
    TUNED_SCHEMA,
    TUNING_BUDGETS,
    WORDS_PER_TOKEN,
    chunker_for,
    k_candidates,
    k_max,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "output" / "v7_runs" / "EXP-36"
OUT_JSON = "dense_hybrid_tuning.json"
OUT_MD = "dense_hybrid_tuning.md"
SELECTION_METRIC = "gold_fact_recall_in_packed_context"
TIE_TOLERANCE = 0.005  # 0.5 percentage points
RRF_K = 60
# R1-R4 suites + the three corpus suites (plan07 S4 task 3)
TUNING_SUITES: tuple[str, ...] = (
    "ruler_niah_multikey_3",
    "babilong_qa1",
    "babilong_qa2",
    "babilong_qa3",
    "ruler_vt",
    "babilong_qa15",
    "babilong_qa16",
    "musique_corpus",
    "2wikimultihopqa_corpus",
    "hotpotqa_corpus",
)
EMBED_DIM = 256
EMBED_SUB_BATCH = 16  # AsyncLMStudioClient.embed_texts default sub_batch_size

PRE_REGISTRATION = {
    "selection_metric": SELECTION_METRIC,
    "definition": (
        "fraction of a dev sample's gold supporting facts whose text occurs verbatim (normalised) in the context "
        "packed by pack_first_fit_exact(TokenBudgeter(B), ranking[:k]); mean over a suite's dev samples; macro "
        "average over suites, each suite equal weight; no Reader call"
    ),
    "gold_evidence": "BenchmarkSample.supporting_facts (needles, variable lines, supporting sentences / paragraphs)",
    "tie_rule": "configs within 0.5 pp of the best macro are tied: smaller chunk first, then smaller k",
    "k_candidates": "every k in 1..k_max, k_max = (B - fixed) // (chunk_tokens + PASSAGE_OVERHEAD_TOKENS)",
    "corpus_suites": "chunk unit = corpus passage (fixed); only k is tuned; their score is independent of chunk size",
    "split": "dev only (G16)",
    "selection_per": "arm x budget (not per suite)",
}


class DevOnlyError(AssertionError):
    """A sample outside the dev split reached the tuner (G16)."""


# --------------------------------------------------------------------------- the metric


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def gold_fact_keys(supporting_facts: Iterable[Any] | None) -> list[str]:
    """Normalised gold facts (``[Title]`` prefix removed); empty facts dropped."""
    keys = [_norm(re.sub(r"^\s*\[[^\]]+\]\s*", "", str(f))) for f in (supporting_facts or [])]
    return [k for k in keys if k]


def gold_recall_in_context(
    passage_ids: Sequence[Any], passage_texts: Sequence[str], supporting_facts: Iterable[Any] | None
) -> float | None:
    """Fraction of gold facts whose text lies in the packed context; ``None`` when the sample has no gold facts.

    A fact is covered when it occurs verbatim (normalised) in one packed passage, or in a run of packed passages that
    are consecutive in the document (a fact cut by a chunk boundary)."""
    keys = gold_fact_keys(supporting_facts)
    if not keys:
        return None
    entries = sorted(zip(passage_ids, passage_texts), key=lambda e: e[0] if isinstance(e[0], int) else -1)
    runs: list[list[str]] = []
    prev: Any = None
    for pid, text in entries:
        if runs and isinstance(pid, int) and isinstance(prev, int) and pid == prev + 1:
            runs[-1].append(text)
        else:
            runs.append([text])
        prev = pid
    hay = [_norm(" ".join(r)) for r in runs]
    return sum(1 for k in keys if any(k in h for h in hay)) / len(keys)


def ceiling_recall(source_text: str, supporting_facts: Iterable[Any] | None) -> float | None:
    """Recall of an unlimited context (the whole source text): the share of gold facts findable at all."""
    return gold_recall_in_context([0], [source_text], supporting_facts)


# --------------------------------------------------------------------------- selection


def macro_score(per_suite: dict[str, float]) -> float:
    return sum(per_suite.values()) / len(per_suite) if per_suite else 0.0


def choose_config(rows: Sequence[dict[str, Any]], tol: float = TIE_TOLERANCE) -> dict[str, Any]:
    """Tie rule: best macro; every config within ``tol`` of it is tied; smaller chunk, then smaller k wins."""
    if not rows:
        raise ValueError("no configurations to choose from")
    best = max(r["macro"] for r in rows)
    tied = [r for r in rows if r["macro"] >= best - tol - 1e-12]
    return min(tied, key=lambda r: (r["chunk_tokens"], r["k"]))


def build_grid(
    recalls: dict[tuple[int, int, int], dict[str, list[float]]],
) -> dict[int, list[dict[str, Any]]]:
    """``{(B, chunk, k): {suite: [sample recalls]}}`` -> ``{B: [row, ...]}`` sorted by (chunk, k)."""
    by_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (b, c, k), per in recalls.items():
        means = {s: sum(v) / len(v) for s, v in per.items() if v}
        by_b[b].append(
            {
                "chunk_tokens": c, "k": k, "macro": macro_score(means),
                "per_suite": means, "n_per_suite": {s: len(v) for s, v in per.items() if v},
            }
        )  # fmt: skip
    return {b: sorted(rows, key=lambda r: (r["chunk_tokens"], r["k"])) for b, rows in sorted(by_b.items())}


# --------------------------------------------------------------------------- split / samples


def dev_ids_sha256(dev_ids: dict[str, list[str]]) -> str:
    canon = json.dumps({s: list(v) for s, v in sorted(dev_ids.items())}, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def assert_dev_only(split: dict[str, Any], suite: str, sample_ids: Iterable[str]) -> None:
    """G16: every id must be in the suite's dev list and none in its test list."""
    entry = split["suites"][suite]
    dev, test = set(entry["dev"]), set(entry["test"])
    bad = [i for i in sample_ids if i not in dev or i in test]
    if bad:
        raise DevOnlyError(f"{suite}: {len(bad)} sample id(s) are not dev-only, e.g. {bad[:3]} (G16)")


def load_dev_by_suite(
    split: dict[str, Any],
    suites: Sequence[str],
    max_per_suite: int | None = None,
    loader: Callable[[str, dict[str, Any], int | None], list[Any]] | None = None,
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """``(samples_by_suite, excluded)``: dev samples in split order; suites without usable gold evidence are excluded
    with the reason. The loader is injectable for tests."""
    load = loader or c4.load_dev_samples
    out: dict[str, list[Any]] = {}
    excluded: dict[str, str] = {}
    for suite in suites:
        if suite not in split.get("suites", {}):
            excluded[suite] = "suite is not in the split file"
            continue
        samples = load(suite, split, max_per_suite)
        assert_dev_only(split, suite, [s.sample_id for s in samples])
        with_facts = [s for s in samples if gold_fact_keys(s.supporting_facts)]
        if not with_facts:
            excluded[suite] = "no dev sample has a supporting fact (no usable gold evidence)"
            continue
        out[suite] = samples
    return out, excluded


# --------------------------------------------------------------------------- the tuning run


def _sample_source_text(arm: Any, sample: Any) -> str:
    """The text gold facts must be findable in: the document, or the whole corpus for a corpus suite."""
    cstore = arm._corpus_store(sample) if hasattr(arm, "_corpus_store") else None
    if cstore is not None:
        return "\n".join(cstore.passage_texts())
    return sample.context_text or ""


async def collect_recalls(
    arm: Any,
    samples_by_suite: dict[str, list[Any]],
    budgets: Sequence[int],
    chunk_grid: Sequence[int],
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[tuple[int, int, int], dict[str, list[float]]], dict[str, dict[str, Any]]]:
    """Per-sample gold recall for every ``(B, chunk, k)``. Returns ``(recalls, diagnostics)``.

    ``arm`` is a ``DenseRAGArm`` / ``HybridRAGArm`` (its ``ranked_candidates_at`` does the chunking, embedding and
    ranking; packing is the arms' ``pack_first_fit_exact`` over ``ranking[:k]``). Corpus-suite samples are ranked once
    and their ``(B, k)`` recall is reused for every chunk size."""
    recalls: dict[tuple[int, int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    corpus_memo: dict[tuple[str, str, int, int], float | None] = {}
    diag: dict[str, dict[str, Any]] = {
        s: {"n_samples": len(v), "n_with_gold": 0, "ceiling": []} for s, v in samples_by_suite.items()
    }
    seen_ceiling: set[tuple[str, str]] = set()
    for c in chunk_grid:
        for suite, samples in samples_by_suite.items():
            for i, s in enumerate(samples):
                facts = s.supporting_facts
                if not gold_fact_keys(facts):
                    continue
                is_corpus = corpus_ref_of(s) is not None
                if (suite, s.sample_id) not in seen_ceiling:
                    seen_ceiling.add((suite, s.sample_id))
                    diag[suite]["n_with_gold"] += 1
                    diag[suite]["ceiling"].append(ceiling_recall(_sample_source_text(arm, s), facts))
                rc = await arm.ranked_candidates_at(s, c)
                for b in budgets:
                    budgeter = TokenBudgeter(int(b))
                    for k in k_candidates(int(b), c):
                        mkey = (suite, s.sample_id, int(b), k)
                        if is_corpus and mkey in corpus_memo:
                            r = corpus_memo[mkey]
                        else:
                            packed = pack_first_fit_exact(budgeter, rc.passages[:k])
                            r = gold_recall_in_context(packed.passage_ids, packed.passage_texts, facts)
                            if is_corpus:
                                corpus_memo[mkey] = r
                        if r is not None:
                            recalls[(int(b), c, k)][suite].append(r)
                if not is_corpus:
                    arm.__dict__.get("_rank_cache", _NoCache()).clear(s.sample_id)  # free the chunk texts
                if progress and (i + 1) % 5 == 0:
                    progress(f"{getattr(arm, 'arm_id', '?')} chunk={c} {suite} {i + 1}/{len(samples)}")
    for suite, d in diag.items():
        ceil = [x for x in d["ceiling"] if x is not None]
        d["ceiling_mean"] = sum(ceil) / len(ceil) if ceil else 0.0
        del d["ceiling"]
    return {k: dict(v) for k, v in recalls.items()}, diag


class _NoCache:
    def clear(self, *_a: Any) -> None:
        return None


def exclude_unfindable(diag: dict[str, dict[str, Any]], excluded: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Suites whose gold facts never occur in their own source text have no usable evidence either."""
    keep: list[str] = []
    out = dict(excluded)
    for suite, d in diag.items():
        if d["ceiling_mean"] <= 0.0:
            out[suite] = "none of the gold facts occurs verbatim in the suite's source text (no usable gold evidence)"
        else:
            keep.append(suite)
    return keep, out


def make_arm(arm_id: str, client: Any, *, require_cache: bool = False, stores_dir: Path | str | None = None) -> Any:
    """A fresh, untuned arm (``tuned_config=None``) whose chunker needs no GPU (mock span adapter)."""
    from src.evaluation import literature_baselines as lb
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester
    from src.ingestion.span_relation_models import create_span_relation_adapter

    ingester = NeuralSpanRelationIngester(adapter=create_span_relation_adapter("mock"))  # chunking only
    kw: dict[str, Any] = {"client": client, "ingester": ingester, "require_cache": require_cache, "tuned_config": None}
    if stores_dir is not None:
        kw.update(stores_dir=Path(stores_dir), extractor_id=PLAN07_EXTRACTOR_ID)
    return lb.DenseRAGArm(**kw) if arm_id == "dense_rag" else lb.HybridRAGArm(**kw)


async def run_tuning(
    client: Any,
    split: dict[str, Any],
    *,
    suites: Sequence[str] = TUNING_SUITES,
    budgets: Sequence[int] = TUNING_BUDGETS,
    chunk_grid: Sequence[int] = CHUNK_TOKENS_GRID,
    arms: Sequence[str] = TUNED_ARMS,
    max_per_suite: int | None = None,
    require_cache: bool = False,
    stores_dir: Path | str | None = None,
    samples_by_suite: dict[str, list[Any]] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the dev tuning and return the result document (json-ready, ``tuned_config`` included)."""
    if samples_by_suite is None:
        samples_by_suite, excluded = load_dev_by_suite(split, suites, max_per_suite)
    else:
        excluded = {}
        for suite, smp in samples_by_suite.items():
            assert_dev_only(split, suite, [s.sample_id for s in smp])
    if not samples_by_suite:
        raise ValueError("no suite with usable gold evidence")
    grid: dict[str, dict[int, list[dict[str, Any]]]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    keep: list[str] = list(samples_by_suite)
    for arm_id in arms:
        arm = make_arm(arm_id, client, require_cache=require_cache, stores_dir=stores_dir)
        recalls, diag = await collect_recalls(arm, samples_by_suite, budgets, chunk_grid, progress)
        keep, excluded = exclude_unfindable(diag, excluded)
        diagnostics = diag
        grid[arm_id] = build_grid(recalls)
    # the exclusion is decided on the data (same for every arm): re-macro over the kept suites only
    if not keep:
        raise ValueError("no suite with findable gold evidence")
    for arm_id in grid:
        for b, rows in grid[arm_id].items():
            for r in rows:
                r["per_suite"] = {s: v for s, v in r["per_suite"].items() if s in keep}
                r["n_per_suite"] = {s: v for s, v in r["n_per_suite"].items() if s in keep}
                r["macro"] = macro_score(r["per_suite"])
    chosen = {a: {b: choose_config(rows) for b, rows in by_b.items()} for a, by_b in grid.items()}
    dev_ids = {s: [x.sample_id for x in samples_by_suite[s]] for s in keep}
    sh = c4.split_hash_status(split)
    return {
        "schema": 1,
        "experiment": "EXP-36",
        "task": "plan07 S4 task 3 (S4.3)",
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "pre_registration": PRE_REGISTRATION,
        "tie_tolerance_pp": TIE_TOLERANCE * 100.0,
        "rrf_k": RRF_K,
        "split": {
            "path": "data/splits/plan07_dev_test.json",
            "split_hash": sh["computed"],
            "hash_matches_file": sh["match"],
        },
        "dev_ids": dev_ids,
        "dev_ids_sha256": dev_ids_sha256(dev_ids),
        "suites_in_macro": keep,
        "suites_excluded": excluded,
        "corpus_suites_note": "chunk unit = corpus passage (fixed); only k is tuned for *_corpus suites",
        "gold_ceiling_by_suite": {s: diagnostics[s]["ceiling_mean"] for s in diagnostics},
        "n_dev_samples": {s: len(v) for s, v in dev_ids.items()},
        "chunk_conversion": {
            "rule": "window words = chunk_tokens x (the document's words per cl100k token); overlap 20%; fallback "
            f"{WORDS_PER_TOKEN} words per token for empty text",
        },
        "budgets": [int(b) for b in budgets],
        "chunk_grid": [int(c) for c in chunk_grid],
        "k_max": {str(b): {str(c): k_max(int(b), c) for c in chunk_grid} for b in budgets},
        "passage_overhead_tokens": PASSAGE_OVERHEAD_TOKENS,
        "grid": {a: {str(b): rows for b, rows in by_b.items()} for a, by_b in grid.items()},
        "chosen": {a: {str(b): r for b, r in by_b.items()} for a, by_b in chosen.items()},
        "tuned_config": {
            "schema": TUNED_SCHEMA,
            "split_hash": sh["computed"],
            "dev_ids_sha256": dev_ids_sha256(dev_ids),
            "selection_metric": SELECTION_METRIC,
            "arms": {
                a: {str(b): {"chunk_tokens": r["chunk_tokens"], "k": r["k"]} for b, r in by_b.items()}
                for a, by_b in chosen.items()
            },
        },
    }


# --------------------------------------------------------------------------- output


def render_markdown(result: dict[str, Any]) -> str:
    pr = result["pre_registration"]
    lines = [
        "# EXP-36 S4.3: Dense RAG / Hybrid RAG dev tuning",
        "",
        f"Created {result['created_at']}  |  split_hash `{result['split']['split_hash']}`  |  "
        f"dev_ids_sha256 `{result['dev_ids_sha256']}`",
        "",
        "## Pre-registered selection",
        "",
        f"- Metric: `{pr['selection_metric']}`. {pr['definition']}.",
        f"- Gold evidence: {pr['gold_evidence']}.",
        f"- Tie rule: {pr['tie_rule']}.",
        f"- k candidates: {pr['k_candidates']}.",
        f"- Corpus suites: {pr['corpus_suites']}.",
        f"- Split: {pr['split']}; selection {pr['selection_per']}.",
        "",
        "## Suites",
        "",
        f"In the macro ({len(result['suites_in_macro'])}): "
        + ", ".join(
            f"{s} (n={result['n_dev_samples'][s]}, gold ceiling {result['gold_ceiling_by_suite'].get(s, 0):.2f})"
            for s in result["suites_in_macro"]
        ),
        "",
        "Excluded: " + (", ".join(f"{s} ({why})" for s, why in result["suites_excluded"].items()) or "none"),
        "",
        "## Chosen configuration",
        "",
        "| arm | budget | chunk (tokens) | k | macro recall | " + " | ".join(result["suites_in_macro"]) + " |",
        "|---|---|---|---|---|" + "---|" * len(result["suites_in_macro"]),
    ]
    for arm, by_b in result["chosen"].items():
        for b, r in by_b.items():
            cells = " | ".join(f"{r['per_suite'].get(s, float('nan')):.3f}" for s in result["suites_in_macro"])
            lines.append(f"| {arm} | {b} | {r['chunk_tokens']} | {r['k']} | {r['macro']:.4f} | {cells} |")
    lines += ["", "## Full grid (macro recall; every k)", ""]
    for arm, by_b in result["grid"].items():
        for b, rows in by_b.items():
            lines += [f"### {arm}, B = {b}", "", "| chunk | k | macro |", "|---|---|---|"]
            lines += [f"| {r['chunk_tokens']} | {r['k']} | {r['macro']:.4f} |" for r in rows]
            lines.append("")
    lines += ["The per-suite values of every grid row are in the json.", ""]
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], out_dir: Path | str = EXP_DIR) -> tuple[Path, Path]:
    """Write ``dense_hybrid_tuning.{json,md}`` (a previous json is kept as ``.prev-<sha8>.json``)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / OUT_JSON, out / OUT_MD
    if jp.is_file():
        old = jp.read_bytes()
        jp.with_name(f"dense_hybrid_tuning.prev-{hashlib.sha256(old).hexdigest()[:8]}.json").write_bytes(old)
    tmp = jp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(jp)
    mp.write_text(render_markdown(result), encoding="utf-8")
    return jp, mp


# --------------------------------------------------------------------------- dry run (no model calls)


class EmbeddingCacheProbe:
    """Read-only look into the persistent embedding cache (sqlite, ``mode=ro``): which texts are already embedded."""

    def __init__(self, path: Path | str, model: str, dim: int = EMBED_DIM, quantize_int8: bool = False) -> None:
        import sqlite3

        from src.core.lmstudio_client import EmbeddingCache

        self._make_key = lambda text: EmbeddingCache.make_key(model, dim, quantize_int8, text)
        self.available = False
        self._conn = None
        p = Path(path)
        if p.is_file():
            try:
                self._conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=5)
                self._conn.execute("SELECT 1 FROM embeddings LIMIT 1").fetchall()
                self.available = True
            except Exception:  # noqa: BLE001 - probe is best effort
                self._conn = None

    def cached(self, texts: Sequence[str]) -> set[str]:
        """The subset of ``texts`` (stripped, as ``embed_texts`` keys them) that is cached."""
        if self._conn is None:
            return set()
        by_key = {self._make_key(t): t for t in texts}
        keys = list(by_key)
        hit: set[str] = set()
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            q = ",".join("?" * len(part))
            for (k,) in self._conn.execute(f"SELECT key FROM embeddings WHERE key IN ({q})", part):
                hit.add(by_key[bytes(k)])
        return hit


def dry_run_plan(
    split: dict[str, Any],
    *,
    suites: Sequence[str] = TUNING_SUITES,
    budgets: Sequence[int] = TUNING_BUDGETS,
    chunk_grid: Sequence[int] = CHUNK_TOKENS_GRID,
    max_per_suite: int | None = None,
    chunker: Callable[[int, str], Any] | None = None,
    probe: Any | None = None,
    stores_dir: Path | str | None = None,
    embed_model: str | None = None,
    samples_by_suite: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Count dev samples, chunks per size, the embedding calls a real run needs. No model call, no GPU.

    Embedding calls follow ``DenseRAGArm._dense_scores``: one ``embed_texts([query] + chunks)`` per sample; the client
    sends cache misses in sub-batches of 16 (one HTTP request each). Texts already in the persistent cache (``probe``)
    or seen earlier in the run cost nothing. The Hybrid arm re-uses the Dense arm's embeddings (same texts), so the
    count covers both arms."""
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester
    from src.ingestion.span_relation_models import create_span_relation_adapter

    if samples_by_suite is None:
        samples_by_suite, excluded = load_dev_by_suite(split, suites, max_per_suite)
    else:
        excluded = {}
    base = NeuralSpanRelationIngester(adapter=create_span_relation_adapter("mock"))

    def default_chunker(c: int, text: str) -> Any:
        return chunker_for(base, c, text)

    make_chunker = chunker or default_chunker
    seen: set[str] = set()
    per_size: dict[str, dict[str, Any]] = {}
    totals = {"unique_texts": 0, "already_cached": 0, "to_embed": 0, "embed_requests": 0}
    corpus_info: dict[str, Any] = {}
    n_samples = {s: len(v) for s, v in samples_by_suite.items()}
    q_texts = {s: [format_embedding_query(x.query).strip() for x in v] for s, v in samples_by_suite.items()}

    def account(texts: list[str]) -> None:
        fresh = [t for t in dict.fromkeys(t.strip() for t in texts) if t not in seen]
        seen.update(fresh)
        cached = probe.cached(fresh) if probe is not None else set()
        miss = len(fresh) - len(cached)
        totals["unique_texts"] += len(fresh)
        totals["already_cached"] += len(cached)
        totals["to_embed"] += miss
        totals["embed_requests"] += math.ceil(miss / EMBED_SUB_BATCH) if miss else 0

    for c in chunk_grid:
        stats: dict[str, Any] = {}
        for suite, samples in samples_by_suite.items():
            if any(corpus_ref_of(x) is not None for x in samples):
                continue
            n_chunks, n_tok, per_sample_max = 0, 0, 0
            for i, x in enumerate(samples):
                info = make_chunker(c, x.context_text).chunk_text(x.context_text)
                chunks = [t[2] for t in info] if info else [x.context_text]
                n_chunks += len(chunks)
                per_sample_max = max(per_sample_max, len(chunks))
                n_tok += sum(TokenBudgeter.count_tokens(t) for t in chunks)
                account([q_texts[suite][i]] + chunks)
            stats[suite] = {
                "chunks": n_chunks, "mean_chunk_tokens": round(n_tok / max(1, n_chunks), 1),
                "max_chunks_per_sample": per_sample_max,
            }  # fmt: skip
        per_size[str(c)] = stats
    for suite, samples in samples_by_suite.items():
        ref = corpus_ref_of(samples[0]) if samples else None
        if ref is None:
            continue
        info: dict[str, Any] = {
            "n_passages": ref.n_passages,
            "n_dev_queries": len(samples),
            "corpus_embeddings_cached": None,
        }
        if stores_dir is not None:
            try:
                store = CorpusStore.open(ref, stores_dir, PLAN07_EXTRACTOR_ID)
                info["corpus_embeddings_cached"] = store.passage_matrix(embed_model or "", EMBED_DIM) is not None
            except Exception as exc:  # noqa: BLE001
                info["corpus_store_error"] = f"{type(exc).__name__}: {exc}"
        corpus_info[suite] = info
        account(q_texts[suite])  # corpus passages come from the shared matrix; only the queries are embedded here
    grid_size = {str(b): {str(c): len(k_candidates(int(b), c)) for c in chunk_grid} for b in budgets}
    return {
        "suites": list(samples_by_suite),
        "excluded": excluded,
        "n_dev_samples": n_samples,
        "chunk_stats_by_size": per_size,
        "corpus_suites": corpus_info,
        "k_candidates_per_chunk_size": grid_size,
        "configs_per_arm": sum(sum(v.values()) for v in grid_size.values()),
        "embedding": {
            **totals,
            "cache_probe_available": bool(probe is not None and getattr(probe, "available", False)),
        },
    }
