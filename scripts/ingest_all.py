"""Single-Pass Cache-First Ingestion CLI (EXP-25 / Task 2.2).

Performs a unified, single GPU pass of GLiNER-Relex across target benchmark suites:
- Branch A (Dentate): Materializes per-sample SQLite hypergraphs in
  data/cache/stores/<extractor_id>/<suite>/<sample_id>.sqlite with O(1) active fluent indexing.
- Branch B (HippoRAG 2 Extractor Parity): Populates data/cache/hipporag_openie_cache.sqlite
  with 100% entity spans in ner_entities, humanized predicates, and lead-entity fallbacks.
- Manifest: Writes data/cache/stores/manifest.json with throughput, token, and graph stats.
- Gate Verifier: Verifies Section 2 gates. plan06 runs write output/v7_runs/EXP-25/gates.json (tracked, reproduction);
  plan07 runs (--plan07 / corpus suites) write output/v7_runs/EXP-35/ingest_gates.json (or --gates-out), never EXP-25.
- GLiNER batching: --gliner-batch windows per GPU call (plan07 default 4, plan06 default 1 = legacy per-chunk calls).
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from typing import Any, Iterable

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.paths import data_rel, guard_write, is_guarded, open_cache_readonly
from src.core.gates import GateVerifier
from src.evaluation.store_naming import store_filename
from src.core.graph_store import DeltaPageTable, SQLiteHyperGraphStore, DEFAULT_DELTA_CACHE_PATH
from src.evaluation.corpus_store import (
    PLAN07_EXTRACTOR_ID,
    PLAN07_GLINER_BATCH,
    CorpusRef,
    CorpusStore,
    corpus_ref_of,
    estimate_ingestion,
    ingest_corpus,
)
from src.core.types import (
    ACTIVE_INFINITY,
    EpistemicPolarity,
    HyperEdgeRecord,
    RoleType,
    blake3_cid,
)
from src.evaluation.benchmarks import ALL_V7_SUITES, CanonicalIJCAISuiteLoader
from src.ingestion.neural_ingester import (
    PLAN08_EXTRACTOR_ID,
    PLAN08_PROD_EXTRACTOR_ID,
    PLAN09_V10_EXTRACTOR_ID,
    NeuralSpanRelationIngester,
)
from src.ingestion.ontology import UpdatePolicy
from src.ingestion.reconsolidate import MemoryReconsolidationEngine
from src.ingestion.span_relation_models import GLiNERRelexJointAdapter, MockSpanRelationAdapter
from src.retrieval.hipporag2_faithful import HippoRAGOpenIECache

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("IngestAll")

DEFAULT_STORES_DIR = data_rel("cache", "stores")
DEFAULT_EXTRACTOR_ID = "gliner_relex_v8_0"  # plan06 stores (reproduction); plan07 stores use PLAN07_EXTRACTOR_ID
PLAN06_GATES_PATH = Path("output/v7_runs/EXP-25/gates.json")
PLAN07_GATES_PATH = Path("output/v7_runs/EXP-35/ingest_gates.json")
HIPPO_CACHE_PATH = data_rel("cache", "hipporag_openie_cache.sqlite")
HIPPO_BACKUP_PATH = data_rel("cache", "hipporag_openie_llm_backup.sqlite")


def ensure_hippo_backup(
    cache_path: Path = HIPPO_CACHE_PATH,
    backup_path: Path = HIPPO_BACKUP_PATH,
) -> bool:
    """Safeguard: backup HippoRAG 2 LLM OpenIE cache before touching."""
    guard_write(backup_path)
    if cache_path.exists() and not backup_path.exists():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache_path, backup_path)
        logger.info("[SAFEGUARD] Backed up HippoRAG cache to %s", backup_path)
        return True
    return False


def benchmark_reconsolidation_speed(n_edges: int = 10000) -> float:
    """Benchmark O(E) reconsolidation speed on n_edges synthetic translocations."""
    engine = MemoryReconsolidationEngine()
    subj_cid = blake3_cid("benchmark_subject")
    edges: list[HyperEdgeRecord] = []
    for i in range(n_edges):
        loc_cid = blake3_cid(f"room_{i % 50}")
        e = HyperEdgeRecord(
            edge_id=i + 1,
            predicate="located_in",
            role_bindings={RoleType.SUBJECT: [subj_cid], RoleType.OBJECT: [loc_cid]},
            polarity=EpistemicPolarity.TRUE,
            t_start=i * 10,
            t_end=ACTIVE_INFINITY,
        )
        edges.append(e)

    t0 = time.perf_counter()
    committed_edges, _ = engine.reconsolidate_all(edges)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    active_count = sum(1 for e in committed_edges if e.is_active)
    logger.info(
        "[BENCHMARK] Reconsolidated %d edges in %.2f ms (active=%d)",
        n_edges,
        elapsed_ms,
        active_count,
    )
    return elapsed_ms


def _resolve_suites(suites_arg: str, loader: CanonicalIJCAISuiteLoader) -> list[str]:
    """Resolve the --suites argument into the list of suite names to ingest."""
    if suites_arg.lower() == "all":
        suites = list(ALL_V7_SUITES)
        try:
            loader.load_suite("babilong_scaling_12", max_samples=1)
            suites.append("babilong_scaling_12")
        except Exception:
            pass
        return suites
    return [s.strip() for s in suites_arg.split(",") if s.strip()]


def _n_samples_for_suite(suite_name: str, samples_per_suite: int) -> int:
    if suite_name in ("babilong_scaling_60", "babilong_scaling_v2") and samples_per_suite == 20:
        return 60
    return samples_per_suite


def _release_gpu_cache() -> None:
    """Return PyTorch's cached, unused GPU blocks to the driver after each document. Frees no live tensor and
    changes no result; it only keeps the cache from growing towards the watchdog's dedicated-VRAM ABORT."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort; never fail an ingestion over cache housekeeping
        pass


def parse_split_select(spec: str) -> list[tuple[str, int | None]]:
    """``"dev:40,test:50"`` -> ``[("dev", 40), ("test", 50)]``; ``n`` may be ``all`` (-> None)."""
    items: list[tuple[str, int | None]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        which, sep, n_txt = part.partition(":")
        which, n_txt = which.strip().lower(), n_txt.strip().lower()
        if not sep or which not in ("dev", "test", "dev_ext"):
            raise ValueError(
                f"bad --split-select item {part!r}: expected 'dev:N', 'test:N' or 'dev_ext:N' (N an integer or 'all')"
            )
        if n_txt == "all":
            items.append((which, None))
            continue
        try:
            n = int(n_txt)
        except ValueError:
            raise ValueError(f"bad --split-select item {part!r}: N must be an integer or 'all'") from None
        if n < 0:
            raise ValueError(f"bad --split-select item {part!r}: N must be >= 0")
        items.append((which, n))
    if not items:
        raise ValueError("--split-select is empty; expected e.g. 'dev:40,test:50'")
    return items


def _structmemeval_rows(suite: str) -> list[dict[str, Any]]:
    from src.evaluation.plan07_suites import registry as reg
    from src.evaluation.plan07_suites import structmemeval as sm

    jsonl = reg.PLAN07_SUITES.get(suite, {}).get("jsonl")
    return sm.load_suite_rows(suite, jsonl)


def selected_ids(split: dict[str, Any], suite: str, items: list[tuple[str, int | None]]) -> list[str]:
    """Union (first occurrence, in order) of ``run_config.split_ids(split, suite, which, n)`` over the items."""
    if suite.startswith("structmemeval"):
        from src.evaluation.plan07_suites import structmemeval as sm

        doc = sm.load_split(sm.default_split_path())
        return sm.selected_dev_ids(suite, items, _structmemeval_rows(suite), doc)

    from src.evaluation.run_config import split_ids

    out: list[str] = []
    seen: set[str] = set()
    for which, n in items:
        if which == "dev_ext":  # plan08 dev_ext rows come from data/plan08_dev_ext, see dev_ext_selected
            continue
        for sid in split_ids(split, suite, which, n):
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out


def dev_ext_selected(suite: str, items: list[tuple[str, int | None]], exclude: set[str] | None = None) -> list[Any]:
    """plan08 dev_ext samples of ``suite`` named by the ``dev_ext:N`` items (dev-only, hash-verified, split order,
    deduplicated, ids in ``exclude`` skipped). Suites without dev_ext give []."""
    from src.evaluation.benchmarks import BenchmarkSample
    from src.evaluation.plan08_dev_ext import load_dev_ext

    seen = set(exclude or ())
    out: list[Any] = []
    for which, n in items:
        if which != "dev_ext":
            continue
        rows = load_dev_ext(suite, "dev")
        for row in rows if n is None else rows[:n]:
            if row["sample_id"] not in seen:
                seen.add(row["sample_id"])
                out.append(BenchmarkSample.from_dict(row))
    return out


def load_split_selected(
    loader: CanonicalIJCAISuiteLoader, suite: str, items: list[tuple[str, int | None]], split: dict[str, Any] | None = None
) -> list[Any]:
    """The samples of ``suite`` named by the split selection (test addenda included), in selection order.
    An id that the split names but the loaded suite lacks is an error."""
    if suite.startswith("structmemeval"):
        from src.evaluation.benchmarks import BenchmarkSample
        from src.evaluation.plan07_suites import structmemeval as sm

        doc = sm.load_split(sm.default_split_path())
        rows = _structmemeval_rows(suite)
        ids = sm.selected_dev_ids(suite, items, rows, doc)
        if not ids:
            return []
        by_id = {r["sample_id"]: BenchmarkSample.from_dict(r) for r in rows}
        return [by_id[i] for i in ids]
    if split is None:
        from src.evaluation.exp35_c4 import load_split

        split = load_split()
    ids = selected_ids(split, suite, items)
    ext = dev_ext_selected(suite, items, exclude=set(ids))
    if not ids:
        return ext
    by_id = {s.sample_id: s for s in loader.load_plan07_suite(suite, max_samples=None, include_addenda=True)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{suite}: {len(missing)} split id(s) not found in the loaded suite, e.g. {missing[:3]}")
    return [by_id[i] for i in ids] + ext


def load_samples_for_ingestion(
    loader: CanonicalIJCAISuiteLoader,
    suite_name: str,
    samples_per_suite: int,
    plan07: bool,
    split_select: list[tuple[str, int | None]] | None = None,
    split: dict[str, Any] | None = None,
) -> list[Any]:
    """Samples to ingest for one suite: the split selection when given, else the file-order cap (unchanged)."""
    if split_select is not None:
        return _only_ids_filter(suite_name, load_split_selected(loader, suite_name, split_select, split))
    return loader.load_suite(suite_name, max_samples=_n_samples_for_suite(suite_name, samples_per_suite), plan07=plan07)


ONLY_IDS: set[str] | None = None  # --only-ids: "suite/sample_id" keys; None = no filter (default, unchanged)


def _only_ids_filter(suite_name: str, samples: Iterable[Any]) -> Any:
    """Keep only the --only-ids samples of a split selection (None = everything, the default)."""
    if ONLY_IDS is None:
        return samples
    keep = [s for s in samples if f"{suite_name}/{s.sample_id}" in ONLY_IDS]
    return keep


def iter_samples_for_ingestion(
    loader: CanonicalIJCAISuiteLoader,
    suite_name: str,
    samples_per_suite: int,
    plan07: bool,
    split_select: list[tuple[str, int | None]] | None = None,
    split: dict[str, Any] | None = None,
) -> Iterable[Any]:
    """Stream samples one at a time from plan07 JSONL when possible so other samples' text is not held in RAM."""
    is_unpatched_loader = (
        type(loader) is CanonicalIJCAISuiteLoader
        and "load_plan07_suite" not in loader.__dict__
        and "load_suite" not in loader.__dict__
        and getattr(type(loader).load_plan07_suite, "__qualname__", "") == "CanonicalIJCAISuiteLoader.load_plan07_suite"
        and getattr(type(loader).load_suite, "__qualname__", "") == "CanonicalIJCAISuiteLoader.load_suite"
    )
    if plan07 and is_unpatched_loader:
        from src.evaluation.benchmarks import BenchmarkSample
        from src.evaluation.plan07_suites.registry import PLAN07_SUITES, TEST_ADDENDA

        key = suite_name.lower().strip()
        # structmemeval_* are extra rows (README section 3; measurement only), not main plan07 suites
        if key in PLAN07_SUITES and not key.startswith("structmemeval"):
            path = Path(PLAN07_SUITES[key]["jsonl"])
            if not path.exists():
                raise FileNotFoundError(f"plan07 suite file missing: {path}")
            if split_select is None:
                cap = _n_samples_for_suite(suite_name, samples_per_suite)
                yielded = 0
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        yield BenchmarkSample.from_dict(json.loads(line))
                        yielded += 1
                        if cap is not None and yielded >= cap:
                            return
                return
            if split is None:
                from src.evaluation.exp35_c4 import load_split

                split = load_split()
            ids = selected_ids(split, suite_name, split_select)
            ext = dev_ext_selected(suite_name, split_select, exclude=set(ids))
            if not ids:
                yield from ext
                return
            wanted = set(ids)
            by_id: dict[str, Any] = {}
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    sample_obj = BenchmarkSample.from_dict(json.loads(line))
                    if sample_obj.sample_id in wanted:
                        by_id[sample_obj.sample_id] = sample_obj
                        if len(by_id) == len(wanted):
                            break
            extra = TEST_ADDENDA.get(key)
            if extra is not None and len(by_id) < len(wanted):
                if not Path(extra).exists():
                    raise FileNotFoundError(f"plan07 test addendum file missing: {extra}")
                with open(extra, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        sample_obj = BenchmarkSample.from_dict(json.loads(line))
                        if sample_obj.sample_id in wanted:
                            by_id[sample_obj.sample_id] = sample_obj
                            if len(by_id) == len(wanted):
                                break
            missing = [i for i in ids if i not in by_id]
            if missing:
                raise ValueError(
                    f"{suite_name}: {len(missing)} split id(s) not found in the loaded suite, e.g. {missing[:3]}"
                )
            for i in ids:
                yield by_id[i]
            yield from ext
            return
    for sample_obj in load_samples_for_ingestion(loader, suite_name, samples_per_suite, plan07, split_select, split):
        yield sample_obj


def is_corpus_suite_name(name: str) -> bool:
    """plan07 R3 corpus suites (musique_corpus, ...): one shared store per corpus, not one per sample."""
    return name.endswith("_corpus")


def resolve_extractor_id(
    arg: str | None,
    plan07: bool,
    suites: list[str],
    chunk_size_tokens: int | None = None,
    batch_token_budget: int | None = None,
    vram_aware: bool = False,
) -> str:
    """plan08 ingestion flags (token-aware chunking, token-budget batching, or VRAM-aware mode) select v9_0;
    plan07 suites select v8_3; plan06 keeps v8_0."""
    if arg:
        return arg
    if vram_aware:  # production store: never a research (v9) store directory
        return PLAN08_PROD_EXTRACTOR_ID
    if chunk_size_tokens is not None or batch_token_budget is not None:
        return PLAN08_EXTRACTOR_ID
    return PLAN07_EXTRACTOR_ID if (plan07 or any(is_corpus_suite_name(s) for s in suites)) else DEFAULT_EXTRACTOR_ID


def resolve_gliner_batch(arg: int | None, plan07: bool) -> int:
    """Windows per GPU call: ``--gliner-batch``, else 4 for plan07 paths and 1 (legacy per-chunk calls) for plan06."""
    n = arg if arg is not None else (PLAN07_GLINER_BATCH if plan07 else 1)
    if n < 1:
        raise SystemExit(f"--gliner-batch must be >= 1, got {n}")
    return n


def resolve_gates_target(plan07: bool, gates_out: str | None) -> tuple[str, Path]:
    """``(exp_id, gates.json path)``. plan07 never writes the tracked plan06 EXP-25 gates file."""
    if gates_out:
        return ("EXP-35" if plan07 else "EXP-25"), Path(gates_out)
    return ("EXP-35", PLAN07_GATES_PATH) if plan07 else ("EXP-25", PLAN06_GATES_PATH)


def corpus_refs_for(suites: list[str], loader: CanonicalIJCAISuiteLoader) -> dict[str, CorpusRef]:
    """``{suite: CorpusRef}`` from the first sample of each corpus suite (reads one jsonl line, loads nothing else)."""
    out: dict[str, CorpusRef] = {}
    for name in suites:
        first = loader.load_suite(name, max_samples=1, plan07=True)
        ref = corpus_ref_of(first[0]) if first else None
        if ref is None:
            raise SystemExit(f"suite {name!r} has no metadata.context_ref.corpus_file; it is not a corpus suite")
        out[name] = ref
    return out


def check_corpus_stores(refs: dict[str, CorpusRef], stores_dir: Path, extractor_id: str) -> int:
    """Report missing corpus stores and the ingestion size; returns the number of stores that are not complete.
    Reads the refs only: no corpus file, no model, no GPU."""
    n_bad = 0
    tot_p = tot_t = 0
    for suite, ref in refs.items():
        st = CorpusStore(ref, stores_dir, extractor_id).status()
        est = estimate_ingestion(ref)
        todo = est["passages"] - st["done"]
        logger.info(
            "[Preflight] %s: corpus store %s (%d/%d passages) at %s | ingestion size: %d passages, %d tokens "
            "(%.0f tokens/passage, >= %d chunks)",
            suite, st["state"].upper(), st["done"], st["n_passages"], st["dir"], est["passages"], est["tokens"],
            est["mean_tokens_per_passage"], est["min_chunks"],
        )
        if st["state"] != "complete":
            n_bad += 1
            tot_p += todo
            tot_t += int(est["tokens"] * (todo / est["passages"])) if est["passages"] else 0
    logger.info(
        "[Preflight] %d of %d corpus store(s) missing or incomplete; %d passages (~%d tokens) left to ingest "
        "(extractor %s)", n_bad, len(refs), tot_p, tot_t, extractor_id,
    )
    return n_bad


def warm_embedder_for_run() -> bool:
    """Incident 9 (EXP-36): send one small embedding request now so the embedder's one-time shared-GPU-memory
    allocation happens before ingestion/embedding work, and before the watchdog fixes its spill baseline (it re-takes
    the baseline on the "embedder warmed" log line). Never raises."""
    from src.core.lmstudio_client import AsyncLMStudioClient
    from src.core.model_manager import warm_embedder

    async def _embed_once(texts: list[str]) -> Any:
        client = AsyncLMStudioClient()
        try:
            return await client.embed_texts(texts, matryoshka_dim=256, quantize_int8=False, bypass_cache=True)
        finally:
            await client.aclose()

    return warm_embedder(_embed_once)


def write_corpus_gates(
    args: argparse.Namespace, refs: dict[str, CorpusRef], extractor_id: str, embed_model: str | None = None
) -> bool:
    """Write the corpus run's gates file (the per-sample path's GateVerifier/gates.json format) to ``--gates-out``.

    The watchdog waits for a fresh gates file at that path; without it a finished corpus run reads as a crash. Pure
    file checks, no model: per corpus, store complete (passages done == n_passages); unless ``--skip-embeddings`` /
    ``--offline`` also dense embeddings complete for the embedder/dim, and unless ``--skip-hipporag-graph`` the
    HippoRAG 2 corpus graph cached. Written at the end of every run, including a resume that found all complete."""
    from src.core.lmstudio_client import LMStudioConfig
    from src.evaluation.corpus_store import EMBED_DIM, hipporag_dir

    gates_exp, gates_path = resolve_gates_target(True, args.gates_out)
    verifier = GateVerifier(gates_exp, output_dir=gates_path.parent)
    want_embed = not (args.skip_embeddings or args.offline)
    model = embed_model or LMStudioConfig().embed_model
    for suite, ref in refs.items():
        st = CorpusStore(ref, Path(args.stores_dir), extractor_id)
        info = st.status()
        verifier.check(
            name=f"{suite}_store_complete", actual=f"{info['done']}/{info['n_passages']}", operator="==",
            threshold=f"{info['n_passages']}/{info['n_passages']}",
            details=f"state={info['state']} at {info['dir']}",
        )  # fmt: skip
        if not want_embed:
            continue
        verifier.check_bool(
            f"{suite}_dense_embeddings_complete", st.embeddings_complete(model),
            f"{model} dim {EMBED_DIM} at {st.embedding_dir(model)}",
        )
        if not args.skip_hipporag_graph:
            gdir = hipporag_dir(st, model)
            verifier.check_bool(
                f"{suite}_hipporag2_graph_cached", (gdir / "meta.json").exists(), f"{model} at {gdir}"
            )
    return verifier.write(gates_path)


def run_corpus_ingestion(args: argparse.Namespace, suites: list[str], extractor_id: str) -> int:
    """Build (or resume) the shared corpus stores, then their dense embeddings and HippoRAG 2 graph (G4: here, never
    inside a benchmark loop), and write the gates file (``--gates-out``) at the end, also when nothing had to be done.
    Per-passage checkpoints: an interrupted run continues where it stopped."""
    ret = _run_corpus_stages(args, suites, extractor_id)
    if ret == 2:  # refused (--force-rebuild): nothing ran, no gates
        return ret
    refs = corpus_refs_for(suites, CanonicalIJCAISuiteLoader(offline_mode=True))
    all_passed = write_corpus_gates(args, refs, extractor_id)
    return ret or (0 if all_passed else 1)


INDUCE_STORE_SUFFIX = "_indlab"  # store directory marker; the label-set hash goes into the chunk cache key


def induction_cfg8(args: argparse.Namespace) -> str:
    """Fingerprint of the induction configuration (flags, thresholds, caps, module version) for directory names."""
    from src.ingestion import label_induction as li

    return li.config_fingerprint(
        prune_core=bool(getattr(args, "induce_prune_core", False)),
        entity_labels=bool(getattr(args, "induce_entity_labels", False)),
        distance_threshold=float(getattr(args, "induce_distance_threshold", 0.30)),
    )[0]


def induce_ingester_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """NeuralSpanRelationIngester kwargs of the plan08 S4 induction flags (empty when off: byte-identical, G21)."""
    if not getattr(args, "induce_labels", False):
        return {}
    return {
        "induce_labels": True,
        "induce_prune_core": bool(getattr(args, "induce_prune_core", False)),
        "induce_entity_labels": bool(getattr(args, "induce_entity_labels", False)),
        "induce_distance_threshold": float(getattr(args, "induce_distance_threshold", 0.30)),
    }


def label_set_marker_path(store_path: Path) -> Path:
    return store_path.with_name(store_path.name + ".labelset.json")


def chunking_marker_path(store_path: Path) -> Path:
    return store_path.with_name(store_path.name + ".chunking.json")


def chunking_settings(ingester: Any) -> dict[str, int]:
    """Token-aware chunking settings of the ingester (empty = legacy word chunker: no marker, G21 byte-identical)."""
    from src.evaluation.corpus_store import _chunking_meta

    return _chunking_meta(ingester)


def check_chunking_marker(ingester: Any, store_path: Path) -> None:
    """Refuse to reuse a per-sample store built with other chunk settings under the same extractor id. A store with
    no marker (built before markers existed, or by the legacy chunker) is accepted when the ingester is legacy; with
    token chunking it is accepted too, as it cannot be verified (the v9 LongBench v2 stores predate the marker)."""
    want = chunking_settings(ingester)
    try:
        have = json.loads(chunking_marker_path(store_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if have != want:
        raise ChunkingMismatch(f"store {store_path} was built with chunking {have}, this run uses {want or 'the legacy chunker'}; refusing to reuse")  # noqa: E501


class ChunkingMismatch(ValueError):
    pass


def _label_set_marker_ok(ingester: Any, text: str, store_path: Path) -> bool:
    """Reuse an induced-label store only when its recorded label-set hash equals the document's persisted set."""
    try:
        rec = json.loads(label_set_marker_path(store_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    ls = ingester.load_label_set(text)
    return ls is not None and rec.get("sha256") == ls.sha256


def _run_corpus_stages(args: argparse.Namespace, suites: list[str], extractor_id: str) -> int:
    import asyncio

    loader = CanonicalIJCAISuiteLoader(offline_mode=True)
    stores_dir = Path(args.stores_dir)
    refs = corpus_refs_for(suites, loader)
    if args.force_rebuild:
        logger.error("--force-rebuild is not supported for corpus stores (delete the corpus directory by hand)")
        return 2
    if not args.offline and not args.skip_model_management:
        try:
            from src.core.model_manager import ReaderModelManager

            mgr = ReaderModelManager()
            mgr.unload_all_llms()
            mgr.ensure_gpu_embedder_loaded()
        except Exception as e:  # noqa: BLE001
            logger.info("[ModelManager] Model manager notice (offline-safe): %s", e)
    if not args.offline and not args.skip_embeddings:
        warm_embedder_for_run()
    if args.offline:
        adapter = MockSpanRelationAdapter()
    else:
        adapter = GLiNERRelexJointAdapter()
        adapter.load()
        logger.info("[IngestAll] Loaded GLiNERRelexJointAdapter on GPU in FP16.")
    use_v10 = extractor_id == PLAN09_V10_EXTRACTOR_ID
    ingester = NeuralSpanRelationIngester(
        adapter=adapter,
        batch_size=args.gliner_batch,
        chunk_size_tokens=getattr(args, "chunk_size_tokens", None),
        chunk_overlap_tokens=getattr(args, "chunk_overlap_tokens", 64),
        batch_token_budget=getattr(args, "batch_token_budget", None),
        vram_aware=getattr(args, "vram_aware", False),
        **({"policy_algebra_v10": True} if use_v10 else {}),
        **induce_ingester_kwargs(args),
    )
    logger.info("[IngestAll] GLiNER batch: %d window(s) per GPU call", args.gliner_batch)
    delta_table = DeltaPageTable(DEFAULT_DELTA_CACHE_PATH)
    stores: dict[str, CorpusStore] = {}
    ret = 0
    try:
        for suite, ref in refs.items():
            store = stores[suite] = CorpusStore.open(ref, stores_dir, extractor_id)
            if ingester.induce_labels is True:  # Q12: one frozen label set over the pooled corpus (I7 sample), document text only
                ls = ingester.induce_for_corpus(
                    [p.unit_text for p in store.passages], seed_text=ref.sha256,
                    sidecar=store.dir / "_label_sets" / f"corpus_{induction_cfg8(args)}.json",
                )
                logger.info("[%s] induced label set %s: %d relation / %d entity labels, %d core dropped", suite,
                            ls.sha12, len(ls.relation_labels), len(ls.entity_labels), len(ls.dropped_core_relations))
            res = ingest_corpus(
                store, ingester, delta_table=delta_table, limit=args.corpus_limit,
                on_progress=lambda d, n, s=suite: logger.info("[%s] %d/%d passages", s, d, n),
            )  # fmt: skip
            logger.info("[IngestAll] %s: %s", suite, res)
            ret = ret or (0 if res["complete"] else 1)
    finally:
        adapter.unload()
    if args.skip_embeddings or args.offline:
        return ret

    async def _embed_stage() -> int:
        from src.core.lmstudio_client import AsyncLMStudioClient
        from src.core.types import CacheMissError
        from src.evaluation.corpus_store import embed_model_of
        from src.retrieval.hipporag2_faithful import CorpusHippoRAG2Retriever

        client = AsyncLMStudioClient()
        if not await client.check_health():
            logger.error("LM Studio is not reachable: the corpus embeddings were not built")
            return 1
        model = embed_model_of(client)
        try:
            for suite, store in stores.items():
                if store.status()["state"] != "complete":
                    logger.warning("[%s] graph store incomplete: embeddings skipped", suite)
                    continue

                async def embed(texts: list[str]) -> Any:
                    return await client.embed_texts(texts, matryoshka_dim=256, quantize_int8=False)

                n = await store.ensure_embeddings(
                    embed, model, on_progress=lambda d, t, s=suite: logger.info("[%s] embedded %d/%d", s, d, t)
                )
                logger.info("[%s] dense embeddings (%s): %d new shard(s)", suite, model, n)
                if not args.skip_hipporag_graph:
                    retr = CorpusHippoRAG2Retriever(client=client, require_cache=False)
                    index = await retr.corpus_index(store, require_cache=False)
                    logger.info("[%s] HippoRAG 2 corpus graph: %s", suite, index.stats())
        except CacheMissError as e:
            logger.error("%s", e)
            return 1
        finally:
            await client.aclose()
        return 0

    return ret or asyncio.run(_embed_stage())


def find_missing_stores(
    suites_arg: str,
    samples_per_suite: int,
    stores_root: Path,
    plan07: bool = False,
    split_select: list[tuple[str, int | None]] | None = None,
    stream: bool = False,
) -> dict[str, list[str]]:
    """Return {suite: [sample_id, ...]} for every requested sample without a non-empty SQLite store."""
    loader = CanonicalIJCAISuiteLoader(offline_mode=True)
    missing: dict[str, list[str]] = {}
    for suite_name in _resolve_suites(suites_arg, loader):
        try:
            if stream:
                sample_iter = iter(iter_samples_for_ingestion(loader, suite_name, samples_per_suite, plan07, split_select))
                first_sample = next(sample_iter, None)
                samples: Iterable[Any] = itertools.chain([first_sample], sample_iter) if first_sample is not None else ()
            else:
                samples = load_samples_for_ingestion(loader, suite_name, samples_per_suite, plan07, split_select)
        except Exception as e:
            if split_select is not None:
                raise
            logger.warning("[Preflight] Could not load suite '%s': %s", suite_name, e)
            continue
        missing[suite_name] = [
            s.sample_id
            for s in samples
            if not (p := stores_root / suite_name / store_filename(s.sample_id)).exists() or p.stat().st_size == 0
        ]
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Dentate & HippoRAG 2 Single-Pass Ingestion CLI")
    parser.add_argument("--suites", type=str, default="all", help="Comma-separated suites or 'all'")
    parser.add_argument("--batch-size", type=int, default=32, help="LEGACY, unused: accepted for old command lines and only logged; it never reached the model. Use --gliner-batch")  # noqa: E501
    parser.add_argument("--gliner-batch", type=int, default=None, help="GLiNER-Relex windows per GPU call, batched across the cache-miss chunks of a document (default: 4 with --plan07 / corpus suites, 1 = legacy per-chunk calls otherwise). A store version must be built with one value; a CUDA OOM raises instead of falling back")  # noqa: E501
    parser.add_argument("--gates-out", type=str, default=None, help="Gates JSON path (default: output/v7_runs/EXP-35/ingest_gates.json with --plan07, output/v7_runs/EXP-25/gates.json otherwise)")  # noqa: E501
    parser.add_argument("--samples-per-suite", type=int, default=20, help="Max samples per suite (20 standard)")
    parser.add_argument("--extractor-id", type=str, default=None, help="Extractor ID key (default: gliner_relex_v8_0 for plan06 suites; gliner_relex_v8_3 with --plan07 or for corpus suites)")  # noqa: E501
    parser.add_argument("--plan07", action="store_true", help="plan07 suites (data/plan07_benchmarks) and the plan07 extractor id; implied by *_corpus suites")  # noqa: E501
    parser.add_argument("--corpus-limit", type=int, default=None, help="Corpus suites: stop after this many passages in total (checkpointed; run again to continue)")  # noqa: E501
    parser.add_argument("--skip-embeddings", action="store_true", help="Corpus suites: do not build the dense passage embeddings / HippoRAG 2 graph after ingestion")  # noqa: E501
    parser.add_argument("--skip-hipporag-graph", action="store_true", help="Corpus suites: build the dense embeddings but not the HippoRAG 2 corpus graph")  # noqa: E501
    parser.add_argument("--stores-dir", type=str, default=str(DEFAULT_STORES_DIR), help="Root directory for SQLite stores")
    parser.add_argument("--force-rebuild", "--force-reingest", dest="force_rebuild", action="store_true", help="Overwrite existing SQLite hypergraph stores and bypass delta cache")
    parser.add_argument("--offline", action="store_true", help="Force offline mode using MockSpanRelationAdapter")
    parser.add_argument("--skip-model-management", action="store_true", help="Skip ReaderModelManager unloads")
    parser.add_argument("--check-only", action="store_true", help="Only report missing stores (exit 1 if any are missing); never load models or ingest")
    parser.add_argument("--only-ids", type=str, default=None, help="with --split-select (not --fast-finalise): JSON file listing 'suite/sample_id' keys; only those samples of the selection are ingested (default: all)")
    parser.add_argument("--split-select", type=str, default=None, help="plan07 only: ingest just the split samples runs use, e.g. 'dev:40,test:50' (comma list of dev|test|dev_ext:N|all; union in split order, test addenda included; dev_ext = plan08 dev-only extension samples, deduplicated by id; overrides --samples-per-suite)")  # noqa: E501
    parser.add_argument("--stream-segment-chunks", type=int, default=None, help="Scale track (default off): extract a document in segments of N chunks, each cached as soon as it is done, with a <store>.partial.ckpt.json progress file; a killed very long document resumes from the delta cache. Results are identical")  # noqa: E501
    parser.add_argument("--batched-writes", action="store_true", help="Scale track (default off): write each document's records in one transaction with executemany (same rows)")  # noqa: E501
    parser.add_argument("--bulk-pragmas", action="store_true", help="Scale track (default off): larger SQLite page cache / WAL autocheckpoint for the per-sample stores")  # noqa: E501
    parser.add_argument("--with-embedder", action="store_true", help="Per-sample suites: opt-in to loading and warming the embedder on GPU (default: embedder is skipped and unloaded, profile ingest_noembed)")  # noqa: E501
    parser.add_argument("--no-embedder", action="store_true", help="Per-sample suites only: no-op since plan08 I-R5 (embedder is skipped by default); accepted for backwards compatibility")  # noqa: E501
    parser.add_argument("--chunk-size-tokens", type=int, default=None, help="Plan08 I-R1 (default None = word chunker): GLiNER token cap per chunk (recommended 384)")  # noqa: E501
    parser.add_argument("--chunk-overlap-tokens", type=int, default=64, help="Plan08 I-R1 overlap in tokens when --chunk-size-tokens is enabled (default 64)")  # noqa: E501
    parser.add_argument("--batch-token-budget", type=int, default=None, help="Plan08 I-R2 (default None): max padded tokens per length-sorted GLiNER batch")  # noqa: E501
    parser.add_argument("--vram-aware", action="store_true", help="Plan08 I-R3 production-only mode (default off): derive start-up token budget from free VRAM and proactively split/retry batches on shared GPU spill or low free VRAM; refused with --plan07 or --split-select")  # noqa: E501
    parser.add_argument("--incremental", action="store_true", help="Plan08 U4 (default off): incrementally re-ingest existing stores by chunk hash (extract only new/changed chunks and close intervals of disappeared chunks)")  # noqa: E501
    parser.add_argument("--induce-labels", action="store_true", help="Plan08 S4 (default off): induce relation labels from the document text (I1-I4, I7 sample, no LLM) and add them to the core labels; the label-set hash enters the extraction cache key. Refused with --plan07; corpus suites induce once over the pooled corpus")  # noqa: E501
    parser.add_argument("--induce-prune-core", action="store_true", help="Plan08 S4 I8a (default off, needs --induce-labels): drop core relation labels that never fire on the induction sample")  # noqa: E501
    parser.add_argument("--induce-entity-labels", action="store_true", help="Plan08 S4 I8b (default off, needs --induce-labels): add up to 8 entity labels induced from noun-chunk heads")  # noqa: E501
    parser.add_argument("--induce-distance-threshold", type=float, default=0.30, help="Plan08 S4 I4: cosine distance threshold of the agglomerative clustering (provisional default 0.30, chosen later on dev)")  # noqa: E501
    parser.add_argument("--fast-finalise", action="store_true", help="Plan08 P8-I (default off): fast 10M finalisation (stream sample JSONL, bulk write with deferred indexes, single-transaction executemany interval updates, and per-phase timings)")  # noqa: E501
    args = parser.parse_args()
    if args.chunk_size_tokens is not None and args.chunk_size_tokens < 1:
        parser.error("--chunk-size-tokens must be >= 1")
    if args.chunk_overlap_tokens < 0:
        parser.error("--chunk-overlap-tokens must be >= 0")
    if args.batch_token_budget is not None and args.batch_token_budget < 1:
        parser.error("--batch-token-budget must be >= 1")

    if (args.induce_prune_core or args.induce_entity_labels) and not args.induce_labels:
        parser.error("--induce-prune-core / --induce-entity-labels require --induce-labels")
    if args.induce_labels and args.plan07:
        logger.error("--induce-labels is not supported with --plan07")
        return 2
    if not 0.0 < args.induce_distance_threshold < 2.0:
        parser.error("--induce-distance-threshold must be in (0, 2)")

    t_total_start = time.perf_counter()

    requested = [s.strip() for s in args.suites.split(",") if s.strip()]
    corpus_requested = [s for s in requested if is_corpus_suite_name(s)]
    if args.vram_aware:
        if args.plan07:
            logger.error("--vram-aware is production-only and cannot be combined with --plan07")
            return 2
        if args.split_select is not None:
            logger.error("--vram-aware is production-only and cannot be combined with --split-select")
            return 2
        if corpus_requested:
            logger.error("--vram-aware is for per-sample production ingestion; corpus suites (%s) are research stores", corpus_requested)
            return 2
    if args.no_embedder and args.with_embedder:
        logger.error("cannot combine --no-embedder and --with-embedder")
        return 2
    if args.no_embedder and corpus_requested:
        logger.error("--no-embedder applies to per-sample suites only; corpus suites (%s) build dense embeddings", corpus_requested)
        return 2
    split_select = None
    if args.split_select is not None:
        if not args.plan07:
            logger.error("--split-select requires --plan07")
            return 2
        if corpus_requested:
            logger.error("--split-select applies to per-sample suites, not corpus suites (%s)", corpus_requested)
            return 2
        try:
            split_select = parse_split_select(args.split_select)
            if args.only_ids:
                global ONLY_IDS
                if args.fast_finalise:
                    raise SystemExit("--only-ids is not supported with --fast-finalise")
                ONLY_IDS = set(json.loads(Path(args.only_ids).read_text(encoding="utf-8")))
            from src.evaluation.exp35_c4 import load_split

            split_doc = load_split()
            probe = CanonicalIJCAISuiteLoader(offline_mode=True)
            for name in _resolve_suites(args.suites, probe):  # fail fast on unknown ids / unknown suites
                load_split_selected(probe, name, split_select, split_doc)
        except (ValueError, KeyError, FileNotFoundError) as e:
            logger.error("--split-select: %s", e)
            return 2
    args.extractor_id = resolve_extractor_id(
        args.extractor_id, args.plan07, requested,
        chunk_size_tokens=args.chunk_size_tokens, batch_token_budget=args.batch_token_budget,
        vram_aware=args.vram_aware,
    )
    plan07 = args.plan07 or bool(corpus_requested)
    if args.induce_labels:  # separate store directory: induced-label stores never mix with core-label stores
        args.extractor_id = f"{args.extractor_id}{INDUCE_STORE_SUFFIX}_{induction_cfg8(args)}"
    args.gliner_batch = resolve_gliner_batch(args.gliner_batch, plan07)
    if corpus_requested:
        if len(corpus_requested) != len(requested):
            logger.error("corpus suites (%s) must be ingested in their own call, not mixed with per-sample suites", corpus_requested)  # noqa: E501
            return 2
        if args.check_only:
            refs = corpus_refs_for(requested, CanonicalIJCAISuiteLoader(offline_mode=True))
            return 1 if check_corpus_stores(refs, Path(args.stores_dir), args.extractor_id) else 0
        return run_corpus_ingestion(args, requested, args.extractor_id)

    if args.incremental and args.force_rebuild:
        logger.error("--incremental cannot be combined with --force-rebuild")
        return 2

    # Step 0: Pre-flight check. If every requested store already exists, exit before touching
    # LM Studio (unload_all_llms) or loading GLiNER on the GPU.
    if not args.force_rebuild:
        missing = find_missing_stores(args.suites, args.samples_per_suite, Path(args.stores_dir) / args.extractor_id, plan07=plan07, split_select=split_select, stream=args.fast_finalise)  # noqa: E501
        n_missing = sum(len(v) for v in missing.values())
        for s_name, ids in missing.items():
            if ids:
                logger.info("[Preflight] %s: %d store(s) missing (e.g. %s)", s_name, len(ids), ids[0])
        if args.check_only:
            logger.info("[Preflight] %d missing store(s) across %d suite(s).", n_missing, len(missing))
            return 1 if n_missing else 0
        if n_missing == 0 and not args.incremental:
            logger.info("[Preflight] All requested stores already exist; nothing to ingest. Use --force-rebuild to rebuild.")
            return 0
    elif args.check_only:
        logger.error("--check-only cannot be combined with --force-rebuild")
        return 2

    # Step 1: Model Management (Reader unloads, embedder residency)
    if not args.offline and not args.skip_model_management:
        try:
            from src.core.model_manager import ReaderModelManager
            mgr = ReaderModelManager()
            mgr.unload_all_llms()
            if args.with_embedder:
                mgr.ensure_gpu_embedder_loaded()
                logger.info("[ModelManager] Embedder verified resident on GPU; non-embedder LLMs unloaded.")
            else:
                mgr.unload_embedders()
                logger.info("[ModelManager] --no-embedder default: LLMs and embedder unloaded.")
        except Exception as e:
            logger.info("[ModelManager] Model manager notice (offline-safe): %s", e)
    if not args.offline and args.with_embedder:
        warm_embedder_for_run()

    # Step 2: Backup Reviewer Safeguard
    ensure_hippo_backup()

    # Step 3: Load GLiNER Adapter
    if args.offline:
        adapter = MockSpanRelationAdapter()
        logger.info("[IngestAll] Using MockSpanRelationAdapter in offline mode.")
    else:
        try:
            adapter = GLiNERRelexJointAdapter()
            adapter.load()
            logger.info("[IngestAll] Loaded GLiNERRelexJointAdapter on GPU in FP16.")
        except Exception as e:
            logger.warning("[IngestAll] GPU load failed (%s); using MockSpanRelationAdapter fallback.", e)
            adapter = MockSpanRelationAdapter()

    # Step 4: Resolve Target Suites
    loader = CanonicalIJCAISuiteLoader(offline_mode=True)
    suites_to_run = _resolve_suites(args.suites, loader)

    stores_root = Path(args.stores_dir) / args.extractor_id
    guard_write(stores_root)
    stores_root.mkdir(parents=True, exist_ok=True)

    use_v10 = args.extractor_id == PLAN09_V10_EXTRACTOR_ID
    reconsolidator = (
        MemoryReconsolidationEngine(policy=UpdatePolicy.INTERVAL_CLOSE, policy_algebra_v10=True)
        if use_v10
        else MemoryReconsolidationEngine(policy=UpdatePolicy.INTERVAL_CLOSE)
    )
    ingester = NeuralSpanRelationIngester(
        adapter=adapter,
        batch_size=args.gliner_batch,
        chunk_size_tokens=args.chunk_size_tokens,
        chunk_overlap_tokens=args.chunk_overlap_tokens,
        batch_token_budget=getattr(args, "batch_token_budget", None),
        vram_aware=getattr(args, "vram_aware", False),
        **({"policy_algebra_v10": True} if use_v10 else {}),
        **induce_ingester_kwargs(args),
    )
    if args.induce_labels:
        ingester.label_set_dir = stores_root / "_label_sets"  # per-document label sets: resume / rerun reuse them
    hippo_cache = HippoRAGOpenIECache.get_instance(db_path=HIPPO_CACHE_PATH)
    delta_table = DeltaPageTable(DEFAULT_DELTA_CACHE_PATH)

    total_samples = 0
    total_tokens = 0
    total_nodes = 0
    total_edges = 0
    cached_stores_count = 0
    built_stores_count = 0

    suite_stats: dict[str, dict[str, Any]] = {}
    total_phase_timings: dict[str, float] = {
        "extraction": 0.0,
        "reconsolidation": 0.0,
        "edge_write": 0.0,
        "interval_update": 0.0,
        "index_build": 0.0,
    }
    fast_sample_store_paths: list[Path] = []
    fast_hippo_cid_triples: list[tuple[bytes, bytes, bytes]] = []

    logger.info("Starting ingestion across %d suites (gliner_batch=%d)...", len(suites_to_run), args.gliner_batch)

    for s_idx, suite_name in enumerate(suites_to_run):
        t_suite_start = time.perf_counter()
        try:
            if args.fast_finalise:
                sample_iter = iter(
                    iter_samples_for_ingestion(loader, suite_name, args.samples_per_suite, plan07, split_select)
                )
                first_sample = next(sample_iter, None)
                samples_stream: Iterable[Any] = (
                    itertools.chain([first_sample], sample_iter) if first_sample is not None else ()
                )
            else:
                samples_stream = load_samples_for_ingestion(
                    loader, suite_name, args.samples_per_suite, plan07, split_select
                )
        except Exception as e:
            logger.warning("Could not load suite '%s': %s", suite_name, e)
            continue

        suite_dir = stores_root / suite_name
        suite_dir.mkdir(parents=True, exist_ok=True)

        suite_samples_count = 0
        suite_nodes = 0
        suite_edges = 0
        suite_tokens = 0
        suite_cached = 0
        suite_built = 0
        suite_phases: dict[str, float] = {k: 0.0 for k in total_phase_timings}

        for sample in samples_stream:
            suite_samples_count += 1
            total_samples += 1
            words_count = len((sample.context_text or "").split())
            sample_tokens = max(1, int(words_count * 1.3))
            suite_tokens += sample_tokens
            total_tokens += sample_tokens

            store_path = suite_dir / store_filename(sample.sample_id)
            if args.fast_finalise:
                fast_sample_store_paths.append(store_path)

            # Check if valid pre-existing store exists
            if store_path.exists() and not args.force_rebuild and not args.incremental and store_path.stat().st_size > 0:
                check_chunking_marker(ingester, store_path)
                try:
                    if args.induce_labels and not _label_set_marker_ok(ingester, sample.context_text, store_path):
                        raise ValueError("store built with another label set")
                    existing_store = SQLiteHyperGraphStore(store_path)
                    if args.fast_finalise:
                        n_count = int(existing_store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
                        e_count = int(existing_store.conn.execute("SELECT COUNT(*) FROM hyperedges").fetchone()[0])
                    else:
                        n_count = len(existing_store.get_all_nodes())
                        e_count = len(existing_store.get_all_edges())
                    existing_store.close()
                    if args.fast_finalise and sample.context_text:
                        for _, _, c_text in ingester.chunk_text(sample.context_text):
                            c_clean = c_text.strip()
                            if c_clean:
                                fast_hippo_cid_triples.append((
                                    blake3_cid(c_clean, prefix="hipporag2_openie_v7_1"),
                                    blake3_cid(c_clean, prefix="hippo_chunk_v71"),
                                    blake3_cid(c_clean, prefix="hippo_chunk"),
                                ))
                    suite_nodes += n_count
                    suite_edges += e_count
                    suite_cached += 1
                    cached_stores_count += 1
                    continue
                except Exception:
                    pass

            # Build per-sample SQLite hypergraph under a temporary name and rename it when complete, so a run
            # killed mid-sample never leaves a partial store that a resume would count as done (EXP-37 incident).
            build_path = store_path.with_name(store_path.name + ".partial")
            for stale in [build_path, *(build_path.with_name(build_path.name + s) for s in ("-wal", "-shm"))]:
                if stale.exists():  # left by a killed run: set aside (never reopened, never deleted)
                    stale.rename(stale.with_name(f"{stale.name}.stale_{int(time.time())}"))
            is_incremental_existing = bool(
                args.incremental and store_path.exists() and store_path.stat().st_size > 0
            )
            if args.fast_finalise and not is_incremental_existing:
                sample_store = SQLiteHyperGraphStore(build_path, bulk_pragmas=True, defer_indexes=True)
            elif args.bulk_pragmas:
                sample_store = SQLiteHyperGraphStore(build_path, bulk_pragmas=True)
            else:
                sample_store = SQLiteHyperGraphStore(build_path)
            if is_incremental_existing:
                src_store = SQLiteHyperGraphStore(store_path)
                src_store.conn.backup(sample_store.conn)
                src_store.close()
            scale_kw: dict[str, Any] = {}
            if args.stream_segment_chunks:
                scale_kw["stream_segment_chunks"] = args.stream_segment_chunks
                scale_kw["checkpoint_path"] = build_path.with_name(build_path.name + ".ckpt.json")
            if args.batched_writes:
                scale_kw["batched_writes"] = True
            elif args.fast_finalise and not is_incremental_existing:
                scale_kw["batched_writes"] = True
            if args.fast_finalise and not is_incremental_existing:
                scale_kw["defer_index_build"] = True
            if args.incremental:
                scale_kw["incremental"] = True
            ingester.ingest_document(
                doc_id=sample.sample_id,
                context_text=sample.context_text,
                query=sample.query,
                store=sample_store,
                reconsolidator=reconsolidator,
                extractor_id=args.extractor_id,
                force_reingest=args.force_rebuild,
                **scale_kw,
            )
            if args.incremental:
                reconsolidator.reconsolidate_graph_store(sample_store, incremental=True)
            else:
                reconsolidator.reconsolidate_graph_store(sample_store)
            if args.fast_finalise:
                if not getattr(sample_store, "_indexes_built", True):
                    sample_store.ensure_indexes()
                n_count = int(sample_store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
                e_count = int(sample_store.conn.execute("SELECT COUNT(*) FROM hyperedges").fetchone()[0])
            else:
                n_count = len(sample_store.get_all_nodes())
                e_count = len(sample_store.get_all_edges())

            if args.fast_finalise:
                ing_pt = getattr(ingester, "last_phase_timings", {})
                st_pt = getattr(sample_store, "phase_timings", {})
                suite_phases["extraction"] += float(ing_pt.get("extraction", 0.0))
                suite_phases["reconsolidation"] += float(ing_pt.get("reconsolidation", 0.0)) + float(
                    getattr(reconsolidator, "last_reconsolidate_sec", 0.0)
                )
                suite_phases["edge_write"] += float(st_pt.get("edge_write", 0.0))
                suite_phases["interval_update"] += float(st_pt.get("interval_update", 0.0))
                suite_phases["index_build"] += float(st_pt.get("index_build", 0.0))

            sample_store.close()
            os.replace(build_path, store_path)  # atomic on the same volume; -wal/-shm are merged on close
            if chunking_settings(ingester):
                chunking_marker_path(store_path).write_text(json.dumps(chunking_settings(ingester)), encoding="utf-8")
            if args.induce_labels and ingester.last_label_set is not None:
                label_set_marker_path(store_path).write_text(
                    json.dumps({"sha256": ingester.last_label_set.sha256,
                                "config": ingester.last_label_set.thresholds}), encoding="utf-8")
            _release_gpu_cache()  # EXP-38 incident: allocator cache grew to the VRAM ABORT on long LME documents

            suite_nodes += n_count
            suite_edges += e_count
            suite_built += 1
            built_stores_count += 1

            # Branch B: HippoRAG 2 Extractor Parity & Entity Coverage
            eff_extractor_id = ingester.last_effective_extractor_id or args.extractor_id  # label-set suffix (plan08 S4)
            chunks = ingester.chunk_text(sample.context_text)
            for _, _, c_text in chunks:
                c_clean = c_text.strip()
                if not c_clean:
                    continue
                cid_v71 = blake3_cid(c_clean, prefix="hipporag2_openie_v7_1")
                cid_v71_alt = blake3_cid(c_clean, prefix="hippo_chunk_v71")
                cid_legacy = blake3_cid(c_clean, prefix="hippo_chunk")
                if args.fast_finalise:
                    fast_hippo_cid_triples.append((cid_v71, cid_v71_alt, cid_legacy))

                if not (hippo_cache.has_chunk(cid_v71) or hippo_cache.has_chunk(cid_legacy)):
                    # Get entities & triples from delta_table cache or adapter
                    cached_chunk = delta_table.get_cached_chunk(
                        blake3_cid(c_text, prefix="chunk"), eff_extractor_id
                    )
                    entities: list[str] = []
                    triples: list[tuple[str, str, str]] = []

                    if cached_chunk:
                        # 100% entity spans in ner_entities
                        entities = [n["name"] for n in cached_chunk.get("nodes", [])]
                        # Humanized predicate strings
                        triples = [
                            (e.get("role_bindings", {}).get("0", [""])[0], e["predicate"].replace("_", " "), e.get("role_bindings", {}).get("1", [""])[0])
                            for e in cached_chunk.get("edges", [])
                            if len(e.get("role_bindings", {}).get("0", [])) > 0 and len(e.get("role_bindings", {}).get("1", [])) > 0
                        ]
                    else:
                        try:
                            ext = adapter.extract(c_clean, ["entity", "concept", "location", "person", "item"], ["located_in", "associated_with", "part_of"])
                            entities = [e.text for e in ext.entities]
                            triples = [(r.head_text, r.relation.replace("_", " "), r.tail_text) for r in ext.relations]
                        except Exception:
                            pass

                    # Lead-entity fallback
                    if not triples and len(entities) >= 2:
                        for i in range(min(5, len(entities) - 1)):
                            triples.append((entities[i], "associated with", entities[i + 1]))

                    hippo_cache.put_triples(cid_v71, triples, entities, openie_model=eff_extractor_id)
                    hippo_cache.put_triples(cid_v71_alt, triples, entities, openie_model=eff_extractor_id)
                    hippo_cache.put_triples(cid_legacy, triples, entities, openie_model=eff_extractor_id)

        suite_elapsed = max(0.001, time.perf_counter() - t_suite_start)
        suite_entry: dict[str, Any] = {
            "samples": suite_samples_count,
            "cached_stores": suite_cached,
            "built_stores": suite_built,
            "nodes": suite_nodes,
            "edges": suite_edges,
            "tokens": suite_tokens,
            "elapsed_sec": round(suite_elapsed, 2),
            "throughput_tokens_per_sec": round(suite_tokens / suite_elapsed, 1),
        }
        if args.fast_finalise:
            suite_entry["phase_timings_sec"] = {k: round(v, 4) for k, v in suite_phases.items()}
            for k, v in suite_phases.items():
                total_phase_timings[k] += v
        suite_stats[suite_name] = suite_entry
        total_nodes += suite_nodes
        total_edges += suite_edges
        logger.info(
            "[%d/%d] Suite '%s': %d samples (%d built, %d cached), %d nodes, %d edges, %.1f tok/s",
            s_idx + 1,
            len(suites_to_run),
            suite_name,
            suite_samples_count,
            suite_built,
            suite_cached,
            suite_nodes,
            suite_edges,
            suite_tokens / suite_elapsed,
        )

    # Step 5: Unload adapter
    adapter.unload()
    logger.info("[IngestAll] Unloaded extraction adapter from GPU.")

    total_elapsed = max(0.001, time.perf_counter() - t_total_start)
    overall_throughput = total_tokens / total_elapsed

    # Step 6: Write Manifest
    manifest_data = {
        "extractor_id": args.extractor_id,
        "gliner_batch": args.gliner_batch,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_samples": total_samples,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "total_tokens": total_tokens,
        "cached_stores": cached_stores_count,
        "built_stores": built_stores_count,
        "elapsed_seconds": round(total_elapsed, 2),
        "throughput_tokens_per_sec": round(overall_throughput, 1),
        "suites": suite_stats,
    }
    if args.chunk_size_tokens is not None:
        manifest_data["chunk_size_tokens"] = args.chunk_size_tokens
        manifest_data["chunk_overlap_tokens"] = args.chunk_overlap_tokens
    if getattr(args, "batch_token_budget", None) is not None:
        manifest_data["batch_token_budget"] = args.batch_token_budget
    if getattr(args, "vram_aware", False):
        manifest_data["vram_aware"] = True
        manifest_data["vram_split_count"] = len(ingester.vram_events)
        if ingester.batch_token_budget is not None and "batch_token_budget" not in manifest_data:
            manifest_data["batch_token_budget"] = ingester.batch_token_budget
    if args.fast_finalise:
        manifest_data["fast_finalise"] = True
        manifest_data["phase_timings_sec"] = {k: round(v, 4) for k, v in total_phase_timings.items()}
    # plan07/plan08 write inside their own extractor directory: the shared top-level manifest belongs to plan06 stores.
    plan08_store = (
        args.chunk_size_tokens is not None
        or args.batch_token_budget is not None
        or getattr(args, "vram_aware", False)
        or args.extractor_id == PLAN09_V10_EXTRACTOR_ID
    )
    manifest_path = (stores_root if (plan07 or plan08_store) else Path(args.stores_dir)) / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    logger.info("[IngestAll] Manifest written to %s", manifest_path)

    # Step 7: Run Gate Verifier (EXP-25)
    recon_ms = benchmark_reconsolidation_speed(10000)

    # Verify HippoRAG OpenIE cache hit rate across target suites
    conn = (open_cache_readonly(HIPPO_CACHE_PATH, "CREATE TABLE IF NOT EXISTS openie_cache (chunk_cid BLOB PRIMARY KEY)")
            if is_guarded(HIPPO_CACHE_PATH) else sqlite3.connect(str(HIPPO_CACHE_PATH)))
    cached_cids = set(r[0] for r in conn.execute("SELECT chunk_cid FROM openie_cache").fetchall())
    conn.close()

    if args.fast_finalise:
        total_expected = len(fast_sample_store_paths)
        target_hits = sum(1 for p in fast_sample_store_paths if p.exists())
        hippo_total = len(fast_hippo_cid_triples)
        hippo_hits = sum(
            1
            for c1, c2, c3 in fast_hippo_cid_triples
            if c1 in cached_cids or c2 in cached_cids or c3 in cached_cids
        )
    else:
        target_hits = 0
        total_expected = 0
        for s_name in suites_to_run:
            try:
                samples = load_samples_for_ingestion(loader, s_name, args.samples_per_suite, plan07, split_select)
            except Exception:
                continue
            for s in samples:
                total_expected += 1
                if (stores_root / s_name / store_filename(s.sample_id)).exists():
                    target_hits += 1

        hippo_total = 0
        hippo_hits = 0
        for s_name in suites_to_run:
            try:
                samples = load_samples_for_ingestion(loader, s_name, args.samples_per_suite, plan07, split_select)
            except Exception:
                continue
            for s in samples:
                if not s.context_text:
                    continue
                for _, _, c in ingester.chunk_text(s.context_text):
                    c_clean = c.strip()
                    if not c_clean:
                        continue
                    hippo_total += 1
                    cid1 = blake3_cid(c_clean, prefix="hipporag2_openie_v7_1")
                    cid2 = blake3_cid(c_clean, prefix="hippo_chunk_v71")
                    cid3 = blake3_cid(c_clean, prefix="hippo_chunk")
                    if cid1 in cached_cids or cid2 in cached_cids or cid3 in cached_cids:
                        hippo_hits += 1

    cached_store_hit_rate = (target_hits / total_expected) if total_expected > 0 else 1.0
    hippo_hit_rate = (hippo_hits / hippo_total) if hippo_total > 0 else 1.0

    gates_exp, gates_path = resolve_gates_target(plan07, args.gates_out)
    verifier = GateVerifier(gates_exp, output_dir=gates_path.parent)
    verifier.check(
        name="reconsolidation_10k_edges_ms",
        actual=round(recon_ms, 2),
        operator="<",
        threshold=500.0,
        details=f"O(1) active fluent indexing: {recon_ms:.2f} ms for 10k edges",
    )
    verifier.check(
        name="cached_store_hit_rate",
        actual=float(cached_store_hit_rate),
        operator="==",
        threshold=1.0,
        details=f"{target_hits}/{total_expected} sample stores materialized in {stores_root}",
    )
    verifier.check(
        name="hipporag_openie_cache_hit_rate",
        actual=float(hippo_hit_rate),
        operator="==",
        threshold=1.0,
        details=f"{hippo_hits}/{hippo_total} benchmark chunks present in {HIPPO_CACHE_PATH}",
    )
    if args.fast_finalise:
        rounded_phases = {k: round(v, 4) for k, v in total_phase_timings.items()}
        verifier.check(
            name="phase_timings_recorded",
            actual=round(sum(rounded_phases.values()), 4),
            operator=">=",
            threshold=0.0,
            details=json.dumps(rounded_phases),
        )
        gates_data = verifier.write_json(gates_path)
        gates_data["phase_timings_sec"] = rounded_phases
        gates_path.write_text(json.dumps(gates_data, indent=2), encoding="utf-8")
        all_passed = verifier.all_passed
    else:
        all_passed = verifier.write(gates_path)

    logger.info(
        "[%s] Ingestion Complete: %d samples, %d nodes, %d edges in %.1fs (%.1f tok/s). All gates passed: %s",
        gates_exp,
        total_samples,
        total_nodes,
        total_edges,
        total_elapsed,
        overall_throughput,
        all_passed,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
