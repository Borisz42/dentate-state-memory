"""plan08 S6 RA1 / RA1b: Graphiti worker. Runs in the ISOLATED venv (``.venv-graphiti``), never in the main environment.

Protocol (JSON in, JSON out; one call per process)::

    python scripts/graphiti_worker.py ingest --request req.json --response res.json
    python scripts/graphiti_worker.py search --request req.json --response res.json

``ingest`` (mode ``llm`` = RA1: ``Graphiti.add_episode`` per session / chunk with the local Reader as extractor;
mode ``gliner`` = RA1b: ``Graphiti.add_triplet`` per cached GLiNER-Relex triple, source sentence as the episode, the
edge's ``valid_at`` given so Graphiti's LLM date extraction is skipped; Graphiti's LLM still merges entities and
decides invalidation). ``search`` runs the RRF recipe (BM25 + cosine over edges, BM25 over episodes, no cross-encoder)
and returns edges and episodes with scores.

Rules (brief ``agy_runs/briefs/s6_graphiti.md``): telemetry off (set and asserted before ``graphiti_core`` is
imported), only 127.0.0.1 endpoints (LM Studio, FalkorDB), ingestion persistent and resumable (a marker file per
``group_id`` with counts and a config hash), every LLM call counted by a wrapper around ``OpenAIGenericClient``
(prompt kind, valid structured output yes/no, latency, tokens) and written to a jsonl per sample.

The module itself imports only the standard library; ``graphiti_core`` is imported lazily, so the main environment can
import this file in tests (with fakes) without Graphiti installed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

TELEMETRY_ENV = "GRAPHITI_TELEMETRY_ENABLED"
os.environ[TELEMETRY_ENV] = "false"  # before any graphiti_core import (it reads the variable when it sends events)


def assert_telemetry_off() -> None:
    if os.environ.get(TELEMETRY_ENV, "").lower() != "false":
        raise RuntimeError(f"{TELEMETRY_ENV} must be 'false' in the Graphiti worker")


assert_telemetry_off()

LOCAL_HOSTS = frozenset({"127.0.0.1"})  # 127.0.0.1 only (memory: "localhost" adds ~2 s per request on this PC)
#: kinds of LLM call; the E12 validity gate (i) is taken over GATE_KINDS (extractor / dedup / invalidation / date)
CALL_KINDS = ("extract", "dedup", "invalidate", "date", "other")
GATE_KINDS = ("extract", "dedup", "invalidate", "date")
DEFAULT_CONFIG: dict[str, Any] = {
    "llm_base_url": "http://127.0.0.1:1234/v1",
    "llm_model": "",
    "embed_model": "",
    "embed_base_url": "http://127.0.0.1:1234/v1",
    "embed_dim": 1024,  # Qwen3-Embedding-0.6B native size
    "falkor_host": "127.0.0.1",
    "falkor_port": 6379,
    "temperature": 0.0,
    "llm_max_tokens": 4096,
    "max_coroutines": 4,
    "structured_output_mode": "json_schema",
    "native_thinking": False,  # G9: native thinking off for every LLM call, as for the Dentate Reader
}

# G9 request fields (the same ones src/core/lmstudio_client.py sends with thinking off)
THINKING_OFF_BODY: dict[str, Any] = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}

# --------------------------------------------------------------------------------------------- call classification

_NAME_KIND_PREFIX = (
    ("extract_nodes_and_edges.", "extract"),
    ("extract_edges.extract_timestamps", "date"),
    ("extract_edges.edge", "extract"),
    ("extract_nodes.extract_message", "extract"),
    ("extract_nodes.extract_text", "extract"),
    ("extract_nodes.extract_json", "extract"),
    ("dedupe_nodes.", "dedup"),
    ("dedupe_edges.", "invalidate"),  # one call decides duplicate_facts AND contradicted_facts (invalidation)
)
_MODEL_KIND = {
    "ExtractedEntities": "extract",
    "ExtractedEdges": "extract",
    "CombinedExtraction": "extract",
    "NodeResolutions": "dedup",
    "NodeDuplicate": "dedup",
    "EdgeDuplicate": "invalidate",
    "EdgeTimestamps": "date",
    "BatchEdgeTimestamps": "date",
}


def classify_call(prompt_name: str | None, response_model_name: str | None) -> str:
    """Kind of a Graphiti LLM call from its ``prompt_name`` (preferred) or its response model class name."""
    name = prompt_name or ""
    for prefix, kind in _NAME_KIND_PREFIX:
        if name.startswith(prefix):
            return kind
    return _MODEL_KIND.get(response_model_name or "", "other")


# ------------------------------------------------------------------------------------------------ call log / wrapper

CURRENT_TRIPLE: contextvars.ContextVar[int | None] = contextvars.ContextVar("graphiti_triple", default=None)
CURRENT_EPISODE: contextvars.ContextVar[int | None] = contextvars.ContextVar("graphiti_episode", default=None)
_CALL_ACC: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("graphiti_call_acc", default=None)


class CallLog:
    """In-memory records plus an append-only jsonl (flushed per record, so a crash loses nothing)."""

    def __init__(self, path: str | Path | None = None, truncate: bool = True) -> None:
        self.path = Path(path) if path else None
        self.records: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if truncate:
                self.path.write_text("", encoding="utf-8")

    def add(self, rec: dict[str, Any]) -> None:
        self.records.append(rec)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        return summarize_calls(self.records)


def summarize_calls(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Records are HTTP attempts (orchestrator decision: every call to the LLM is a call, each tenacity retry its own).
    ``valid_rate`` is attempt-level over GATE_KINDS; ``first_attempt_valid_rate`` looks at attempt 1 only."""
    per_kind: dict[str, dict[str, Any]] = {}
    for k in CALL_KINDS:
        rs = [r for r in records if r.get("kind") == k]
        per_kind[k] = {
            "calls": len(rs),
            "valid": sum(1 for r in rs if r.get("valid")),
            "seconds": round(sum(float(r.get("latency_s", 0.0)) for r in rs), 3),
        }
    gate = [r for r in records if r.get("kind") in GATE_KINDS]
    first = [r for r in gate if int(r.get("attempt", 1)) == 1]
    n_gate, n_valid = len(gate), sum(1 for r in gate if r.get("valid"))
    per_triple: Counter[int] = Counter(r["triple"] for r in records if r.get("triple") is not None)
    return {
        "calls_total": len(records),
        "logical_calls": sum(1 for r in records if int(r.get("attempt", 1)) == 1),
        "gate_calls": n_gate,
        "gate_valid": n_valid,
        "valid_rate": (n_valid / n_gate) if n_gate else None,
        "first_attempt_valid_rate": (sum(1 for r in first if r.get("valid")) / len(first)) if first else None,
        "per_kind": per_kind,
        "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in records),
        "completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in records),
        "llm_seconds": round(sum(float(r.get("latency_s", 0.0)) for r in records), 3),
        "triples_with_calls": len(per_triple),
        "calls_by_triple": {str(k): v for k, v in sorted(per_triple.items())},
    }


_CALL_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("graphiti_call_ctx", default=None)


def make_counting_client_class(
    base: type, log_getter: Callable[[], CallLog | None], extra_body: dict[str, Any] | None = None
) -> type:
    """Subclass of ``base`` (``OpenAIGenericClient`` in the worker, a fake in tests) that records every HTTP attempt
    (``_generate_response``, which tenacity retries inside ``generate_response``) as its own record: kind, valid
    structured output yes/no (the reply parses and validates against the response model), attempt number, latency,
    tokens. A failed validation is recorded and the raw result is returned (Graphiti validates by itself); an
    exception is recorded and re-raised to the retry logic. Graphiti swallows some errors; this wrapper sees them first.
    ``extra_body`` (e.g. ``THINKING_OFF_BODY``) is merged into every chat-completions request."""

    class CountingLLMClient(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._install_usage_hook()

        def _install_usage_hook(self) -> None:
            comp = getattr(getattr(getattr(self, "client", None), "chat", None), "completions", None)
            create = getattr(comp, "create", None)
            if comp is None or create is None or getattr(create, "_dentate_counted", False):
                return

            async def counted_create(*a: Any, **kw: Any) -> Any:
                if extra_body:
                    kw["extra_body"] = {**extra_body, **(kw.get("extra_body") or {})}
                resp = await create(*a, **kw)
                acc = _CALL_ACC.get()
                usage = getattr(resp, "usage", None)
                if acc is not None and usage is not None:
                    acc["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                    acc["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                return resp

            counted_create._dentate_counted = True  # type: ignore[attr-defined]
            try:
                comp.create = counted_create
            except Exception:  # pragma: no cover - read-only client objects
                pass

        async def generate_response(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            response_model = kwargs.get("response_model", args[0] if args else None)
            prompt_name = kwargs.get("prompt_name", args[4] if len(args) > 4 else None)
            model_name = getattr(response_model, "__name__", None)
            ctx = {"kind": classify_call(prompt_name, model_name), "prompt_name": prompt_name or "",
                   "model_name": model_name or "", "attempt": 0}
            tok = _CALL_CTX.set(ctx)
            try:
                return await super().generate_response(messages, *args, **kwargs)
            finally:
                _CALL_CTX.reset(tok)

        async def _generate_response(self, messages: Any, response_model: Any = None, *args: Any, **kwargs: Any) -> Any:
            ctx = _CALL_CTX.get() or {"kind": classify_call(None, getattr(response_model, "__name__", None)),
                                      "prompt_name": "", "model_name": getattr(response_model, "__name__", "") or "", "attempt": 0}
            ctx["attempt"] += 1
            acc: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0}
            atok = _CALL_ACC.set(acc)
            t0 = time.perf_counter()
            valid, error, result = False, "", None
            try:
                result = await super()._generate_response(messages, response_model, *args, **kwargs)
                valid = isinstance(result, dict)
                if not valid:
                    error = "not_a_dict"
                elif response_model is not None and hasattr(response_model, "model_validate"):
                    try:
                        response_model.model_validate(result)
                    except Exception as exc:  # recorded; the raw result goes back to Graphiti
                        valid, error = False, f"{type(exc).__name__}: {str(exc)[:200]}"
            except Exception as exc:
                valid, error = False, f"{type(exc).__name__}: {str(exc)[:200]}"
                raise
            finally:
                _CALL_ACC.reset(atok)
                log = log_getter()
                if log is not None:
                    log.add({
                        "kind": ctx["kind"], "prompt_name": ctx["prompt_name"], "response_model": ctx["model_name"],
                        "valid": bool(valid), "error": error, "attempt": ctx["attempt"],
                        "latency_s": round(time.perf_counter() - t0, 4),
                        "prompt_tokens": acc["prompt_tokens"], "completion_tokens": acc["completion_tokens"],
                        "triple": CURRENT_TRIPLE.get(), "episode": CURRENT_EPISODE.get(),
                    })
            return result

    CountingLLMClient.__name__ = "CountingLLMClient"
    return CountingLLMClient


# ------------------------------------------------------------------------------------------------------- helpers


def assert_local_url(url: str) -> None:
    host = urlparse(url if "://" in url else f"http://{url}").hostname or ""
    if host not in LOCAL_HOSTS:
        raise RuntimeError(f"Graphiti worker talks to 127.0.0.1 only (got {url!r})")


def parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def marker_path(state_dir: str | Path, mode: str, group_id: str) -> Path:
    return Path(state_dir) / mode / f"{group_id}.marker.json"


def config_hash(mode: str, cfg: dict[str, Any], payload: list[Any], version: str) -> str:
    """sha256 of the ingestion-relevant configuration and payload (a changed Reader, embedder, version, episode list or
    triple list invalidates an old marker)."""
    keys = ("llm_model", "embed_model", "embed_dim", "temperature", "llm_max_tokens", "structured_output_mode",
            "native_thinking")
    blob = json.dumps(
        {"mode": mode, "cfg": {k: cfg.get(k) for k in keys}, "payload": payload, "graphiti_core": version},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def read_marker(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def edge_name_of(predicate: str) -> str:
    """Graphiti relation names are SCREAMING_SNAKE_CASE."""
    out = "".join(c if c.isalnum() else "_" for c in str(predicate).strip().upper())
    return "_".join(p for p in out.split("_") if p) or "RELATED_TO"


# ------------------------------------------------------------------------------------------------- graphiti types


class _GraphitiTypes:
    """The ``graphiti_core`` classes the ingest loops need, resolved lazily (tests pass a fake with the same names)."""

    def __init__(self) -> None:
        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

        self.EntityEdge, self.EntityNode, self.EpisodicNode, self.EpisodeType = EntityEdge, EntityNode, EpisodicNode, EpisodeType

    @staticmethod
    def utc_now() -> datetime:
        return datetime.now(timezone.utc)


def build_triplet(t: dict[str, Any], group_id: str, types: Any, episode: Any | None = None) -> tuple[Any, Any, Any]:
    """One ``EntityEdge`` per triple: ``fact`` = the rendered proposition, ``valid_at`` = the given event time (given, so
    Graphiti skips its LLM date extraction), ``name`` = the predicate, the source sentence's episode attached."""
    now = types.utc_now()
    src = types.EntityNode(name=str(t["subject"]), group_id=group_id, labels=["Entity"], created_at=now)
    tgt = types.EntityNode(name=str(t["object"]), group_id=group_id, labels=["Entity"], created_at=now)
    valid_at = parse_iso(t["valid_at"]) if t.get("valid_at") else None
    edge = types.EntityEdge(
        group_id=group_id, source_node_uuid=src.uuid, target_node_uuid=tgt.uuid, created_at=now,
        name=edge_name_of(t["predicate"]), fact=str(t["fact"]), valid_at=valid_at, reference_time=valid_at,
        episodes=[episode.uuid] if episode is not None else [],
    )
    return src, edge, tgt


# ------------------------------------------------------------------------------------------------ real backend


def graphiti_version() -> str:
    try:
        from importlib.metadata import version

        return version("graphiti-core")
    except Exception:
        return "unknown"


class _NoCrossEncoder:
    """RRF recipe: no cross-encoder. Graphiti needs an object; calling it is a bug."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:  # pragma: no cover
        raise RuntimeError("the RA1 search recipe has no cross-encoder")


def no_cross_encoder() -> Any:
    """A ``CrossEncoderClient`` subclass instance (Graphiti's pydantic clients model checks the type) that refuses calls.
    Built lazily: ``graphiti_core`` exists only in ``.venv-graphiti``."""
    from graphiti_core.cross_encoder.client import CrossEncoderClient

    class _Refusing(_NoCrossEncoder, CrossEncoderClient):
        pass

    return _Refusing()


def build_graphiti(cfg: dict[str, Any], group_id: str, call_log: CallLog) -> Any:
    """The real ``Graphiti``: FalkorDB driver bound to the ``group_id`` graph, the counting ``OpenAIGenericClient`` against
    LM Studio, the OpenAI-compatible embedder against LM Studio, no cross-encoder."""
    assert_telemetry_off()
    for url in (cfg["llm_base_url"], cfg["embed_base_url"], f"{cfg['falkor_host']}:{cfg['falkor_port']}"):
        assert_local_url(url)
    from graphiti_core import Graphiti
    from graphiti_core.driver.falkordb_driver import FalkorDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    client_cls = make_counting_client_class(
        OpenAIGenericClient, lambda: call_log, None if cfg.get("native_thinking") else THINKING_OFF_BODY
    )
    llm = client_cls(
        config=LLMConfig(
            api_key="lm-studio", model=cfg["llm_model"], small_model=cfg["llm_model"], base_url=cfg["llm_base_url"],
            temperature=float(cfg["temperature"]), max_tokens=int(cfg["llm_max_tokens"]),
        ),
        max_tokens=int(cfg["llm_max_tokens"]),
        structured_output_mode=cfg["structured_output_mode"],
    )
    embedder = OpenAIEmbedder(OpenAIEmbedderConfig(
        embedding_model=cfg["embed_model"], api_key="lm-studio", base_url=cfg["embed_base_url"],
        embedding_dim=int(cfg["embed_dim"]),
    ))
    driver = FalkorDriver(host=cfg["falkor_host"], port=int(cfg["falkor_port"]), database=group_id)
    return Graphiti(
        graph_driver=driver, llm_client=llm, embedder=embedder, cross_encoder=no_cross_encoder(),
        max_coroutines=int(cfg["max_coroutines"]),
    )


class Deps:
    """Injection point: ``make_graphiti(cfg, group_id, call_log)``, ``types`` (lazy), ``search_config(limit)``."""

    def __init__(
        self, make_graphiti: Callable[..., Any] | None = None, types_factory: Callable[[], Any] | None = None,
        version: str | None = None, search_config_factory: Callable[[int], Any] | None = None,
        clear_group: Callable[[Any, str], Any] | None = None,
    ) -> None:
        self.clear_group = clear_group or _clear_group
        self.deterministic_search = make_graphiti is None  # only with the real FalkorDriver (injected fakes have none)
        self.make_graphiti = make_graphiti or build_graphiti
        self.search_config = search_config_factory or search_config
        self._types_factory = types_factory or _GraphitiTypes
        self._types: Any = None
        self.version = version if version is not None else graphiti_version()

    @property
    def types(self) -> Any:
        if self._types is None:
            self._types = self._types_factory()
        return self._types


def search_config(limit: int) -> Any:
    """RRF recipe, no cross-encoder: edges by BM25 + cosine fused with RRF, episodes by BM25 with RRF, no nodes or
    communities."""
    from graphiti_core.search.search_config import (
        EdgeReranker, EdgeSearchConfig, EdgeSearchMethod, EpisodeReranker, EpisodeSearchConfig, EpisodeSearchMethod,
        SearchConfig,
    )

    return SearchConfig(
        edge_config=EdgeSearchConfig(
            search_methods=[EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity], reranker=EdgeReranker.rrf
        ),
        episode_config=EpisodeSearchConfig(search_methods=[EpisodeSearchMethod.bm25], reranker=EpisodeReranker.rrf),
        limit=int(limit),
    )


# --------------------------------------------------------------------------------------------------------- ingest


def _iso(dt: Any) -> str | None:
    return dt.isoformat() if dt is not None else None


async def _clear_group(graphiti: Any, group_id: str) -> None:
    """Delete everything of the group: ``Node`` (all labels), entity nodes and episode nodes explicitly."""
    from graphiti_core.nodes import EntityNode, EpisodicNode, Node

    for cls in (Node, EntityNode, EpisodicNode):
        try:
            await cls.delete_by_group_id(graphiti.driver, group_id)
        except Exception as exc:  # a missing graph is fine
            print(f"[graphiti_worker] clear group {group_id} ({cls.__name__}): {type(exc).__name__}: {exc}", file=sys.stderr)


async def ingest_episodes(graphiti: Any, req: dict[str, Any], types: Any) -> dict[str, Any]:
    """RA1: ``add_episode`` per session / chunk, sequentially in chronological order (Graphiti's requirement)."""
    group_id = req["group_id"]
    index: dict[str, int] = {}
    failed: list[dict[str, Any]] = []
    n_edges = 0
    for ordinal, ep in enumerate(req["episodes"]):
        tok = CURRENT_EPISODE.set(ordinal)
        try:
            res = await graphiti.add_episode(
                name=ep["name"], episode_body=ep["body"],
                source_description=ep.get("source_description", "dentate dev sample"),
                reference_time=parse_iso(ep["reference_time"]),
                source=types.EpisodeType[ep.get("source", "text")], group_id=group_id,
            )
            index[res.episode.uuid] = ordinal
            n_edges += len(getattr(res, "edges", []) or [])
        except Exception as exc:
            failed.append({"episode": ordinal, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        finally:
            CURRENT_EPISODE.reset(tok)
    return {
        "episode_index": index, "episodes": len(req["episodes"]), "episodes_ok": len(index), "failed": failed,
        "edges_added": n_edges,
    }


async def ingest_triples(graphiti: Any, req: dict[str, Any], types: Any) -> dict[str, Any]:
    """RA1b: ``add_triplet`` per cached triple. The source sentence is saved as an ``EpisodicNode`` (one per distinct
    sentence) that the edge points to; Graphiti's LLM merges the entities and decides duplicates / invalidation."""
    group_id = req["group_id"]
    driver = graphiti.driver
    episodes: dict[str, Any] = {}  # sentence -> EpisodicNode
    order: list[str] = []
    failed: list[dict[str, Any]] = []
    n_edges = 0
    doc_pos: dict[str, int] = {}  # sentence -> its document position (the triples carry it; arm_fidelity's doc-order check)
    for t in req["triples"]:
        if t.get("doc_pos") is not None:
            k = str(t.get("source_sentence") or t["fact"])
            doc_pos[k] = min(doc_pos.get(k, int(t["doc_pos"])), int(t["doc_pos"]))
    for i, t in enumerate(req["triples"]):
        tok = CURRENT_TRIPLE.set(i)
        try:
            sent = str(t.get("source_sentence") or t["fact"])
            ep = episodes.get(sent)
            if ep is None:
                valid_at = parse_iso(t["valid_at"]) if t.get("valid_at") else types.utc_now()
                ep = types.EpisodicNode(
                    name=f"sentence_{len(episodes)}", group_id=group_id, labels=[], source=types.EpisodeType.text,
                    source_description=t.get("source_description", "dentate dev sample sentence"), content=sent,
                    valid_at=valid_at, created_at=types.utc_now(), entity_edges=[],
                )
                await ep.save(driver)
                episodes[sent] = ep
                order.append(sent)
            src, edge, tgt = build_triplet(t, group_id, types, ep)
            res = await graphiti.add_triplet(src, edge, tgt, ep)
            for e in res.edges:
                if e.uuid not in ep.entity_edges:
                    ep.entity_edges.append(e.uuid)
            n_edges += len(res.edges)
        except Exception as exc:
            failed.append({"triple": i, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        finally:
            CURRENT_TRIPLE.reset(tok)
    for sent in order:  # persist the episode -> edge links
        try:
            await episodes[sent].save(driver)
        except Exception as exc:
            failed.append({"episode_save": sent[:40], "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    return {
        "episode_index": {episodes[s].uuid: doc_pos.get(s, n) for n, s in enumerate(order)}, "episodes": len(order),
        "triples": len(req["triples"]), "triples_ok": len(req["triples"]) - sum(1 for f in failed if "triple" in f),
        "failed": failed, "edges_added": n_edges,
    }


async def cmd_ingest(req: dict[str, Any], deps: Deps) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **req["config"]}
    mode, group_id = req["mode"], req["group_id"]
    if mode not in ("llm", "gliner"):
        raise ValueError(f"unknown mode {mode!r}")
    payload = req["episodes"] if mode == "llm" else req["triples"]
    chash = config_hash(mode, cfg, payload, deps.version)
    if cfg.get("fulltext_symbol_fix", True) and deps.deterministic_search:
        _drop_symbol_only_terms()
    mpath = marker_path(req["state_dir"], mode, group_id)
    marker = read_marker(mpath)
    if (marker is not None and marker.get("config_hash") == chash and marker.get("complete", True)
            and not req.get("force")):
        return {
            "ok": True, "resumed": True, "group_id": group_id, "marker_path": str(mpath), "counts": marker["counts"],
            "ingest_seconds": marker.get("ingest_seconds", 0.0), "llm": marker.get("llm", {}),
            "calls_path": marker.get("calls_path", ""), "time_kind": marker.get("time_kind", ""),
        }
    log = CallLog(req["calls_path"], truncate=True)
    t0 = time.perf_counter()
    graphiti = deps.make_graphiti(cfg, group_id, log)
    try:
        # every non-resumed ingest starts from an empty group, marker or not (a crash may have left a partial graph)
        await deps.clear_group(graphiti, group_id)
        await graphiti.build_indices_and_constraints()
        counts = await (ingest_episodes if mode == "llm" else ingest_triples)(graphiti, req, deps.types)
    finally:
        close = getattr(graphiti, "close", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass
    seconds = round(time.perf_counter() - t0, 3)
    llm = log.summary()
    index = counts.pop("episode_index")
    out_marker = {
        "group_id": group_id, "sample_id": req.get("sample_id", ""), "mode": mode, "config_hash": chash,
        "graphiti_core": deps.version, "counts": counts, "episode_index": index, "ingest_seconds": seconds,
        "llm": llm, "calls_path": str(req["calls_path"]), "time_kind": req.get("time_kind", ""),
        "complete": not counts.get("failed"), "failures": counts.get("failed", []),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(mpath, out_marker)
    return {
        "ok": True, "resumed": False, "complete": out_marker["complete"], "group_id": group_id,
        "marker_path": str(mpath), "counts": counts,
        "ingest_seconds": seconds, "llm": llm, "calls_path": str(req["calls_path"]),
        "time_kind": req.get("time_kind", ""),
    }


# ---------------------------------------------------------------------------------------------------------- search


def _drop_symbol_only_terms() -> Callable[[], None]:
    """plan09 E-K3 deviation (ingestion AND search): graphiti-core 0.31.2 builds the FalkorDB fulltext query from the words of the
    text; a word that is only a symbol (a bare ``_``) becomes a term RediSearch rejects (``Syntax error ... near part``), and the
    triple that issued it is lost (4 triples in attempt 5). Drop words without a letter or digit after the library's own sanitising.
    Queries that were valid are unchanged."""
    import graphiti_core.driver.falkordb.fulltext as ft

    orig = ft.sanitize_falkor_fulltext_query

    def patched(query: str) -> str:
        return " ".join(w for w in orig(query).split() if any(c.isalnum() for c in w))

    ft.sanitize_falkor_fulltext_query = patched  # type: ignore[assignment]

    def restore() -> None:
        ft.sanitize_falkor_fulltext_query = orig  # type: ignore[assignment]

    return restore


def _drop_group_clause_for_search() -> Callable[[], None]:
    """plan09 E-K3 deviation (search only). Graphiti's FalkorDB fulltext query is ``(@group_id:"<g>") (term | term ...)``. The
    group_id clause is a FULLTEXT term of every document of the graph, so it adds a score component that, measured on the GCP
    attempt-5 dump, differs on every RDB load (terms alone and the group clause alone are stable, their combination is not).
    A graph holds exactly one group and the Cypher ``group_id IN $group_ids`` filter that follows still scopes the result, so
    dropping the clause from the fulltext string changes no result set, only removes that score artefact."""
    from graphiti_core.driver.falkordb_driver import FalkorDriver

    orig = FalkorDriver.build_fulltext_query

    def patched(self: Any, query: str, group_ids: Any = None, max_query_length: int = 128) -> str:
        return orig(self, query, None, max_query_length)

    FalkorDriver.build_fulltext_query = patched  # type: ignore[method-assign]

    def restore() -> None:
        FalkorDriver.build_fulltext_query = orig  # type: ignore[method-assign]

    return restore


def _tiebreak_search_queries() -> Callable[[], None]:
    """Secondary sort key ``uuid ASC`` on the edge / episode search queries (``ORDER BY score DESC LIMIT $limit``), so equal
    scores come back in a fixed order (Graphiti adds none). Candidate sets, scores and the RRF recipe are untouched."""
    import re as _re

    from graphiti_core.driver.falkordb_driver import FalkorDriver

    orig = FalkorDriver.execute_query
    pat = _re.compile(r"ORDER BY score DESC(\s+)LIMIT \$limit")

    def fix(cypher: Any) -> Any:
        if isinstance(cypher, str) and "RETURN" in cypher and "AS uuid" in cypher:
            return pat.sub(lambda m: "ORDER BY score DESC, uuid ASC" + m.group(1) + "LIMIT $limit", cypher)
        return cypher

    async def patched(self: Any, cypher_query_: Any, **kwargs: Any) -> Any:
        return await orig(self, fix(cypher_query_), **kwargs)

    FalkorDriver.execute_query = patched  # type: ignore[method-assign]

    def restore() -> None:
        FalkorDriver.execute_query = orig  # type: ignore[method-assign]

    return restore


def install_search_determinism() -> Callable[[], None]:
    """Both search-only changes; returns one restore function. Ingestion never calls this."""
    undo = [_drop_symbol_only_terms(), _drop_group_clause_for_search(), _tiebreak_search_queries()]

    def restore() -> None:
        for u in reversed(undo):
            u()

    return restore


async def cmd_search(req: dict[str, Any], deps: Deps) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **req["config"]}
    mode, group_id = req["mode"], req["group_id"]
    marker = read_marker(marker_path(req["state_dir"], mode, group_id))
    if marker is None:
        raise RuntimeError(f"group {group_id} is not ingested (no marker); ingest before search")
    index: dict[str, int] = marker.get("episode_index", {})
    edge_limit, episode_limit = int(req["edge_limit"]), int(req["episode_limit"])
    log = CallLog(None)
    restore_search = install_search_determinism() if cfg.get("search_determinism", True) and deps.deterministic_search else (lambda: None)
    graphiti = deps.make_graphiti(cfg, group_id, log)
    t0 = time.perf_counter()
    try:
        qvec = None
        if req.get("embed_query"):  # the instruction-formatted query (embedding_query.py), embedded by Graphiti's embedder
            qvec = await graphiti.embedder.create(input_data=[req["embed_query"]])
        res = await graphiti.search_(
            req["query"], deps.search_config(max(edge_limit, episode_limit)), group_ids=[group_id], query_vector=qvec
        )
    finally:
        close = getattr(graphiti, "close", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass
        restore_search()
    edges = []
    for e, s in zip(res.edges[:edge_limit], list(res.edge_reranker_scores)[:edge_limit] + [0.0] * edge_limit):
        pos = [index[u] for u in (e.episodes or []) if u in index]
        edges.append({
            "uuid": e.uuid, "name": e.name, "fact": e.fact, "valid_at": _iso(e.valid_at), "invalid_at": _iso(e.invalid_at),
            "expired_at": _iso(e.expired_at), "score": float(s), "episodes": list(e.episodes or []),
            "position": min(pos) if pos else None,
        })
    episodes = []
    for ep, s in zip(res.episodes[:episode_limit], list(res.episode_reranker_scores)[:episode_limit] + [0.0] * episode_limit):
        episodes.append({
            "uuid": ep.uuid, "name": ep.name, "content": ep.content, "valid_at": _iso(ep.valid_at), "score": float(s),
            "position": index.get(ep.uuid),
        })
    return {
        "ok": True, "group_id": group_id, "edges": edges, "episodes": episodes,
        "search_seconds": round(time.perf_counter() - t0, 4), "recipe": "edge:bm25+cosine/rrf episode:bm25/rrf no-cross-encoder",
    }


# ------------------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None, deps: Deps | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("command", choices=("ingest", "search"))
    ap.add_argument("--request", required=True)
    ap.add_argument("--response", required=True)
    args = ap.parse_args(argv)
    assert_telemetry_off()
    deps = deps or Deps()
    resp_path = Path(args.response)
    try:
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
        run = cmd_ingest if args.command == "ingest" else cmd_search
        out = asyncio.run(run(req, deps))
        write_json_atomic(resp_path, out)
        return 0
    except Exception as exc:
        write_json_atomic(resp_path, {
            "ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:],
        })
        return 1


if __name__ == "__main__":
    sys.exit(main())
