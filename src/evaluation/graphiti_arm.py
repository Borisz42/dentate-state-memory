"""plan08 S6 RA1 / RA1b: the Graphiti baseline arms ``graphiti_llm`` and ``graphiti_gliner`` (main environment).

Graphiti lives in an isolated venv (``.venv-graphiti``); this module never imports it. The arm calls
``scripts/graphiti_worker.py`` (a subprocess, JSON files in / out, one FalkorDB graph per sample = ``group_id``):

* ``graphiti_llm``    RA1  : extraction LLM, invalidation LLM. ``Graphiti.add_episode`` per session (LongMemEval_S) or
                              sentence chunk (BABILong) with the Reader (LM Studio) as extractor.
* ``graphiti_gliner`` RA1b : extraction GLiNER-Relex (the cached v9 store's edges), invalidation LLM.
                              ``Graphiti.add_triplet`` per cached triple, ``valid_at`` = the edge's event time (below),
                              the source sentence as the episode. The **primary** Graphiti comparison.

Answering is the shared baseline machinery (``_BudgetedPassageMixin``): the facts (edges) then the episodes of
Graphiti's RRF search, packed first-fit rank order under ``TokenBudgeter(B)`` (the Reader's tokenizer, P8-E), shown in
that rank order, one Reader call with the R2 contract; no Stream 1, no critics (P8-A). Scope: LongMemEval_S and BABILong
qa1-3 at <= 16K; every other suite raises ``GraphitiScopeError``.

``valid_at`` of an RA1b edge (documented mapping): the edge's ``t_start`` (the clock Dentate itself uses) mapped
monotonically to a datetime. Suites with session dates (LongMemEval_S): the session date of the edge's provenance plus
one second per distinct ``t_start`` within that session (an edge whose session is unknown carries the previous
session's date forward). Others (BABILong): ``2000-01-01T00:00Z`` + dense rank of ``t_start`` in minutes. RB1 (event
time) was not adopted (S4, E17), so no RB1 time is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.core.paths import data_rel
from src.core.paths import data_path, guard_write
from src.core.lmstudio_client import DEFAULT_EMBEDDING_MODEL, DEFAULT_WORKHORSE_LLM, AsyncLMStudioClient
from src.core.types import ArmFallbackError, RoleType
from src.evaluation.arm_fidelity import require_nonempty_ranking, retrieval_trace_fields
from src.evaluation.benchmarks import BenchmarkSample
from src.evaluation.budget import ScoredPassage
from src.evaluation.literature_baselines import (
    RankedCandidates,
    _BudgetedPassageMixin,
    _RankCache,
    _rank_key,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = REPO_ROOT / "scripts" / "graphiti_worker.py"
DEFAULT_STATE_DIR = data_path("cache", "graphiti")
SCOPE_SUITES = ("longmemeval_s", "babilong_qa1", "babilong_qa2", "babilong_qa3")
SCOPE_MAX_TOKENS = 16384
SYNTHETIC_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
MODES = {"graphiti_llm": "llm", "graphiti_gliner": "gliner"}
EDGE_LIMIT = 20
EPISODE_LIMIT = 10
EPISODE_WORDS = 150  # sentence chunks of about one Dense-RAG chunk (BABILong); LongMemEval sessions are cut above this x 4
SESSION_EPISODE_WORDS = 600


class GraphitiScopeError(ValueError):
    """The sample is outside the RA1 scope (LongMemEval_S and BABILong qa1-3 at <= 16K)."""


class GraphitiWorkerError(RuntimeError):
    """The worker subprocess failed (message carries its error and stderr tail)."""


def check_scope(sample: BenchmarkSample) -> None:
    if sample.suite not in SCOPE_SUITES:
        raise GraphitiScopeError(
            f"Graphiti arms are only defined on {SCOPE_SUITES} (plan08 RA1); got suite {sample.suite!r}"
        )
    n = int(getattr(sample, "context_length_tokens", 0) or 0)
    if sample.suite.startswith("babilong") and n > SCOPE_MAX_TOKENS:
        raise GraphitiScopeError(f"BABILong sample {sample.sample_id} has {n} tokens; Graphiti scope is <= {SCOPE_MAX_TOKENS}")


def group_id_for(mode: str, suite: str, sample_id: str, reader_model: str) -> str:
    """Graphiti ``group_id`` (ASCII alphanumerics, dash, underscore): one graph per (mode, sample, Reader)."""
    h = hashlib.sha1(f"{suite}|{sample_id}|{reader_model}".encode("utf-8")).hexdigest()[:16]
    return f"dentate_{mode}_{h}"


# ------------------------------------------------------------------------------------------------ episodes (RA1)

_SESSION_RE = re.compile(r"(?:^|\n)### Session (\d+):\nSession Date: ([^\n]*)\nSession Content:\n")
_DT_RE = re.compile(r"(\d{4})[/-](\d{2})[/-](\d{2})(?:\D+(\d{1,2}):(\d{2}))?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def parse_session_datetime(text: str) -> datetime | None:
    m = _DT_RE.search(text or "")
    if not m:
        return None
    try:
        return datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4] or 0), int(m[5] or 0), tzinfo=timezone.utc)
    except ValueError:
        return None


def _pack_units(units: list[str], max_words: int, joiner: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    n = 0
    for u in units:
        w = len(u.split())
        if cur and n + w > max_words:
            out.append(joiner.join(cur))
            cur, n = [], 0
        cur.append(u)
        n += w
    if cur:
        out.append(joiner.join(cur))
    return out


def episodes_from_text(suite: str, context_text: str, chunk_words: int = EPISODE_WORDS) -> tuple[list[dict[str, Any]], str]:
    """RA1 episodes and the time kind. LongMemEval_S: one episode per session (cut at turn boundaries above
    ``4 x chunk_words`` words), ``source=message``, reference time = the session date. Otherwise: sentence chunks of about
    ``chunk_words`` words, ``source=text``, reference time = epoch + one minute per episode."""
    raw = str(context_text or "").strip()
    heads = list(_SESSION_RE.finditer(raw))
    eps: list[dict[str, Any]] = []
    if heads:
        for i, m in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(raw)
            body = raw[m.end():end].strip()
            ref = parse_session_datetime(m.group(2)) or (SYNTHETIC_EPOCH + timedelta(days=i))
            parts = _pack_units([p for p in re.split(r"\n\s*\n", body) if p.strip()], SESSION_EPISODE_WORDS, "\n\n") or [body]
            for k, part in enumerate(parts):
                eps.append({
                    "name": f"session_{m.group(1)}_part_{k}", "body": part, "source": "message",
                    "reference_time": (ref + timedelta(seconds=k)).isoformat(),
                    "source_description": f"conversation session {m.group(1)} dated {m.group(2).strip()}",
                })
        return eps, "session_date"
    sents = [s.strip() for s in _SENT_RE.split(raw) if s.strip()]
    for i, chunk in enumerate(_pack_units(sents, chunk_words, " ") or ([raw] if raw else [])):
        eps.append({
            "name": f"chunk_{i}", "body": chunk, "source": "text",
            "reference_time": (SYNTHETIC_EPOCH + timedelta(minutes=i)).isoformat(),
            "source_description": f"{suite} document chunk {i}",
        })
    return eps, "synthetic_clock"


# ---------------------------------------------------------------------------------------------- triples (RA1b)


def triples_from_store(store: Any, context_text: str, renderer: Any | None = None) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """One triple dict per store edge that has a subject and an object (all edges, closed intervals included: Graphiti's
    LLM decides invalidation, not Dentate's rule). Returns ``(triples, time_kind, stats)``; see the module docstring for
    ``valid_at``. ``fact`` is the rendered proposition (``MemoryRenderer.render_edge_nl``), ``source_sentence`` the
    sentence of the provenance chunk that mentions most of the edge's entities."""
    from src.ingestion.event_time import anchor_from_ranges, edge_sentence, session_anchor_ranges

    if renderer is None:
        from src.pipeline.memory_renderer import MemoryRenderer

        renderer = MemoryRenderer()
    nodes = store.get_all_nodes()
    provs = store.get_all_provenance()
    edges = sorted(store.get_all_edges(), key=lambda e: (e.t_start, e.edge_id))
    ranges = session_anchor_ranges(context_text)
    stats = {"edges": len(edges), "skipped_no_subject_or_object": 0, "anchored": 0}
    rows: list[dict[str, Any]] = []
    last_anchor: date | None = None
    for e in edges:
        scid = e.subject_cids
        ocid = e.object_cids or e.get_role_cids(RoleType.ATTRIBUTE)
        if not scid or not ocid or scid[0] not in nodes or ocid[0] not in nodes:
            stats["skipped_no_subject_or_object"] += 1
            continue
        subj, obj = nodes[scid[0]].name, nodes[ocid[0]].name
        prov = provs.get(e.provenance_id)
        text = prov.verbatim_text if prov is not None else ""
        anchor = anchor_from_ranges(ranges, int(prov.char_start)) if (ranges and prov is not None) else None
        if anchor is None and text:
            own = session_anchor_ranges(text)
            anchor = own[0][2] if own else None
        if anchor is not None:
            stats["anchored"] += 1
            last_anchor = anchor
        sent = edge_sentence(text, [subj, obj]) if text else ""
        at = text.find(sent) if sent else -1
        doc_key = (str(prov.doc_id), int(prov.chunk_index), int(prov.char_start) + max(at, 0)) if prov is not None else None
        rows.append({
            "doc_key": doc_key, "t_start": int(e.t_start), "anchor": anchor if anchor is not None else last_anchor, "subject": subj,
            "predicate": e.predicate, "object": obj, "fact": renderer.render_edge_nl(e, nodes),
            "source_sentence": sent, "edge_id": int(e.edge_id),
        })
    first_anchor = next((r["anchor"] for r in rows if r["anchor"] is not None), None)
    session_kind = first_anchor is not None
    doc_rank = {k: n for n, k in enumerate(sorted({r["doc_key"] for r in rows if r["doc_key"] is not None}))}
    rank_in_day: dict[date, dict[int, int]] = {}
    dense: dict[int, int] = {}
    triples: list[dict[str, Any]] = []
    for r in rows:
        if session_kind:
            day = r["anchor"] or first_anchor  # edges before the first known session take its date
            ranks = rank_in_day.setdefault(day, {})
            sec = ranks.setdefault(r["t_start"], len(ranks))
            valid = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(seconds=min(sec, 86399))
        else:
            valid = SYNTHETIC_EPOCH + timedelta(minutes=dense.setdefault(r["t_start"], len(dense)))
        triples.append({
            "idx": len(triples), "subject": r["subject"], "predicate": r["predicate"], "object": r["object"],
            "fact": r["fact"], "source_sentence": r["source_sentence"] or r["fact"], "valid_at": valid.isoformat(),
            "t_start": r["t_start"], "edge_id": r["edge_id"],
            "doc_pos": doc_rank.get(r["doc_key"]),  # document position of the source sentence (provenance order)
            "source_description": "cached GLiNER-Relex triple source sentence",
        })
    return triples, ("session_date" if session_kind else "synthetic_clock"), stats


# ------------------------------------------------------------------------------------------------ worker client


def find_graphiti_python() -> Path:
    cands = [os.environ.get("GRAPHITI_PYTHON", "")]
    for root in (REPO_ROOT, REPO_ROOT.parent.parent / "dentate"):
        cands += [str(root / ".venv-graphiti" / "Scripts" / "python.exe"), str(root / ".venv-graphiti" / "bin" / "python")]
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    raise GraphitiWorkerError("Graphiti venv python not found: set GRAPHITI_PYTHON or create .venv-graphiti")


def worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GRAPHITI_TELEMETRY_ENABLED"] = "false"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill a worker subprocess and its children (Windows: ``taskkill /T``)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


class GraphitiWorkerClient:
    """Runs one worker command in the Graphiti venv: request JSON -> subprocess -> response JSON."""

    def __init__(self, python: Path | str | None = None, worker: Path | str | None = None, timeout_s: float = 7200.0) -> None:
        self.python = Path(python) if python else None
        self.worker = Path(worker) if worker else WORKER_SCRIPT
        self.timeout_s = timeout_s
        self._procs: set[subprocess.Popen] = set()
        self._procs_lock = threading.Lock()
        self._killed = False

    def kill_all(self) -> int:
        """Kill every running worker subprocess (and its children); the blocked ``run`` calls raise ``GraphitiWorkerError``.
        Used by a wall-clock cap. Returns the number of processes killed."""
        with self._procs_lock:
            self._killed = True
            procs = list(self._procs)
        n = 0
        for p in procs:
            if p.poll() is None:
                _kill_tree(p)
                n += 1
        return n

    def run(self, cmd: str, request: dict[str, Any]) -> dict[str, Any]:
        python = self.python or find_graphiti_python()
        with tempfile.TemporaryDirectory(prefix="graphiti_req_") as td:
            req_p, res_p = Path(td) / "request.json", Path(td) / "response.json"
            req_p.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
            with self._procs_lock:
                if self._killed:
                    raise GraphitiWorkerError(f"graphiti worker {cmd} cancelled before start")
                popen = subprocess.Popen(
                    [str(python), "-X", "utf8", str(self.worker), cmd, "--request", str(req_p), "--response", str(res_p)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                    env=worker_env(), cwd=str(REPO_ROOT),
                )
                self._procs.add(popen)
            try:
                try:
                    _out, err = popen.communicate(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    _kill_tree(popen)
                    popen.communicate()
                    raise
            finally:
                with self._procs_lock:
                    self._procs.discard(popen)
            killed = self._killed
            resp = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {"ok": False, "error": "no response file"}
        if killed and (popen.returncode != 0 or not resp.get("ok")):
            raise GraphitiWorkerError(f"graphiti worker {cmd} killed (cancelled)")
        if popen.returncode != 0 or not resp.get("ok"):
            raise GraphitiWorkerError(f"graphiti worker {cmd} failed: {resp.get('error')} | stderr: {(err or '')[-800:]}")
        return resp

    async def arun(self, cmd: str, request: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self.run, cmd, request)


# -------------------------------------------------------------------------------------------------------- the arm


def render_edge(e: dict[str, Any], time_kind: str) -> str:
    """Zep's fact line. Real session dates: ``- fact (Date range: from - until)``; under a synthetic clock the dates mean
    nothing to the Reader, so only a superseded fact is marked."""
    fact = str(e.get("fact", "")).strip()
    if time_kind == "session_date":
        v = (e.get("valid_at") or "")[:10] or "unknown"
        end = (e.get("invalid_at") or e.get("expired_at") or "")[:10] or "present"
        return f"- {fact} (Date range: {v} - {end})"
    return f"- {fact}" + (" (superseded)" if (e.get("invalid_at") or e.get("expired_at")) else "")


class GraphitiArm(_BudgetedPassageMixin):
    """Base class of the two Graphiti arms; ``mode`` is ``"llm"`` (RA1) or ``"gliner"`` (RA1b)."""

    arm_id: str = "graphiti_llm"
    display_name: str = "Graphiti (LLM extraction, LLM invalidation)"
    mode: str = "llm"
    requires_budget = True
    budget_prompt_header = "Context Passages:"
    budget_reader_kind = "rag"

    def __init__(
        self,
        client: AsyncLMStudioClient | None = None,
        ingester: Any | None = None,
        thinking_budget: int = 0,
        prompt_style: str = "one_shot_exemplar",
        render_mode: str = "natural",
        reasoning_directive: str | None = None,
        max_tokens: int | None = None,
        reasoning_config: str | None = "__default__",
        require_cache: bool = False,
        stores_dir: Path | str = data_rel("cache", "stores"),
        extractor_id: str = "gliner_relex_v9_0",
        worker: Any | None = None,
        state_dir: Path | str | None = None,
        reader_model: str | None = None,
        embed_model: str | None = None,
        graphiti_config: dict[str, Any] | None = None,
        edge_limit: int = EDGE_LIMIT,
        episode_limit: int = EPISODE_LIMIT,
        instruct_query: bool = True,
        ingest_concurrency: int = 1,
        worker_timeout_s: float | None = None,
        **kwargs: Any,
    ) -> None:
        self.client, self.ingester = client, ingester
        self.thinking_budget, self.prompt_style, self.render_mode = thinking_budget, prompt_style, render_mode
        self.reasoning_directive, self.max_tokens, self.reasoning_config = reasoning_directive, max_tokens, reasoning_config
        self.require_cache = require_cache
        self.stores_dir, self.extractor_id = Path(stores_dir), extractor_id
        self.worker = worker if worker is not None else (
            GraphitiWorkerClient() if worker_timeout_s is None else GraphitiWorkerClient(timeout_s=float(worker_timeout_s))
        )
        self.state_dir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
        cfg_obj = getattr(client, "config", None)
        self.reader_model = reader_model or getattr(cfg_obj, "reader_model", None) or DEFAULT_WORKHORSE_LLM
        self.embed_model = embed_model or getattr(cfg_obj, "embed_model", None) or DEFAULT_EMBEDDING_MODEL
        self.graphiti_config = {
            "llm_model": self.reader_model, "embed_model": self.embed_model, **(graphiti_config or {}),
        }
        self.edge_limit, self.episode_limit, self.instruct_query = int(edge_limit), int(episode_limit), bool(instruct_query)
        self.top_k = self.edge_limit + self.episode_limit
        self.tuned = None
        self.tuned_key = self.arm_id
        self.ingest_concurrency = max(1, int(ingest_concurrency))
        self._gid_locks: dict[str, asyncio.Lock] = {}  # one lock per group_id: the same sample is never ingested twice at once
        self._ingest_sem: asyncio.Semaphore | None = None  # shared bound over all samples, created inside the running loop
        self._ingested: dict[str, dict[str, Any]] = {}

    # -- payload ------------------------------------------------------------------------------------------------
    def _payload(self, sample: BenchmarkSample) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """``({"episodes": ...} or {"triples": ...}, time_kind, build stats)``."""
        if self.mode == "llm":
            eps, kind = episodes_from_text(sample.suite, sample.context_text)
            return {"episodes": eps}, kind, {"episodes": len(eps)}
        from src.evaluation.literature_baselines import load_cached_store

        store = load_cached_store(self.stores_dir, self.extractor_id, sample, require_cache=True)
        if store is None:  # pragma: no cover - require_cache=True raises
            raise ArmFallbackError(f"[{self.arm_id}] no cached store for {sample.sample_id}")
        try:
            triples, kind, stats = triples_from_store(store, sample.context_text)
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                close()
        if not triples:
            raise ArmFallbackError(f"[{self.arm_id}] the cached store of {sample.sample_id} has no triples")
        return {"triples": triples}, kind, stats

    def group_id(self, sample: BenchmarkSample) -> str:
        return group_id_for(self.mode, sample.suite, sample.sample_id, self.reader_model)

    def _request(self, sample: BenchmarkSample, **extra: Any) -> dict[str, Any]:
        return {
            "mode": self.mode, "group_id": self.group_id(sample), "sample_id": sample.sample_id,
            "config": dict(self.graphiti_config), "state_dir": str(self.state_dir), **extra,
        }

    # -- ingest / search ----------------------------------------------------------------------------------------
    async def ingest_sample(self, sample: BenchmarkSample, force: bool = False) -> dict[str, Any]:
        """Ingest ``sample`` into its Graphiti graph unless a marker with the same config hash exists (resumable).
        Returns the worker response (counts, LLM-call summary, ``resumed``) plus ``time_kind`` and build stats."""
        guard_write(self.state_dir)  # the Graphiti worker writes its state here (DENTATE_DATA_ROOT is read-only)
        check_scope(sample)
        gid = self.group_id(sample)
        if self._ingest_sem is None:
            self._ingest_sem = asyncio.Semaphore(self.ingest_concurrency)
        lock = self._gid_locks.setdefault(gid, asyncio.Lock())
        async with lock:  # same sample: the second caller waits, then hits the cache
            if gid in self._ingested and not force:
                return self._ingested[gid]
            async with self._ingest_sem:  # at most ``ingest_concurrency`` samples in flight (default 1 = sequential)
                payload, kind, stats = await asyncio.to_thread(self._payload, sample)
                calls = self.state_dir / self.mode / f"{gid}.calls.jsonl"
                # worker.arun runs the subprocess in a thread (asyncio.to_thread), so the event loop stays free
                res = await self.worker.arun("ingest", self._request(
                    sample, **payload, time_kind=kind, calls_path=str(calls), force=force,
                ))
                res = {**res, "time_kind": kind, "build_stats": stats}
                self._ingested[gid] = res
                return res

    async def ranked_candidates(self, sample: BenchmarkSample) -> RankedCandidates:
        cache = self.__dict__.setdefault("_rank_cache", _RankCache())
        return await cache.get_or_compute(_rank_key(sample), lambda: self._compute_ranking(sample))

    def _embed_query(self, query: str) -> str | None:
        if not self.instruct_query:
            return None
        from src.core.embedding_query import format_embedding_query

        return format_embedding_query(query, "passage")

    async def _compute_ranking(self, sample: BenchmarkSample) -> RankedCandidates:
        t_ing = time.perf_counter()
        ing = await self.ingest_sample(sample)
        ingest_wall_ms = (time.perf_counter() - t_ing) * 1000.0
        t_ret = time.perf_counter()
        res = await self.worker.arun("search", self._request(
            sample, query=sample.query, embed_query=self._embed_query(sample.query), edge_limit=self.edge_limit,
            episode_limit=self.episode_limit,
        ))
        kind = ing.get("time_kind", "synthetic_clock")
        texts: list[str] = [render_edge(e, kind) for e in res.get("edges", [])]
        positions: list[int | None] = [e.get("position") for e in res.get("edges", [])]
        scores = [float(e.get("score", 0.0)) for e in res.get("edges", [])]
        for ep in res.get("episodes", []):
            texts.append(str(ep.get("content", "")).strip())
            positions.append(ep.get("position"))
            scores.append(float(ep.get("score", 0.0)))
        keep = [i for i, t in enumerate(texts) if t.strip()]
        require_nonempty_ranking(self.arm_id, sample.sample_id, keep, self.require_cache)
        n_total = int(ing.get("counts", {}).get("episodes", 0) or len(keep))
        order = list(range(len(keep)))
        # passage ids are rank positions, so the packer's document-order display is the rank order (facts, then episodes)
        passages = [ScoredPassage(n, texts[i], scores[i]) for n, i in enumerate(keep)]
        doc_pos = [positions[i] if positions[i] is not None else n_total for i in keep]
        trace = retrieval_trace_fields(f"graphiti_{self.mode}_rrf", [texts[i] for i in keep], doc_pos, max(n_total, len(keep)), self.top_k)
        llm = ing.get("llm", {}) or {}
        n_triples = int(ing.get("counts", {}).get("triples", 0) or 0)
        extras = {
            "graphiti_mode": self.mode, "graphiti_group_id": self.group_id(sample), "graphiti_time_kind": kind,
            "graphiti_ingest_resumed": bool(ing.get("resumed")), "graphiti_ingest_seconds": float(ing.get("ingest_seconds", 0.0)),
            "graphiti_ingest_counts": ing.get("counts", {}), "graphiti_llm_calls": int(llm.get("calls_total", 0) or 0),
            "graphiti_llm_valid_rate": llm.get("valid_rate"),
            "graphiti_llm_calls_per_triple": (llm.get("calls_total", 0) / n_triples) if n_triples else None,
            "graphiti_edges": len(res.get("edges", [])), "graphiti_episodes": len(res.get("episodes", [])),
            "graphiti_search_seconds": res.get("search_seconds"), "graphiti_recipe": res.get("recipe"),
            "graphiti_ingest_wall_ms": ingest_wall_ms,
        }
        return RankedCandidates(
            sample_id=sample.sample_id, passages=passages, retrieval_source=f"graphiti_{self.mode}_rrf",
            n_chunks_total=max(n_total, len(keep)), trace=trace, extras=extras, internal=res,
            ingestion_ms=max(0.001, float(ing.get("ingest_seconds", 0.0)) * 1000.0),
            ranking_ms=max(0.001, (time.perf_counter() - t_ret) * 1000.0),
        )

    async def evaluate_sample(self, sample: BenchmarkSample, token_budget: int | None = None) -> Any:
        if token_budget is None:
            raise ValueError(f"{self.arm_id} is only defined under a numeric token budget (--budget B)")
        check_scope(sample)
        return await self._evaluate_budgeted(sample, int(token_budget))


class GraphitiLLMArm(GraphitiArm):
    """RA1: extraction LLM, invalidation LLM."""

    arm_id = "graphiti_llm"
    display_name = "Graphiti (LLM extraction)"
    mode = "llm"


class GraphitiGlinerArm(GraphitiArm):
    """RA1b: extraction GLiNER-Relex (cached triples via ``add_triplet``), invalidation LLM. Primary Graphiti comparison."""

    arm_id = "graphiti_gliner"
    display_name = "Graphiti (GLiNER triples)"
    mode = "gliner"


GRAPHITI_ARMS: dict[str, type[GraphitiArm]] = {"graphiti_llm": GraphitiLLMArm, "graphiti_gliner": GraphitiGlinerArm}

