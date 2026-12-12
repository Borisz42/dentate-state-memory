"""Harness wiring of the ARV verifier components (plan09 step 3.3; SPEC_arv section 5).

``attach_arv_components(engine, levers)`` is called once per arm by ``exp37_retrieval.apply_levers``. It does nothing
unless lever ``ARV`` is on (G21: flag off = no attribute is touched, prompts / calls / traces byte-identical). With the
lever on it sets, only where the caller has not already injected one:

* ``engine.arv_extractor``: ``IngesterExtractor`` over a CPU twin of the sample ingester (same chunking, same label-set
  policy and extractor id as the store: G19 / G20; GLiNER runs on CPU so the Reader's GPU residency is untouched);
* ``engine.arv_embedder``: lazy in-process CPU bge-small (``label_induction.default_embedder``), loaded on first use.

ARV stays a verifier (G34): nothing here changes an answer, a prompt or a Reader call. ``engine.arv_nli_scorer`` is never
set here (V.2b is adopted only by E-V1b).
"""

from __future__ import annotations

import copy
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.retrieval.levers import lever_value
from src.verification.arv import arv_enabled

logger = logging.getLogger(__name__)
CPU_DEVICE = "cpu"  # torch device identifier (interface token, G5': ARV never uses CUDA)


_EMBED_MEMO: dict[tuple[str, str], Any] = {}  # (model tag, exact text) -> float32 row, shared by every embedder of the process
_EMBED_LOCK = threading.Lock()
_EMBED_DB_PREFIX = "arv_text_embed_v2"
_TAG_CACHE: list[str] = []


def _model_tag() -> str:
    """Identity of the embedding stack: model id, revision (commit hash when obtainable), sentence-transformers and torch
    versions. Any change gives a new tag, hence a new memo namespace and a new cache file."""
    if _TAG_CACHE:
        return _TAG_CACHE[0]
    from src.ingestion import label_induction as li

    rev = "norev"
    try:
        from huggingface_hub import snapshot_download

        rev = Path(snapshot_download(li.EMBED_MODEL, local_files_only=True)).name
    except Exception:
        pass
    try:
        import sentence_transformers
        import torch

        vers = f"st{sentence_transformers.__version__}-torch{torch.__version__}"
    except Exception:
        vers = "nover"
    _TAG_CACHE.append(f"{li.EMBED_MODEL}@{rev}|{vers}")
    return _TAG_CACHE[0]


def _embed_db_path(tag: str) -> Any:
    import hashlib

    from src.core import paths

    return paths.data_root() / "cache" / f"{_EMBED_DB_PREFIX}_{hashlib.sha256(tag.encode('utf-8')).hexdigest()[:16]}.sqlite"


def _disk_get(texts: Sequence[str], tag: str) -> dict[str, Any]:
    """Valid rows of ``texts`` already on disk (read-only). A row whose blob is not dim*4 bytes or holds a non-finite
    value is a miss; any failure is a miss."""
    import sqlite3

    import numpy as np

    p = _embed_db_path(tag)
    out: dict[str, Any] = {}
    if not p.exists():
        return out
    try:
        con = sqlite3.connect(f"file:{p.resolve().as_posix()}?mode=ro", uri=True)
        try:
            for i in range(0, len(texts), 500):
                chunk = texts[i : i + 500]
                q = "SELECT t, d, v FROM e WHERE t IN (%s)" % ",".join("?" * len(chunk))
                for t, d, v in con.execute(q, chunk):
                    if not isinstance(v, (bytes, bytearray)) or not isinstance(d, int) or d <= 0 or len(v) != d * 4:
                        continue
                    row = np.frombuffer(v, dtype=np.float32)
                    if np.all(np.isfinite(row)):
                        out[t] = row
        finally:
            con.close()
    except Exception as exc:  # cache is an optimisation only
        logger.warning("ARV embedding disk cache read failed (%s: %s)", type(exc).__name__, exc)
    return out


def _disk_put(rows: dict[str, Any], tag: str) -> None:
    import sqlite3

    from src.core import paths

    p = _embed_db_path(tag)
    try:
        paths.guard_write(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(p), timeout=60)
        try:
            con.execute("CREATE TABLE IF NOT EXISTS e (t TEXT PRIMARY KEY, d INTEGER, v BLOB)")
            con.executemany(
                "INSERT OR IGNORE INTO e VALUES (?,?,?)", [(t, int(v.shape[0]), v.tobytes()) for t, v in rows.items()]
            )
            con.commit()
        finally:
            con.close()
    except Exception as exc:  # read-only data root, locked file: skip the write
        logger.warning("ARV embedding disk cache write skipped (%s: %s)", type(exc).__name__, exc)


def lazy_cpu_embedder() -> Callable[[Sequence[str]], Any]:
    """Embedder callable that loads the CPU bge-small model on its first call (so a run that never links stays cheap).

    Memoised: a text is embedded once per process (and once ever, via a sqlite file under the data root named by the
    model id / revision / library versions) instead of once per call; a corpus store holds ~1e5 node names that ARV
    linking embeds on every fuzzy link. Every uncached text is encoded alone (``encode([text])``), so its vector does
    not depend on which other texts were requested with it or on what was cached before. The model call runs outside the
    lock; threads computing the same text get identical bits."""
    holder: dict[str, Any] = {}

    def embed(texts: Sequence[str]) -> Any:
        import numpy as np

        from src.ingestion import label_induction as li

        texts = list(texts)
        tag = _model_tag()
        with _EMBED_LOCK:
            missing = list(dict.fromkeys(t for t in texts if (tag, t) not in _EMBED_MEMO))
        if missing:
            disk = _disk_get(missing, tag)
            with _EMBED_LOCK:
                for t, r in disk.items():
                    _EMBED_MEMO.setdefault((tag, t), r)
                missing = [t for t in missing if (tag, t) not in _EMBED_MEMO]
        if missing:
            fn = holder.get("fn")
            if fn is None:
                fn = holder["fn"] = li.default_embedder()
            new: dict[str, Any] = {}
            for t in missing:
                row = np.asarray(fn([t]), dtype=np.float32).reshape(-1)
                new[t] = np.ascontiguousarray(row)
            with _EMBED_LOCK:
                for t, r in new.items():
                    _EMBED_MEMO.setdefault((tag, t), r)
            _disk_put(new, tag)
        with _EMBED_LOCK:
            return np.stack([_EMBED_MEMO[(tag, t)] for t in texts]) if texts else np.zeros((0, 0), dtype=np.float32)

    return embed


def cpu_twin(ingester: Any) -> Any:
    """Shallow copy of ``ingester`` whose adapter is a CPU adapter of the same backend (mock adapters are shared)."""
    from src.ingestion.span_relation_models import GLiNERRelexJointAdapter

    adapter = getattr(ingester, "adapter", None)
    if not isinstance(adapter, GLiNERRelexJointAdapter) or adapter.device == CPU_DEVICE:
        return ingester  # mock / already-CPU adapters are shared
    twin = copy.copy(ingester)
    twin.adapter = GLiNERRelexJointAdapter(model_id=adapter.model_id, device=CPU_DEVICE)
    return twin


def attach_arv_components(engine: Any, levers: Mapping[str, Any] | None) -> bool:
    """Wire extractor + embedder onto ``engine`` iff lever ARV is on. Returns True when something was attached."""
    # plan09 S.3 certifies views through the same verifier components, so lever S3 wires them too (S3 and ARV both off: no-op, G21)
    if engine is None or not (arv_enabled(levers) or lever_value(levers or {}, "S3") is not None):
        return False
    done = False
    if getattr(engine, "arv_extractor", None) is None and getattr(engine, "ingester", None) is not None:
        try:
            from src.verification.arv_extractor import IngesterExtractor

            engine.arv_extractor = IngesterExtractor(cpu_twin(engine.ingester))
            done = True
        except Exception as exc:  # the run goes on: ARV then reports UNVERIFIABLE (no_extractor)
            logger.warning("ARV extractor not wired (%s: %s); verdicts will be UNVERIFIABLE", type(exc).__name__, exc)
    if getattr(engine, "arv_embedder", None) is None:
        engine.arv_embedder = lazy_cpu_embedder()
        done = True
    return done
