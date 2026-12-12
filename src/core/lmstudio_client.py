"""LM Studio HTTP API client, embedding cache, VRAM monitor, and answer parser.

Provides AsyncLMStudioClient pointed at http://127.0.0.1:1234/v1 with persistent
SQLite EmbeddingCache, <think>...</think> tag stripping, choice logprob extraction,
and VRAM safety monitoring (< 7,800 MB cap).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
import logging
import sqlite3
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Sequence

import httpx
import numpy as np

from src.core.paths import data_rel, is_guarded, open_cache_readonly, readonly_write_skipped
from src.core.backbones import (
    BACKBONES,
    EMBEDDING_MODEL_ID,
    PRIMARY_BACKBONE,
    resolve_backbone,
)
from src.core.response_cache import (
    CACHE_SCHEMA_VERSION,
    CACHEABLE_FINISH_REASONS,
    cache_key,
    r2_contract_version,
    record_cache_outcome,
)
from src.core.truncation_monitor import TruncationMonitor
from src.core.types import blake3_cid, matryoshka_project_and_quantize

logger = logging.getLogger("lmstudio_client")

DEFAULT_LMSTUDIO_BASE_URL = "http://127.0.0.1:1234/v1"
# plan09 A.16: local OpenAI-compatible Reader servers only (G24); the host is always 127.0.0.1 (README 2.4)
READER_BACKENDS = ("lmstudio", "llama-server")
DEFAULT_LLAMA_SERVER_BASE_URL = "http://127.0.0.1:8080/v1"
# plan09 step 1.17 (E-D1): the chosen development serving profile, one place. ``flags`` maps runner attribute -> value
# (``reader_cache_prompt`` / ``reader_mtp`` use the CLI "on"/"off" spelling); ``slots`` = Reader parallel slots and
# sample concurrency; ``reader_url`` is the llama-server base URL.
SERVING_PROFILES: dict[str, dict[str, Any]] = {
    "s_dev": {
        "flags": {
            "reader_backend": "llama-server", "reader_top_k": 1, "reader_seed": 20261123,
            "reader_cache_prompt": "on", "reader_mtp": "on",
        },
        "slots": 1,
        "temperature": 0.0,
        "reader_url": "http://127.0.0.1:8080/v1",
    },
}


def apply_serving_profile(args: Any, error: Any) -> None:
    """Fill the runner flags from ``args.serving_profile`` (no-op when absent). A conflicting explicit flag calls
    ``error(message)`` (argparse's ``parser.error``). Sets ``args.concurrency`` / ``concurrency_explicit`` to the slots."""
    name = getattr(args, "serving_profile", None)
    if name is None:
        return
    prof = SERVING_PROFILES[name]
    for attr, want in prof["flags"].items():
        have = getattr(args, attr, None)
        if have is not None and have != want:
            error(f"--serving-profile {name} fixes --{attr.replace('_', '-')} {want}; got {have}")
        setattr(args, attr, want)
    url = getattr(args, "reader_url", None)
    if url is not None and url.rstrip("/") != prof["reader_url"]:
        error(f"--serving-profile {name} fixes --reader-url {prof['reader_url']}; got {url}")
    args.reader_url = prof["reader_url"]
    conc = getattr(args, "concurrency_explicit", None)
    if conc is not None and int(conc) > prof["slots"]:
        error(f"--serving-profile {name} runs {prof['slots']} Reader slot and sample concurrency {prof['slots']}; got --concurrency {conc}")
    args.concurrency_explicit = prof["slots"]
    args.concurrency = prof["slots"]


DEFAULT_WORKHORSE_LLM = BACKBONES[PRIMARY_BACKBONE].lmstudio_id
DEFAULT_EMBEDDING_MODEL = EMBEDDING_MODEL_ID
DEFAULT_CACHE_PATH = data_rel("cache", "embedding_cache_v7.sqlite").as_posix()

# plan08 S6 EMB-C: where cache misses are embedded. ``lmstudio`` (default) is the historical behaviour.
EMBED_MODE_ENV = "DENTATE_EMBED_MODE"
EMBED_SIDECAR_URL_ENV = "DENTATE_EMBED_SIDECAR_URL"
DEFAULT_EMBED_SIDECAR_URL = "http://127.0.0.1:8765"  # 127.0.0.1, never localhost (about 2 s per request on this PC)
EMBED_MODES = ("lmstudio", "cache_only", "sidecar")


class EmbeddingCacheMiss(RuntimeError):
    """``DENTATE_EMBED_MODE=cache_only`` met a text that is not in the embedding cache."""


class EmbeddingSidecarError(RuntimeError):
    """The CPU embedding sidecar could not embed a batch (never zero-filled)."""


def validate_sidecar_url(url: str) -> str:
    """The sidecar URL with trailing slash stripped; the host must be exactly 127.0.0.1 (never localhost) else ValueError."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname != "127.0.0.1":
        raise ValueError(f"embedding sidecar URL must be http(s)://127.0.0.1[:port], got {url!r}")
    return url.rstrip("/")


def embed_mode() -> str:
    """The active embed mode from ``DENTATE_EMBED_MODE`` (default ``lmstudio``); unknown values raise."""
    import os
    mode = (os.environ.get(EMBED_MODE_ENV) or "lmstudio").strip().lower()
    if mode not in EMBED_MODES:
        raise ValueError(f"{EMBED_MODE_ENV}={mode!r} is not one of {EMBED_MODES}")
    return mode


# Zero-vector fallbacks of embed_texts (a failed LM Studio sub-batch). Events are scoped per sample: inside
# ``with collect_embed_fallbacks() as events:`` every ``embed_zero_fill:<n>`` raised by tasks started in that context lands
# in ``events`` (contextvars: concurrent/nested samples do not see each other's events). Outside any collector only a
# bounded process-wide diagnostic tail is kept.
EMBED_ZERO_FILL_EVENT = "embed_zero_fill"
_EMBED_COLLECTOR: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("embed_fallback_collector", default=None)
_EMBED_FALLBACK_LOCK = threading.Lock()
_EMBED_FALLBACK_EVENTS: collections.deque[str] = collections.deque(maxlen=1000)  # diagnostics only
_EMBED_FALLBACK_TOTAL = 0


@contextlib.contextmanager
def collect_embed_fallbacks():
    """Yield a list that receives every embedding zero-fill event raised inside this context (and its asyncio tasks)."""
    events: list[str] = []
    token = _EMBED_COLLECTOR.set(events)
    try:
        yield events
    finally:
        _EMBED_COLLECTOR.reset(token)


def _record_embed_fallback(event: str) -> None:
    global _EMBED_FALLBACK_TOTAL
    collector = _EMBED_COLLECTOR.get()
    if collector is not None:
        collector.append(event)
        return
    with _EMBED_FALLBACK_LOCK:
        _EMBED_FALLBACK_TOTAL += 1
        _EMBED_FALLBACK_EVENTS.append(event)


def drain_embed_fallback_events() -> list[str]:
    """Diagnostics: return and clear the bounded un-scoped tail (events raised outside any collector)."""
    with _EMBED_FALLBACK_LOCK:
        out = list(_EMBED_FALLBACK_EVENTS)
        _EMBED_FALLBACK_EVENTS.clear()
    return out


def embed_fallback_count() -> int:
    """Diagnostics: un-scoped zero-fill events since process start."""
    with _EMBED_FALLBACK_LOCK:
        return _EMBED_FALLBACK_TOTAL



@dataclass(slots=True)
class LMStudioConfig:
    base_url: str = DEFAULT_LMSTUDIO_BASE_URL
    decision_url: str | None = None
    reader_model: str = DEFAULT_WORKHORSE_LLM
    embed_model: str = DEFAULT_EMBEDDING_MODEL
    decision_model: str = "kev-0.8b"
    timeout_sec: float = 900.0
    # plan09 A.16 / G42 (all optional; None = omitted from the wire payload)
    backend: str = "lmstudio"
    reader_quant: str = ""
    reader_mtp: bool | None = None
    top_k: int | None = None
    seed: int | None = None
    cache_prompt: bool | None = None


@dataclass(slots=True)
class CompletionResult:
    """Result from a single chat completion call."""
    content: str
    raw_content: str
    thinking_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    used_model: str = ""
    thinking_tokens: int = 0
    thinking_truncated: bool = False
    # EXP-29 / G9 structured-reasoning telemetry (None / 0 when no schema contract was used)
    config_id: str = ""
    schema_valid: bool | None = None
    final_answer: str | None = None
    reasoning_chars: int = 0
    reasoning_tokens: int = 0
    n_steps: int = 0
    answer_chars: int = 0
    output_chars: int = 0
    output_hit_ceiling: bool = False
    max_tokens_used: int = 0
    admission_wait_ms: float = 0.0
    admission_mode: str = "ratio"
    prompt_tokens_exact: int | None = None
    chat_template_source: str = ""
    admission_retries: int = 0
    admission_cuts: list = field(default_factory=list)
    reader_cache_hit: bool = False  # plan09 G36: served from the Reader response cache

    @property
    def text(self) -> str:
        """Compatibility property."""
        return self.content

DEFAULT_CONTEXT_CAPACITY_TOKENS = 262144
ADMISSION_FRACTION = 0.95
PROMPT_CHARS_PER_TOKEN_ESTIMATE = 3.0   # short prompts: conservative (digit / ID heavy text can hit ~3 chars per token)
LONG_PROMPT_CHARS = 20_000              # above this the estimate uses an exact cl100k_base count instead
ESTIMATE_SAFETY_CAP = 1.6


def _raw_prompt_token_estimate(messages: Sequence[dict[str, Any]]) -> int:
    """Estimate prompt tokens without the safety factor.

    Short prompts use a conservative 3.0 chars/token (the earlier 3.8 can underestimate digit- and
    identifier-heavy text). Long prompts (the 4K-128K scaling documents, ~100K tokens) use an exact
    ``cl100k_base`` count, which is within a few percent of the Reader tokenizers on English text and
    avoids rejecting prompts that really fit (a flat 3.0 would over-reserve ~40% on prose).
    """
    texts = [str(m.get("content", "")) for m in messages]
    chars = sum(len(t) for t in texts)
    if chars >= LONG_PROMPT_CHARS:
        try:
            from src.evaluation.budget import TokenBudgeter

            if TokenBudgeter.get_encoding() is not None:
                return sum(TokenBudgeter.count_tokens(t) for t in texts) + 16 + 8 * len(messages)
        except Exception:  # pragma: no cover - tokenizer unavailable: fall through to the char estimate
            pass
    return int(chars / PROMPT_CHARS_PER_TOKEN_ESTIMATE) + 16 + 8 * len(messages)


# Reader-token calibration (EXP-35 reader_token_calibration.json, linear fit on the Plan06 traces):
# reader_tokens = alpha + beta * cl100k(context_text + query). The one place these constants live.
READER_TOKEN_CALIBRATION: dict[str, tuple[float, float]] = {
    "lfm3": (513.1752451228949, 1.0175122705260853),
    "qwen": (521.6501021758274, 1.021389726455858),
}


# Conservative per-request upper bound on (server prompt_tokens / cl100k(context + query)) for the packed path.
# LFM3: measured on the 249 completed requests >= 20K cl100k tokens of the EXP-35 C4 run
# (output/benchmark_runs/run_20261111_031508_c4/sample_traces.jsonl): median 1.029, q99 1.076, max 1.0884
# (ruler_fwe, 115K tokens) -> max rounded up to 0.005 = 1.09 (the regression mean 1.0175 and the q75 1.03 are not
# upper bounds). Qwen: 1.35. The prose-calibrated slope + 0.03 (1.0514) was not an upper bound: RULER
# niah_multikey_3 (UUID/number-heavy) sent 66,355 Qwen server tokens for ~49.9K counted tokens (ratio ~1.33) and
# LM Studio returned 400 (context 57,344). 1.35 = measured 1.33 + margin.
READER_RATIO_UPPER: dict[str, float] = {"lfm3": 1.09, "qwen": 1.35}


def reader_calibration_for(model: str | None) -> tuple[float, float]:
    """(alpha, beta) for the backbone; an unknown model gets the larger-slope (Qwen) pair, the conservative one."""
    name = (model or "").lower()
    if "lfm" in name:
        return READER_TOKEN_CALIBRATION["lfm3"]
    return READER_TOKEN_CALIBRATION["qwen"]


def reader_ratio_upper_for(model: str | None) -> float:
    return READER_RATIO_UPPER["lfm3"] if "lfm" in (model or "").lower() else READER_RATIO_UPPER["qwen"]


def calibrated_reader_tokens(cl100k_tokens: int, model: str | None = None) -> int:
    """Upper-bound Reader-token count of a prompt with ``cl100k_tokens`` cl100k tokens (context + query).

    ``max(ratio_upper * x, alpha + beta * x)``: the ratio bound already contains the template overhead for
    long prompts; the regression term covers short ones where the intercept dominates.
    """
    x = max(0, int(cl100k_tokens))
    alpha, beta = reader_calibration_for(model)
    return int(max(reader_ratio_upper_for(model) * x, alpha + beta * x)) + 1


# True while the caller sends a prompt it packed to a token budget (head_tail). Such a prompt is admitted on its
# calibrated Reader-token count, not on the adaptive safety factor learned from other (shorter / differently
# tokenised) prompts. Un-packed prompts never see this flag and keep the conservative, ratcheting estimate.
_PACKED_PROMPT_ADMISSION: contextvars.ContextVar[bool] = contextvars.ContextVar("packed_prompt_admission", default=False)


@contextlib.contextmanager
def packed_prompt_admission():
    """Mark requests issued inside the block as packed to a token budget (calibrated admission, no ratchet)."""
    token = _PACKED_PROMPT_ADMISSION.set(True)
    try:
        yield
    finally:
        _PACKED_PROMPT_ADMISSION.reset(token)


def calibrated_prompt_token_estimate(messages: Sequence[dict[str, Any]], model: str | None = None) -> int:
    """Calibrated Reader-token estimate of a request: alpha + beta * cl100k(non-system text).

    The calibration was fit on measured ``prompt_tokens`` against cl100k(context + query); its intercept alpha
    already contains the system-prompt / chat-template overhead, so system messages are not counted again.
    """
    texts = [str(m.get("content", "")) for m in messages if m.get("role") != "system"] or [
        str(m.get("content", "")) for m in messages
    ]
    try:
        from src.evaluation.budget import TokenBudgeter

        if TokenBudgeter.get_encoding() is not None:
            return calibrated_reader_tokens(sum(TokenBudgeter.count_tokens(t) for t in texts), model)
    except Exception:  # pragma: no cover - tokenizer unavailable: conservative char estimate
        pass
    return _raw_prompt_token_estimate(messages)


def estimate_prompt_tokens(messages: Sequence[dict[str, Any]], safety: float = 1.0) -> int:
    """Conservative prompt-token estimate used only for admission control.

    ``safety`` (>= 1) is raised by the client when the server reports more prompt tokens than estimated.
    """
    return int(_raw_prompt_token_estimate(messages) * max(1.0, safety))


CONTEXT_OVERFLOW_MARKER = "Context size has been exceeded"
OVERFLOW_RETRY_MAX = 3
OVERFLOW_CUT_MARGIN = 0.02

# Cuts made by the overflow-retry loop of the request being sent (read by ``complete_chat`` after the call).
_OVERFLOW_CUTS: contextvars.ContextVar[Any] = contextvars.ContextVar("overflow_cuts", default=None)
# P8-E fix round: geometric document cuts per overflow retry (share of the prompt estimate), so a server rejection
# whose error text carries no token counts still converges in OVERFLOW_RETRY_MAX attempts.
OVERFLOW_CUT_FRACTIONS = (0.10, 0.20, 0.35)
_NO_DOCUMENT_CUT = "no_document_cut"  # flag on, budgeted arm: an overflow raises instead of cutting or halving
_DOC_CUT_ALLOWED: contextvars.ContextVar[bool] = contextvars.ContextVar("doc_cut_allowed", default=False)


@contextlib.contextmanager
def allow_document_cut(allowed: bool = True):
    """Scope in which a context overflow may cut the document (full-context arms only, P8-E)."""
    tok = _DOC_CUT_ALLOWED.set(bool(allowed))
    try:
        yield
    finally:
        _DOC_CUT_ALLOWED.reset(tok)


class ContextOverflowError(RuntimeError):
    """The server rejected the prompt for context length after every allowed overflow-retry cut."""


# plan09 A.1 (e): llama-server's own wording of the same rejection (its 400 body is JSON with ``exceed_context_size_error``)
_LLAMACPP_OVERFLOW_MARKERS = ("exceeds the available context size", "exceed_context_size_error", "exceeds the context size")


def is_context_overflow_error(status_code: int, body: str) -> bool:
    """True for LM Studio's context-length rejection (HTTP 400 carrying its ``Context size has been exceeded`` text)."""
    low = (body or "").lower()
    return int(status_code) == 400 and (
        CONTEXT_OVERFLOW_MARKER.lower() in low or any(m in low for m in _LLAMACPP_OVERFLOW_MARKERS)
    )


def parse_overflow_tokens(body: str, capacity: int | None, max_tokens: int, prompt_estimate: int) -> int:
    """Tokens by which the request overflowed: from the server text (``n_prompt_tokens`` / ``n_ctx``) when it states
    them, else from the calibrated prompt estimate + ``max_tokens`` against the loaded capacity (at least 1)."""
    m_p = re.search(r"n_prompt_tokens\D{0,6}(\d+)", body or "")
    m_c = re.search(r"n_ctx\D{0,6}(\d+)", body or "")
    if m_p and m_c:
        return max(1, int(m_p.group(1)) + int(max_tokens) - int(m_c.group(1)))
    if capacity:
        return max(1, int(prompt_estimate) + int(max_tokens) - int(capacity))
    return 1


_CTX_PREFIX = "Context:\n"
_CTX_SUFFIX = "\n\nQuestion:"


def cut_messages_for_overflow(
    messages: Sequence[dict[str, Any]],
    cut_reader_tokens: int,
    model: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Cut ``cut_reader_tokens`` Reader tokens out of the document of the longest non-system message with the SAME
    head+tail packer the full-context arms use (``pack_window_exact``), keeping the question. Returns the new
    messages and a trace record, or ``None`` when nothing can be cut."""
    from src.evaluation.budget import TokenBudgeter, pack_window_exact

    idx, best = -1, 0
    for i, m in enumerate(messages):
        if m.get("role") == "system":
            continue
        n = len(str(m.get("content", "")))
        if n > best:
            idx, best = i, n
    if idx < 0:
        return None
    content = str(messages[idx].get("content", ""))
    pre = content.index(_CTX_PREFIX) + len(_CTX_PREFIX) if content.startswith(_CTX_PREFIX) else 0
    suf = content.rfind(_CTX_SUFFIX)
    suf = suf if suf > pre else len(content)
    prefix, body, suffix = content[:pre], content[pre:suf], content[suf:]
    body_cl = TokenBudgeter.count_tokens(body)
    body_reader = calibrated_reader_tokens(body_cl, model)
    if body_cl <= 32 or body_reader <= 0:
        return None
    keep_cl = int(body_cl * max(0.0, 1.0 - cut_reader_tokens / body_reader))
    keep_cl = max(32, min(keep_cl, body_cl - 1))
    packed = pack_window_exact(TokenBudgeter(keep_cl), body)
    out = [dict(m) for m in messages]
    out[idx]["content"] = prefix + packed.text + suffix
    return out, {
        "cut_reader_tokens": int(cut_reader_tokens),
        "doc_tokens_before_cl100k": body_cl,
        "doc_tokens_after_cl100k": packed.token_count,
        "doc_budget_cl100k": keep_cl,
        "message_index": idx,
    }


class ModelNotLoadedError(RuntimeError):
    """The requested model has no loaded LM Studio instance; sending the request would JIT-load a duplicate."""


class _CountingAsyncClient(httpx.AsyncClient):
    """httpx client that counts POSTs in flight (chat completions vs embeddings) for the S7.R occupancy heartbeat."""

    chat_inflight = 0
    embed_inflight = 0

    async def post(self, url, *args, **kwargs):  # type: ignore[override]
        key = "embed_inflight" if "embeddings" in str(url) else "chat_inflight"
        setattr(self, key, getattr(self, key) + 1)
        try:
            return await super().post(url, *args, **kwargs)
        finally:
            setattr(self, key, getattr(self, key) - 1)


class PromptTooLargeError(RuntimeError):
    """A single request cannot fit the unified KV cache even when it runs alone."""


class TokenAdmissionController:
    """FIFO token-weighted admission for a unified KV cache shared by several parallel slots (Task 6.3).

    Each request reserves ``estimated_prompt_tokens + max_tokens``. A request waits while the in-flight
    total would exceed ``fraction * capacity``; a request that cannot fit even alone is rejected up
    front (``PromptTooLargeError``). Admission is strictly FIFO: only the head of the wait queue is ever
    admitted, so a large request cannot be starved by a stream of small ones that happen to fit.
    A request larger than the limit (but within capacity) is admitted only when nothing else is in flight.
    Waits longer than ``log_after_sec`` are logged.
    """

    def __init__(
        self,
        capacity_tokens: int = DEFAULT_CONTEXT_CAPACITY_TOKENS,
        fraction: float = ADMISSION_FRACTION,
        log_after_sec: float = 60.0,
    ) -> None:
        self.capacity_tokens = int(capacity_tokens)
        self.fraction = float(fraction)
        self.log_after_sec = float(log_after_sec)
        self.inflight_tokens = 0
        self.max_inflight_tokens = 0
        self.long_waits: list[float] = []
        self._waiters: collections.deque[tuple[int, asyncio.Future]] = collections.deque()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def limit_tokens(self) -> int:
        return int(self.capacity_tokens * self.fraction)

    def can_ever_fit(self, tokens: int) -> bool:
        return tokens <= self.capacity_tokens

    def _bind_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._waiters = collections.deque()
            self.inflight_tokens = 0

    def _fits(self, tokens: int) -> bool:
        return self.inflight_tokens == 0 or self.inflight_tokens + tokens <= self.limit_tokens

    def _take(self, tokens: int) -> None:
        self.inflight_tokens += tokens
        self.max_inflight_tokens = max(self.max_inflight_tokens, self.inflight_tokens)

    def _drain(self) -> None:
        while self._waiters and self._fits(self._waiters[0][0]):
            tokens, fut = self._waiters.popleft()
            if fut.done():  # cancelled while queued
                continue
            self._take(tokens)
            fut.set_result(None)

    async def acquire(self, tokens: int) -> float:
        """Reserve ``tokens`` (FIFO); returns seconds waited."""
        if not self.can_ever_fit(tokens):
            raise PromptTooLargeError(f"request needs {tokens} tokens > capacity {self.capacity_tokens}")
        self._bind_loop()
        t0 = time.monotonic()
        if not self._waiters and self._fits(tokens):
            self._take(tokens)
            return 0.0
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiters.append((tokens, fut))
        try:
            while True:
                try:
                    await asyncio.wait_for(asyncio.shield(fut), timeout=self.log_after_sec)
                    break
                except asyncio.TimeoutError:
                    logger.warning(
                        "[ADMISSION] request (%d tokens) waiting %.0f s: in-flight %d / limit %d",
                        tokens, time.monotonic() - t0, self.inflight_tokens, self.limit_tokens,
                    )
        except BaseException:
            if fut.done() and not fut.cancelled():
                self.inflight_tokens = max(0, self.inflight_tokens - tokens)  # granted just as we were cancelled
            else:
                fut.cancel()
            self._waiters = collections.deque(w for w in self._waiters if w[1] is not fut)
            self._drain()
            raise
        waited = time.monotonic() - t0
        if waited > self.log_after_sec:
            self.long_waits.append(waited)
            logger.warning("[ADMISSION] request (%d tokens) admitted after a %.0f s wait", tokens, waited)
        return waited

    async def release(self, tokens: int) -> None:
        self._bind_loop()
        self.inflight_tokens = max(0, self.inflight_tokens - tokens)
        self._drain()


def extract_thinking_and_content(text: str) -> tuple[str, str]:
    """Separate <think>...</think> blocks from final content."""
    thinking_parts: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        thinking_parts.append(match.group(1).strip())
        return ""

    cleaned = re.sub(r"<think>(.*?)</think>", _repl, text, flags=re.DOTALL)

    # Handle unclosed <think> if generation was cut off mid-reasoning
    if "<think>" in cleaned:
        parts = cleaned.split("<think>", 1)
        cleaned = parts[0]
        thinking_parts.append(parts[1].strip())

    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]

    return cleaned.strip(), "\n".join(p for p in thinking_parts if p).strip()


def strip_thinking_tags(text: str) -> str:
    """Convenience helper returning just the cleaned text without <think> tags."""
    clean, _ = extract_thinking_and_content(text)
    return clean


def extract_concise_final_answer(raw_text: str, task_type: str = "short_qa") -> str:
    """Extract a clean, concise final answer string from raw model output.

    Handles:
    1. Thinking tags (<think>...</think>) including unclosed/truncated blocks
    2. Planning tasks (parenthesized PDDL action sequences)
    3. Explicit FINAL_ANSWER: / Answer: / Conclusion: markers (taking the LAST match)
    4. Markdown bold/code formatting (**answer**, `answer`) and LaTeX \\boxed{}
    5. Truncated chain-of-thought recovery for numeric/token/boolean answers
    """
    if not raw_text:
        return ""

    # 1. Strip closed and unclosed <think> tags via strip_thinking_tags
    clean = strip_thinking_tags(raw_text)
    if not clean:
        # Fallback if the entire completion was inside an unclosed <think> block
        clean = re.sub(r"^.*?<think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()

    # 2. Planning task: extract parenthesized PDDL actions.
    #    Prefer the text AFTER the last FINAL_ANSWER marker; otherwise use the LAST
    #    contiguous action block, so a plan that is echoed twice is never doubled.
    if task_type == "planning":
        # domain-free: an action is any parenthesized group "(name arg ...)" with at least a name and one argument
        action_re = re.compile(r"\(\s*[A-Za-z][\w\-]*(?:\s+[^\s()]+)+\s*\)")
        fa = list(re.finditer(r"FINAL[_\s]*ANSWER\s*[:\-]?", clean, flags=re.IGNORECASE))
        if fa:
            tail_actions = action_re.findall(clean[fa[-1].end():])
            if tail_actions:
                return "\n".join(a.strip().lower() for a in tail_actions)
            # Plain-wording plan (worded like the example, separated by "; " or newlines): keep every action
            from src.verification.strips_domain import split_plan_actions

            tail_plan = split_plan_actions(clean[fa[-1].end():].strip().lstrip(":-").strip())
            if tail_plan:
                return "; ".join(tail_plan)
        # Split into contiguous blocks: a new block starts when >=1 non-action, non-empty line intervenes
        blocks: list[list[str]] = []
        current: list[str] = []
        for ln in clean.splitlines():
            acts = action_re.findall(ln)
            if acts:
                current.extend(a.strip().lower() for a in acts)
            elif ln.strip():
                if current:
                    blocks.append(current)
                    current = []
        if current:
            blocks.append(current)
        if blocks:
            return "\n".join(blocks[-1])
        action_lines = re.findall(r"\([a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)+\)", clean)
        if action_lines:
            return "\n".join(action_lines)

    # 3. Check for LaTeX \boxed{...}
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", clean)
    if boxed_matches:
        clean = boxed_matches[-1].strip()
    else:
        # 4. Check for explicit FINAL_ANSWER / Final Answer / Answer / Conclusion markers (take LAST match)
        marker_matches = list(
            re.finditer(
                r"(?:FINAL[_\s]*ANSWER|Final\s+Answer|Conclusion|Therefore,\s+the\s+(?:final\s+)?answer\s+is|The\s+(?:final\s+)?answer\s+is)\s*[:\-–—is]*\s*(.+)",
                clean,
                flags=re.IGNORECASE,
            )
        )
        if marker_matches:
            candidate = marker_matches[-1].group(1).strip()
            candidate = candidate.splitlines()[0].strip()
            clean = candidate
        else:
            # Check for "Answer: ..." on its own line
            ans_line_matches = list(
                re.finditer(r"^(?:Answer|Output|Result)\s*[:\-–—]\s*(.+)$", clean, flags=re.IGNORECASE | re.MULTILINE)
            )
            if ans_line_matches:
                clean = ans_line_matches[-1].group(1).strip()
            else:
                # 5. Filter out numbered reasoning headers (e.g. "1. **Stream 2 Analysis**: ...")
                lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
                non_meta_lines = [
                    ln for ln in lines
                    if not re.match(
                        r"^(?:\d+\.\s*\*\*|\*\*(?:Stream|Step|Passage|Pointer|Analysis|Resolution)|Let's\s+|We\s+need\s+to|Based\s+on\s+Stream)",
                        ln,
                        flags=re.IGNORECASE,
                    )
                ]
                if non_meta_lines:
                    clean = non_meta_lines[-1]
                elif lines:
                    clean = lines[-1]

                # If the remaining line is still a long reasoning sentence (> 80 chars),
                # look for an explicit token/key or terminal number in the text
                if len(clean) > 80:
                    tok_m = re.findall(r"\b(?:TOKEN|KEY)-[A-Za-z0-9_\-]+\b", raw_text)
                    if tok_m:
                        clean = tok_m[-1]
                    else:
                        val_m = re.findall(
                            r"(?:value|balance|equals|is|holds)\s+(?:of\s+)?[`'\"]?([-+]?\d[\d,]*(?:\.\d+)?(?:\s+credits)?)[`'\"]?",
                            clean,
                            flags=re.IGNORECASE,
                        )
                        if val_m:
                            clean = val_m[-1].strip()

    # 6. Strip surrounding markdown, quotes, and conversational prefixes
    clean = re.sub(
        r"^(?:The\s+correct\s+answer\s+is|The\s+final\s+answer\s+is|The\s+answer\s+is|It\s+is)\s+",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip()
    clean = clean.strip("*_`\"' ")
    if clean.endswith(".") and not re.search(r"\b(?:St|Mr|Mrs|Dr|Jr|Sr|Inc|Ltd|Co|vs|etc)\.$", clean):
        clean = clean[:-1].strip()
    clean = clean.strip("*_`\"' ")

    # Normalize option letters if enclosed: "(A) foo" -> "(A)"
    opt_match = re.match(r"^(\([A-D]\))(?:\s*$|[\s\.\,\:\-])", clean)
    if opt_match:
        return opt_match.group(1)

    return clean


class VRAMMonitor:
    """GPU memory sampler using nvidia-smi with hard < 7,800 MB safety cap."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self.peak_vram_mb: float = 0.0
        self.baseline_vram_mb: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def query_current_vram_mb() -> float:
        """Query current GPU memory usage in MB via nvidia-smi."""
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.strip().splitlines()[0].strip())
        except Exception:
            pass
        return 0.0

    @classmethod
    def get_used_vram_mb(cls) -> float:
        """Alias for query_current_vram_mb() (Task 1.1)."""
        return cls.query_current_vram_mb()

    def start(self) -> None:
        self.baseline_vram_mb = self.query_current_vram_mb()
        self.peak_vram_mb = self.baseline_vram_mb
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            curr = self.query_current_vram_mb()
            if curr > self.peak_vram_mb:
                self.peak_vram_mb = curr
            self._stop_event.wait(self.interval_sec)

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        curr = self.query_current_vram_mb()
        if curr > self.peak_vram_mb:
            self.peak_vram_mb = curr
        return self.peak_vram_mb

    # -- shared (spill-over) / dedicated GPU memory of LM Studio processes (plan07 G5') ----------
    _LMS_NAME_KEYS = ("lm studio", "lmstudio", "llama-server", "lms")

    @classmethod
    def lmstudio_pids(cls) -> set[int]:
        """PIDs of LM Studio / llama-server processes (and their descendants). Empty set if psutil fails."""
        pids: set[int] = set()
        try:
            import psutil

            for proc in psutil.process_iter(["name"]):
                name = (proc.info.get("name") or "").lower()
                if any(k in name for k in cls._LMS_NAME_KEYS):
                    pids.add(proc.pid)
                    try:
                        pids.update(c.pid for c in proc.children(recursive=True))
                    except Exception:
                        pass
        except Exception:
            return set()
        return pids

    @staticmethod
    def parse_typeperf_gpu_process_memory(text: str, pids: set[int] | Sequence[int]) -> float | None:
        """Sum a typeperf CSV sample (one row) over instances ``pid_<PID>_...`` with PID in ``pids``.
        Values are bytes; returns MB. None if the output has no parsable counter columns."""
        import csv
        import io

        rows = [r for r in csv.reader(io.StringIO(text)) if r]
        header_idx = next((i for i, r in enumerate(rows) if r[0].startswith("(PDH-CSV")), None)
        if header_idx is None or header_idx + 1 >= len(rows):
            return None
        header, values = rows[header_idx], rows[header_idx + 1]
        total = 0.0
        seen = False
        target_pids = set(pids) if not isinstance(pids, set) else pids
        for col, val in zip(header[1:], values[1:]):
            m = re.search(r"\(pid_(\d+)_", col)
            if not m:
                continue
            seen = True
            if int(m.group(1)) in target_pids:
                try:
                    total += float(val)
                except ValueError:
                    pass
        return total / (1024 * 1024) if seen else None

    @classmethod
    def _read_gpu_counter_mb(
        cls,
        counter: str,
        extra_pids: Sequence[int] | set[int] | int | None = None,
    ) -> float | None:
        """Sum of the GPU Process Memory(*) per-process <counter> over LM Studio PIDs (and optional extra_pids), in MB (typeperf). None if unavailable."""
        try:
            pids = cls.lmstudio_pids()
            if extra_pids is not None:
                if isinstance(extra_pids, int):
                    pids.add(extra_pids)
                else:
                    pids.update(extra_pids)
            if not pids:
                return None
            res = subprocess.run(
                ["typeperf", rf"\GPU Process Memory(*)\{counter}", "-sc", "1"],
                capture_output=True, text=True, timeout=20.0, check=False,
            )
            if res.returncode != 0:
                return None
            return cls.parse_typeperf_gpu_process_memory(res.stdout, pids)
        except Exception:
            return None

    @classmethod
    def get_shared_gpu_usage_mb(
        cls,
        extra_pids: Sequence[int] | set[int] | int | None = None,
    ) -> float | None:
        """Shared (non-dedicated, i.e. spilled-over system RAM) GPU memory used by LM Studio processes (plus extra_pids), MB."""
        return cls._read_gpu_counter_mb("Shared Usage", extra_pids=extra_pids)

    @classmethod
    def get_dedicated_gpu_usage_mb(
        cls,
        extra_pids: Sequence[int] | set[int] | int | None = None,
    ) -> float | None:
        """Dedicated VRAM used by LM Studio processes (plus extra_pids), MB (per-process counter)."""
        return cls._read_gpu_counter_mb("Dedicated Usage", extra_pids=extra_pids)

    @staticmethod
    def get_total_vram_mb() -> float | None:
        """GPU total memory (nvidia-smi memory.total), MB."""
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5.0, check=False,
            )
            vals = [float(x) for x in res.stdout.split() if x.strip()]
            return max(vals) if vals else None
        except Exception:
            return None

    @staticmethod
    def get_gpu_used_mb() -> float | None:
        """Current GPU used memory via nvidia-smi memory.used, in MB (None if unavailable)."""
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5.0, check=False,
            )
            vals = [float(x) for x in res.stdout.split() if x.strip()]
            return max(vals) if vals else None
        except Exception:
            return None

    @classmethod
    def get_free_vram_mb(cls) -> float | None:
        """Free dedicated VRAM in MB (total - used), or None if unavailable."""
        total = cls.get_total_vram_mb()
        used = cls.get_gpu_used_mb()
        if total is None or used is None:
            return None
        return max(0.0, total - used)

    def is_safe(self, cap_mb: float = 7800.0) -> bool:
        return self.query_current_vram_mb() < cap_mb


class LMStudioEnvironmentManager:
    """Manages dynamic, hardware-optimized LM Studio and PyTorch environments per evaluation arm.

    Ensures that:
    1. Base LLM runs with full dedicated 16K context on GPU (zero GLiNER, zero embedder VRAM).
    2. Dense RAG and graph baselines run with 8K context and CPU RAM embedder (zero GLiNER).
    3. Dentate v7 runs with compact 4K context LLM on GPU and CPU RAM embedder, leaving > 3 GB
       clean VRAM headroom for live CUDA GLiNER extraction without PCIe paging or RAM spillover.
    """

    READER_MODEL_ID: str = DEFAULT_WORKHORSE_LLM
    EMBEDDER_MODEL_ID: str = EMBEDDING_MODEL_ID
    RETRIEVAL_SLOT_CTX: int = 16384
    RETRIEVAL_PARALLEL_SLOTS: int = 6
    BASE_LLM_PARALLEL_SLOTS: int = 6

    @classmethod
    def _get_lms_executable(cls) -> str:
        exe = shutil.which("lms")
        if exe:
            return exe
        user_lms = Path.home() / ".lmstudio" / "bin" / "lms.exe"
        if user_lms.exists():
            return str(user_lms)
        return "lms"

    @classmethod
    def get_loaded_models(cls) -> dict[str, dict[str, Any]]:
        """Query currently loaded models and context sizes via `lms ps`."""
        try:
            out = subprocess.check_output([cls._get_lms_executable(), "ps"], text=True)
        except Exception as e:
            logger.warning("Failed executing `lms ps`: %s", e)
            return {}

        models: dict[str, dict[str, Any]] = {}
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[0] != "IDENTIFIER":
                ident = parts[0]
                ctx = None
                parallel = None
                for i, p in enumerate(parts):
                    if p.isdigit() and int(p) >= 1024:
                        ctx = int(p)
                        if i + 1 < len(parts) and parts[i + 1].isdigit():
                            parallel = int(parts[i + 1])
                        break
                models[ident] = {"context": ctx, "parallel": parallel, "line": line}
        return models

    @classmethod
    def configure_environment_for_arm(
        cls,
        arm_id: str,
        adapter: Any | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Dynamically reconfigures LM Studio and PyTorch CUDA state for the given arm.

        Enforces strict GPU isolation:
        - PyTorch GLiNER is always unloaded from CUDA before Reader LLM inference (Guardrail 9).
        - Base LLM unloads Embedder model from LM Studio and uses 262144 (256K) context on LFM3-1.7B (or 16384 on Qwen3.5-4B).
        - Dense RAG, HippoRAG 2, DecisionRAG, LLM-Modulo, and Dentate v7 run Embedder on GPU (--gpu max, ~600 MB GPU VRAM,
          total VRAM ~6,005 MB, well below the 7,800 MB cap) and allocate slot_ctx=16384 * target_parallel slots on LFM3-1.7B.
        - Automatically steps down parallel slots if VRAM exceeds 7,400 MB.

        Returns telemetry dict of the resulting hardware state.
        """
        loaded = cls.get_loaded_models()
        if not model_id:
            non_embedders = [m for m in loaded if "embed" not in m.lower()]
            target_model_id = non_embedders[0] if non_embedders else cls.READER_MODEL_ID
        else:
            target_model_id = model_id

        try:
            backbone_spec = resolve_backbone(target_model_id)
        except ValueError:
            backbone_spec = BACKBONES[PRIMARY_BACKBONE]

        is_256k_capable = backbone_spec.max_context_tokens >= 262144

        # Target specs per arm (EXP-14: Full-Context Regime vs. Retrieval/Memory Regime)
        if arm_id == "base_llm":
            target_parallel = cls.BASE_LLM_PARALLEL_SLOTS if is_256k_capable else 1
            target_llm_ctx = backbone_spec.max_context_tokens
            need_embedder = False
            need_gliner = False
        else:  # dense_rag, hipporag2, decision_rag, llm_modulo_raw, dentate
            slot_ctx = cls.RETRIEVAL_SLOT_CTX
            target_parallel = cls.RETRIEVAL_PARALLEL_SLOTS if is_256k_capable else 1
            target_llm_ctx = min(backbone_spec.max_context_tokens, slot_ctx * target_parallel)
            need_embedder = True
            need_gliner = False

        # 1. Handle GLiNER adapter: Always unload from CUDA before Reader LLM inference (Guardrail 9)
        if adapter is not None and getattr(adapter, "is_loaded", False):
            logger.info("[%s] Unloading PyTorch GLiNER from CUDA...", arm_id)
            adapter.unload()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        # 2. Handle Reader LLM in LM Studio
        cur_llm_info = loaded.get(target_model_id, {})
        cur_llm_ctx = cur_llm_info.get("context")
        cur_parallel = cur_llm_info.get("parallel")
        # Preserve active model if already loaded with sufficient or greater context and parallel slots
        needs_reload = False
        if cur_llm_ctx is None:
            needs_reload = True
        elif cur_llm_ctx < target_llm_ctx or (cur_parallel is not None and cur_parallel < target_parallel):
            needs_reload = True

        if needs_reload:
            print(f" [{arm_id.upper()} ENV] Reconfiguring Reader LLM ({target_model_id}): ctx {cur_llm_ctx}->{target_llm_ctx}, parallel {cur_parallel}->{target_parallel}...")
            try:
                for m_k in loaded:
                    if m_k == target_model_id or m_k.startswith(f"{target_model_id}:"):
                        subprocess.run(
                            ["lms", "unload", m_k],
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                time.sleep(1.0)
                cmd = [
                    "lms", "load", target_model_id,
                    "-c", str(target_llm_ctx),
                    "--gpu", "max",
                    "--parallel", str(target_parallel),
                    "-y",
                ]
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                print(f" [{arm_id.upper()} ENV] Reader LLM ready ({target_llm_ctx} context, parallel {target_parallel}).")

                # Step-down protection if VRAM exceeds 7400 MB (Safety Cap < 7,800 MB)
                cur_vram = VRAMMonitor.query_current_vram_mb()
                while cur_vram > 7750.0 and target_parallel > 1:
                    stepped_parallel = max(1, target_parallel - 2) if target_parallel > 2 else 1
                    stepped_ctx = cls.RETRIEVAL_SLOT_CTX * stepped_parallel if arm_id != "base_llm" else target_llm_ctx
                    print(f" [{arm_id.upper()} ENV] VRAM {cur_vram:.1f} MB exceeds 7400 MB threshold! Stepping down parallel slots: {target_parallel} -> {stepped_parallel} (ctx {stepped_ctx})...")
                    for m_k in cls.get_loaded_models():
                        if m_k == target_model_id or m_k.startswith(f"{target_model_id}:"):
                            subprocess.run(
                                ["lms", "unload", m_k],
                                check=False,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                    time.sleep(1.0)
                    cmd = [
                        "lms", "load", target_model_id,
                        "-c", str(stepped_ctx),
                        "--gpu", "max",
                        "--parallel", str(stepped_parallel),
                        "-y",
                    ]
                    subprocess.run(cmd, capture_output=True, text=True, check=True)
                    target_parallel = stepped_parallel
                    target_llm_ctx = stepped_ctx
                    cur_vram = VRAMMonitor.query_current_vram_mb()
                    print(f" [{arm_id.upper()} ENV] Reader LLM reloaded with {stepped_parallel} parallel slots (VRAM: {cur_vram:.1f} MB).")
            except Exception as e:
                logger.error("[%s] Failed reloading Reader LLM (%s): %s", arm_id, target_model_id, e)

        # 3. Handle Embedder in LM Studio (Guardrail G5: permanently permitted and kept resident)
        embedder_info = loaded.get(cls.EMBEDDER_MODEL_ID)
        embedder_loaded = embedder_info is not None
        embedder_ctx = embedder_info.get("context") if embedder_info else None

        if need_embedder and (not embedder_loaded or embedder_ctx != 2048):
            if embedder_loaded and embedder_ctx != 2048:
                try:
                    for m_k in loaded:
                        if m_k == cls.EMBEDDER_MODEL_ID or m_k.startswith(f"{cls.EMBEDDER_MODEL_ID}:"):
                            subprocess.run(
                                ["lms", "unload", m_k],
                                check=False,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                    time.sleep(0.5)
                except Exception:
                    pass
            print(f" [{arm_id.upper()} ENV] Loading Embedder into GPU VRAM (--gpu max)...")
            try:
                cmd = [
                    "lms", "load", cls.EMBEDDER_MODEL_ID,
                    "--gpu", "max",
                    "-c", "2048",
                    "-y",
                ]
                subprocess.run(cmd, capture_output=True, text=True, check=True)
            except Exception as e:
                logger.warning("[%s] Failed loading embedder: %s", arm_id, e)

        post_vram = VRAMMonitor.query_current_vram_mb()
        status = {
            "arm_id": arm_id,
            "target_llm_ctx": target_llm_ctx,
            "target_parallel": target_parallel,
            "need_embedder": need_embedder,
            "need_gliner": need_gliner,
            "vram_mb": post_vram,
        }
        print(f" [{arm_id.upper()} ENV] Active VRAM: {post_vram:.1f} MB (Safety Cap: < 7,800 MB)")
        return status


class EmbeddingCache:
    """Process-wide persistent SQLite + in-memory cache for Matryoshka embeddings."""
    _instance: EmbeddingCache | None = None
    _mem: dict[bytes, np.ndarray] = {}
    hits: int = 0
    misses: int = 0

    def __init__(self, cache_path: Path | str = DEFAULT_CACHE_PATH) -> None:
        self.cache_path = str(cache_path)
        self._db_conn = None
        if self.cache_path != ":memory:" and is_guarded(self.cache_path):
            # DENTATE_DATA_ROOT set: read-only cache, puts are skipped (reads keep working)
            self._db_conn = open_cache_readonly(self.cache_path, "CREATE TABLE IF NOT EXISTS embeddings (key BLOB PRIMARY KEY, model TEXT NOT NULL, dim INTEGER NOT NULL, is_int8 INTEGER NOT NULL, vector BLOB NOT NULL)")
        elif self.cache_path != ":memory:":
            Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
            import sqlite3
            self._db_conn = sqlite3.connect(self.cache_path)
            self._db_conn.execute("PRAGMA journal_mode = WAL;")
            self._db_conn.execute("PRAGMA synchronous = NORMAL;")
            self._db_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    key BLOB PRIMARY KEY,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    is_int8 INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )
            self._db_conn.commit()

    @classmethod
    def get_instance(cls, cache_path: Path | str = DEFAULT_CACHE_PATH) -> EmbeddingCache:
        if cls._instance is None:
            cls._instance = cls(cache_path)
        return cls._instance

    @classmethod
    def make_key(cls, model: str, dim: int, quantize_int8: bool, text: str) -> bytes:
        prefix = f"{model}:{dim}:{int(quantize_int8)}"
        return blake3_cid(text, prefix=prefix)

    @classmethod
    def get(cls, key: bytes, quantize_int8: bool = True) -> np.ndarray | None:
        if key in cls._mem:
            cls.hits += 1
            return cls._mem[key]

        inst = cls._instance
        if inst and inst._db_conn:
            cur = inst._db_conn.execute("SELECT vector FROM embeddings WHERE key = ?", (key,))
            row = cur.fetchone()
            if row:
                raw_bytes = row[0]
                dtype = np.int8 if quantize_int8 else np.float32
                vec = np.frombuffer(raw_bytes, dtype=dtype)
                if not quantize_int8 and len(raw_bytes) == 512:
                    # Legacy float16 buffer (512 bytes): restore to 256-D float32
                    vec = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
                if len(vec) == 256:
                    cls.hits += 1
                    cls._mem[key] = vec
                    return vec

        cls.misses += 1
        return None

    @classmethod
    def put_batch(
        cls,
        items: list[tuple[bytes, np.ndarray]],
        model: str = "",
        dim: int = 256,
        quantize_int8: bool = True,
    ) -> None:
        """Batch-persist embeddings to RAM cache and SQLite with a single transaction."""
        if not items:
            return
        for k, v in items:
            cls._mem[k] = v
        inst = cls._instance
        if inst and inst._db_conn:
            records = [
                (k, model, dim, int(quantize_int8), v.tobytes())
                for k, v in items
            ]
            try:
                inst._db_conn.executemany(
                    """
                    INSERT OR REPLACE INTO embeddings (key, model, dim, is_int8, vector)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    records,
                )
                inst._db_conn.commit()
            except sqlite3.OperationalError as exc:
                if not readonly_write_skipped(exc, "EmbeddingCache"):
                    raise

    @classmethod
    def put(
        cls,
        key: bytes,
        vec: np.ndarray,
        model: str = "",
        dim: int = 256,
        quantize_int8: bool = True,
    ) -> None:
        cls.put_batch([(key, vec)], model=model, dim=dim, quantize_int8=quantize_int8)

    @classmethod
    def clear(cls) -> None:
        cls._mem.clear()
        cls.hits = 0
        cls.misses = 0
        inst = cls._instance
        if inst and inst._db_conn:
            try:
                inst._db_conn.execute("DELETE FROM embeddings")
                inst._db_conn.commit()
            except sqlite3.OperationalError as exc:
                if not readonly_write_skipped(exc, "EmbeddingCache"):
                    raise


# plan09 G36: set (to a list) by complete_chat while a cacheable request is in flight; the inner call appends to it when
# it answers an altered request (adaptive max_tokens reduction), so that result is never stored under the keyed request.
_REQUEST_ALTERED: contextvars.ContextVar[list | None] = contextvars.ContextVar("reader_request_altered", default=None)


# wire model id resolved by complete_chat for the cache key; the inner call reuses it (one lookup per call)
_RESOLVED_WIRE: contextvars.ContextVar[tuple[str, str] | None] = contextvars.ContextVar("reader_resolved_wire", default=None)


def _mark_request_altered() -> None:
    altered = _REQUEST_ALTERED.get()
    if altered is not None:
        altered.append(True)


def _normalise_base_url(url: str) -> str:
    """127.0.0.1 over localhost (Windows 11 IPv6 2 s stall); any other host is refused (README 2.4)."""
    from urllib.parse import urlparse

    out = re.sub(r"://localhost(?=[:/]|$)", "://127.0.0.1", url).rstrip("/")
    if urlparse(out).hostname != "127.0.0.1":
        raise ValueError(f"Reader base URL must use host 127.0.0.1 (never localhost or a remote host), got {url!r}")
    return out


def _validate_request_params(top_k: Any, seed: Any, cache_prompt: Any) -> None:
    """plan09 A.16: wrong types / values raise before any request."""
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an int, got {type(top_k).__name__}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if cache_prompt is not None and not isinstance(cache_prompt, bool):
        raise TypeError(f"cache_prompt must be a bool, got {type(cache_prompt).__name__}")


def _build_chat_payload(
    *,
    backend: str,
    wire_model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    eff_disable_thinking: bool,
    reasoning_effort: str | None,
    response_format: dict[str, Any] | None,
    stop: list[str] | None,
    top_k: int | None,
    seed: int | None,
    cache_prompt: bool | None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """The first-attempt ``/chat/completions`` payload. Defaults are byte-identical to the pre-plan09 payload; the
    A.16 keys are appended last, only when set; ``llama-server`` never gets ``reasoning_effort``."""
    payload: dict[str, Any] = {
        "model": wire_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if eff_disable_thinking:
        if backend != "llama-server":
            payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif enable_thinking:
        if reasoning_effort and backend != "llama-server":
            payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif reasoning_effort and backend != "llama-server":
        payload["reasoning_effort"] = reasoning_effort

    if response_format:
        payload["response_format"] = response_format

    if stop is not None:
        payload["stop"] = list(stop)
    _append_request_params(payload, top_k, seed, cache_prompt)
    return payload


def _append_request_params(payload: dict[str, Any], top_k: int | None, seed: int | None, cache_prompt: bool | None) -> None:
    if top_k is not None:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed
    if cache_prompt is not None:
        payload["cache_prompt"] = cache_prompt


def reader_serving_record(
    config: LMStudioConfig,
    *,
    context_length: int,
    slots: int,
    kv_unified: bool = False,
    server_version: str | None = None,
    response_cache: Any = None,
    temperature: float = 0.0,
    serving_profile: str | None = None,
) -> dict[str, Any]:
    """plan09 G42: how the Reader was served (pure, deterministic, JSON-serialisable, no timestamps)."""
    from src.core.response_cache import CACHE_SCHEMA_VERSION

    if int(slots) < 1 or int(context_length) < 1:
        raise ValueError(f"slots and context_length must be >= 1 (got slots={slots}, context_length={context_length})")
    llama = config.backend == "llama-server"
    rec = {
        "reader_id": config.reader_model,
        "quantisation": config.reader_quant,
        "mtp": config.reader_mtp,
        "thinking_off": (
            "chat_template_kwargs.enable_thinking=false" if llama
            else "reasoning_effort=none+chat_template_kwargs.enable_thinking=false"
        ),
        "backend": config.backend,
        "base_url": re.sub(r"://localhost(?=[:/]|$)", "://127.0.0.1", config.base_url).rstrip("/"),
        "server_version": server_version,
        "context_length": int(context_length),
        "slots": int(slots),
        "kv_unified": bool(kv_unified),
        "effective_slot_context": int(context_length) if kv_unified else int(context_length) // int(slots),
        "response_cache": {
            "enabled": response_cache is not None,
            "path": str(response_cache.path) if response_cache is not None else None,
            "schema_version": CACHE_SCHEMA_VERSION,
        },
        "temperature": temperature,
        "top_k": config.top_k,
        "seed": config.seed,
        "cache_prompt": config.cache_prompt,
    }
    if serving_profile is not None:  # only a profile run adds the key; the record is otherwise unchanged
        rec["serving_profile"] = serving_profile
    return rec


class AsyncLMStudioClient:
    """Async client for LM Studio /v1 endpoints with choice logprob and MRL embedding support."""

    _prior_logprobs_cache: dict[tuple[str, tuple[str, ...]], dict[str, float]] = {}

    def __init__(
        self,
        config: LMStudioConfig | None = None,
        base_url: str | None = None,
        cache_path: str = DEFAULT_CACHE_PATH,
        timeout_sec: float = 900.0,
        response_cache: Any = None,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            url = base_url or DEFAULT_LMSTUDIO_BASE_URL
            self.config = LMStudioConfig(base_url=url, timeout_sec=timeout_sec)
        if self.config.backend not in READER_BACKENDS:
            raise ValueError(f"unknown Reader backend {self.config.backend!r}; expected one of {READER_BACKENDS}")

        # plan09 G36: None = follow DENTATE_READER_CACHE, False = disabled, an instance = use it (env ignored)
        if response_cache is None:
            from src.core.response_cache import reader_cache_from_env

            self._response_cache = reader_cache_from_env()
        elif response_cache is False:
            self._response_cache = None
        else:
            self._response_cache = response_cache

        # Force 127.0.0.1 over localhost to eliminate Windows 11 IPv6 2s stall; any other host is refused
        self.base_url = _normalise_base_url(self.config.base_url)
        self.decision_url = (
            self.config.decision_url.replace("://localhost:", "://127.0.0.1:").rstrip("/")
            if self.config.decision_url
            else None
        )

        self._client = _CountingAsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=60.0, read=self.config.timeout_sec, write=60.0, pool=60.0),
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
        )
        self.cache = EmbeddingCache.get_instance(cache_path)
        self._last_health_check_time: float = 0.0
        self._last_health_status: bool = False
        self.admission = TokenAdmissionController()
        self.estimate_safety = 1.0
        self.exact_admission: bool = False
        self.reader_tokenizer: Any = None
        self._identifier_cache: dict[str, str] = {}

    @property
    def response_cache(self) -> Any:
        """plan09 G36: the resolved ResponseCache, or None when the cache is disabled."""
        return getattr(self, "_response_cache", None)

    @response_cache.setter
    def response_cache(self, value: Any) -> None:
        self._response_cache = None if value is False else value

    @property
    def reader_inflight(self) -> int:
        """Chat-completion POSTs currently in flight (occupancy heartbeat)."""
        return int(getattr(self._client, "chat_inflight", 0))

    @property
    def embed_inflight(self) -> int:
        return int(getattr(self._client, "embed_inflight", 0))

    @property
    def admission_waiting(self) -> int:
        return len(getattr(self.admission, "_waiters", ()))

    async def _fetch_loaded_instances(self) -> list[dict[str, Any]] | None:
        """Loaded instances from GET /api/v0/models (state == "loaded"). None if the lookup is unavailable."""
        root = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        try:
            resp = await self._client.get(f"{root}/api/v0/models")
            if resp.status_code != 200:
                return None
            data = resp.json().get("data", [])
        except Exception:
            return None
        return [m for m in data if isinstance(m, dict) and m.get("state") == "loaded"]

    async def resolve_loaded_identifier(self, requested: str) -> str:
        """Identifier of the *loaded* instance for ``requested`` (identifier or model key), cached per client.

        Requests must address the loaded instance, never a bare model key that LM Studio may JIT-load as a
        second instance (F3). Raises ModelNotLoadedError if the lookup works but the model is not loaded;
        if the lookup itself is unavailable the requested name is used unchanged (the request then fails
        on its own if the server is down).
        """
        if getattr(self.config, "backend", "lmstudio") == "llama-server":
            return requested  # plan09 A.16: no LM Studio instance lookup, no model-load call
        cached = self._identifier_cache.get(requested)
        if cached is not None:
            return cached
        loaded = await self._fetch_loaded_instances()
        if loaded is None:
            return requested
        want = requested.lower()
        for m in loaded:
            ident = str(m.get("id") or m.get("identifier") or "")
            if ident and ident.lower() == want:
                self._identifier_cache[requested] = ident
                return ident
        for m in loaded:
            ident = str(m.get("id") or m.get("identifier") or "")
            key = str(m.get("modelKey") or m.get("model_key") or "")
            if ident and key and key.lower() == want:
                self._identifier_cache[requested] = ident
                return ident
        ids = [str(m.get("id") or m.get("identifier")) for m in loaded]
        raise ModelNotLoadedError(
            f"model {requested!r} is not loaded in LM Studio (loaded: {ids or 'none'}); refusing to send a request "
            "that would JIT-load a duplicate instance. Load it with ReaderModelManager first."
        )

    def set_context_tokens(self, capacity_tokens: int) -> None:
        """Set the loaded unified-context size used by token-weighted admission control."""
        self.admission = TokenAdmissionController(capacity_tokens=capacity_tokens)

    def set_exact_admission(self, enabled: bool = True, tokenizer: Any = None) -> None:
        """Toggle exact Reader-tokenizer admission (with optional tokenizer override)."""
        self.exact_admission = bool(enabled)
        if tokenizer is not None:
            self.reader_tokenizer = tokenizer

    async def aclose(self) -> None:
        await self._client.aclose()

    def check_health_sync(
        self,
        ttl_sec: float = 15.0,
        *,
        false_ttl_sec: float = 2.0,
        retries: int = 3,
        timeout_sec: float = 2.0,
        backoff_sec: float = 0.25,
    ) -> bool:
        """Synchronous connectivity check with retries and asymmetric TTL caching.

        A healthy (``True``) result stays cached for ``ttl_sec`` (default 15 s); an
        unhealthy (``False``) result is cached for at most ``min(ttl_sec, false_ttl_sec)``
        (default 2 s) after ``retries`` attempts (default 3 x 2 s timeout with short backoff)
        so a transient stall never drops an entire batch.
        """
        now = time.monotonic()
        if getattr(self, "_health_checked", False):
            effective_ttl = ttl_sec if self._last_health_status else min(ttl_sec, false_ttl_sec)
            if (now - self._last_health_check_time) < effective_ttl:
                return self._last_health_status

        ok = False
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            try:
                with httpx.Client(base_url=self.base_url, timeout=timeout_sec) as sync_cli:
                    resp = sync_cli.get("/models")
                    if resp.status_code == 200:
                        ok = True
                        break
            except Exception:
                pass
            if attempt + 1 < attempts and backoff_sec > 0:
                time.sleep(backoff_sec * (attempt + 1))

        self._last_health_status = ok
        self._last_health_check_time = time.monotonic()
        self._health_checked = True
        return ok

    async def check_health(self) -> bool:
        """Async connectivity check."""
        try:
            resp = await self._client.get("/models")
            return resp.status_code == 200
        except Exception:
            return False

    async def health_check(self) -> bool:
        """Async connectivity check alias."""
        return await self.check_health()

    @property
    def is_healthy(self) -> bool:
        """Synchronous check whether LM Studio endpoint is reachable."""
        return self.check_health_sync()

    async def complete_chat(
        self,
        prompt: str = "",
        system_prompt: str = "",
        model: str | None = None,
        messages: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        disable_thinking: bool = True,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        thinking_budget: int = 0,
        slot_context_tokens: int = 16384,
        stop: list[str] | None = None,
        reasoning_schema: Any | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        cache_prompt: bool | None = None,
        bypass_cache: bool = False,
    ) -> CompletionResult:
        """Chat completion with token-weighted admission control and optional schema-constrained reasoning.

        When ``reasoning_schema`` (a ``ReasoningSchema``) is given, its ``json_schema`` is sent as
        ``response_format`` with the schema-derived ``max_tokens`` and native thinking disabled (config ``F``
        instead enables its native thinking budget). Per-call telemetry is attached to the result.

        plan09: ``top_k`` / ``seed`` / ``cache_prompt`` (per-call value overrides the config; ``None`` = omitted from
        the wire), and the G36 response cache (``bypass_cache=True`` neither reads nor writes it).
        """
        eff_top_k = top_k if top_k is not None else getattr(self.config, "top_k", None)
        eff_seed = seed if seed is not None else getattr(self.config, "seed", None)
        eff_cache_prompt = cache_prompt if cache_prompt is not None else getattr(self.config, "cache_prompt", None)
        _validate_request_params(eff_top_k, eff_seed, eff_cache_prompt)
        chosen_model = model or self.config.reader_model
        if messages is not None:
            resolved_messages = list(messages)
        else:
            resolved_messages = []
            if system_prompt:
                resolved_messages.append({"role": "system", "content": system_prompt})
            resolved_messages.append({"role": "user", "content": prompt})

        structured = False
        config_id = ""
        enable_thinking = False
        if reasoning_schema is not None:
            config_id = reasoning_schema.config_id
            max_tokens = reasoning_schema.max_tokens
            if reasoning_schema.json_schema is not None:
                structured = True
                response_format = reasoning_schema.response_format()
                disable_thinking = True
                thinking_budget = 0
            else:
                disable_thinking = False
                thinking_budget = reasoning_schema.thinking_budget
                enable_thinking = True

        # plan09 G36: look the request up before admission (a hit sends nothing and takes no admission slot)
        cache = getattr(self, "_response_cache", None)
        cache_k: str | None = None
        resolved_wire: tuple[str, str] | None = None
        if cache is None or bypass_cache:
            record_cache_outcome("bypassed")
        else:
            wire_model = await self.resolve_loaded_identifier(chosen_model)
            resolved_wire = (chosen_model, wire_model)
            request = _build_chat_payload(
                backend=getattr(self.config, "backend", "lmstudio"), wire_model=wire_model, messages=resolved_messages,
                temperature=temperature, max_tokens=max_tokens,
                eff_disable_thinking=disable_thinking and (thinking_budget <= 0), reasoning_effort=reasoning_effort,
                response_format=response_format, stop=stop, top_k=eff_top_k, seed=eff_seed, cache_prompt=eff_cache_prompt,
                enable_thinking=enable_thinking,
            )
            cache_k = cache_key({
                "schema": CACHE_SCHEMA_VERSION,
                "request": request,
                "reader": {
                    "model": chosen_model,
                    "quantisation": getattr(self.config, "reader_quant", ""),
                    "mtp": getattr(self.config, "reader_mtp", None),
                },
                "thinking": {
                    "disabled": disable_thinking and (thinking_budget <= 0),
                    "budget": thinking_budget,
                    "reasoning_effort": reasoning_effort,
                    **({"enable_thinking": True} if enable_thinking else {}),
                },
                "r2": {"config_id": config_id, "version": r2_contract_version()},
                "server": {"backend": getattr(self.config, "backend", "lmstudio"), "host_class": "loopback"},
            })
            hit = self._cache_lookup(cache, cache_k)
            if hit is not None:
                record_cache_outcome("hits")
                if hit.thinking_truncated:
                    with TruncationMonitor.config_context(config_id):
                        ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
                        TruncationMonitor.record_thinking_truncated(
                            caller=ctx_arm or chosen_model,
                            sample_id=ctx_samp,
                            max_tokens=int(hit.max_tokens_used),
                            completion_tokens=hit.completion_tokens,
                            raw_tail=hit.raw_content,
                        )
                return hit
            record_cache_outcome("misses")
        altered: list = []
        altered_token = _REQUEST_ALTERED.set(altered if cache_k is not None else None)
        wire_token = _RESOLVED_WIRE.set(resolved_wire)
        try:
            return await self._complete_chat_uncached(
                prompt=prompt, system_prompt=system_prompt, model=model, chosen_model=chosen_model,
                resolved_messages=resolved_messages, temperature=temperature, max_tokens=max_tokens,
                disable_thinking=disable_thinking, reasoning_effort=reasoning_effort, response_format=response_format,
                timeout_sec=timeout_sec, thinking_budget=thinking_budget, slot_context_tokens=slot_context_tokens,
                stop=stop, reasoning_schema=reasoning_schema, structured=structured, config_id=config_id,
                enable_thinking=enable_thinking,
                top_k=eff_top_k, seed=eff_seed, cache_prompt=eff_cache_prompt,
                cache=cache if cache_k is not None else None, cache_k=cache_k, altered=altered,
            )
        finally:
            _RESOLVED_WIRE.reset(wire_token)
            _REQUEST_ALTERED.reset(altered_token)

    @staticmethod
    def _cache_lookup(cache: Any, key: str) -> CompletionResult | None:
        """A stored result (``reader_cache_hit=True``) or None (miss, unreadable entry, or a stale field set)."""
        try:
            stored = cache.get(key)
        except Exception as exc:  # noqa: BLE001 - a broken cache must never fail the Reader call
            logger.warning("[G36] response cache read failed (%s); treating as a miss", exc)
            return None
        if stored is None:
            return None
        names = {f.name for f in dataclasses.fields(CompletionResult)} - {"reader_cache_hit"}
        if set(stored) != names:
            return None
        return CompletionResult(**stored, reader_cache_hit=True)

    @staticmethod
    def _cache_store(cache: Any, key: str, comp: CompletionResult) -> None:
        value = {f.name: getattr(comp, f.name) for f in dataclasses.fields(CompletionResult) if f.name != "reader_cache_hit"}
        try:
            cache.put(key, value)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[G36] response cache write failed (%s); result not cached", exc)

    async def _complete_chat_uncached(
        self,
        *,
        prompt: str,
        system_prompt: str,
        model: str | None,
        chosen_model: str,
        resolved_messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        disable_thinking: bool,
        reasoning_effort: str | None,
        response_format: dict[str, Any] | None,
        timeout_sec: float | None,
        thinking_budget: int,
        slot_context_tokens: int,
        stop: list[str] | None,
        reasoning_schema: Any | None,
        structured: bool,
        config_id: str,
        enable_thinking: bool = False,
        top_k: int | None,
        seed: int | None,
        cache_prompt: bool | None,
        cache: Any,
        cache_k: str | None,
        altered: list,
    ) -> CompletionResult:
        comp = await self._complete_chat_admitted(
            prompt=prompt, system_prompt=system_prompt, model=model, chosen_model=chosen_model,
            resolved_messages=resolved_messages, temperature=temperature, max_tokens=max_tokens,
            disable_thinking=disable_thinking, reasoning_effort=reasoning_effort, response_format=response_format,
            timeout_sec=timeout_sec, thinking_budget=thinking_budget, slot_context_tokens=slot_context_tokens,
            stop=stop, reasoning_schema=reasoning_schema, structured=structured, config_id=config_id,
            enable_thinking=enable_thinking,
            top_k=top_k, seed=seed, cache_prompt=cache_prompt,
        )
        if cache is not None and not altered and not comp.admission_cuts and comp.finish_reason in CACHEABLE_FINISH_REASONS:
            self._cache_store(cache, cache_k, comp)
        return comp

    async def _complete_chat_admitted(
        self,
        *,
        prompt: str,
        system_prompt: str,
        model: str | None,
        chosen_model: str,
        resolved_messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        disable_thinking: bool,
        reasoning_effort: str | None,
        response_format: dict[str, Any] | None,
        timeout_sec: float | None,
        thinking_budget: int,
        slot_context_tokens: int,
        stop: list[str] | None,
        reasoning_schema: Any | None,
        structured: bool,
        config_id: str,
        enable_thinking: bool = False,
        top_k: int | None,
        seed: int | None,
        cache_prompt: bool | None,
    ) -> CompletionResult:
        from src.core.reader_tokenizer import active_reader_tokenizer, reader_admission_mode

        admission_mode = reader_admission_mode(self, chosen_model)
        prompt_tokens_exact: int | None = None
        chat_template_source = ""
        packed_prompt = _PACKED_PROMPT_ADMISSION.get()

        exact_tok = active_reader_tokenizer(self, chosen_model) if admission_mode == "exact_tokenizer" else None
        if exact_tok is not None:
            raw_estimate, chat_template_source = exact_tok.count_messages_tokens(
                resolved_messages, model_name=chosen_model
            )
            prompt_tokens_exact = raw_estimate
            safety = 1.0
        elif packed_prompt:
            raw_estimate = calibrated_prompt_token_estimate(resolved_messages, chosen_model)
            safety = 1.0
        else:
            raw_estimate = _raw_prompt_token_estimate(resolved_messages)
            safety = self.estimate_safety
        reserve = int(raw_estimate * safety) + int(max_tokens)
        exclusive_recheck = False
        with TruncationMonitor.config_context(config_id):
            if prompt_tokens_exact is None and not packed_prompt and not self.admission.can_ever_fit(reserve):
                # The raw estimate x ratcheted safety over-counts some text; re-check with the calibrated
                # estimate before refusing. If it fits, send as an exclusive request (reserve = full limit).
                calibrated = calibrated_prompt_token_estimate(resolved_messages, chosen_model)
                if self.admission.can_ever_fit(calibrated + int(max_tokens)):
                    exclusive_recheck = True
                    logger.warning(
                        "[ADMISSION] raw estimate %d x safety %.2f + max_tokens %d = %d > capacity %d, but calibrated "
                        "estimate %d fits; sending as an exclusive request (server-reported tokens logged after)",
                        raw_estimate, safety, int(max_tokens), reserve, self.admission.capacity_tokens, calibrated,
                    )
                    raw_estimate = calibrated
                    safety = 1.0
                    reserve = min(self.admission.capacity_tokens,
                                  max(calibrated + int(max_tokens), self.admission.limit_tokens))
            if not self.admission.can_ever_fit(reserve):
                TruncationMonitor.record_error(
                    TruncationMonitor.PROMPT_TRUNCATED,
                    details={
                        "reason": "request cannot fit the unified context even alone",
                        "reserve_tokens": reserve,
                        "max_tokens": max_tokens,
                        "capacity_tokens": self.admission.capacity_tokens,
                        "admission_mode": admission_mode,
                        "prompt_tokens_exact": prompt_tokens_exact,
                    },
                )
                return CompletionResult(
                    content="", raw_content="", finish_reason="prompt_truncated", used_model=chosen_model,
                    config_id=config_id, max_tokens_used=int(max_tokens),
                    admission_mode=admission_mode, prompt_tokens_exact=prompt_tokens_exact,
                    chat_template_source=chat_template_source,
                )
            waited = await self.admission.acquire(reserve)
            cuts: list[dict[str, Any]] = []
            if admission_mode in ("overflow_retry", "exact_tokenizer"):
                # flag on: a server overflow cuts the document of a full-context arm (logged) or raises for any
                # other arm; max_tokens is never halved silently (P8-E). Flag off (ratio): legacy path unchanged.
                _cuts_token = _OVERFLOW_CUTS.set(cuts if _DOC_CUT_ALLOWED.get() else _NO_DOCUMENT_CUT)
            else:
                _cuts_token = _OVERFLOW_CUTS.set(None)
            try:
                _param_kwargs: dict[str, Any] = {}  # plan09 A.16: forwarded only when set (defaults call as before)
                if top_k is not None:
                    _param_kwargs["top_k"] = top_k
                if seed is not None:
                    _param_kwargs["seed"] = seed
                if cache_prompt is not None:
                    _param_kwargs["cache_prompt"] = cache_prompt
                comp = await self._complete_chat_inner(
                    system_prompt=system_prompt,
                    model=model,
                    messages=resolved_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    disable_thinking=disable_thinking,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    timeout_sec=timeout_sec,
                    thinking_budget=thinking_budget,
                    slot_context_tokens=slot_context_tokens,
                    stop=stop,
                    structured=structured,
                    enable_thinking=enable_thinking,
                    **_param_kwargs,
                )
            finally:
                _OVERFLOW_CUTS.reset(_cuts_token)
                await self.admission.release(reserve)

            comp.admission_wait_ms = waited * 1000.0
            comp.admission_mode = admission_mode
            comp.admission_retries = len(cuts)
            comp.admission_cuts = cuts
            comp.prompt_tokens_exact = prompt_tokens_exact
            comp.chat_template_source = chat_template_source
            if prompt_tokens_exact is not None:
                if comp.prompt_tokens and comp.prompt_tokens != prompt_tokens_exact:
                    logger.debug(
                        "[ADMISSION] exact tokenizer counted %d (%s), server reported %d",
                        prompt_tokens_exact, chat_template_source, comp.prompt_tokens,
                    )
            elif packed_prompt:
                if comp.prompt_tokens and comp.prompt_tokens > raw_estimate:
                    logger.warning(
                        "[ADMISSION] packed prompt: calibrated estimate %d < server-reported %d (safety factor not changed)",
                        raw_estimate, comp.prompt_tokens,
                    )
            elif exclusive_recheck:
                logger.warning(
                    "[ADMISSION] exclusive re-checked prompt: calibrated estimate %d, server-reported %d (safety factor not changed)",
                    raw_estimate, comp.prompt_tokens or 0,
                )
            elif comp.prompt_tokens and comp.prompt_tokens > raw_estimate * self.estimate_safety:
                # The estimate under-counted for this tokenizer / text: reserve more from now on.
                self.estimate_safety = min(ESTIMATE_SAFETY_CAP, max(self.estimate_safety, 1.02 * comp.prompt_tokens / max(1, raw_estimate)))
                logger.warning(
                    "[ADMISSION] prompt-token estimate %d < server-reported %d; safety factor raised to %.2f",
                    raw_estimate, comp.prompt_tokens, self.estimate_safety,
                )
            comp.config_id = config_id
            comp.max_tokens_used = int(max_tokens)
            if reasoning_schema is None:
                return comp
            comp.output_chars = len(comp.raw_content or "")
            comp.output_hit_ceiling = bool(comp.completion_tokens and comp.completion_tokens >= int(max_tokens))
            if structured:
                from src.core.reasoning_schemas import parse_reader_output

                out = parse_reader_output(comp.raw_content, reasoning_schema)
                comp.schema_valid = bool(out.valid)
                comp.final_answer = out.final_answer
                comp.reasoning_chars = out.reasoning_chars
                comp.n_steps = out.n_steps
                comp.answer_chars = out.answer_chars
                total_chars = max(1, comp.output_chars)
                comp.reasoning_tokens = int(round(comp.completion_tokens * out.reasoning_chars / total_chars))
                if comp.finish_reason == "length" and not out.valid:
                    comp.thinking_truncated = True
                    ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
                    TruncationMonitor.record_thinking_truncated(
                        caller=ctx_arm or chosen_model,
                        sample_id=ctx_samp,
                        max_tokens=int(max_tokens),
                        completion_tokens=comp.completion_tokens,
                        raw_tail=comp.raw_content,
                    )
            else:
                from src.core.reasoning_schemas import parse_reader_output

                out = parse_reader_output(comp.content, reasoning_schema)
                comp.schema_valid = out.valid
                comp.final_answer = out.final_answer
                comp.answer_chars = out.answer_chars
                comp.reasoning_chars = len(comp.thinking_text or "")
                comp.reasoning_tokens = comp.thinking_tokens
            return comp

    async def _overflow_retry(
        self,
        payload: dict[str, Any],
        err_body: str,
        timeout: Any,
        cuts: list[dict[str, Any]],
        model: str | None,
    ) -> Any:
        """Cut-and-retry after a context-length rejection; returns the successful response or raises."""
        capacity = getattr(self.admission, "capacity_tokens", None)
        for attempt in range(1, OVERFLOW_RETRY_MAX + 1):
            msgs = payload.get("messages", [])
            est = calibrated_prompt_token_estimate(msgs, model)
            overflow = parse_overflow_tokens(err_body, capacity, int(payload.get("max_tokens", 0)), est)
            has_counts = bool(re.search(r"n_prompt_tokens\D{0,6}\d+", err_body or "")
                              and re.search(r"n_ctx\D{0,6}\d+", err_body or ""))
            frac = 0.0 if has_counts else OVERFLOW_CUT_FRACTIONS[min(attempt, len(OVERFLOW_CUT_FRACTIONS)) - 1]
            cut_tokens = max(overflow + int(math.ceil(OVERFLOW_CUT_MARGIN * est)), int(math.ceil(frac * est)))
            cut = cut_messages_for_overflow(msgs, cut_tokens, model)
            if cut is None:
                break
            payload["messages"], record = cut
            record.update(attempt=attempt, overflow_tokens=overflow, prompt_estimate_tokens=est, cut_fraction=frac,
                          max_tokens=int(payload.get("max_tokens", 0)), capacity_tokens=capacity)
            cuts.append(record)
            ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
            logger.warning(
                "[ADMISSION] overflow_retry %d/%d: server rejected the prompt for context length; cut %d Reader "
                "tokens (max(overflow %d + 2%%, geometric share)) from the document (head+tail)",
                attempt, OVERFLOW_RETRY_MAX, cut_tokens, overflow,
            )
            TruncationMonitor.record_window_cap_reached(
                arm_id=ctx_arm, sample_id=ctx_samp,
                details={**record, "admission_mode": "overflow_retry", "truncated_by_design": True},
            )
            try:
                resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as err:
                body = ""
                try:
                    body = err.response.text[:300]
                except Exception:
                    pass
                if not is_context_overflow_error(err.response.status_code, body):
                    raise
                err_body = body
        raise ContextOverflowError(
            f"context overflow persisted after {len(cuts)} document cut(s) (admission_mode=overflow_retry)"
        )

    async def _complete_chat_inner(
        self,
        prompt: str = "",
        system_prompt: str = "",
        model: str | None = None,
        messages: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        disable_thinking: bool = True,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        thinking_budget: int = 0,
        slot_context_tokens: int = 16384,
        stop: list[str] | None = None,
        structured: bool = False,
        enable_thinking: bool = False,
        top_k: int | None = None,
        seed: int | None = None,
        cache_prompt: bool | None = None,
    ) -> CompletionResult:
        """Execute chat completion and separate thinking text from final answer.

        Enforces Guardrail 11 (Zero Silent Truncations + Explicit Truncation Error Logging)
        and executes a 32-token assistant prefill `</think>\nFINAL_ANSWER: ` recovery call
        if `finish_reason == "length"` or an unclosed `<think>` block lacks `FINAL_ANSWER:`.
        """
        chosen_model = model or self.config.reader_model
        if messages is not None:
            resolved_messages = list(messages)
        else:
            resolved_messages = []
            if system_prompt:
                resolved_messages.append({"role": "system", "content": system_prompt})
            resolved_messages.append({"role": "user", "content": prompt})

        eff_disable_thinking = disable_thinking and (thinking_budget <= 0)
        _pre = _RESOLVED_WIRE.get()  # already resolved by complete_chat for the cache key: one lookup per call
        wire_model = _pre[1] if _pre is not None and _pre[0] == chosen_model else await self.resolve_loaded_identifier(chosen_model)
        backend = getattr(self.config, "backend", "lmstudio")
        payload = _build_chat_payload(
            backend=backend, wire_model=wire_model, messages=resolved_messages, temperature=temperature,
            max_tokens=max_tokens, eff_disable_thinking=eff_disable_thinking, reasoning_effort=reasoning_effort,
            response_format=response_format, stop=stop, top_k=top_k, seed=seed, cache_prompt=cache_prompt,
            enable_thinking=enable_thinking,
        )

        t0 = time.perf_counter()
        eff_timeout_sec = timeout_sec or max(self.config.timeout_sec, 900.0)
        timeout = httpx.Timeout(connect=60.0, read=eff_timeout_sec, write=60.0, pool=60.0)
        resp = None
        for attempt in range(3):
            try:
                resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
                resp.raise_for_status()
                break
            except httpx.HTTPStatusError as err:
                if err.response.status_code == 400:
                    err_body = ""
                    try:
                        err_body = err.response.text[:300]
                    except Exception:
                        pass

                    overflow_cuts = _OVERFLOW_CUTS.get()
                    if overflow_cuts == _NO_DOCUMENT_CUT and is_context_overflow_error(400, err_body):
                        # flag on, no document-cut scope (budgeted arm, repair turn, other Reader calls): the legacy
                        # recovery below may run, but it is recorded (never silent; the S1/S7 gates count it).
                        ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
                        TruncationMonitor.record_error(
                            TruncationMonitor.PROMPT_TRUNCATED,
                            details={
                                "reason": "context overflow outside a document-cut scope (exact admission on)",
                                "arm_id": ctx_arm, "sample_id": ctx_samp,
                                "max_tokens": payload.get("max_tokens", max_tokens), "response_body": err_body,
                            },
                        )
                    if isinstance(overflow_cuts, list) and is_context_overflow_error(400, err_body):
                        # overflow_retry admission: cut the document by the overflow + 2 % (same head+tail packer),
                        # retry at most OVERFLOW_RETRY_MAX times, log every cut. Never truncates silently.
                        resp = await self._overflow_retry(payload, err_body, timeout, overflow_cuts, chosen_model)
                        break

                    # Adaptive max_tokens reduction if context overflow occurred
                    if is_context_overflow_error(400, err_body) and payload.get("max_tokens", 0) > 256:
                        reduced_max = max(256, payload["max_tokens"] // 2)
                        logger.warning(
                            "[LMSTUDIO] Context size exceeded with max_tokens=%d. Retrying with adaptive max_tokens=%d...",
                            payload["max_tokens"],
                            reduced_max,
                        )
                        payload["max_tokens"] = reduced_max
                        _mark_request_altered()
                        await asyncio.sleep(0.5)
                        try:
                            resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
                            resp.raise_for_status()
                            break
                        except Exception:
                            if payload["max_tokens"] > 256:
                                payload["max_tokens"] = 256
                                _mark_request_altered()
                                try:
                                    resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
                                    resp.raise_for_status()
                                    break
                                except Exception:
                                    pass
                    else:
                        # Brief backoff in case of transient KV slot contention
                        await asyncio.sleep(0.5)
                        try:
                            resp = await self._client.post("/chat/completions", json=payload, timeout=timeout)
                            resp.raise_for_status()
                            break
                        except Exception:
                            pass

                    if resp is not None and resp.is_success:
                        break

                    ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
                    if not is_context_overflow_error(400, err_body):
                        # plan09 A.1 (e): labelled by what the server said, not blindly as a context overflow
                        TruncationMonitor.record_error(
                            TruncationMonitor.LMSTUDIO_HTTP_400,
                            details={
                                "status_code": 400,
                                "prompt_chars": len(prompt),
                                "max_tokens": payload.get("max_tokens", max_tokens),
                                "error": str(err),
                                "response_body": err_body,
                            },
                        )
                    elif ctx_arm == "base_llm":
                        TruncationMonitor.record_window_cap_reached(
                            arm_id="base_llm",
                            sample_id=ctx_samp,
                            details={
                                "status_code": 400,
                                "prompt_chars": len(prompt),
                                "max_tokens": payload.get("max_tokens", max_tokens),
                                "error": str(err),
                                "response_body": err_body,
                            },
                        )
                    else:
                        TruncationMonitor.record_error(
                            TruncationMonitor.LMSTUDIO_CONTEXT_OVERFLOW,
                            details={
                                "status_code": 400,
                                "prompt_chars": len(prompt),
                                "max_tokens": payload.get("max_tokens", max_tokens),
                                "error": str(err),
                                "response_body": err_body,
                            },
                        )
                    return CompletionResult(
                        content="",
                        raw_content="",
                        thinking_text="",
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        finish_reason="error",
                        used_model=chosen_model,
                    )
                else:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.5 * (attempt + 1))
            except (httpx.ReadTimeout, httpx.TimeoutException, httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError, httpx.NetworkError) as net_err:
                if attempt == 2:
                    logger.error("[LMSTUDIO] Network error during generation (%s) after 3 attempts.", net_err)
                    return CompletionResult(
                        content="",
                        raw_content="",
                        thinking_text="",
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        finish_reason="network_error",
                        used_model=chosen_model,
                    )
                logger.warning("[LMSTUDIO] Transient network error (%s), retrying (attempt %d/3)...", net_err, attempt + 1)
                await asyncio.sleep(0.5 * (attempt + 1))

        if resp is None:
            return CompletionResult(
                content="",
                raw_content="",
                thinking_text="",
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                finish_reason="error",
                used_model=chosen_model,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = resp.json()
        choice = data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        raw_text = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason", "stop")
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        completion_details = usage.get("completion_tokens_details", {}) or {}
        reasoning_tokens = int(completion_details.get("reasoning_tokens", 0) or 0)

        if structured:
            # Schema-constrained JSON output: no <think> handling and no FINAL_ANSWER recovery call.
            return CompletionResult(
                content=raw_text,
                raw_content=raw_text,
                thinking_text=reasoning_content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                used_model=chosen_model,
                thinking_tokens=reasoning_tokens,
            )

        # Preliminary thinking extraction to determine thinking tokens and clean content
        clean_text, thinking = extract_thinking_and_content(raw_text)
        if not clean_text and reasoning_content:
            clean_text, thinking = extract_thinking_and_content(reasoning_content)
            if not clean_text:
                clean_text = reasoning_content
            thinking = reasoning_content
        elif reasoning_content and not thinking:
            thinking = reasoning_content

        if reasoning_tokens > 0:
            thinking_tokens = reasoning_tokens
        elif thinking:
            from src.core.reader_tokenizer import active_reader_tokenizer, exact_admission_enabled

            _rt = active_reader_tokenizer(self, chosen_model) if exact_admission_enabled(self) else None
            if _rt is not None:
                thinking_tokens = max(1, _rt.count_tokens(thinking))
            else:
                thinking_tokens = max(1, int(round(len(thinking.split()) * 1.3)))
        else:
            thinking_tokens = 0

        # Task 1.1: Detect thinking truncation when:
        # (finish_reason == "length" and ("<think>" in raw_text and "</think>" not in raw_text))
        # OR (finish_reason == "length" and thinking_tokens > 0 and "FINAL_ANSWER:" not in clean_text)
        # OR (finish_reason == "length" and bool(reasoning_content) and not clean_text.strip())
        thinking_truncated = False
        is_think_trunc = (
            (finish_reason == "length" and ("<think>" in raw_text and "</think>" not in raw_text))
            or (finish_reason == "length" and thinking_tokens > 0 and "FINAL_ANSWER:" not in clean_text)
            or (finish_reason == "length" and bool(reasoning_content) and not clean_text.strip())
        )
        if is_think_trunc:
            thinking_truncated = True
            ctx_arm, ctx_samp = TruncationMonitor.get_active_context()
            raw_tail = raw_text or reasoning_content
            TruncationMonitor.record_thinking_truncated(
                caller=ctx_arm or chosen_model,
                sample_id=ctx_samp,
                max_tokens=max_tokens,
                completion_tokens=completion_tokens,
                raw_tail=raw_tail,
            )

        # Check for unclosed <think> without FINAL_ANSWER or finish_reason == "length"
        combined_raw = (f"<think>{reasoning_content}</think>\n{raw_text}" if reasoning_content and "<think>" not in raw_text else raw_text)
        has_unclosed_think = ("<think>" in combined_raw and "</think>" not in combined_raw) or (bool(reasoning_content) and not raw_text.strip())
        has_final_answer = bool(
            re.search(r"FINAL[_\s]*ANSWER\s*[:\-]", combined_raw, flags=re.IGNORECASE)
            or re.search(r"\(\s*(?:pick-?up|put-?down|stack|unstack|attack|succumb|overcome|feast)\s+[^\(\)\n]+\)", combined_raw, flags=re.IGNORECASE)
        )

        if finish_reason == "length" or (has_unclosed_think and not has_final_answer):
            if not has_final_answer and not is_think_trunc:
                # Execute 128-token recovery call with user follow-up prompt
                try:
                    prior_content = (raw_text or reasoning_content).rstrip()
                    recovery_messages = list(resolved_messages) + [
                        {"role": "assistant", "content": prior_content},
                        {"role": "user", "content": "Conclude now and state: FINAL_ANSWER: <exact concise answer>"},
                    ]
                    recovery_payload: dict[str, Any] = {
                        "model": wire_model,
                        "messages": recovery_messages,
                        "temperature": 0.0,
                        "max_tokens": 128,
                    }
                    if backend != "llama-server":
                        recovery_payload["reasoning_effort"] = "none"
                    recovery_payload["chat_template_kwargs"] = {"enable_thinking": False}
                    _append_request_params(recovery_payload, top_k, seed, cache_prompt)
                    rec_resp = await self._client.post("/chat/completions", json=recovery_payload, timeout=httpx.Timeout(30.0))
                    if rec_resp.status_code == 200:
                        rec_data = rec_resp.json()
                        rec_choice = rec_data.get("choices", [{}])[0]
                        rec_content = (rec_choice.get("message", {}).get("content") or "").strip()
                        if rec_content:
                            if not re.search(r"FINAL[_\s]*ANSWER", rec_content, flags=re.IGNORECASE):
                                raw_text = f"{raw_text}\nFINAL_ANSWER: {rec_content}"
                            else:
                                raw_text = f"{raw_text}\n{rec_content}"
                            has_final_answer = True
                            finish_reason = "stop"
                except Exception as rec_err:
                    logger.warning("[LMSTUDIO] 128-token recovery failed: %s", rec_err)

            if not has_final_answer:
                # Check if extract_concise_final_answer can still extract a candidate answer from raw_text
                tentative = extract_concise_final_answer(raw_text or reasoning_content)
                if tentative and tentative.lower() not in ("", "unknown"):
                    raw_text = f"{raw_text}\nFINAL_ANSWER: {tentative}"
                    has_final_answer = True
                    finish_reason = "stop"

            if not has_final_answer and not is_think_trunc:
                TruncationMonitor.record_error(
                    TruncationMonitor.OUTPUT_MAX_TOKENS_TRUNCATED,
                    details={
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "max_tokens": max_tokens,
                        "has_unclosed_think": has_unclosed_think,
                    },
                )
            elif has_final_answer and not is_think_trunc:
                finish_reason = "stop"

        if re.search(r"\(\s*(?:pick-?up|put-?down|stack|unstack|attack|succumb|overcome|feast)\s+[^\(\)\n]+\)", raw_text, flags=re.IGNORECASE):
            if not re.search(r"FINAL[_\s]*ANSWER", raw_text, flags=re.IGNORECASE):
                raw_text = f"FINAL_ANSWER: {raw_text.strip()}"

        clean_text, thinking = extract_thinking_and_content(raw_text)
        if not clean_text and reasoning_content:
            clean_text, thinking = extract_thinking_and_content(reasoning_content)
            if not clean_text:
                clean_text = reasoning_content
            thinking = reasoning_content
        elif reasoning_content and not thinking:
            thinking = reasoning_content

        return CompletionResult(
            content=clean_text,
            raw_content=raw_text or reasoning_content,
            thinking_text=thinking,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            used_model=chosen_model,
            thinking_tokens=thinking_tokens,
            thinking_truncated=thinking_truncated,
        )

    async def extract_choice_logprobs(
        self,
        prompt: str,
        choice_tokens: Sequence[str],
        model: str | None = None,
        debias_prior: bool = True,
    ) -> dict[str, float]:
        """Single-pass choice scoring over candidate tokens with optional content-free prior debiasing."""
        chosen_model = model or self.config.reader_model
        payload: dict[str, Any] = {
            "model": await self.resolve_loaded_identifier(chosen_model),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if getattr(self.config, "backend", "lmstudio") == "llama-server":
            # plan09 1.17: llama-server never gets reasoning_effort; top_k/seed/cache_prompt follow the Reader config
            payload.pop("reasoning_effort", None)
            _append_request_params(
                payload, getattr(self.config, "top_k", None), getattr(self.config, "seed", None),
                getattr(self.config, "cache_prompt", None),
            )

        token_logprobs: dict[str, float] = {}
        generated_token: str = ""
        try:
            resp = await self._client.post("/chat/completions", json=payload, timeout=httpx.Timeout(60.0))
            resp.raise_for_status()
            data = resp.json()
            choice = data.get("choices", [{}])[0]
            generated_token = (choice.get("message", {}).get("content") or "").strip()
            logprobs_obj = choice.get("logprobs")
            if logprobs_obj and isinstance(logprobs_obj, dict):
                content_list = logprobs_obj.get("content") or []
                if content_list and isinstance(content_list, list):
                    first_content = content_list[0] if isinstance(content_list[0], dict) else {}
                    top_list = first_content.get("top_logprobs") or []
                    for item in top_list:
                        if isinstance(item, dict) and "token" in item:
                            token_logprobs[item["token"].strip()] = float(item.get("logprob", -20.0))
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 400:
                await asyncio.sleep(0.5)
                try:
                    retry_payload = dict(payload)
                    retry_payload.pop("chat_template_kwargs", None)
                    resp = await self._client.post("/chat/completions", json=retry_payload, timeout=httpx.Timeout(60.0))
                    resp.raise_for_status()
                    data = resp.json()
                    choice = data.get("choices", [{}])[0]
                    generated_token = (choice.get("message", {}).get("content") or "").strip()
                    logprobs_obj = choice.get("logprobs")
                    if logprobs_obj and isinstance(logprobs_obj, dict):
                        content_list = logprobs_obj.get("content") or []
                        if content_list and isinstance(content_list, list):
                            first_content = content_list[0] if isinstance(content_list[0], dict) else {}
                            top_list = first_content.get("top_logprobs") or []
                            for item in top_list:
                                if isinstance(item, dict) and "token" in item:
                                    token_logprobs[item["token"].strip()] = float(item.get("logprob", -20.0))
                except Exception as ex2:
                    logger.warning("[LOGPROBS] Logprob retry failed (%s); using fallback", ex2)
            else:
                logger.warning("[LOGPROBS] Logprob query failed (%s); using fallback", err)
        except Exception as ex:
            logger.warning("[LOGPROBS] Logprob query failed (%s); using fallback", ex)

        if not token_logprobs:
            # Fallback if logprobs not supported by backend: check single generated token
            if generated_token:
                for c in choice_tokens:
                    if generated_token.lower() == c.lower():
                        weights = {opt: 0.1 / max(1, len(choice_tokens) - 1) for opt in choice_tokens}
                        weights[c] = 0.9
                        return weights
            n = len(choice_tokens) or 1
            return {c: 1.0 / n for c in choice_tokens}

        prior_logprobs: dict[str, float] = {}
        if debias_prior and choice_tokens:
            cache_key = (chosen_model, tuple(choice_tokens))
            if cache_key in self._prior_logprobs_cache:
                prior_logprobs = self._prior_logprobs_cache[cache_key]
            else:
                prior_prompt = "Select choice: " + ", ".join(choice_tokens) + "\nChoice:"
                prior_payload = dict(payload, messages=[{"role": "user", "content": prior_prompt}])
                try:
                    prior_resp = await self._client.post("/chat/completions", json=prior_payload, timeout=httpx.Timeout(10.0))
                    if prior_resp.status_code == 200:
                        pchoice = prior_resp.json().get("choices", [{}])[0]
                        plogprobs = pchoice.get("logprobs")
                        if plogprobs and isinstance(plogprobs, dict):
                            pcontent = plogprobs.get("content") or []
                            if pcontent and isinstance(pcontent[0], dict):
                                ptop = pcontent[0].get("top_logprobs") or []
                                for item in ptop:
                                    if isinstance(item, dict) and "token" in item:
                                        prior_logprobs[item["token"].strip()] = float(item.get("logprob", 0.0))
                        self._prior_logprobs_cache[cache_key] = prior_logprobs
                except Exception:
                    pass

        # Compute unnormalized log-scores
        unnorm: dict[str, float] = {}
        for c in choice_tokens:
            lp = token_logprobs.get(c, token_logprobs.get(c.upper(), token_logprobs.get(c.lower(), -20.0)))
            prior = prior_logprobs.get(c, 0.0)
            unnorm[c] = lp - prior

        # Softmax normalization
        max_val = max(unnorm.values()) if unnorm else 0.0
        exp_vals = {c: float(np.exp(v - max_val)) for c, v in unnorm.items()}
        total = sum(exp_vals.values()) or 1.0
        return {c: exp_vals[c] / total for c in choice_tokens}

    async def embed_texts(
        self,
        texts: Sequence[str],
        model: str | None = None,
        matryoshka_dim: int = 256,
        quantize_int8: bool = True,
        sub_batch_size: int = 16,
        max_concurrency: int = 4,
        bypass_cache: bool = False,
    ) -> np.ndarray:
        """Compute Matryoshka embeddings with persistent SQLite caching and concurrent sub-batching."""
        if not texts:
            dtype = np.int8 if quantize_int8 else np.float32
            return np.zeros((0, matryoshka_dim), dtype=dtype)

        chosen_model = model or self.config.embed_model
        clean_texts = [str(t).strip() for t in texts]

        results: dict[int, np.ndarray] = {}
        miss_indices: list[int] = []
        miss_keys: list[bytes] = []

        for idx, text in enumerate(clean_texts):
            key = EmbeddingCache.make_key(chosen_model, matryoshka_dim, quantize_int8, text)
            if not bypass_cache:
                cached = EmbeddingCache.get(key, quantize_int8=quantize_int8)
                if cached is not None:
                    results[idx] = cached
                    continue
            miss_indices.append(idx)
            miss_keys.append(key)

        mode = embed_mode() if miss_indices else "lmstudio"
        if miss_indices and mode == "cache_only":
            raise EmbeddingCacheMiss(
                f"{EMBED_MODE_ENV}=cache_only: {len(miss_indices)} of {len(clean_texts)} texts are not in the embedding "
                f"cache (model={chosen_model}, dim={matryoshka_dim}); first miss: {clean_texts[miss_indices[0]][:80]!r}"
            )
        if miss_indices and mode == "sidecar":
            await self._embed_misses_via_sidecar(
                miss_indices, miss_keys, clean_texts, results, chosen_model, matryoshka_dim, quantize_int8, sub_batch_size
            )
        elif miss_indices:
            wire_model = await self.resolve_loaded_identifier(chosen_model)
            sem = asyncio.Semaphore(min(max_concurrency, 2))

            async def _fetch_sub_batch(batch_items: list[tuple[int, bytes, str]]) -> None:
                batch_texts = [item[2] for item in batch_items]
                async with sem:
                    last_exc = None
                    for attempt in range(3):
                        try:
                            resp = await self._client.post(
                                "/embeddings",
                                json={"model": wire_model, "input": batch_texts},
                                timeout=httpx.Timeout(120.0),
                            )
                            resp.raise_for_status()
                            last_exc = None
                            break
                        except Exception as e:
                            last_exc = e
                            if attempt < 2:
                                await asyncio.sleep(1.0 * (attempt + 1))
                    if last_exc is not None:
                        logger.warning("[LMSTUDIO] Embedding sub-batch failed (%s). Filling with zeros.", last_exc)
                        _record_embed_fallback(f"{EMBED_ZERO_FILL_EVENT}:{len(batch_items)}")
                        for item in batch_items:
                            results[item[0]] = np.zeros(matryoshka_dim, dtype=np.int8 if quantize_int8 else np.float32)
                        return
                    data = resp.json().get("data", [])
                    data_sorted = sorted(data, key=lambda it: it.get("index", 0))
                    raw_vecs = np.array([it["embedding"] for it in data_sorted], dtype=np.float32)
                    if raw_vecs.ndim == 1:
                        raw_vecs = raw_vecs.reshape(1, -1)

                    projected = matryoshka_project_and_quantize(
                        raw_vecs,
                        target_dim=matryoshka_dim,
                        quantize_int8=quantize_int8,
                    )
                    if projected.ndim == 1:
                        projected = projected.reshape(1, -1)
                    batch_to_cache: list[tuple[bytes, np.ndarray]] = []
                    for i_sub, (orig_idx, k, _) in enumerate(batch_items):
                        v = projected[i_sub]
                        results[orig_idx] = v
                        batch_to_cache.append((k, v))
                    EmbeddingCache.put_batch(
                        batch_to_cache,
                        model=chosen_model,
                        dim=matryoshka_dim,
                        quantize_int8=quantize_int8,
                    )

            sub_batches = []
            for i in range(0, len(miss_indices), sub_batch_size):
                sub = [(miss_indices[j], miss_keys[j], clean_texts[miss_indices[j]])
                       for j in range(i, min(i + sub_batch_size, len(miss_indices)))]
                sub_batches.append(sub)

            await asyncio.gather(*[_fetch_sub_batch(sb) for sb in sub_batches])

        out_dtype = np.int8 if quantize_int8 else np.float32
        return np.array([results[i] for i in range(len(clean_texts))], dtype=out_dtype)

    async def _sidecar_embed_raw(self, texts: list[str]) -> np.ndarray:
        """Full-width (un-cut, un-normalised) vectors for ``texts`` from the CPU sidecar (127.0.0.1). Raises on failure."""
        import os
        url = validate_sidecar_url(os.environ.get(EMBED_SIDECAR_URL_ENV) or DEFAULT_EMBED_SIDECAR_URL)
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as http:
                resp = await http.post(f"{url}/embed", json={"texts": texts})
                resp.raise_for_status()
                vecs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        except Exception as exc:
            raise EmbeddingSidecarError(f"embedding sidecar at {url} failed: {exc}") from exc
        if vecs.ndim != 2 or vecs.shape[0] != len(texts):
            raise EmbeddingSidecarError(f"embedding sidecar returned shape {vecs.shape} for {len(texts)} texts")
        return vecs

    async def _embed_misses_via_sidecar(
        self,
        miss_indices: list[int],
        miss_keys: list[bytes],
        clean_texts: list[str],
        results: dict[int, np.ndarray],
        chosen_model: str,
        matryoshka_dim: int,
        quantize_int8: bool,
        sub_batch_size: int,
    ) -> None:
        """EMB-C sidecar mode: same Matryoshka cut + normalisation as the LM Studio path, stored under the same key."""
        for i in range(0, len(miss_indices), sub_batch_size):
            idx = miss_indices[i:i + sub_batch_size]
            keys = miss_keys[i:i + sub_batch_size]
            raw = await self._sidecar_embed_raw([clean_texts[j] for j in idx])
            projected = matryoshka_project_and_quantize(raw, target_dim=matryoshka_dim, quantize_int8=quantize_int8)
            if projected.ndim == 1:
                projected = projected.reshape(1, -1)
            for row, j in enumerate(idx):
                results[j] = projected[row]
            EmbeddingCache.put_batch(
                [(k, projected[row]) for row, k in enumerate(keys)],
                model=chosen_model, dim=matryoshka_dim, quantize_int8=quantize_int8,
            )

    async def embed_batch(
        self,
        texts: list[str],
        model: str | None = None,
        matryoshka_dim: int = 256,
        quantize_int8: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Compatibility wrapper returning (embeddings, latency_ms)."""
        t0 = time.perf_counter()
        arr = await self.embed_texts(
            texts=texts,
            model=model,
            matryoshka_dim=matryoshka_dim,
            quantize_int8=quantize_int8,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return arr, latency_ms


def probe_llama_server(base_url: str, expected_slots: int, *, get: Any = None, timeout_sec: float = 5.0) -> dict[str, Any]:
    """plan09 1.17: ask a live llama-server how it runs (``/props``, else ``/slots``). Returns ``{"server_version", "slots",
    "mtp"}`` (``mtp`` is None when not detectable) or raises ``RuntimeError`` unless exactly ``expected_slots`` slots are
    reported or the slot count cannot be read. ``get`` (default ``httpx.get``) is injectable for tests."""
    get = get or httpx.get
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    props: dict[str, Any] = {}
    slots: int | None = None
    try:
        r = get(root + "/props", timeout=timeout_sec)
        if r.status_code == 200:
            props = r.json() or {}
            if props.get("total_slots") is not None:
                slots = int(props["total_slots"])
    except Exception:  # noqa: BLE001
        pass
    if slots is None:
        try:
            r = get(root + "/slots", timeout=timeout_sec)
            if r.status_code == 200 and isinstance(r.json(), list):
                slots = len(r.json())
        except Exception:  # noqa: BLE001
            pass
    if slots is None:
        raise RuntimeError(f"cannot read the slot count of the llama-server at {root} (/props and /slots unavailable)")
    if slots != int(expected_slots):
        raise RuntimeError(f"llama-server at {root} reports {slots} slot(s); the serving profile needs {expected_slots} (start it with -np {expected_slots})")
    ver = props.get("build_info")
    text = json.dumps(props).lower()
    mtp: bool | None = None
    if any(k in text for k in ("mtp", "speculative", "draft")):
        mtp = "mtp" in text
    gen = props.get("default_generation_settings") or {}
    n_ctx = gen.get("n_ctx") if gen.get("n_ctx") is not None else props.get("n_ctx")
    return {"server_version": str(ver) if ver else None, "slots": slots, "mtp": mtp,
            "n_ctx": int(n_ctx) if n_ctx is not None else None}


def check_profile_embed_mode(error: Any, environ: Any = None) -> None:
    """plan09 1.17: under a serving profile the Reader server is llama-server, which has no embedder; embeddings must come
    from the embedding cache (``cache_only``) or the CPU sidecar, never be POSTed to the Reader server."""
    env = os.environ if environ is None else environ
    mode = (env.get(EMBED_MODE_ENV) or "lmstudio").strip().lower()
    if mode not in ("cache_only", "sidecar"):
        error(f"--serving-profile needs {EMBED_MODE_ENV} in ('cache_only', 'sidecar') (got {mode!r}): the llama-server "
              "Reader has no embedder and embeddings must not be POSTed to it")
