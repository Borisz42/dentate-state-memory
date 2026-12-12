"""Centralized Zero-Truncation Monitor (Guardrail 11).

Tracks and logs any unexpected truncation across input contexts, retrieved passages,
LM Studio context windows, or output max_tokens completions.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import json
import logging
from pathlib import Path
import threading
from typing import Any

logger = logging.getLogger("dentate.core.truncation_monitor")

_current_arm_id: contextvars.ContextVar[str] = contextvars.ContextVar("truncation_arm_id", default="unknown")
_current_sample_id: contextvars.ContextVar[str] = contextvars.ContextVar("truncation_sample_id", default="unknown")
_current_config_id: contextvars.ContextVar[str] = contextvars.ContextVar("truncation_config_id", default="")


class ThinkingTruncationError(RuntimeError):
    """Raised when an LLM generation runs out of tokens inside a thinking block (RC-1, G1)."""
    pass


class TruncationMonitor:
    """Process-wide singleton recorder for Guardrail 11 truncation errors."""

    INPUT_CONTEXT_TRUNCATED = "INPUT_CONTEXT_TRUNCATED"
    RETRIEVED_PASSAGE_CLIPPED = "RETRIEVED_PASSAGE_CLIPPED"
    LMSTUDIO_CONTEXT_OVERFLOW = "LMSTUDIO_CONTEXT_OVERFLOW"
    LMSTUDIO_HTTP_400 = "LMSTUDIO_HTTP_400"  # plan09 A.1 (e): an HTTP 400 whose body is not the context-length text
    OUTPUT_MAX_TOKENS_TRUNCATED = "OUTPUT_MAX_TOKENS_TRUNCATED"
    BASE_LLM_WINDOW_CAP_REACHED = "BASE_LLM_WINDOW_CAP_REACHED"
    THINKING_TRUNCATED = "THINKING_TRUNCATED"
    PROMPT_TRUNCATED = "PROMPT_TRUNCATED"

    fail_on_thinking_truncation: bool = False
    total_errors: int = 0
    window_cap_events: int = 0
    errors_by_kind: dict[str, int] = {}
    errors_by_arm: dict[str, int] = {}
    sample_errors: dict[tuple[str, str], str] = {}
    events: list[dict[str, Any]] = []
    jsonl_path: Path | None = None
    _lock = threading.Lock()

    @classmethod
    def reset(cls, run_dir: Path | str | None = None) -> None:
        """Reset counters and optionally bind output `truncation_errors.jsonl` in `run_dir`."""
        with cls._lock:
            cls.total_errors = 0
            cls.window_cap_events = 0
            cls.errors_by_kind = {}
            cls.errors_by_arm = {}
            cls.sample_errors = {}
            cls.events = []
            cls.fail_on_thinking_truncation = False
            if run_dir is not None:
                rdir = Path(run_dir)
                rdir.mkdir(parents=True, exist_ok=True)
                cls.jsonl_path = rdir / "truncation_errors.jsonl"
                # Create the file if missing so Guardrail 11 check sees 0 lines when 0 errors occur.
                # An existing log (resumed run) is never truncated (G11: never delete error logs).
                cls.jsonl_path.touch(exist_ok=True)
            else:
                cls.jsonl_path = None

    @classmethod
    def set_context(cls, arm_id: str, sample_id: str) -> tuple[contextvars.Token[str], contextvars.Token[str]]:
        """Set async context variables for the active arm and sample."""
        t_arm = _current_arm_id.set(arm_id)
        t_samp = _current_sample_id.set(sample_id)
        return t_arm, t_samp

    @classmethod
    def reset_context(cls, tokens: tuple[contextvars.Token[str], contextvars.Token[str]]) -> None:
        """Restore async context variables."""
        t_arm, t_samp = tokens
        _current_arm_id.reset(t_arm)
        _current_sample_id.reset(t_samp)

    @classmethod
    def get_active_context(cls) -> tuple[str, str]:
        return _current_arm_id.get(), _current_sample_id.get()

    @classmethod
    @contextlib.contextmanager
    def task_context(cls, arm_id: str = "unknown", sample_id: str = "unknown", suite: str = ""):
        """Context manager scoping async/sync execution to an arm and sample."""
        tokens = cls.set_context(arm_id, sample_id)
        try:
            yield
        finally:
            cls.reset_context(tokens)

    @classmethod
    @contextlib.contextmanager
    def config_context(cls, config_id: str | None):
        """Scope events to a Reader reasoning config (EXP-29) so the watchdog can ignore config `F`."""
        token = _current_config_id.set(config_id or "")
        try:
            yield
        finally:
            _current_config_id.reset(token)

    @classmethod
    def get_active_config_id(cls) -> str:
        return _current_config_id.get()

    @classmethod
    def record_error(
        cls,
        kind: str,
        arm_id: str | None = None,
        sample_id: str | None = None,
        details: str | dict[str, Any] = "",
    ) -> dict[str, Any]:
        """Record a truncation error, log `[TRUNCATION_ERROR]`, and append to `truncation_errors.jsonl`."""
        ctx_arm, ctx_sample = cls.get_active_context()
        eff_arm = arm_id or ctx_arm or "unknown"
        eff_sample = sample_id or ctx_sample or "unknown"
        ts = dt.datetime.now().isoformat()

        record = {
            "timestamp": ts,
            "kind": kind,
            "arm_id": eff_arm,
            "sample_id": eff_sample,
            "details": details,
        }
        cfg_id = _current_config_id.get()
        if cfg_id:
            record["config_id"] = cfg_id

        logger.error(
            "[TRUNCATION_ERROR] kind=%s arm=%s sample_id=%s details=%s",
            kind,
            eff_arm,
            eff_sample,
            details,
        )

        with cls._lock:
            cls.total_errors += 1
            cls.errors_by_kind[kind] = cls.errors_by_kind.get(kind, 0) + 1
            cls.errors_by_arm[eff_arm] = cls.errors_by_arm.get(eff_arm, 0) + 1
            cls.sample_errors[(eff_arm, eff_sample)] = kind
            cls.events.append(record)
            if cls.jsonl_path is not None:
                try:
                    with open(cls.jsonl_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception as exc:
                    logger.warning("Failed writing to truncation_errors.jsonl: %s", exc)

        return record

    @classmethod
    def record_thinking_truncated(
        cls,
        caller: str = "",
        sample_id: str = "",
        max_tokens: int = 0,
        completion_tokens: int = 0,
        raw_tail: str = "",
    ) -> dict[str, Any]:
        """Record thinking truncation event, update counters, and optionally raise ThinkingTruncationError."""
        ctx_arm, ctx_sample = cls.get_active_context()
        eff_caller = caller or ctx_arm or "unknown"
        eff_sample = sample_id or ctx_sample or "unknown"
        details = {
            "caller": eff_caller,
            "sample_id": eff_sample,
            "max_tokens": max_tokens,
            "completion_tokens": completion_tokens,
            "raw_tail": raw_tail[-300:] if len(raw_tail) > 300 else raw_tail,
        }
        record = cls.record_error(
            kind=cls.THINKING_TRUNCATED,
            arm_id=eff_caller,
            sample_id=eff_sample,
            details=details,
        )
        if cls.fail_on_thinking_truncation:
            raise ThinkingTruncationError(
                f"Thinking was truncated in {eff_caller} for sample {eff_sample} "
                f"({completion_tokens}/{max_tokens} tokens): {details['raw_tail']}"
            )
        return record

    @classmethod
    def record_window_cap_reached(
        cls,
        arm_id: str | None = None,
        sample_id: str | None = None,
        details: str | dict[str, Any] = "",
    ) -> dict[str, Any]:
        """Record architectural window cap reached (e.g., 16K secondary model on >16K scaling sample)."""
        ctx_arm, ctx_sample = cls.get_active_context()
        eff_arm = arm_id or ctx_arm or "unknown"
        eff_sample = sample_id or ctx_sample or "unknown"
        ts = dt.datetime.now().isoformat()
        record = {
            "timestamp": ts,
            "kind": cls.BASE_LLM_WINDOW_CAP_REACHED,
            "arm_id": eff_arm,
            "sample_id": eff_sample,
            "details": details,
        }
        logger.warning(
            "[BASE_LLM_WINDOW_CAP_REACHED] arm=%s sample_id=%s details=%s",
            eff_arm,
            eff_sample,
            details,
        )
        with cls._lock:
            cls.window_cap_events += 1
        return record

    @classmethod
    def get_sample_error(cls, arm_id: str, sample_id: str) -> str | None:
        with cls._lock:
            return cls.sample_errors.get((arm_id, sample_id))

    @classmethod
    def summary(cls) -> dict[str, Any]:
        with cls._lock:
            return {
                "total_errors": cls.total_errors,
                "window_cap_events": cls.window_cap_events,
                "errors_by_kind": dict(cls.errors_by_kind),
                "errors_by_arm": dict(cls.errors_by_arm),
                "jsonl_path": str(cls.jsonl_path) if cls.jsonl_path else None,
            }
