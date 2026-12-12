"""Single Reader-turn helper shared by every arm and the Dentate engine (Guardrail G9).

A Reader turn resolves the reasoning contract (explicit config id, or the persisted default for the
reader's backbone), builds the matching system prompt, calls LM Studio with the schema-derived
``response_format`` / ``max_tokens``, and returns the scored prediction (``final_answer`` only).
With no contract configured the legacy FINAL_ANSWER path is used unchanged.
"""

from __future__ import annotations

from typing import Any

from src.core.prompts import build_reader_system_prompt
from src.core.reasoning_schemas import ReasoningSchema, prediction_from_completion, resolve_reasoning_schema


def _reader_model_of(client: Any) -> str | None:
    cfg = getattr(client, "config", None)
    model = getattr(cfg, "reader_model", None)
    return model if isinstance(model, str) else None


async def reader_turn(
    client: Any,
    prompt: str,
    arm_kind: str,
    prompt_style: str,
    task_type: str,
    thinking_budget: int,
    reasoning_directive: str | None,
    max_tokens: int,
    reasoning_config: str | None = "__default__",
    disable_thinking: bool | None = None,
    include_thinking_rules: bool = True,
    bypass_cache: bool = False,
) -> tuple[Any, str, ReasoningSchema | None]:
    """Run one Reader generation. Returns ``(completion, predicted_answer, schema_or_None)``.

    ``bypass_cache=True`` (plan09 G36) is forwarded to ``complete_chat``; the kwarg is omitted when False so clients
    without the parameter keep working."""
    schema = resolve_reasoning_schema(reasoning_config, _reader_model_of(client))
    cache_kw: dict[str, Any] = {"bypass_cache": True} if bypass_cache else {}

    if schema is None:
        if include_thinking_rules:
            system_prompt = build_reader_system_prompt(
                arm_kind, prompt_style, task_type=task_type,
                thinking_budget=thinking_budget, reasoning_directive=reasoning_directive,
            )
        else:
            system_prompt = build_reader_system_prompt(arm_kind, prompt_style, task_type=task_type)
        comp = await client.complete_chat(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
            disable_thinking=(thinking_budget <= 0) if disable_thinking is None else disable_thinking,
            thinking_budget=thinking_budget,
            **cache_kw,
        )
        return comp, prediction_from_completion(comp, None, task_type), None

    if schema.json_schema is None:  # "F": free native thinking reference
        system_prompt = build_reader_system_prompt(
            arm_kind, prompt_style, task_type=task_type, thinking_budget=schema.thinking_budget,
        )
    else:
        system_prompt = build_reader_system_prompt(
            arm_kind, prompt_style, task_type=task_type, reasoning_schema=schema,
        )
    comp = await client.complete_chat(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=schema.max_tokens,
        reasoning_schema=schema,
        **cache_kw,
    )
    return comp, prediction_from_completion(comp, schema, task_type), schema
