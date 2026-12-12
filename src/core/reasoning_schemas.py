"""Schema-constrained Reader output contract (Section 6 / EXP-29, Guardrail G9).

Every Reader turn emits ONE JSON object whose reasoning fields are generated before
``final_answer`` (always the last property). All string fields carry a hard character
bound, so the total output length has a hard ceiling ``max_output_chars`` and
``max_tokens`` is sized from it with the conservative tokenizer floor ``RHO_FLOOR``:

    max_tokens * RHO_FLOOR >= max_output_chars

Configurations ``R0``-``R6`` vary reasoning length and structure only; ``F`` is the
free native-thinking reference (no schema). Nothing in this module may depend on which
benchmark a question comes from: configuration selection takes only a configuration id
and a reader model identifier.

All schemas come from the single parametric builder ``build_schema`` so field bounds,
``max_output_chars`` and ``max_tokens`` can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any

RHO_FLOOR: float = 1.8
"""Conservative characters-per-token floor used to size ``max_tokens`` from character bounds."""

FINAL_ANSWER_BOUNDS: tuple[int, int] = (1, 350)

SCHEMA_TRANSPORT_PATTERN = "pattern"
SCHEMA_TRANSPORT_MIN_MAX = "min_max_length"

_transport: str = SCHEMA_TRANSPORT_PATTERN

# Whitespace allowance (chars) per structural JSON token (`{ } [ ] , :`). The prompt asks for compact
# JSON; the probe (scripts/probe_json_schema_output.py) records the realised overhead.
WHITESPACE_PER_STRUCTURAL_TOKEN: int = 1

# Under the min/max-length transport a content character may be JSON-escaped (x2 worst case).
ESCAPE_EXPANSION: int = 2

# Fields whose max bound exceeds CHUNK_CHARS are encoded as an array of string chunks of at most
# CHUNK_CHARS characters (llama.cpp does not reliably enforce large `{m,n}` pattern bounds: EXP-29 v8_1).
CHUNK_CHARS: int = 500
DEFAULT_CHUNK_CHARS: int = 500  # the Reader contract's reasoning cap (P8-M7 / E24 raises it per run via set_reasoning_cap)
MIN_REASONING_CAP: int = 100
MAX_REASONING_CAP: int = 6000

# Regex body of the pattern transport: forbids quotes, backslashes and newlines, so each content
# character costs exactly one output character (no JSON escape expansion).
_PATTERN_CHAR_CLASS = r'[^"\\\n]'


def is_chunked(bounds: tuple[int, int] | None) -> bool:
    return bool(bounds) and bounds[1] > CHUNK_CHARS


def max_chunks(bounds: tuple[int, int]) -> int:
    return math.ceil(bounds[1] / CHUNK_CHARS)


def _effective_max(bounds: tuple[int, int] | None) -> int:
    """Hard character ceiling of a field: its bound, or ``maxItems * CHUNK_CHARS`` when chunked."""
    if not bounds:
        return 0
    return max_chunks(bounds) * CHUNK_CHARS if is_chunked(bounds) else bounds[1]


def set_reasoning_cap(chars: int | None) -> int:
    """P8-M7 (E24): set the per-chunk reasoning cap (``CHUNK_CHARS``) of every schema built from now on, for every arm.

    ``None`` restores the default 500 (schemas and prompts are then byte-identical to a process that never called this).
    Fields whose bound exceeds the cap stay chunk arrays of at most ``chars`` characters; ``max_output_chars`` and
    ``max_tokens`` follow from the new ceiling (``max_tokens_for`` keeps ``max_tokens * RHO_FLOOR >= max_output_chars``).
    Returns the cap now in force."""
    global CHUNK_CHARS
    if chars is None:
        CHUNK_CHARS = DEFAULT_CHUNK_CHARS
        return CHUNK_CHARS
    n = int(chars)
    if not MIN_REASONING_CAP <= n <= MAX_REASONING_CAP:
        raise ValueError(f"reasoning cap must be in [{MIN_REASONING_CAP}, {MAX_REASONING_CAP}] characters, got {n}")
    CHUNK_CHARS = n
    return CHUNK_CHARS


def get_reasoning_cap() -> int:
    return CHUNK_CHARS


def reasoning_cap_hits(raw: str | None, cap: int | None = None) -> int:
    """Number of reasoning strings (chunks) in a raw Reader completion that are exactly ``cap`` characters long, i.e.
    that hit the per-chunk cap (the EXP-39 definition: 306 strings at exactly 500). ``final_answer`` is not counted;
    unparsable output counts 0."""
    limit = int(cap) if cap is not None else CHUNK_CHARS
    try:
        obj = json.loads((raw or "").strip(), strict=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0
    if not isinstance(obj, dict):
        return 0
    hits = 0

    def walk(v: Any) -> None:
        nonlocal hits
        if isinstance(v, str):
            hits += 1 if len(v) == limit else 0
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    for k, v in obj.items():
        if k != "final_answer":
            walk(v)
    return hits


def set_schema_transport(transport: str) -> None:
    """Switch between ``pattern`` (preferred) and ``min_max_length`` (fallback) string bounds."""
    global _transport
    if transport not in (SCHEMA_TRANSPORT_PATTERN, SCHEMA_TRANSPORT_MIN_MAX):
        raise ValueError(f"Unknown schema transport '{transport}'")
    _transport = transport


def get_schema_transport() -> str:
    return _transport


@dataclass(frozen=True, slots=True)
class SchemaBounds:
    """Per-field character bounds ``(min, max)``. ``None`` means the field is absent."""

    target: tuple[int, int] | None = None
    evidence: tuple[int, int] | None = None          # TED
    deduction: tuple[int, int] | None = None         # TED
    step_evidence: tuple[int, int] | None = None     # Steps
    step_inference: tuple[int, int] | None = None    # Steps
    conclusion: tuple[int, int] | None = None        # Steps
    max_steps: int = 4
    final_answer: tuple[int, int] = FINAL_ANSWER_BOUNDS

    def ceiling_chars(self, structure: str) -> int:
        """Reasoning-character ceiling after chunk rounding (``>= reasoning_chars``, < it + 500 per chunked field)."""
        e = _effective_max
        if structure == "ted":
            return e(self.target) + e(self.evidence) + e(self.deduction)
        if structure == "steps":
            return e(self.target) + self.max_steps * (e(self.step_evidence) + e(self.step_inference)) + e(self.conclusion)
        return 0

    def reasoning_chars(self, structure: str) -> int:
        if structure == "ted":
            return sum(b[1] for b in (self.target, self.evidence, self.deduction) if b)
        if structure == "steps":
            per_step = (self.step_evidence or (0, 0))[1] + (self.step_inference or (0, 0))[1]
            return (self.target or (0, 0))[1] + self.max_steps * per_step + (self.conclusion or (0, 0))[1]
        return 0


@dataclass(frozen=True, slots=True)
class ReasoningSchema:
    config_id: str                 # "R0".."R6", "F"
    structure: str                 # "direct" | "ted" | "steps" | "free"
    json_schema: dict | None       # None only for "F"
    system_prompt: str             # template description + output contract + one generic worked example
    max_output_chars: int          # sum of field bounds + JSON structural literals + whitespace allowance
    max_tokens: int                # max_tokens * RHO_FLOOR >= max_output_chars
    thinking_budget: int = 0       # native thinking budget; > 0 only for "F"
    bounds: SchemaBounds | None = None
    transport: str = SCHEMA_TRANSPORT_PATTERN
    worked_example: dict | None = field(default=None, compare=False)

    @property
    def is_json_schema(self) -> bool:
        return self.json_schema is not None

    def response_format(self) -> dict[str, Any] | None:
        """LM Studio ``response_format`` payload (``None`` for the free reference)."""
        if self.json_schema is None:
            return None
        return {
            "type": "json_schema",
            "json_schema": {"name": f"reader_{self.config_id}", "strict": True, "schema": self.json_schema},
        }


@dataclass(slots=True)
class ReaderOutput:
    """Parsed Reader output. Only ``final_answer`` is ever scored."""

    final_answer: str
    reasoning: dict[str, Any] = field(default_factory=dict)
    valid: bool | None = True       # None for the free reference (no schema)
    n_steps: int = 0
    reasoning_chars: int = 0
    answer_chars: int = 0
    error: str = ""


# ---------------------------------------------------------------------------
# Schema construction
# ---------------------------------------------------------------------------

def _string_schema(bounds: tuple[int, int], transport: str) -> dict[str, Any]:
    lo, hi = bounds
    if transport == SCHEMA_TRANSPORT_PATTERN:
        return {"type": "string", "pattern": f"^{_PATTERN_CHAR_CLASS}{{{lo},{hi}}}$"}
    return {"type": "string", "minLength": lo, "maxLength": hi}


def _field_schema(bounds: tuple[int, int], transport: str) -> dict[str, Any]:
    """Plain bounded string, or a bounded array of <= CHUNK_CHARS-character chunks for large bounds."""
    if not is_chunked(bounds):
        return _string_schema(bounds, transport)
    return {
        "type": "array",
        "minItems": 1,
        "maxItems": max_chunks(bounds),
        "items": _string_schema((min(bounds[0], CHUNK_CHARS), CHUNK_CHARS), transport),
    }


def _object(props: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props.keys()),
        "additionalProperties": False,
    }


def build_schema(structure: str, bounds: SchemaBounds, transport: str | None = None) -> dict:
    """Single parametric builder. ``final_answer`` is always the last property."""
    tr = transport or _transport
    props: dict[str, dict[str, Any]] = {}
    if structure == "direct":
        pass
    elif structure == "ted":
        props["target"] = _field_schema(bounds.target, tr)
        props["evidence"] = _field_schema(bounds.evidence, tr)
        props["deduction"] = _field_schema(bounds.deduction, tr)
    elif structure == "steps":
        props["target"] = _field_schema(bounds.target, tr)
        props["steps"] = {
            "type": "array",
            "minItems": 1,
            "maxItems": bounds.max_steps,
            "items": _object({
                "evidence": _field_schema(bounds.step_evidence, tr),
                "inference": _field_schema(bounds.step_inference, tr),
            }),
        }
        props["conclusion"] = _field_schema(bounds.conclusion, tr)
    else:
        raise ValueError(f"Unknown reasoning structure '{structure}'")
    props["final_answer"] = _string_schema(bounds.final_answer, tr)
    return _object(props)


def _skeleton(structure: str, bounds: SchemaBounds) -> Any:
    """Maximal-length object with empty strings (literals only)."""
    def lit(b: tuple[int, int] | None) -> Any:
        return [""] * max_chunks(b) if is_chunked(b) else ""

    if structure == "direct":
        return {"final_answer": ""}
    if structure == "ted":
        return {"target": lit(bounds.target), "evidence": lit(bounds.evidence),
                "deduction": lit(bounds.deduction), "final_answer": ""}
    steps = [{"evidence": lit(bounds.step_evidence), "inference": lit(bounds.step_inference)}
             for _ in range(bounds.max_steps)]
    return {"target": lit(bounds.target), "steps": steps, "conclusion": lit(bounds.conclusion), "final_answer": ""}


def _structural_tokens(text: str) -> int:
    return sum(text.count(c) for c in "{}[],:")


def compute_max_output_chars(
    structure: str,
    bounds: SchemaBounds,
    transport: str | None = None,
    whitespace_per_token: int | None = None,
) -> int:
    """Hard ceiling on output characters: field bounds + JSON literals + whitespace allowance."""
    tr = transport or _transport
    ws = WHITESPACE_PER_STRUCTURAL_TOKEN if whitespace_per_token is None else whitespace_per_token
    skeleton = json.dumps(_skeleton(structure, bounds), separators=(",", ":"))
    content = bounds.ceiling_chars(structure) + bounds.final_answer[1]
    if tr == SCHEMA_TRANSPORT_MIN_MAX:
        content *= ESCAPE_EXPANSION
    return content + len(skeleton) + ws * _structural_tokens(skeleton)


def max_tokens_for(max_output_chars: int, table_max_tokens: int, transport: str | None = None) -> int:
    """Table ``max_tokens``, widened (to a multiple of 64) only if needed to keep ``max_tokens * RHO_FLOOR >= max_output_chars``.

    Never changes a config whose table value already satisfies the invariant (R0, R1, R4).
    """
    need = math.ceil(max_output_chars / RHO_FLOOR)
    if table_max_tokens >= need:
        return table_max_tokens
    return math.ceil(need / 64) * 64


# ---------------------------------------------------------------------------
# Configuration ladder (Task 6.2)
# ---------------------------------------------------------------------------

_B = SchemaBounds
_TABLE: dict[str, tuple[str, SchemaBounds, int]] = {
    "R0": ("direct", _B(), 512),
    "R1": ("ted", _B(target=(10, 100), evidence=(15, 200), deduction=(15, 200)), 1024),
    "R2": ("ted", _B(target=(10, 300), evidence=(15, 3300), deduction=(15, 3000)), 4096),
    "R3": ("ted", _B(target=(10, 500), evidence=(15, 6700), deduction=(15, 6300)), 8192),
    "R4": ("steps", _B(target=(10, 80), step_evidence=(15, 60), step_inference=(10, 40), conclusion=(10, 60)), 1280),
    "R5": ("steps", _B(target=(10, 300), step_evidence=(15, 950), step_inference=(10, 450), conclusion=(10, 700)), 4096),
    "R6": ("steps", _B(target=(10, 500), step_evidence=(15, 1950), step_inference=(10, 950), conclusion=(10, 1400)), 8192),
}
FREE_CONFIG_ID = "F"
FREE_THINKING_BUDGET = 16384
FREE_ANSWER_BUDGET = 2048
FREE_MAX_TOKENS = FREE_THINKING_BUDGET + FREE_ANSWER_BUDGET  # 18,432

SCHEMA_CONFIG_IDS: tuple[str, ...] = tuple(_TABLE.keys())
ALL_CONFIG_IDS: tuple[str, ...] = SCHEMA_CONFIG_IDS + (FREE_CONFIG_ID,)

# Generic worked examples: invented entities only, short enough for every length tier.
_EXAMPLE_QUESTION = "Where is the founder of Acme Corp now?"
_EXAMPLE_TED = {
    "target": "Current location of Acme Corp's founder.",
    "evidence": "Acme Corp was founded by Alice. Alice moved from London to Paris.",
    "deduction": "Founder = Alice; latest location = Paris.",
    "final_answer": "Paris",
}
_EXAMPLE_STEPS = {
    "target": "Current location of Acme Corp's founder.",
    "steps": [
        {"evidence": "Acme Corp was founded by Alice.", "inference": "Founder = Alice."},
        {"evidence": "Alice moved from London to Paris.", "inference": "Alice is now in Paris."},
    ],
    "conclusion": "Founder Alice is in Paris.",
    "final_answer": "Paris",
}
_EXAMPLE_DIRECT = {"final_answer": "Paris"}

def _example_for(structure: str, bounds: SchemaBounds, base: dict) -> dict:
    """Worked example with every chunked field wrapped as a one-element chunk array."""
    def w(key: str, b: tuple[int, int] | None, d: dict) -> Any:
        return [d[key]] if is_chunked(b) else d[key]

    if structure == "ted":
        return {"target": w("target", bounds.target, base), "evidence": w("evidence", bounds.evidence, base),
                "deduction": w("deduction", bounds.deduction, base), "final_answer": base["final_answer"]}
    if structure == "steps":
        steps = [{"evidence": w("evidence", bounds.step_evidence, st), "inference": w("inference", bounds.step_inference, st)}
                 for st in base["steps"]]
        return {"target": w("target", bounds.target, base), "steps": steps,
                "conclusion": w("conclusion", bounds.conclusion, base), "final_answer": base["final_answer"]}
    return dict(base)


def _chunk_rule() -> str:
    return (
        "Fields shown as JSON arrays hold long text split into chunks: each array item is one string of at most "
        f"{CHUNK_CHARS} characters, the array has at least 1 item, and the maximum item count is fixed by the schema. "
        "Fill as few chunks as needed (usually 1); when a chunk is full, continue in the next item."
    )


_CHUNK_RULE = _chunk_rule()  # default-cap text (kept for importers); prompts are built with _chunk_rule()

_COMMON_RULES = (
    "Respond with exactly one JSON object and nothing else: no markdown fences, no text before or after it. "
    "Write compact JSON on a single line. Inside field values never use double quotes, backslashes or line breaks. "
    "Fields are written in the order given, so finish your reasoning fields before writing `final_answer`. "
    "`final_answer` is the shortest exact answer span (an entity, date, number, yes/no, or true/false/unknown); "
    "when the question asks for a plan, it is the actions worded exactly like the example plan in the prompt, "
    "separated by a semicolon followed by a space (`; `), without numbering or extra text. "
    "If the question asks for a name, date, number, place, title or other short fact, `final_answer` is only that span, "
    "a few words, not a sentence."
)

_STRUCTURE_TEXT = {
    "direct": "REASONING CONTRACT: One field. `final_answer`: the answer to the question.",
    "ted": (
        "REASONING CONTRACT: Fields in order. `target`: the exact thing the question asks for (entity, state, date, "
        "or truth value). `evidence`: quote the facts from the provided text that matter (prefer the latest active "
        "state over outdated states). `deduction`: state what follows from the evidence. `final_answer`: the answer."
    ),
    "steps": (
        "REASONING CONTRACT: Fields in order. `target`: the exact thing the question asks for (entity, state, date, "
        "or truth value). `steps`: 1 to 4 steps; each step quotes one fact or passage as `evidence` (prefer the "
        "latest active state over outdated states) and states what follows from it as `inference`. `conclusion`: "
        "link the inferences to the answer. `final_answer`: the shortest exact answer span."
    ),
}


def _build_system_prompt(structure: str, example: dict, chunked: bool = False) -> str:
    rendered = json.dumps(example, separators=(",", ":"), ensure_ascii=False)
    rules = f"{_COMMON_RULES} {_chunk_rule()}" if chunked else _COMMON_RULES
    return (
        f"{_STRUCTURE_TEXT[structure]}\n"
        f"OUTPUT CONTRACT: {rules}\n"
        f"WORKED EXAMPLE (invented entities):\n"
        f"Question: {_EXAMPLE_QUESTION}\n"
        f"Output: {rendered}"
    )


def get_reasoning_schema(
    config_id: str,
    transport: str | None = None,
    whitespace_per_token: int | None = None,
) -> ReasoningSchema:
    """Return the registered schema for ``config_id`` (``R0``-``R6`` or ``F``)."""
    cid = str(config_id).strip().upper()
    if cid == FREE_CONFIG_ID:
        return ReasoningSchema(
            config_id=FREE_CONFIG_ID,
            structure="free",
            json_schema=None,
            system_prompt="",
            max_output_chars=0,
            max_tokens=FREE_MAX_TOKENS,
            thinking_budget=FREE_THINKING_BUDGET,
        )
    if cid not in _TABLE:
        raise ValueError(f"Unknown reasoning config '{config_id}'. Known: {list(ALL_CONFIG_IDS)}")
    tr = transport or _transport
    structure, bounds, table_tokens = _TABLE[cid]
    max_chars = compute_max_output_chars(structure, bounds, tr, whitespace_per_token)
    base = {"direct": _EXAMPLE_DIRECT, "ted": _EXAMPLE_TED, "steps": _EXAMPLE_STEPS}[structure]
    example = _example_for(structure, bounds, base)
    chunked = any(is_chunked(b) for b in (bounds.target, bounds.evidence, bounds.deduction,
                                          bounds.step_evidence, bounds.step_inference, bounds.conclusion))
    return ReasoningSchema(
        config_id=cid,
        structure=structure,
        json_schema=build_schema(structure, bounds, tr),
        system_prompt=_build_system_prompt(structure, example, chunked),
        max_output_chars=max_chars,
        max_tokens=max_tokens_for(max_chars, table_tokens, tr),
        bounds=bounds,
        transport=tr,
        worked_example=example,
    )


def registry(transport: str | None = None) -> dict[str, ReasoningSchema]:
    return {cid: get_reasoning_schema(cid, transport) for cid in ALL_CONFIG_IDS}


def resolve_reasoning_schema(
    reasoning_config: str | None = "__default__",
    reader_model: str | None = None,
) -> ReasoningSchema | None:
    """Resolve the Reader contract for one call (G9).

    ``"__default__"`` reads the persisted default for the reader's backbone from
    ``src/core/backbones.py``; ``None`` or ``"none"`` disables the schema contract (legacy path);
    any other value is an explicit configuration id. The result depends only on these two
    arguments.
    """
    cfg = reasoning_config
    if cfg == "__default__":
        from src.core import backbones

        try:
            key = backbones.resolve_backbone(reader_model).key
        except ValueError:
            key = backbones.PRIMARY_BACKBONE
        cfg = backbones.DEFAULT_REASONING_CONFIG_BY_BACKBONE.get(key) or backbones.DEFAULT_REASONING_CONFIG
    if cfg is None or str(cfg).strip().lower() in ("", "none", "legacy"):
        return None
    return get_reasoning_schema(str(cfg))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _validate(obj: Any, schema: dict) -> str:
    try:
        import jsonschema

        errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(obj), key=lambda e: list(e.path))
        return errs[0].message[:200] if errs else ""
    except ImportError:  # pragma: no cover - jsonschema is a declared dependency
        return "" if isinstance(obj, dict) and "final_answer" in obj else "missing final_answer"


def _join_chunks(val: Any) -> Any:
    """Chunk arrays (list of strings) are reported as one string, chunks joined by a single space."""
    if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
        return " ".join(val)
    return val


def _flatten_reasoning(obj: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "final_answer":
            continue
        if k == "steps" and isinstance(v, list):
            out[k] = [{kk: _join_chunks(vv) for kk, vv in it.items()} if isinstance(it, dict) else it for it in v]
        else:
            out[k] = _join_chunks(v)
    return out


def parse_reader_json(text: str) -> Any:
    """Strict-structure JSON parse of a schema-constrained completion.

    ``strict=False`` only admits raw control characters (TAB, newline) inside string values, which
    LM Studio's json_schema decoding can emit; truncated or malformed JSON still raises.
    """
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        # plan09 A.1 (a): an orphan ``</think>`` (opening tag lives in the prompt template) before the JSON
        if "</think>" not in text:
            raise
        return json.loads(text.rsplit("</think>", 1)[-1].strip(), strict=False)


def clean_final_answer(answer: str) -> str:
    """plan09 A.1 (a): an orphan ``</think>`` inside a ``final_answer`` value (frozen S7 row ``answer_type:f4832f80``:
    ``'<uuid>}</think>{'``) must not make the junk after it the answer. When nothing alphanumeric follows the tag the
    text before it is the answer; any other shape is left exactly as it was (G21)."""
    if "</think>" not in answer:
        return answer
    head, _, tail = answer.partition("</think>")
    if head.strip() and not any(ch.isalnum() for ch in tail):
        return head.strip().rstrip("}]\"") or head.strip()  # also the stray closing JSON punctuation
    return answer


def parse_reader_output(raw: str, schema: ReasoningSchema) -> ReaderOutput:
    """Parse and validate Reader output; only ``final_answer`` is meant for scoring.

    For JSON-schema configs an invalid object yields ``valid=False`` and an empty ``final_answer``
    (never a heuristic salvage). For the free reference the answer is read from ``FINAL_ANSWER:``.
    """
    text = (raw or "").strip()
    if schema.json_schema is None:
        from src.core.lmstudio_client import extract_concise_final_answer

        ans = extract_concise_final_answer(text)
        return ReaderOutput(final_answer=ans, valid=None, answer_chars=len(ans))

    try:
        obj = parse_reader_json(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return ReaderOutput(final_answer="", valid=False, error=f"json: {str(exc)[:120]}")
    if not isinstance(obj, dict):
        return ReaderOutput(final_answer="", valid=False, error="json: top-level value is not an object")
    err = _validate(obj, schema.json_schema)
    if err:
        return ReaderOutput(final_answer="", reasoning=_flatten_reasoning(obj),
                            valid=False, error=f"schema: {err}")

    answer = clean_final_answer(str(obj["final_answer"]))
    reasoning = _flatten_reasoning(obj)
    steps = obj.get("steps")
    n_steps = len(steps) if isinstance(steps, list) else 0
    r_chars = 0
    for key, val in reasoning.items():
        if isinstance(val, str):
            r_chars += len(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    r_chars += sum(len(str(v)) for v in item.values())
    return ReaderOutput(
        final_answer=answer, reasoning=reasoning, valid=True, n_steps=n_steps,
        reasoning_chars=r_chars, answer_chars=len(answer),
    )


def prediction_from_completion(comp: Any, schema: ReasoningSchema | None, task_type: str = "short_qa") -> str:
    """Predicted answer string for scoring: ``final_answer`` only when a schema contract was used."""
    from src.core.lmstudio_client import extract_concise_final_answer

    if schema is not None and schema.json_schema is not None:
        if getattr(comp, "schema_valid", None) is not True:
            return ""
        return extract_concise_final_answer(f"FINAL_ANSWER: {comp.final_answer}", task_type=task_type)
    return extract_concise_final_answer(comp.content, task_type=task_type)


_TELEMETRY_KEYS = (
    "config_id", "schema_valid", "reasoning_chars", "reasoning_tokens", "n_steps", "answer_chars",
    "output_hit_ceiling", "max_tokens", "output_chars", "finish_reason",
)


def telemetry_from_completions(comps: list[Any]) -> dict[str, Any]:
    """Aggregate per-call telemetry over one or more Reader turns (back-prompt rounds included)."""
    comps = [c for c in comps if c is not None]
    if not comps:
        return {}
    last = comps[-1]
    flags = [c.schema_valid for c in comps if getattr(c, "schema_valid", None) is not None]
    return {
        "config_id": getattr(last, "config_id", None) or "",
        "schema_valid": (all(flags) if flags else None),
        "reasoning_chars": sum(getattr(c, "reasoning_chars", 0) for c in comps),
        "reasoning_tokens": sum(getattr(c, "reasoning_tokens", 0) for c in comps),
        "n_steps": getattr(last, "n_steps", 0),
        "answer_chars": getattr(last, "answer_chars", 0),
        "output_hit_ceiling": any(getattr(c, "output_hit_ceiling", False) for c in comps),
        "max_tokens": getattr(last, "max_tokens_used", 0),
        "output_chars": sum(getattr(c, "output_chars", 0) for c in comps),
        "finish_reason": getattr(last, "finish_reason", ""),
    }
