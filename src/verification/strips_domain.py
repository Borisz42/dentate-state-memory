"""General STRIPS planning support for the state-transition critic (plan07 G14).

Nothing here knows any planning domain. The domain (predicates and action schemas) is extracted from the
natural-language domain description found in the *prompt* by a constrained-LLM call (JSON-schema
``response_format``), validated against the solved example that the same prompt contains (the extraction is
accepted only if the example plan is applicable and reaches the example goal), and cached on disk keyed by
``sha256(domain text) + model id + schema version``. If no extraction passes the self-check the critic
abstains; there is no fallback to built-in knowledge.

Public entry points:
    ``plan_spec_from_prompt(prompt_text, client, cache_dir=...)``  (async)  -> dict | None
    ``plan_spec_from_prompt_sync(...)``                                         -> dict | None
    ``Domain`` / ``parse_facts`` / ``parse_plan_text`` / ``simulate`` / ``bfs_plan`` (pure, offline)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence
from src.core.paths import data_path, is_guarded

logger = logging.getLogger("dentate.verification.strips_domain")

STRIPS_SCHEMA_VERSION = "strips-v1"
SPEC_KIND = "strips"
SPEC_KIND_ABSTAIN = "strips_abstain"
ABSTAIN_SELF_CHECK = "abstain: domain extraction failed self-check"
ABSTAIN_INSTANCE = "abstain: instance state/goal not parsable with the extracted templates"
DEFAULT_CACHE_DIR = data_path("cache", "strips_domains")
EXTRACTION_TEMPERATURES = (0.0, 0.3, 0.6)

Fact = tuple  # (predicate_name, arg1, arg2, ...)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Predicate:
    name: str
    arity: int
    template: str  # lowercase NL sentence with {0}, {1}, ...


@dataclass(frozen=True, slots=True)
class Literal:
    pred: str
    args: tuple[str, ...]  # parameter names
    negated: bool = False


@dataclass(frozen=True, slots=True)
class Action:
    name: str
    params: tuple[str, ...]
    template: str  # lowercase NL action line with {0}, {1}, ... in parameter order
    pre: tuple[Literal, ...]
    add: tuple[Literal, ...]
    delete: tuple[Literal, ...]


@dataclass(slots=True)
class Domain:
    predicates: dict[str, Predicate]
    actions: dict[str, Action]
    _pred_re: list[tuple[Predicate, re.Pattern[str]]] = field(default_factory=list, repr=False)
    _act_re: list[tuple[Action, re.Pattern[str]]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._pred_re = sorted(
            ((p, _template_regex(p.template)) for p in self.predicates.values()),
            key=lambda t: -_literal_len(t[0].template),
        )
        self._act_re = sorted(
            ((a, _template_regex(a.template)) for a in self.actions.values()),
            key=lambda t: -_literal_len(t[0].template),
        )

    def to_json(self) -> dict[str, Any]:
        def lit(x: Literal) -> dict[str, Any]:
            return {"pred": x.pred, "args": list(x.args), "negated": x.negated}

        return {
            "predicates": [{"name": p.name, "arity": p.arity, "template": p.template} for p in self.predicates.values()],
            "actions": [
                {
                    "name": a.name,
                    "parameters": list(a.params),
                    "template": a.template,
                    "preconditions": [lit(x) for x in a.pre],
                    "add": [lit(x) for x in a.add],
                    "delete": [lit(x) for x in a.delete],
                }
                for a in self.actions.values()
            ],
        }


# ---------------------------------------------------------------------------
# JSON schema (fixed, domain-free) and validation
# ---------------------------------------------------------------------------

_LITERAL_SCHEMA = {
    "type": "object",
    "properties": {
        "pred": {"type": "string"},
        "args": {"type": "array", "items": {"type": "string"}},
        "negated": {"type": "boolean"},
    },
    "required": ["pred", "args", "negated"],
    "additionalProperties": False,
}

STRIPS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "predicates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arity": {"type": "integer"},
                    "template": {"type": "string"},
                },
                "required": ["name", "arity", "template"],
                "additionalProperties": False,
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "parameters": {"type": "array", "items": {"type": "string"}},
                    "template": {"type": "string"},
                    "preconditions": {"type": "array", "items": _LITERAL_SCHEMA},
                    "add": {"type": "array", "items": _LITERAL_SCHEMA},
                    "delete": {"type": "array", "items": _LITERAL_SCHEMA},
                },
                "required": ["name", "parameters", "template", "preconditions", "add", "delete"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["predicates", "actions"],
    "additionalProperties": False,
}

_PLACEHOLDER = re.compile(r"\{(\d+)\}")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _template_ok(template: str, arity: int) -> bool:
    idx = sorted({int(m) for m in _PLACEHOLDER.findall(template)})
    return idx == list(range(arity))


def domain_from_json(obj: Any) -> Domain:
    """Validate a decoded extraction and build a :class:`Domain`. Raises ``ValueError`` when malformed."""
    if not isinstance(obj, dict):
        raise ValueError("extraction is not a JSON object")
    preds: dict[str, Predicate] = {}
    for p in obj.get("predicates") or []:
        name = str(p.get("name", "")).strip().lower()
        arity = int(p.get("arity", -1))
        tmpl = _norm_text(str(p.get("template", "")))
        if not name or arity < 0 or not _template_ok(tmpl, arity):
            raise ValueError(f"bad predicate {p!r}")
        preds[name] = Predicate(name, arity, tmpl)
    if not preds:
        raise ValueError("no predicates")

    def lits(raw: Iterable[Any], params: tuple[str, ...], allow_neg: bool) -> tuple[Literal, ...]:
        out = []
        for x in raw or []:
            pn = str(x.get("pred", "")).strip().lower()
            args = tuple(str(a).strip().lower() for a in x.get("args", []))
            neg = bool(x.get("negated", False))
            if pn not in preds or len(args) != preds[pn].arity or any(a not in params for a in args):
                raise ValueError(f"bad literal {x!r}")
            if neg and not allow_neg:
                raise ValueError("negated effect literal")
            out.append(Literal(pn, args, neg))
        return tuple(out)

    acts: dict[str, Action] = {}
    for a in obj.get("actions") or []:
        name = str(a.get("name", "")).strip().lower()
        params = tuple(str(x).strip().lower() for x in a.get("parameters", []))
        tmpl = _norm_text(str(a.get("template", "")))
        if not name or len(set(params)) != len(params) or not _template_ok(tmpl, len(params)):
            raise ValueError(f"bad action {a!r}")
        acts[name] = Action(
            name, params, tmpl,
            lits(a.get("preconditions"), params, True),
            lits(a.get("add"), params, False),
            lits(a.get("delete"), params, False),
        )
    if not acts:
        raise ValueError("no actions")
    return Domain(preds, acts)


# ---------------------------------------------------------------------------
# Template matching
# ---------------------------------------------------------------------------

_TOKEN = r"[a-z0-9_][a-z0-9_\-]*"
_SEP = re.compile(r"(?:\s|,|;|\.|\band\b)*")


def _literal_len(template: str) -> int:
    return len(_PLACEHOLDER.sub("", template))


def _template_regex(template: str) -> re.Pattern[str]:
    parts = _PLACEHOLDER.split(template)  # literal, idx, literal, idx, ...
    seen: set[int] = set()
    rx = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            words = part.split()
            core = r"\s+".join(re.escape(w) for w in words)
            lead = r"\s+" if part[:1].isspace() and i > 0 else ""
            trail = r"\s+" if part[-1:].isspace() and i < len(parts) - 1 else ""
            if words:
                rx.append(lead + core + trail)
            elif part and 0 < i < len(parts) - 1:
                rx.append(r"\s+")
        else:
            k = int(part)
            if k in seen:
                rx.append(f"(?P=a{k})")
            else:
                seen.add(k)
                rx.append(f"(?P<a{k}>{_TOKEN})")
    return re.compile("".join(rx) + r"(?![a-z0-9_\-])")


def render(template: str, args: Sequence[str]) -> str:
    return _PLACEHOLDER.sub(lambda m: str(args[int(m.group(1))]), template)


def _args_of(m: re.Match[str], n: int) -> tuple[str, ...]:
    return tuple(m.group(f"a{i}") for i in range(n))


def parse_facts(text: str, domain: Domain) -> list[Fact] | None:
    """Parse a comma/'and'-separated list of facts using the predicate NL templates.

    Returns ``None`` when any part of the text is not covered by a template (so the caller can abstain)."""
    t = _norm_text(text)
    pos = 0
    facts: list[Fact] = []
    while True:
        pos = _SEP.match(t, pos).end()
        if pos >= len(t):
            return facts
        for pred, rx in domain._pred_re:
            m = rx.match(t, pos)
            if m:
                facts.append((pred.name, *_args_of(m, pred.arity)))
                pos = m.end()
                break
        else:
            return None


def parse_action_line(line: str, domain: Domain) -> tuple[str, tuple[str, ...]] | None:
    """Parse one plan line (NL template wording, or '(name arg ...)') into (action name, args)."""
    s = _norm_text(line)
    s = re.sub(r"^\s*(?:\d+[.)]|[-*])\s+", "", s).rstrip(" .;")
    if not s:
        return None
    for act, rx in domain._act_re:
        m = rx.fullmatch(s)
        if m:
            return act.name, _args_of(m, len(act.params))
    m = re.fullmatch(r"\(\s*([^\s()]+)((?:\s+[^\s()]+)*)\s*\)", s)
    if m:
        key = re.sub(r"[^a-z0-9]", "", m.group(1))
        for act in domain.actions.values():
            if re.sub(r"[^a-z0-9]", "", act.name) == key:
                args = tuple(m.group(2).split())
                if len(args) == len(act.params):
                    return act.name, args
    return None


_IGNORED_PLAN_LINES = re.compile(r"^(?:\[plan\]|\[plan end\]|```\w*|plan:?|my plan is as follows:?)$")


_PAREN_GROUP = re.compile(r"\([^()]*\)")


def split_plan_actions(text: str) -> list[str]:
    """Split a candidate plan into one action string per element (shared by the critics and the plan scorer).

    Plan answer format: actions separated by "; ". Newlines are accepted as separators too (legacy answers), and a
    run of adjacent parenthesized actions such as "(a x) (b y)" is split into its actions. Empty pieces are dropped.
    """
    out: list[str] = []
    for line in (text or "").splitlines():
        for piece in line.split(";"):
            piece = piece.strip()
            if not piece:
                continue
            groups = _PAREN_GROUP.findall(piece)
            if len(groups) > 1 and _PAREN_GROUP.sub("", piece).replace(",", "").strip() == "":
                out.extend(g.strip() for g in groups)
            else:
                out.append(piece)
    return out


def parse_plan_text(text: str, domain: Domain) -> tuple[list[tuple[str, tuple[str, ...]]], str | None]:
    """Parse a candidate plan. Returns (steps, error); error names the first line that is not an action."""
    steps: list[tuple[str, tuple[str, ...]]] = []
    for raw in split_plan_actions(text):
        s = _norm_text(raw)
        if not s or _IGNORED_PLAN_LINES.match(s):
            continue
        parsed = parse_action_line(raw, domain)
        if parsed is None:
            return steps, raw.strip()
        steps.append(parsed)
    return steps, None


# ---------------------------------------------------------------------------
# Simulator and planner
# ---------------------------------------------------------------------------

def _ground(lit: Literal, binding: dict[str, str]) -> Fact:
    return (lit.pred, *[binding[a] for a in lit.args])


def render_fact(domain: Domain, fact: Fact) -> str:
    return render(domain.predicates[fact[0]].template, fact[1:])


def render_action(domain: Domain, name: str, args: Sequence[str]) -> str:
    return render(domain.actions[name].template, args)


def render_state(domain: Domain, state: Iterable[Fact]) -> str:
    return "; ".join(sorted(render_fact(domain, f) for f in state))


def _first_failed_pre(act: Action, binding: dict[str, str], state: frozenset[Fact] | set[Fact]) -> Literal | None:
    for lit in act.pre:
        if (_ground(lit, binding) in state) == lit.negated:
            return lit
    return None


def apply_action(act: Action, args: Sequence[str], state: frozenset[Fact]) -> frozenset[Fact]:
    binding = dict(zip(act.params, args))
    new = set(state)
    for lit in act.delete:
        new.discard(_ground(lit, binding))
    for lit in act.add:
        new.add(_ground(lit, binding))
    return frozenset(new)


@dataclass(slots=True)
class SimResult:
    ok: bool                    # every step applicable
    goal_met: bool
    message: str = ""           # first failure, in the domain's own NL wording
    failed_step: int | None = None
    final_state: frozenset[Fact] = frozenset()


def simulate(
    domain: Domain,
    init: Iterable[Fact],
    goal: Iterable[Fact],
    steps: Sequence[tuple[str, Sequence[str]]],
) -> SimResult:
    state = frozenset(init)
    goal_l = list(goal)
    for i, (name, args) in enumerate(steps, 1):
        act = domain.actions.get(name)
        if act is None or len(args) != len(act.params):
            return SimResult(False, False, f"step {i}: '{name}' is not an allowed action", i, state)
        bad = _first_failed_pre(act, dict(zip(act.params, args)), state)
        if bad is not None:
            need = render_fact(domain, _ground(bad, dict(zip(act.params, args))))
            cond = f"it must NOT be true that {need}" if bad.negated else f"it must be true that {need}"
            return SimResult(
                False, False,
                f"step {i} ('{render_action(domain, name, args)}') is impossible: {cond}, but it is not the case at that point",
                i, state,
            )
        state = apply_action(act, args, state)
    missing = [g for g in goal_l if g not in state]
    if missing:
        goals = "; ".join(render_fact(domain, g) for g in missing)
        return SimResult(True, False, f"the plan is executable but the goal is not reached: {goals} is still false", None, state)
    return SimResult(True, True, "", None, state)


def ground_actions(domain: Domain, objects: Sequence[str]) -> list[tuple[Action, tuple[str, ...]]]:
    out = []
    for act in domain.actions.values():
        for args in product(objects, repeat=len(act.params)):
            out.append((act, args))
    return out


def bfs_plan(
    domain: Domain,
    init: Iterable[Fact],
    goal: Iterable[Fact],
    objects: Sequence[str],
    max_nodes: int = 20000,
) -> list[tuple[str, tuple[str, ...]]] | None:
    """Shortest plan by breadth-first search over ground STRIPS actions; ``None`` if the node cap is hit."""
    goal_set = set(goal)
    start = frozenset(init)
    if goal_set <= start:
        return []
    gas = [(a, args, dict(zip(a.params, args))) for a, args in ground_actions(domain, objects)]
    queue: deque[tuple[frozenset[Fact], tuple[tuple[str, tuple[str, ...]], ...]]] = deque([(start, ())])
    seen = {start}
    while queue and len(seen) < max_nodes:
        state, hist = queue.popleft()
        for act, args, binding in gas:
            if _first_failed_pre(act, binding, state) is not None:
                continue
            nxt = apply_action(act, args, state)
            if nxt in seen:
                continue
            h2 = hist + ((act.name, args),)
            if goal_set <= nxt:
                return list(h2)
            seen.add(nxt)
            queue.append((nxt, h2))
    return None


def describe_actions(domain: Domain) -> str:
    """Action schemas in the domain's own wording (for a derivation when no plan is found)."""
    lines = []
    for a in domain.actions.values():
        ph = [f"<{p}>" for p in a.params]

        def r(ls: Sequence[Literal]) -> str:
            return "; ".join(
                ("NOT " if x.negated else "") + render(domain.predicates[x.pred].template, [f"<{y}>" for y in x.args]) for x in ls
            ) or "nothing"

        lines.append(f"- {render(a.template, ph)}: requires {r(a.pre)}; makes true {r(a.add)}; makes false {r(a.delete)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt layout (format markers of the one-shot prompt, no domain words)
# ---------------------------------------------------------------------------

# --- input-format cues of the one-shot prompt, not domain knowledge (G14 decision, plan07 S4 log) ---
STATEMENT_CUE = "[STATEMENT]"
PLAN_CUE = "[PLAN]"
PLAN_END_CUE = "[PLAN END]"
INIT_CUE = "As initial conditions I have that"
GOAL_CUE = "My goal is to have that"
PLAN_INTRO_CUE = "My plan is as follows"
# ----------------------------------------------------------------------------------------------------
PLANNING_PROMPT_RE = re.compile("|".join(re.escape(c) for c in (STATEMENT_CUE, PLAN_CUE)), re.I)
_STATEMENT = re.compile(re.escape(STATEMENT_CUE), re.I)
_EXAMPLE = re.compile(
    re.escape(STATEMENT_CUE) + r"(.*?)" + re.escape(PLAN_CUE) + r"(.*?)" + re.escape(PLAN_END_CUE), re.I | re.S
)
_STMT_PARTS = re.compile(
    r"^\s*" + re.escape(INIT_CUE) + r",?\s*(.*?)\s*" + re.escape(GOAL_CUE) + r"\s*(.*?)\s*(?:"
    + re.escape(PLAN_INTRO_CUE) + r":?)?\s*$",
    re.I | re.S,
)


@dataclass(slots=True)
class PromptParts:
    domain_text: str
    examples: list[tuple[str, str, str]]       # (init_text, goal_text, plan_text) of solved examples
    instance: tuple[str, str] | None           # (init_text, goal_text) of the unsolved last statement


def _split_statement(stmt: str) -> tuple[str, str] | None:
    m = _STMT_PARTS.match(stmt.strip())
    return (m.group(1), m.group(2)) if m else None


def split_prompt(prompt: str) -> PromptParts | None:
    first = _STATEMENT.search(prompt)
    if not first:
        return None
    domain_text = prompt[: first.start()].strip()
    examples = []
    for m in _EXAMPLE.finditer(prompt):
        sp = _split_statement(m.group(1))
        if sp:
            examples.append((sp[0], sp[1], m.group(2).strip()))
    # the unsolved instance is the last [STATEMENT] after the last solved example
    last_end = list(_EXAMPLE.finditer(prompt))[-1].end() if examples else first.start()
    tail = prompt[last_end:]
    stmts = list(_STATEMENT.finditer(tail)) if examples else list(_STATEMENT.finditer(prompt))
    instance = None
    # last [STATEMENT] whose body is a statement (the question may itself mention the cue)
    for st in reversed(stmts):
        body = (tail if examples else prompt)[st.end():]
        body = re.split(re.escape(PLAN_CUE), body, flags=re.I)[0]
        instance = _split_statement(body)
        if instance is not None:
            break
    return PromptParts(domain_text, examples, instance)


# ---------------------------------------------------------------------------
# Extraction (constrained LLM), self-check, cache
# ---------------------------------------------------------------------------

_EXTRACT_SYSTEM = (
    "You convert a natural-language planning-domain description into a STRIPS model and answer with JSON only."
)

_EXTRACT_INSTRUCTIONS = """\
Read the DOMAIN DESCRIPTION and the solved EXAMPLE below and output the STRIPS model of the domain.

Rules:
- "predicates": every kind of fact that appears in action preconditions/effects or in the initial/goal statements. "name" is a short identifier; "arity" is the number of objects; "template" is the fact written exactly as it is phrased in the example statements (lowercase), with {0}, {1}, ... where the object names go. Example of a template: "the {0} lamp is lit".
- "actions": every action. "parameters" are variable names. "template" is the action written exactly as an action line of the example plan is phrased (lowercase), with {0}, {1}, ... for the parameters in order. "preconditions" are literals that must hold (set "negated" to true for a fact that must NOT hold). "add" lists facts the action makes true, "delete" lists facts it makes false. Literal "args" use only that action's parameter names.
- Copy the effects and preconditions faithfully from the description; do not invent or drop any.
- Do not output object names; only schemas.

DOMAIN DESCRIPTION:
{domain}

EXAMPLE (statement and solved plan):
Initial conditions: {init}
Goal: {goal}
Plan:
{plan}
"""


def _parse_json_loose(text: str) -> Any:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            return json.loads(text[i:j + 1])
        raise


def self_check(domain: Domain, example: tuple[str, str, str], check_deletions: bool = True) -> tuple[bool, str]:
    """Accept an extraction only if the prompt's solved example is applicable, reaches its goal, and every
    single-step-deleted variant of the example plan is rejected (unmet precondition or unmet goal).

    The deletion check catches dropped preconditions and missing effects that the plain replay cannot see.
    It is skipped only when the example is trivially redundant independent of the extraction (goal already
    true in the initial state)."""
    init_t, goal_t, plan_t = example
    init = parse_facts(init_t, domain)
    goal = parse_facts(goal_t, domain)
    if init is None or goal is None:
        return False, "example initial/goal conditions not covered by the predicate templates"
    steps, err = parse_plan_text(plan_t, domain)
    if err is not None or not steps:
        return False, f"example plan line not covered by the action templates: {err!r}"
    res = simulate(domain, init, goal, steps)
    if not (res.ok and res.goal_met):
        return False, res.message
    if check_deletions and not set(goal) <= set(init):
        for i in range(len(steps)):
            variant = simulate(domain, init, goal, steps[:i] + steps[i + 1:])
            if variant.ok and variant.goal_met:
                return False, f"deleting example step {i + 1} still reaches the goal (a precondition or effect is missing)"
    return True, ""


def domain_key(domain_text: str, model_id: str) -> str:
    norm = _norm_text(domain_text)
    h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{h}|{model_id}|{STRIPS_SCHEMA_VERSION}".encode("utf-8")).hexdigest()


def _model_id(client: Any, model: str | None) -> str:
    if model:
        return model
    cfg = getattr(client, "config", None)
    return str(getattr(cfg, "reader_model", None) or "unknown-model")


def _cache_read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _cache_write(path: Path, payload: dict[str, Any]) -> None:
    if is_guarded(path):  # DENTATE_DATA_ROOT set: read-only cache dir, skip the write
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except Exception as exc:  # cache is an optimisation only
        logger.warning("strips cache write failed: %s", exc)


async def extract_domain(
    domain_text: str,
    example: tuple[str, str, str],
    client: Any,
    model: str | None = None,
    max_attempts: int = 3,
) -> tuple[Domain | None, int, str]:
    """Run up to ``max_attempts`` constrained extractions (temperature varied) until one passes the self-check."""
    prompt = (
        _EXTRACT_INSTRUCTIONS.replace("{domain}", domain_text)
        .replace("{init}", example[0]).replace("{goal}", example[1]).replace("{plan}", example[2])
    )
    rf = {"type": "json_schema", "json_schema": {"name": "strips_domain", "strict": True, "schema": STRIPS_JSON_SCHEMA}}
    last = "no attempt"
    for k in range(max_attempts):
        temp = EXTRACTION_TEMPERATURES[min(k, len(EXTRACTION_TEMPERATURES) - 1)]
        comp = await client.complete_chat(
            prompt=prompt,
            system_prompt=_EXTRACT_SYSTEM,
            model=model,
            temperature=temp,
            max_tokens=4096,
            disable_thinking=True,
            response_format=rf,
        )
        try:
            dom = domain_from_json(_parse_json_loose(getattr(comp, "content", "") or ""))
        except Exception as exc:
            last = f"invalid extraction: {exc}"
            continue
        ok, why = self_check(dom, example)
        if ok:
            return dom, k + 1, ""
        last = why
    return None, max_attempts, last


def _build_spec(domain: Domain, parts: PromptParts, key: str) -> dict[str, Any]:
    if parts.instance is None:
        return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_INSTANCE, "domain_key": key}
    init = parse_facts(parts.instance[0], domain)
    goal = parse_facts(parts.instance[1], domain)
    if init is None or goal is None or not goal:
        return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_INSTANCE, "domain_key": key}
    objs = sorted({a for f in [*init, *goal] for a in f[1:]})
    return {
        "kind": SPEC_KIND,
        "domain_key": key,
        "domain": domain.to_json(),
        "objects": objs,
        "init": [list(f) for f in init],
        "goal": [list(f) for f in goal],
        "init_text": _norm_text(parts.instance[0]),
        "goal_text": _norm_text(parts.instance[1]),
    }


async def plan_spec_from_prompt(
    prompt_text: str,
    client: Any,
    cache_dir: str | os.PathLike[str] | None = None,
    model: str | None = None,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    """Build the critic's plan spec from the prompt alone (never from gold data).

    Returns ``None`` when the prompt is not a one-shot planning prompt; a spec with ``kind == "strips"`` when the
    domain was extracted, passed the self-check and the instance state/goal parsed; otherwise an abstain spec
    (``kind == "strips_abstain"``, with ``reason``). Extractions are cached per distinct domain text.
    """
    parts = split_prompt(prompt_text or "")
    if parts is None or not parts.domain_text:
        return None
    if not parts.examples:
        return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_SELF_CHECK + " (no solved example in the prompt)", "domain_key": ""}
    example = parts.examples[0]
    mid = _model_id(client, model)
    key = domain_key(parts.domain_text, mid)
    path = Path(cache_dir or DEFAULT_CACHE_DIR) / f"{key}.json"

    cached = _cache_read(path)
    if cached and cached.get("schema_version") == STRIPS_SCHEMA_VERSION:
        if cached.get("status") == "failed":
            return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_SELF_CHECK, "domain_key": key}
        try:
            dom = domain_from_json(cached["domain"])
            if self_check(dom, example)[0]:
                return _build_spec(dom, parts, key)
        except Exception:
            pass
        return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_SELF_CHECK, "domain_key": key}

    dom, attempts, why = await extract_domain(parts.domain_text, example, client, model=model, max_attempts=max_attempts)
    base = {"schema_version": STRIPS_SCHEMA_VERSION, "model": mid, "attempts": attempts}
    if dom is None:
        logger.warning("strips extraction failed self-check after %d attempts: %s", attempts, why)
        _cache_write(path, {**base, "status": "failed", "reason": why})
        return {"kind": SPEC_KIND_ABSTAIN, "reason": ABSTAIN_SELF_CHECK, "domain_key": key}
    _cache_write(path, {**base, "status": "ok", "domain": dom.to_json()})
    return _build_spec(dom, parts, key)


def plan_spec_from_prompt_sync(prompt_text: str, client: Any, cache_dir: str | os.PathLike[str] | None = None, **kw: Any) -> dict[str, Any] | None:
    """Blocking wrapper for callers outside an event loop."""
    return asyncio.run(plan_spec_from_prompt(prompt_text, client, cache_dir, **kw))


# ---------------------------------------------------------------------------
# Spec accessors used by the critic
# ---------------------------------------------------------------------------

PLANNER_SOLVER_GENERAL = "general"
PLANNER_SOLVER_DOMAIN_SPECIFIC = "domain_specific"
PLANNER_SOLVERS = (PLANNER_SOLVER_GENERAL, PLANNER_SOLVER_DOMAIN_SPECIFIC)


def validate_planner_solver(name: str) -> str:
    if name not in PLANNER_SOLVERS:
        raise ValueError(f"planner solver must be one of {PLANNER_SOLVERS}, got {name!r}")
    return name


async def plan_spec_for_prompt(
    prompt_text: str,
    client: Any,
    planner_solver: str = PLANNER_SOLVER_GENERAL,
    cache_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """THE swap point of the planner spec (run-level option, G15: identical for Dentate and every critic arm).

    ``general``: ``plan_spec_from_prompt`` (cached constrained-LLM extraction, self-checked). ``domain_specific``:
    the separately labelled hard-coded tool ``src.tools.domain_specific_solver`` (no LLM call, prompt only).
    """
    validate_planner_solver(planner_solver)
    if planner_solver == PLANNER_SOLVER_DOMAIN_SPECIFIC:
        from src.tools.domain_specific_solver import domain_specific_plan_spec

        return domain_specific_plan_spec(prompt_text)
    return await plan_spec_from_prompt(prompt_text, client, cache_dir)


def is_strips_spec(spec: dict[str, Any] | None) -> bool:
    return bool(spec) and spec.get("kind") in (SPEC_KIND, SPEC_KIND_ABSTAIN)


def spec_domain(spec: dict[str, Any]) -> Domain:
    return domain_from_json(spec["domain"])
