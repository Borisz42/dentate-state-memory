"""DOMAIN-SPECIFIC SOLVER tool: hard-coded Blocksworld and Mystery Blocksworld action schemas.

This module is domain-specific on purpose. The Blocksworld and Mystery Blocksworld STRIPS action schemas are
hard-coded below and selected from a fixed table keyed by the domain description found in the prompt.

Why it exists (plan07 rule D3): the generalised planner critic (``src/verification/strips_domain.py``, a
constrained-LLM STRIPS extraction accepted only if the prompt's solved example passes a self-check) produced 0%
VAL-valid plans on dev Blocksworld with the 1.7B Reader; the extraction fails its self-check, so the critic never
runs (``output/v7_runs/EXP-36/d3_check.md``). The pre-registered consequence is that the hard-coded solver lives
outside the Dentate modules as this separately labelled tool, which Dentate AND every critic arm (LLM-Modulo with
tools, Base LLM + critics, Oracle + critics, LLM-Modulo raw) get identically (G15). Results produced with it are
labelled "domain-specific solver" in the PlanBench table, never "general planner critic".

Origin: the schemas are the ones removed from ``src/verification/modulo_critics.py`` (``StateTransitionBFSCritic``:
the Mystery vocabulary attack / succumb / overcome / feast over province / planet / harmony / pain / craves and the
Blocksworld pickup / putdown / stack / unstack preconditions and effects), restored from commit ``0f5c62e^`` (the
parent of the S4 work-in-progress commit that generalised the critic) and expressed as the same
``strips_domain.Domain`` type the generalised critic consumes, so ``StateTransitionBFSCritic`` is reused unchanged.

Inputs: the prompt text only. It never reads ``sample.metadata`` (plan_spec, PDDL paths, gold plans) or any other
gold field (G2). The object names and the initial / goal facts come from the prompt's last statement, parsed with
the fixed fact templates below.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.verification import strips_domain as sd
from src.verification.strips_domain import Action, Domain, Literal, Predicate

logger = logging.getLogger("dentate.tools.domain_specific_solver")

TOOL_LABEL = "domain-specific solver"
PLANNER_SOLVER_NAME = "domain_specific"
DOMAIN_KEY_PREFIX = "domain-specific-solver-v1:"


def _l(pred: str, *args: str, neg: bool = False) -> Literal:
    return Literal(pred, tuple(args), neg)


def _blocksworld() -> Domain:
    preds = [
        Predicate("clear", 1, "the {0} block is clear"),
        Predicate("ontable", 1, "the {0} block is on the table"),
        Predicate("on", 2, "the {0} block is on top of the {1} block"),
        Predicate("handempty", 0, "the hand is empty"),
        Predicate("holding", 1, "i am holding the {0} block"),
    ]
    acts = [
        Action("pickup", ("x",), "pick up the {0} block",
               (_l("clear", "x"), _l("ontable", "x"), _l("handempty")),
               (_l("holding", "x"),),
               (_l("clear", "x"), _l("ontable", "x"), _l("handempty"))),
        Action("putdown", ("x",), "put down the {0} block",
               (_l("holding", "x"),),
               (_l("clear", "x"), _l("ontable", "x"), _l("handempty")),
               (_l("holding", "x"),)),
        Action("stack", ("x", "y"), "stack the {0} block on top of the {1} block",
               (_l("holding", "x"), _l("clear", "y")),
               (_l("on", "x", "y"), _l("clear", "x"), _l("handempty")),
               (_l("holding", "x"), _l("clear", "y"))),
        Action("unstack", ("x", "y"), "unstack the {0} block from on top of the {1} block",
               (_l("on", "x", "y"), _l("clear", "x"), _l("handempty")),
               (_l("holding", "x"), _l("clear", "y")),
               (_l("on", "x", "y"), _l("clear", "x"), _l("handempty"))),
    ]
    return Domain({p.name: p for p in preds}, {a.name: a for a in acts})


def _mystery_blocksworld() -> Domain:
    preds = [
        Predicate("province", 1, "province object {0}"),
        Predicate("planet", 1, "planet object {0}"),
        Predicate("harmony", 0, "harmony"),
        Predicate("pain", 1, "pain object {0}"),
        Predicate("craves", 2, "object {0} craves object {1}"),
    ]
    acts = [
        Action("attack", ("x",), "attack object {0}",
               (_l("province", "x"), _l("planet", "x"), _l("harmony")),
               (_l("pain", "x"),),
               (_l("province", "x"), _l("planet", "x"), _l("harmony"))),
        Action("succumb", ("x",), "succumb object {0}",
               (_l("pain", "x"),),
               (_l("province", "x"), _l("planet", "x"), _l("harmony")),
               (_l("pain", "x"),)),
        Action("overcome", ("x", "y"), "overcome object {0} from object {1}",
               (_l("province", "y"), _l("pain", "x")),
               (_l("harmony"), _l("province", "x"), _l("craves", "x", "y")),
               (_l("province", "y"), _l("pain", "x"))),
        Action("feast", ("x", "y"), "feast object {0} from object {1}",
               (_l("craves", "x", "y"), _l("province", "x"), _l("harmony")),
               (_l("pain", "x"), _l("province", "y")),
               (_l("craves", "x", "y"), _l("province", "x"), _l("harmony"))),
    ]
    return Domain({p.name: p for p in preds}, {a.name: a for a in acts})


# Fixed table: domain name -> (phrases that must all occur in the lower-cased, whitespace-normalised domain text,
# builder). Ordered; the first row whose phrases all occur wins.
_DOMAIN_TABLE: tuple[tuple[str, tuple[str, ...], Any], ...] = (
    ("mystery_blocksworld",
     ("attack object", "feast object from another object", "succumb object", "overcome object from another object"),
     _mystery_blocksworld),
    ("blocksworld",
     ("pick up a block", "unstack a block from on top of another block", "put down a block",
      "stack a block on top of another block"),
     _blocksworld),
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def detect_domain(domain_text: str) -> tuple[str, Domain] | None:
    """``(name, Domain)`` for the domain description found in the prompt, ``None`` when it is not in the table."""
    t = _norm(domain_text)
    for name, phrases, build in _DOMAIN_TABLE:
        if all(p in t for p in phrases):
            return name, build()
    return None


def domain_specific_plan_spec(prompt_text: str) -> dict[str, Any] | None:
    """The critic's plan spec for ``prompt_text`` from the hard-coded schemas (prompt only, no gold data, no LLM).

    ``None`` when the prompt is not a one-shot planning prompt; an abstain spec when the domain text is not in the
    table, the prompt has no solved example, the schemas fail the prompt's own example, or the instance does not
    parse. Same spec type as ``strips_domain.plan_spec_from_prompt``.
    """
    parts = sd.split_prompt(prompt_text or "")
    if parts is None or not parts.domain_text:
        return None
    found = detect_domain(parts.domain_text)
    if found is None:
        return {"kind": sd.SPEC_KIND_ABSTAIN, "reason": "abstain: domain not in the domain-specific solver table",
                "domain_key": ""}
    name, dom = found
    key = DOMAIN_KEY_PREFIX + name
    if not parts.examples:
        return {"kind": sd.SPEC_KIND_ABSTAIN, "reason": sd.ABSTAIN_SELF_CHECK + " (no solved example in the prompt)",
                "domain_key": key}
    ok, why = sd.self_check(dom, parts.examples[0])
    if not ok:
        logger.warning("domain-specific schemas fail the prompt example (%s): %s", name, why)
        return {"kind": sd.SPEC_KIND_ABSTAIN, "reason": sd.ABSTAIN_SELF_CHECK, "domain_key": key}
    return sd._build_spec(dom, parts, key)


async def domain_specific_plan_spec_async(prompt_text: str, client: Any = None) -> dict[str, Any] | None:
    """Async twin of ``strips_domain.plan_spec_from_prompt`` (``client`` is unused: no LLM call)."""
    return domain_specific_plan_spec(prompt_text)
