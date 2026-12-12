"""plan08 §2d (lever ``G2D``, default off; control ``G2D_RANDOM``): threshold-free sufficiency gate + ONE retry.

Every check is a boolean on the Reader's final answer, no threshold and no gold:

* ``abstention``: the normalised answer is an abstention (empty / "unknown" / a refusal phrase).
* ``ungrounded``: the answer (each of its content tokens) does not occur in the packed evidence the Reader saw.
* ``superseded``: Stream 1 / the graph holds one current value for the asked slot at the shared time scope and the
  answer states a replaced value of that slot (the shared superseded-answer critic, which never "corrects" a history
  question: an active time scope or a history question passes). ``None`` where the arm has no graph.
* ``unlinked``: the answer's entity is not within one hop of a question entity in the arm's graph; ``None`` (no-op)
  without a graph or when either entity cannot be located.

The gate fires if any check is true. The retry is a NEW Reader call (never a verdict field, Guardrail 7) on targeted
evidence: the arm's own ranking re-ranked by the question's entities plus the new entities of the first answer, packed
by the arm's own packer under the same token budget, and, for ``superseded``, one line stating the current value.
Acceptance: an abstention is always replaced; any other gated answer only if the retry answer is grounded in the retry
evidence; otherwise the first answer stays. Lever off: nothing here is called (prompts, rounds, rows and hashes are
byte-identical).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from src.evaluation.metrics import normalize_answer

G2D = "G2D"
G2D_RANDOM = "G2D_RANDOM"
G2D_LEVERS: tuple[str, ...] = (G2D, G2D_RANDOM)

# grammar (closed class), not domain vocabulary; "yes / no / true / false / unknown" are the Reader's answer forms
_FUNCTION_WORDS = frozenset((
    "a an the of in on at to for from by with as into onto over under about and or but nor if then than that this "
    "these those is are was were be been being am do does did has have had it its he she they them his her their "
    "we you i me my our your not no yes true false unknown".split()
))
_REFUSAL_RE = re.compile(
    r"\b(unanswerable|insufficient|cannot (?:be )?(?:determined?|answered?)|can ?not (?:determine|answer)|"
    r"unable to (?:determine|find|answer)|(?:not|never) (?:enough|sufficient|specified|mentioned|provided|stated|available)|"
    r"no (?:information|record|mention|data))\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text: Any) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def content_tokens(text: Any) -> list[str]:
    return [t for t in tokens(text) if t not in _FUNCTION_WORDS]


def is_abstention(answer: Any) -> bool:
    """Empty / "unknown" after the scorer's normalisation, or a refusal phrase."""
    norm = normalize_answer(str(answer or ""))
    return norm in ("", "unknown") or bool(_REFUSAL_RE.search(str(answer)))


def is_grounded(answer: Any, evidence: Any) -> bool:
    """Every content token of the answer occurs in the evidence (an answer without content tokens is vacuously grounded;
    abstentions are decided by ``is_abstention`` first)."""
    need = content_tokens(answer)
    if not need:
        return True
    have = set(tokens(evidence))
    return all(t in have for t in need)


def new_trace(mode: str) -> dict[str, Any]:
    return {
        "mode": mode, "checks": {}, "fired": False, "retried": False, "accepted": False, "first_answer": "",
        "retry_answer": None, "retry_grounded": None, "reason": "", "seeds": [], "current_line": "",
        "retry_prompt_tokens": 0, "retry_completion_tokens": 0,
    }


def mode_of(levers: Mapping[str, Any] | None) -> str | None:
    """``"random"`` (control) beats ``"gate"``; ``None`` = both off. Rate of the control: ``random_rate``."""
    from src.retrieval.levers import lever_value

    if lever_value(levers, G2D_RANDOM) is not None:
        return "random"
    if lever_value(levers, G2D) is not None:
        return "gate"
    return None


def random_rate(levers: Mapping[str, Any] | None) -> float:
    from src.retrieval.levers import lever_value

    v = lever_value(levers, G2D_RANDOM)
    return 0.0 if v is None else float(v)


def random_draw(sample_id: str, rate: float) -> bool:
    """Deterministic pseudo-random decision of the control: fires iff ``u(sample_id) < rate`` (u uniform in [0, 1))."""
    h = hashlib.sha256(f"g2d_random|{sample_id}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    return u < float(rate)


# --------------------------------------------------------------------------- graph checks


def _ngrams(text: str, nmax: int = 5) -> set[str]:
    toks = tokens(text)
    out: set[str] = set()
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            out.add(" ".join(toks[i:i + n]))
    return out


def _entity_cids(text: str, nodes_by_cid: Mapping[bytes, Any]) -> set[bytes]:
    grams = _ngrams(text)
    found: set[bytes] = set()
    for cid, node in nodes_by_cid.items():
        names = [getattr(node, "name", "")] + list(getattr(node, "aliases", ()) or ())
        for nm in names:
            key = " ".join(tokens(nm))
            if len(key) >= 2 and key in grams and key not in _FUNCTION_WORDS:
                found.add(cid)
                break
    return found


def linked_check(question: str, answer: str, edges: Sequence[Any], nodes_by_cid: Mapping[bytes, Any]) -> bool | None:
    """True = the answer's entity is NOT within one hop (a shared hyperedge) of a question entity. ``None`` = no-op (no
    graph, or the question / answer names no node of it)."""
    if not edges or not nodes_by_cid:
        return None
    q = _entity_cids(question, nodes_by_cid)
    a = _entity_cids(answer, nodes_by_cid)
    if not q or not a:
        return None
    if q & a:
        return False
    for e in edges:
        members = set(e.all_entity_cids())
        if members & q and members & a:
            return False
    return True


def superseded_check(
    bank: Any, query: str, answer: str, edges: Sequence[Any], nodes_by_cid: Mapping[bytes, Any], time_scope: Any = None
) -> tuple[bool | None, dict[str, Any]]:
    """The shared superseded-answer critic on the FINAL answer. Fires only when the memory holds ONE current value of the
    slot and the answer states a replaced value; a question about the past (active time scope / history wording) never
    fires, so a history answer is not "corrected" to the current value. ``(None, {})`` without a graph / critic."""
    critic = getattr(bank, "superseded_critic", None)
    if critic is None or not edges:
        return None, {}
    v = critic.verify_candidate(query, answer, list(edges), dict(nodes_by_cid), time_scope=time_scope)
    if v.passed:
        return False, {}
    md = dict(v.metadata or {})
    cur = list(md.get("current_values") or [])
    if len(cur) != 1:
        return False, {}
    return True, md


def current_value_line(meta: Mapping[str, Any]) -> str:
    cur = list(meta.get("current_values") or [])
    if not cur:
        return ""
    return f"Current value of the {meta.get('attribute', 'attribute')} of {meta.get('entity', 'the entity')}: {cur[0]}."


# --------------------------------------------------------------------------- the gate


def gate_checks(
    *, question: str, answer: str, evidence: str, bank: Any = None, edges: Sequence[Any] | None = None,
    nodes_by_cid: Mapping[bytes, Any] | None = None, time_scope: Any = None,
) -> tuple[dict[str, bool | None], dict[str, Any]]:
    """The four booleans (``None`` = no-op for this arm) and the superseded critic's metadata (for the current line)."""
    abst = is_abstention(answer)
    sup, sup_meta = (None, {}) if abst else superseded_check(bank, question, answer, edges or [], nodes_by_cid or {}, time_scope)
    linked = None if abst else linked_check(question, answer, edges or [], nodes_by_cid or {})
    checks: dict[str, bool | None] = {
        "abstention": abst,
        "ungrounded": (not abst) and (not is_grounded(answer, evidence)),
        "superseded": sup,
        "unlinked": linked,
    }
    return checks, sup_meta


def fires(checks: Mapping[str, bool | None]) -> bool:
    return any(bool(v) for v in checks.values())


# --------------------------------------------------------------------------- targeted evidence


def seed_tokens(question: str, first_answer: str) -> tuple[list[str], list[str]]:
    """``(question seeds, new seeds)``: content tokens of the question, and those of the first answer the question lacks."""
    q = list(dict.fromkeys(content_tokens(question)))
    qs = set(q)
    new = [t for t in dict.fromkeys(content_tokens(first_answer)) if t not in qs] if not is_abstention(first_answer) else []
    return q, new


def seeded_order(texts: Sequence[str], q_seeds: Sequence[str], new_seeds: Sequence[str], k_rrf: int = 60) -> list[int]:
    """Indices of ``texts`` (the arm's ranking, best first) re-ranked by the seeds: reciprocal-rank fusion of the original
    rank and the rank by idf-weighted seed overlap (new seeds count double). Deterministic; ties keep the original rank."""
    n = len(texts)
    if n == 0:
        return []
    sets = [set(tokens(t)) for t in texts]
    seeds = list(dict.fromkeys([*q_seeds, *new_seeds]))
    weight_of = {s: (2.0 if s in set(new_seeds) else 1.0) for s in seeds}
    df = {s: sum(1 for st in sets if s in st) for s in seeds}
    import math

    idf = {s: math.log(1.0 + (n - df[s] + 0.5) / (df[s] + 0.5)) for s in seeds}
    score = [sum(weight_of[s] * idf[s] for s in seeds if s in st) for st in sets]
    by_seed = sorted(range(n), key=lambda i: (-score[i], i))
    rank_seed = {i: r for r, i in enumerate(by_seed)}
    fused = {i: 1.0 / (k_rrf + i) + (1.0 / (k_rrf + rank_seed[i]) if score[i] > 0 else 0.0) for i in range(n)}
    return sorted(range(n), key=lambda i: (-fused[i], i))


def accept(first: str, checks: Mapping[str, bool | None], retry_answer: str, retry_evidence: str) -> tuple[bool, bool]:
    """``(accepted, retry_grounded)``: an abstention is always replaced; any other gated answer only by a retry answer
    grounded in its own evidence."""
    grounded = is_grounded(retry_answer, retry_evidence) and not is_abstention(retry_answer)
    if checks.get("abstention"):
        return True, grounded
    return grounded, grounded
