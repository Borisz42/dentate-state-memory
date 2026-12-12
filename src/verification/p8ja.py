"""plan08 P8-J(a) (lever ``P8JA``, default off): ordering confidence for superseded / timeline critiques.

The superseded-answer critic and the timeline branch of the Horn critic tell the Reader "value A was replaced by value B".
That claim is only as good as the evidence that B came AFTER A. This module checks that evidence (structure only, no
word lists, no gold) before the back-prompt is issued; low confidence = no back-prompt (the critic passes), counted.

Lever off: nothing here is called, so verdicts, back-prompts, prompts, rows and cell hashes are byte-identical.
A ``CriticVerdict`` still never supplies an answer (Guardrail 7): this only decides WHETHER a critique is issued.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

CRITIC_NAMES = ("SupersededAnswerCritic", "ASPHornLogicCritic")

# explicit calendar time: YYYY-MM[-DD] (or "/" separators), optional HH:MM. A bare integer (a synthetic tick) never matches.
_DATE_RE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?(?!\d)(?:[^\d]{0,12}?(\d{1,2}):(\d{2}))?")


def p8ja_new_trace() -> dict[str, Any]:
    """The zeroed ``lever_trace["P8JA"]``: per critic ``{fired, suppressed_low_confidence}`` plus one event per decision
    (the claimed stale value, the claimed current value, the Reader's answer) for offline false-positive scoring."""
    return {"critics": {n: {"fired": 0, "suppressed_low_confidence": 0} for n in CRITIC_NAMES}, "events": []}


def record(trace: dict[str, Any], critic: str, stale: str, current: Any, answer: str, confidence: str) -> bool:
    """Count one critique decision; returns True when the back-prompt may be issued (high confidence)."""
    high = confidence == "high"
    c = trace["critics"].setdefault(critic, {"fired": 0, "suppressed_low_confidence": 0})
    c["fired" if high else "suppressed_low_confidence"] += 1
    trace["events"].append({
        "critic": critic, "claimed_stale": str(stale), "claimed_current": current if isinstance(current, str) else (
            list(current) if current else []),
        "answer": answer, "confidence": confidence, "fired": high,
    })
    return high


def _get(ev: Any, name: str) -> Any:
    if ev is None:
        return None
    return ev.get(name) if isinstance(ev, Mapping) else getattr(ev, name, None)


def explicit_time(text: Any) -> tuple[int, int, int, int, int] | None:
    """``(year, month, day, hour, minute)`` of an explicit date in ``text`` (missing parts 0); ``None`` for no date."""
    if not isinstance(text, str):
        return None
    m = _DATE_RE.search(text)
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    d = int(m.group(3)) if m.group(3) else 0
    if not (1 <= mo <= 12 and 0 <= d <= 31):
        return None
    hh = int(m.group(4)) if m.group(4) else 0
    mi = int(m.group(5)) if m.group(5) else 0
    return (y, mo, d, hh, mi)


def _doc_time(p: Any) -> Any:
    """A recorded document / session timestamp of a provenance record (``None`` when the store keeps none)."""
    for name in ("doc_timestamp", "session_time", "session_date", "doc_time"):
        v = _get(p, name)
        if v not in (None, ""):
            return explicit_time(v) if isinstance(v, str) else v
    return None


def ordering_confidence(ev_old: Any, ev_new: Any, prov: Mapping[int, Any] | None = None) -> str:
    """``"high"`` when the evidence orders ``ev_old`` strictly before ``ev_new``, else ``"low"``.

    ``ev_*`` are ``StateEvent`` objects or timeline dicts (``prov`` id, ``t_qualifier`` / ``qualifier``, ``t_start``,
    ``valid_start``); ``prov`` maps a provenance id to its ``EdgeProvenance`` (``None`` / missing id = unknown source).
    Rules, in this order (a contradicting explicit time is final):

    1. Explicit event times. Both events carry a parseable calendar date in their time qualifier (``YYYY-MM[-DD]``,
       optional ``HH:MM``; a synthetic tick is not one), or both carry an event clock (``valid_start``), and the two
       differ: high if the old one is strictly earlier, low if it is later (the explicit times contradict the claim).
       Equal times give no order: fall through.
    2. Same document. Both events' provenance records are known and share a ``doc_id``: high iff the old record lies
       strictly before the new one by ``(chunk_index, char_start)``; if both come from the SAME record (one passage), high
       iff the old event started strictly earlier on the document-order clock (``t_start``).
    3. Different documents / sessions. Both records carry a recorded document or session timestamp
       (``doc_timestamp`` / ``session_time`` / ``session_date`` / ``doc_time``) and the old one is strictly earlier: high.
    4. Anything else (unknown source, equal synthetic ticks, different documents without a recorded order): low.
    """
    if ev_old is None or ev_new is None:
        return "low"
    t_o = explicit_time(_get(ev_old, "t_qualifier") or _get(ev_old, "qualifier"))
    t_n = explicit_time(_get(ev_new, "t_qualifier") or _get(ev_new, "qualifier"))
    if t_o is not None and t_n is not None and t_o != t_n:
        return "high" if t_o < t_n else "low"
    v_o, v_n = _get(ev_old, "valid_start"), _get(ev_new, "valid_start")
    if v_o is not None and v_n is not None and v_o != v_n:
        return "high" if v_o < v_n else "low"
    po, pn = _get(ev_old, "prov"), _get(ev_new, "prov")
    if not prov or po is None or pn is None or po not in prov or pn not in prov:
        return "low"
    ro, rn = prov[po], prov[pn]
    doc_o, doc_n = _get(ro, "doc_id"), _get(rn, "doc_id")
    if po == pn:
        s_o, s_n = _get(ev_old, "t_start"), _get(ev_new, "t_start")
        return "high" if s_o is not None and s_n is not None and s_o < s_n else "low"
    if doc_o == doc_n and doc_o is not None:
        pos_o = (_get(ro, "chunk_index"), _get(ro, "char_start"))
        pos_n = (_get(rn, "chunk_index"), _get(rn, "char_start"))
        if None in pos_o or None in pos_n:
            return "low"
        return "high" if pos_o < pos_n else "low"
    d_o, d_n = _doc_time(ro), _doc_time(rn)
    if d_o is not None and d_n is not None:
        try:
            return "high" if d_o < d_n else "low"
        except TypeError:
            return "low"
    return "low"
