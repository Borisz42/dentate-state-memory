"""plan08 P8-M4 (lever ``P8M4``): list-answer enumeration read from the memory's provenance text.

Used when the store holds no pointer / assignment edges. Regex only (no model): every line of the provenance text whose
whole clause is an assignment statement, ``[word] IDENT = (numeral | [word] IDENT)``, becomes an edge of an assignment
graph; the graph is resolved transitively (cycle-safe) and every identifier whose resolved value equals the asked numeral
(or that resolves through the asked identifier) is listed. No domain or benchmark word is matched: the optional leading
token is any single word.
"""

from __future__ import annotations

import math
import re
import threading
from typing import Any

P8M4_HEADER = "[VERIFIED SYMBOLIC DERIVATION: VARIABLE & POINTER CHAIN LIST]"
P8M4_PREFIX = "Verified List Answer:"

_ASSIGN = re.compile(
    r"^\s*(?:[A-Za-z]\w*\s+)?([A-Za-z]\w*)\s*=\s*(?:[A-Za-z]\w*\s+)?([A-Za-z]\w*|[-+]?\d+(?:\.\d+)?)\s*[.;]?\s*$"
)
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
_ASKED_NUM = re.compile(r"(?<![\w.+-])[-+]?\d+(?:\.\d+)?(?![\w-])")  # a standalone numeral token (not COVID-19, 3rd, 10-year)
_ALL = re.compile(r"(?<!after )\b(?:all|every|each|list)\b", re.IGNORECASE)
_CACHE: dict[int, list[tuple[str, str]]] = {}
_LOCK = threading.Lock()


def _documents(prov: dict[int, Any], ids: list[int]) -> list[str]:
    """The provenance chunks of each document merged by ``char_start`` with an overlap cursor (so a statement cut at a
    chunk boundary is whole again): a chunk starting inside the merged text contributes only its new tail, a true gap
    becomes a newline."""
    by_doc: dict[Any, list[int]] = {}
    for k in ids:
        by_doc.setdefault(getattr(prov[k], "doc_id", None), []).append(k)
    docs: list[str] = []
    for ks in by_doc.values():
        merged, cursor = "", None
        for k in ks:
            text, start = prov[k].verbatim_text or "", getattr(prov[k], "char_start", 0)
            if cursor is None:
                merged, cursor = text, start + len(text)
            elif start <= cursor:
                if start + len(text) > cursor:
                    merged += text[cursor - start:]
                    cursor = start + len(text)
            else:
                merged += "\n" + text
                cursor = start + len(text)
        docs.append(merged)
    return docs


def _statements(prov: dict[int, Any]) -> list[tuple[str, str]]:
    """``(identifier, rhs)`` of every assignment-shaped line, in text order; cached by the CONTENT of the provenance map
    under a lock (never by object identity)."""
    ids = sorted(prov, key=lambda k: (getattr(prov[k], "char_start", 0), k))
    key = hash(tuple((k, getattr(prov[k], "doc_id", None), getattr(prov[k], "char_start", 0), hash(prov[k].verbatim_text or "")) for k in ids))
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    out: list[tuple[str, str]] = []
    for text in _documents(prov, ids):
        if "=" not in text:
            continue
        for line in text.splitlines():
            if "=" not in line:
                continue
            m = _ASSIGN.match(line)
            if m:
                out.append((m.group(1), m.group(2)))
    with _LOCK:
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)), None)
        _CACHE[key] = out
    return out


def _same(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    except ValueError:
        return a == b


def derive_list_text(query: str, prov: dict[int, Any] | None, trace: dict[str, Any] | None = None) -> str:
    """The list derivation over the provenance text; ``""`` when the quantifier cue is absent, no statement exists or
    nothing matches the asked value / identifier."""
    info: dict[str, Any] = trace if trace is not None else {}
    info.update({"fired": False, "source": "text", "members": 0, "fallback": None})
    if not prov or not _ALL.search(query):
        info["fallback"] = "no_cue" if prov else "no_provenance"
        return ""
    stmts = _statements(prov)
    if not stmts:
        info["fallback"] = "no_statements"
        return ""
    assign: dict[str, str] = {}
    first: dict[str, int] = {}
    for i, (name, rhs) in enumerate(stmts):
        assign[name] = rhs  # a later assignment replaces the earlier one
        first.setdefault(name, i)

    def resolve(name: str) -> tuple[str | None, list[str]]:
        hops, seen, cur = [name], {name}, name
        while True:
            rhs = assign.get(cur)
            if rhs is None:
                return None, hops
            if _NUM.fullmatch(rhs):
                return rhs, hops
            if rhs in seen:
                return None, hops  # cycle
            hops.append(rhs)
            seen.add(rhs)
            cur = rhs

    resolved = {n: resolve(n) for n in assign}
    members: list[tuple[str, list[str]]] = []
    target = ""
    for tok in dict.fromkeys(_ASKED_NUM.findall(query)):
        hit = [(n, h) for n, (v, h) in resolved.items() if v is not None and _same(v, tok)]
        if hit:
            members, target = hit, tok
            break
    if not members:
        asked = [n for n in re.findall(r"[A-Za-z]\w*", query) if len(n) >= 2 and n in assign]
        for n in asked:
            hit = [(m, h) for m, (v, h) in resolved.items() if v is not None and m != n and n in h[1:]]
            if hit:
                members, target = hit, n
                break
    if not members:
        info["fallback"] = "no_match"
        return ""
    if len(members) < 2 or not any(len(h) > 1 for _, h in members):  # a real chain: >= 2 members, one via a pointer
        info["fallback"] = "no_chain"
        return ""
    members.sort(key=lambda m: (len(m[1]), first[m[0]]))
    info.update({"fired": True, "members": len(members)})
    lines = [P8M4_HEADER, f"Target: {target}"]
    lines += [f"Resolution Chain: {' -> '.join(h)}" for _, h in members]
    lines.append(f"{P8M4_PREFIX} {', '.join(n for n, _ in members)}")
    return "\n".join(lines)
