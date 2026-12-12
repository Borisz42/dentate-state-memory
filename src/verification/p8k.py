"""plan08 P8-K (lever ``P8K``, default off): Stream 1 precedence and the consistency critic.

Two generic pieces, shared by the Dentate engine and every critic arm through the shared critic bank (G15):

* ``with_precedence``: one short sentence, placed before the question, saying the verified values of Stream 1 override
  conflicting statements in the source passages. Added only when the derivation asserts at least one verified value.
* ``consistency_backprompt``: when Stream 1 asserts exactly ONE value and the Reader's normalised answer neither equals
  nor contains it, a single back-prompt quoting that value (the Reader may keep its answer).

Lever off: neither function is called, so prompts, rounds, rows and hashes are byte-identical.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from src.evaluation.metrics import normalize_answer

P8K_CRITIC_NAME = "p8k_consistency"

# the answer lines of a derivation (same prefixes as ``run_config.stream1_summary``)
_PREFIXES = ("Verified Current Active State:", "Verified Time-Scoped State:")
_QP_HEADER = "[VERIFIED SYMBOLIC DERIVATION: QUESTION-SPECIFIC ANSWER]"
_QP_PREFIX = "Verified Query Answer:"
_P8C_HEADER = "[VERIFIED SYMBOLIC DERIVATION: WH-QUESTION DEDUCTION]"  # plan08 P8-C (same strings as run_config)
_P8C_PREFIX = "Verified Deduction Answer:"
_LIST_HEADER = "[VERIFIED SYMBOLIC DERIVATION: VARIABLE & POINTER CHAIN LIST]"  # plan08 P8-M4 (same strings as run_config)
_LIST_PREFIX = "Verified List Answer:"
_P8C_INDUCTION = "Kind: induction"  # an induction answer is an ordinary value for P8-K (entity gate, no back-prompt)

PRECEDENCE_SENTENCE = (
    "Where a verified value in Stream 1 conflicts with a statement in the source passages, "
    "the verified value in Stream 1 takes precedence."
)


def asserted_values(derivation: str | None) -> list[str]:
    """The distinct verified values a derivation asserts (current, time-scoped, and the QP answer line)."""
    if not isinstance(derivation, str) or not derivation.strip():
        return []
    prefixes = _PREFIXES + ((_QP_PREFIX,) if _QP_HEADER in derivation else ())
    if _P8C_HEADER in derivation:
        prefixes += (_P8C_PREFIX,)
    if _LIST_HEADER in derivation:
        prefixes += (_LIST_PREFIX,)
    out: list[str] = []
    for line in derivation.splitlines():
        s = line.lstrip()
        p = next((x for x in prefixes if s.startswith(x)), None)
        if p is not None:
            v = s[len(p):].strip()
            if v and v not in out:
                out.append(v)
    return out


def precedence_values(derivation: str | None) -> list[str]:
    """The asserted values that call for the precedence sentence: a P8-C induction answer is recorded (``asserted_values``,
    ``stream1_summary``) but never earns the sentence."""
    if not isinstance(derivation, str) or (_P8C_INDUCTION not in derivation and _LIST_HEADER not in derivation):
        return asserted_values(derivation)
    out: list[str] = []
    for block in _blocks_text(derivation):
        if _P8C_HEADER in block and _P8C_INDUCTION in block:
            continue
        if _LIST_HEADER in block:  # plan08 P8-M4: a list answer is recorded but earns no precedence sentence (yet)
            continue
        out.extend(v for v in asserted_values(block) if v not in out)
    return out


def _blocks_text(derivation: str) -> list[str]:
    blocks: list[list[str]] = []
    for line in derivation.splitlines():
        if line.startswith("[VERIFIED SYMBOLIC DERIVATION") or not blocks:
            blocks.append([])
        blocks[-1].append(line)
    return ["\n".join(b) for b in blocks]


def with_precedence(prompt: str, derivation: str | None, certified: Sequence[str] | None = None) -> tuple[str, bool]:
    """``(prompt, added)``: precedence sentence before ``Question:`` / ``Answer:`` when Stream 1 asserts a value."""
    sent = S3_PRECEDENCE_SENTENCE if certified is not None else PRECEDENCE_SENTENCE
    if not (certified if certified is not None else precedence_values(derivation)):
        return prompt, False
    for marker in ("\n\nQuestion:", "\nAnswer:"):
        i = prompt.rfind(marker)
        if i >= 0:
            return f"{prompt[:i]}\n\n{sent}{prompt[i:]}", True
    return f"{sent}\n\n{prompt}", True


def precedence_cost() -> int:
    """Tokens the sentence adds to a prompt (the shared ``TokenBudgeter`` count the budget fit uses): reserved from the
    evidence budget before the fit so the final prompt stays within B."""
    from src.evaluation.budget import TokenBudgeter

    return int(TokenBudgeter.count_tokens("\n\n" + PRECEDENCE_SENTENCE))


# --------------------------------------------------------------------------- relevance of the asserted value

_AUX = frozenset(
    "is are was were am do does did can could will would shall should has have had may might must".split()
)
_COUNT_RE = re.compile(r"\bhow\s+(?:many|much)\b", re.IGNORECASE)


def is_yes_no_question(question: str) -> bool:
    words = re.findall(r"[A-Za-z']+", question or "")
    return bool(words) and words[0].lower() in _AUX


def _blocks(derivation: str) -> list[tuple[bool, str, list[str]]]:
    """``(is_qp, entity, values)`` per derivation block (a block starts at a ``[VERIFIED SYMBOLIC DERIVATION`` line)."""
    blocks: list[list[str]] = []
    for line in derivation.splitlines():
        if line.startswith("[VERIFIED SYMBOLIC DERIVATION") or not blocks:
            blocks.append([])
        blocks[-1].append(line)
    out = []
    for b in blocks:
        text = "\n".join(b)
        # a QP answer and a P8-C deduction answer are question-specific; a P8-C induction answer is an ordinary value
        is_qp = _QP_HEADER in text or (_P8C_HEADER in text and _P8C_INDUCTION not in text)
        entity = next((ln.split(":", 1)[1].strip() for ln in b if ln.startswith("Entity:")), "")
        out.append((is_qp, entity, asserted_values(text)))
    return out


def _induction_blocks(derivation: str) -> list[list[str]]:
    """The P8-C induction blocks of a derivation (header + ``Kind: induction``)."""
    blocks: list[list[str]] = []
    for line in derivation.splitlines():
        if line.startswith("[VERIFIED SYMBOLIC DERIVATION") or not blocks:
            blocks.append([])
        blocks[-1].append(line)
    return [b for b in blocks if b and b[0].startswith(_P8C_HEADER) and _P8C_INDUCTION in "\n".join(b)]


def relevant_values(derivation: str | None, query: str) -> list[tuple[str, bool]]:
    """The asserted values that are about the question: QP answers always (``qp=True``); current / time-scoped values
    only when their block's entity occurs (word-bounded, any case) in the question and the question is not a count
    question (the value cannot be compared with a number)."""
    if not isinstance(derivation, str) or not derivation.strip():
        return []
    vals: list[tuple[str, bool]] = []
    for is_qp, entity, values in _blocks(derivation):
        if is_qp:
            vals.extend((v, True) for v in values)
        elif entity and not _COUNT_RE.search(query or "") and re.search(
            rf"(?<!\w){re.escape(entity)}(?!\w)", query or "", re.IGNORECASE
        ):
            vals.extend((v, False) for v in values)
    seen: list[tuple[str, bool]] = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    return seen


def _parts(value: str) -> list[str]:
    parts = [p.strip() for p in re.split(r",|\band\b", value) if p.strip()]
    return parts or [value]


def answer_matches(answer: str, value: str, qp: bool = False) -> bool:
    """The normalised answer equals or contains (on token boundaries) the normalised value; a QP list value
    ("a, b") matches when every part is in the answer (order-insensitive)."""
    a = normalize_answer(answer)
    parts = _parts(value) if qp else [value]
    for part in parts:
        v = normalize_answer(part)
        if v and not (a == v or f" {v} " in f" {a} "):
            return False
    return True


def consistency_backprompt(
    answer: str,
    derivation: str | None,
    query: str = "",
    certified: Sequence[str] | None = None,
) -> str | None:
    """The critique to back-prompt with, or ``None``: not exactly one relevant asserted value, a yes/no question or
    bare yes/no answer, or the answer already matches."""
    if is_yes_no_question(query) or normalize_answer(answer) in ("yes", "no"):
        return None
    if certified is not None:
        return _s3_consistency_backprompt(answer, certified)
    vals = relevant_values(derivation, query)
    if len(vals) != 1:
        return None
    if any(_P8C_INDUCTION in "\n".join(b) for b in _induction_blocks(derivation)):
        return None  # induction answers are rendered and asserted but never back-prompted
    value, qp = vals[0]
    if answer_matches(answer, value, qp):
        return None
    return (
        f"The verified symbolic derivation (Stream 1) asserts: {value}. Your answer \"{answer.strip()}\" differs from it. "
        "Verified values take precedence over conflicting passage text. Please reconsider; if the verified value answers "
        "the question, use it, otherwise you may keep your answer."
    )


def p8k_trace(precedence_added: bool = False) -> dict[str, Any]:
    return {"precedence_added": bool(precedence_added), "critic_fired": 0, "answer_changed": 0}


# --------------------------------------------------------------------------- plan09 S.3 CV certified views

from dataclasses import dataclass

S3_CERTIFIED, S3_CANDIDATE, S3_NO_RECORD_STATUS, S3_UNRESOLVED_STATUS = (
    "CERTIFIED", "CANDIDATE", "NO_RECORD", "UNRESOLVED"
)
S3_SRC_SLOT = "slot"
S3_SRC_DERIV = "derivation"
S3_STREAM1_BANNER = "[STREAM 1: MEMORY STATE (CERTIFIED VALUES AND CANDIDATE FACTS)]"
S3_CERTIFIED_HEADER = "Certified State (checked against the memory for this question):"
S3_CANDIDATE_HEADER = "Candidate Facts (not certified; may be outdated or wrong):"
S3_NO_RECORD = "NO RECORD AT"
S3_UNRESOLVED = "UNRESOLVED"
S3_ARM_KIND = "dentate_s3"
S3_PRECEDENCE_SENTENCE = (
    "Where a certified value in Stream 1 conflicts with a statement in the source passages, "
    "the certified value in Stream 1 takes precedence."
)


def s3_precedence_cost() -> int:
    """Tokens ``S3_PRECEDENCE_SENTENCE`` adds to a prompt."""
    from src.evaluation.budget import TokenBudgeter

    return int(TokenBudgeter.count_tokens("\n\n" + S3_PRECEDENCE_SENTENCE))


def _s3_consistency_backprompt(answer: str, certified: Sequence[str]) -> str | None:
    seen_norm: set[str] = set()
    uniq: list[str] = []
    for v in certified:
        nv = normalize_answer(v)
        if nv and nv not in seen_norm:
            seen_norm.add(nv)
            uniq.append(v)
    if len(uniq) != 1:
        return None
    value = uniq[0]
    if answer_matches(answer, value, False):
        return None
    return (
        f"The certified memory state (Stream 1) asserts: {value}. Your answer \"{answer.strip()}\" differs from it. "
        "Certified values take precedence over conflicting passage text. Please reconsider; if the certified value answers "
        "the question, use it, otherwise you may keep your answer."
    )


def s3_variant(levers: Mapping[str, Any] | None) -> str | None:
    """``None`` (off), ``"a"`` (candidates shown), or ``"b"`` (candidates omitted). Invalid values raise ``ValueError``."""
    from src.evaluation.exp37_retrieval import _lever_value
    from src.retrieval.levers import lever_value

    if lever_value(levers, "S3") is None:
        return None
    raw = levers["S3"]  # type: ignore[index]
    if isinstance(raw, str):
        parsed = _lever_value(raw.strip())
        if parsed is True:
            return "b"
        low = raw.strip().lower()
        if low == "a":
            return "a"
        if low == "b":
            return "b"
        raise ValueError(f"invalid S3 lever value: {raw!r}")
    if isinstance(raw, bool):
        return "b"
    if isinstance(raw, (int, float)) and (raw == 1 or raw == 1.0):
        return "b"
    raise ValueError(f"invalid S3 lever value: {raw!r}")


@dataclass(frozen=True)
class S3View:
    """One Stream 1 view evaluated by slot lint + ARV certification."""

    source: str               # "slot" | "derivation"
    subject: str              # slot subject name / derivation block "Entity:" ("" if none)
    attribute: str            # slot attribute ("" for derivation values)
    lint: str                 # CLEAN | THIN | CONFLICT
    status: str               # CERTIFIED | CANDIDATE | NO_RECORD | UNRESOLVED
    value: str | None         # the asked value (None for NO_RECORD / UNRESOLVED)
    values: tuple[str, ...]   # UNRESOLVED: the competing values, (t_start, order) order; else ()
    t: int | None             # t_q used (None = now)
    linked: bool              # the slot subject is a question entity (ARV V.2 step-1 linking)


def is_rendered_authoritative(view: S3View) -> bool:
    """True iff ``view`` belongs in the certified/authoritative section of Stream 1."""
    return view.status == S3_CERTIFIED or (
        view.status in (S3_NO_RECORD_STATUS, S3_UNRESOLVED_STATUS) and view.linked
    )


def s3_rendered_views(views: Sequence[S3View], derivation: str | None = None) -> tuple[S3View, ...]:
    """Return the subset of ``views`` that S.3 Stream 1 rendering actually considers."""
    from src.verification.question_parse import QP_HEADER, QP_MARKER

    qp_answered = QP_HEADER in (derivation or "") and QP_MARKER in (derivation or "")
    if qp_answered:
        return tuple(v for v in views if v.source != S3_SRC_SLOT)
    return tuple(views)


def certified_values(views: Sequence[S3View]) -> list[str]:
    """Values of CERTIFIED views in order."""
    return [v.value for v in views if v.status == S3_CERTIFIED and v.value is not None]


def certify_value(
    question: str,
    value: str,
    store: Any,
    *,
    extractor: Any,
    embedder: Any = None,
    t_q: int | None = None,
) -> bool:
    """ARV certificate test (V.2 steps 1 and 5, ``reasoning=""``) on a Stream 1 value."""
    if extractor is None or store is None or not str(value or "").strip():
        return False
    from src.verification import arv

    try:
        res = arv.verify(
            arv.ArvCase(question=question, answer=str(value), reasoning="", t_q=t_q),
            store,
            extractor=extractor,
            embedder=embedder,
            nli_scorer=None,
        )
        return res.verdict == arv.Verdict.CERTIFIED
    except Exception:
        return False


def _linked_cids(
    question: str,
    nodes: Mapping[bytes, Any],
    extractor: Any,
    embedder: Any = None,
) -> set[bytes]:
    """Question entity cids resolved by ARV V.2 step-1 linking."""
    if extractor is None or not nodes:
        return set()
    import numpy as np
    from src.core.types import NodeType
    from src.verification import arv

    try:
        spans = [s for s in extractor.entity_spans(question) if arv.arv_norm(s)]
    except Exception:
        return set()
    if not spans:
        return set()

    linkable = sorted(c for c, n in nodes.items() if n.node_type != NodeType.PASSAGE)
    exact_index: dict[str, bytes] = {}
    for c in linkable:
        n = nodes[c]
        for key in [arv.arv_norm(n.name), *sorted(arv.arv_norm(a) for a in n.aliases)]:
            if key:
                exact_index.setdefault(key, c)
    node_names = [nodes[c].name for c in linkable]

    out: set[bytes] = set()
    for sp in spans:
        k = arv.arv_norm(sp)
        if not k:
            continue
        hit = exact_index.get(k)
        if hit is not None:
            out.add(hit)
            continue
        if embedder is None or not linkable:
            continue
        try:
            vecs = np.asarray(embedder([sp, *node_names]), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
            vt, vn = vecs[0], vecs[1:]
        except Exception:
            continue
        cands = sorted(((float(np.dot(vt, v)), c) for v, c in zip(vn, linkable)))
        cands.sort(key=lambda x: (-x[0], x[1]))
        c1 = cands[0][0]
        c2 = cands[1][0] if len(cands) > 1 else -1.0
        if c1 >= arv.LINK_TAU and c1 - c2 >= arv.LINK_MARGIN:
            out.add(cands[0][1])
    return out


def s3_views(
    question: str,
    slots: Sequence[Any],
    store: Any,
    *,
    extractor: Any,
    embedder: Any = None,
    time_scope: Any = None,
    derivation: str | None = None,
) -> tuple[S3View, ...]:
    """Build deterministic S.3 views for functional slots and derivation values."""
    from src.verification.functional_state import (
        LINT_CLEAN,
        LINT_CONFLICT,
        norm_value,
        slot_conflict_values,
        slot_lint,
    )

    ts_active = time_scope is not None and bool(getattr(time_scope, "active", False))
    t_q = getattr(time_scope, "t_q", None) if ts_active else None
    kind = getattr(time_scope, "kind", "") if ts_active else ""
    anchor = getattr(time_scope, "anchor", "") if ts_active else ""

    nodes = store.nodes if store is not None else {}
    # linking embeds every store node name when a question span has no exact hit (minutes on a corpus store): only run it
    # when a functional slot or a derivation value needs the result (no view is produced otherwise), once per call
    _linked_memo: list[set[bytes]] = []

    def _get_linked() -> set[bytes]:
        if not _linked_memo:
            _linked_memo.append(_linked_cids(question, nodes, extractor, embedder))
        return _linked_memo[0]

    cert_cache: dict[tuple[str, int | None], bool] = {}

    def _cert(val: str) -> bool:
        key = (norm_value(val), t_q)
        if key not in cert_cache:
            cert_cache[key] = certify_value(
                question, val, store, extractor=extractor, embedder=embedder, t_q=t_q
            )
        return cert_cache[key]

    views: list[S3View] = []
    for slot in slots:
        if not slot.functional:
            continue
        linked = slot.subject_cid in _get_linked()
        lint = slot_lint(slot, t_q)
        ev = slot.scoped_value(kind, t_q, anchor) if ts_active else slot.current
        if lint == LINT_CONFLICT:
            vals = tuple(slot_conflict_values(slot, t_q))
            views.append(
                S3View(
                    source="slot",
                    subject=slot.subject,
                    attribute=slot.attribute,
                    lint=lint,
                    status=S3_UNRESOLVED_STATUS,
                    value=None,
                    values=vals,
                    t=t_q,
                    linked=linked,
                )
            )
        elif ev is None and linked:
            views.append(
                S3View(
                    source="slot",
                    subject=slot.subject,
                    attribute=slot.attribute,
                    lint=lint,
                    status=S3_NO_RECORD_STATUS,
                    value=None,
                    values=(),
                    t=t_q,
                    linked=True,
                )
            )
        elif ev is None:
            continue
        elif lint == LINT_CLEAN and linked and _cert(ev.value):
            views.append(
                S3View(
                    source="slot",
                    subject=slot.subject,
                    attribute=slot.attribute,
                    lint=lint,
                    status=S3_CERTIFIED,
                    value=ev.value,
                    values=(),
                    t=t_q,
                    linked=True,
                )
            )
        else:
            views.append(
                S3View(
                    source="slot",
                    subject=slot.subject,
                    attribute=slot.attribute,
                    lint=lint,
                    status=S3_CANDIDATE,
                    value=ev.value,
                    values=(),
                    t=t_q,
                    linked=linked,
                )
            )

    slot_pairs: dict[tuple[str, str], str] = {}
    for v in views:
        if v.source != S3_SRC_SLOT:
            continue
        vals = (v.value,) if v.value is not None else v.values
        for val in vals:
            slot_pairs[(norm_value(v.subject), norm_value(val))] = v.lint
    if isinstance(derivation, str) and derivation.strip():
        from src.verification import arv

        linked_names: set[str] | None = None
        for _is_qp, entity, vals in _blocks(derivation):
            for val in vals:
                if linked_names is None:
                    linked_names = {arv.arv_norm(nodes[c].name) for c in _get_linked() if c in nodes}
                pair = (norm_value(entity), norm_value(val))
                if pair in slot_pairs:
                    continue
                status = S3_CERTIFIED if _cert(val) else S3_CANDIDATE
                ent_linked = bool(entity) and arv.arv_norm(entity) in linked_names
                views.append(
                    S3View(
                        source="derivation",
                        subject=entity,
                        attribute="",
                        lint=LINT_CLEAN,
                        status=status,
                        value=val,
                        values=(),
                        t=t_q,
                        linked=ent_linked,
                    )
                )

    return tuple(views)
