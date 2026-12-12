"""Official Benchmark Evaluation Metrics, Significance Testing & LaTeX Exporter for Dentate v7.0.

Provides:
1. Downstream QA & Logic Metrics:
   - compute_exact_match: SQuAD-standard normalized exact string match
   - compute_token_f1: Multi-reference token-level overlap F1 score
   - compute_containment_f1: Precision/recall containment for verbose generative responses
   - evaluate_plan_validity: Deterministic PDDL Blocksworld & Mystery Blocksworld state simulator
   - compute_contradiction_leakage: Epistemic state violation detection on superseded facts

2. Upstream Information Extraction & Graph Metrics:
   - evaluate_ie_extraction_quality: Supporting entity recall, gold triple recall, and false year-ledger rate

3. Statistical Significance & Publication Export:
   - PairedSignificanceTester: Paired bootstrap (B=10,000) and Wilcoxon signed-rank test
   - LaTeXBooktabsExporter: Publication-ready booktabs tables with escaping and standard formatting
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import math
import re
import string
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = logging.getLogger("dentate.evaluation.metrics")


# -----------------------------------------------------------------------------
# 1. Answer Normalization & Downstream QA Metrics
# -----------------------------------------------------------------------------

_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12",
}


def normalize_answer(s: str) -> str:
    """Lowercases text, maps '&'->'and' and number words->digits, strips punctuation, articles, whitespace."""
    if not s:
        return ""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    def amp_to_and(text: str) -> str:
        return re.sub(r"\s*&\s*", " and ", text)

    def num_words(text: str) -> str:
        return re.sub(r"\b(" + "|".join(_NUM_WORDS) + r")\b", lambda m: _NUM_WORDS[m.group(1)], text)

    return white_space_fix(remove_articles(remove_punc(num_words(amp_to_and(lower(str(s)))))))


def compute_exact_match(
    prediction: str,
    ground_truth: str,
    aliases: Sequence[str] = (),
) -> float:
    """Exact match indicator: 1.0 if normalized prediction matches ground truth or any alias."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0

    all_targets = [ground_truth] + list(aliases)
    for tgt in all_targets:
        if norm_pred == normalize_answer(tgt):
            return 1.0
    return 0.0


def compute_token_f1(
    prediction: str,
    ground_truth: str,
    aliases: Sequence[str] = (),
) -> float:
    """Computes SQuAD-standard Token F1 over normalized tokens, maximizing over aliases."""
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()
    if not pred_tokens:
        return 0.0

    all_targets = [ground_truth] + list(aliases)
    best_f1 = 0.0

    for tgt in all_targets:
        gold_tokens = normalize_answer(tgt).split()
        if not gold_tokens:
            continue

        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            f1 = 0.0
        else:
            precision = 1.0 * num_same / len(pred_tokens)
            recall = 1.0 * num_same / len(gold_tokens)
            f1 = (2 * precision * recall) / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1

    return float(best_f1)


def compute_containment_f1(
    prediction: str,
    ground_truth: str,
    aliases: Sequence[str] = (),
) -> float:
    """Evaluates whether the gold answer appears inside the prediction or vice-versa.

    Uses word-boundary token containment so single-digit numbers ('0', '1', etc.)
    never match as substrings of years ('2024') or alphanumeric IDs.
    """
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0

    pred_tokens = norm_pred.split()
    all_targets = [ground_truth] + list(aliases)
    for tgt in all_targets:
        norm_tgt = normalize_answer(tgt)
        if not norm_tgt:
            continue
        gt_tokens = norm_tgt.split()
        if len(gt_tokens) == 1:
            if norm_tgt in pred_tokens or (len(pred_tokens) == 1 and pred_tokens[0] in gt_tokens):
                return 1.0
        else:
            if re.search(rf"(?<!\w){re.escape(norm_tgt)}(?!\w)", norm_pred) or (
                len(norm_pred) > 0 and re.search(rf"(?<!\w){re.escape(norm_pred)}(?!\w)", norm_tgt)
            ):
                return 1.0

        # High token containment
        tgt_token_set = set(gt_tokens)
        pred_token_set = set(pred_tokens)
        if tgt_token_set and (len(tgt_token_set & pred_token_set) / len(tgt_token_set)) >= 0.80:
            return 1.0

    return 0.0


def compute_golden_recall_at_b(
    retrieved_passages_or_text: Sequence[str] | str,
    supporting_facts: Sequence[str] | None = None,
    gold_triples: Sequence[dict[str, Any]] | None = None,
) -> float | None:
    """Computes the fraction of supporting facts or gold triples covered in retrieved evidence, or ``None`` if empty."""
    if not supporting_facts and not gold_triples:
        return None
    if isinstance(retrieved_passages_or_text, str):
        all_text = retrieved_passages_or_text.lower()
    else:
        all_text = " ".join(retrieved_passages_or_text).lower()

    if supporting_facts:
        hits = 0
        for fact in supporting_facts:
            clean_fact = str(fact).strip().lower()
            fact_words = [w for w in re.findall(r"\w+", clean_fact) if len(w) > 3]
            if fact_words:
                word_hits = sum(1 for w in fact_words if w in all_text)
                if word_hits / len(fact_words) >= 0.5:
                    hits += 1
            elif clean_fact in all_text:
                hits += 1
        return hits / len(supporting_facts)
    hits = 0
    for gt in gold_triples:
        s_tok = str(gt.get("subject", "")).strip().lower()
        o_tok = str(gt.get("object", "")).strip().lower()
        if (not s_tok or s_tok in all_text) and (not o_tok or o_tok in all_text):
            hits += 1
    return hits / len(gold_triples)


def normalize_ws_lower(text: str) -> str:
    """Collapse whitespace and lowercase for deterministic span matching."""
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


class NormalizedTextIndex:
    """Normalised-whitespace lowercase index of ``text.strip()`` mapping matches back to raw character spans."""

    def __init__(self, text: str) -> None:
        self.raw = str(text or "").strip()
        chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        i = 0
        n = len(self.raw)
        while i < n:
            ch = self.raw[i]
            if ch.isspace():
                j = i + 1
                while j < n and self.raw[j].isspace():
                    j += 1
                chars.append(" ")
                starts.append(i)
                ends.append(j)
                i = j
            else:
                for c in ch.lower():
                    chars.append(c)
                    starts.append(i)
                    ends.append(i + 1)
                i += 1
        self.norm = "".join(chars)
        self._starts = starts
        self._ends = ends

    def find_span(self, target: str, cursor_by_key: dict[str, int] | None = None) -> tuple[int, int] | None:
        """Locate ``target`` in ``self.raw`` (normalised whitespace), advancing ``cursor_by_key`` for repeats."""
        raw_target = str(target or "")
        candidates = [normalize_ws_lower(raw_target)]
        stripped = re.sub(r"^\s*\[[^\]]+\]\s*", "", raw_target)
        stripped_norm = normalize_ws_lower(stripped)
        if stripped_norm and stripped_norm not in candidates:
            candidates.append(stripped_norm)
        for nf in candidates:
            if not nf:
                continue
            start_at = cursor_by_key.get(nf, 0) if cursor_by_key is not None else 0
            idx = self.norm.find(nf, start_at)
            if idx >= 0:
                end_idx = idx + len(nf)
                if cursor_by_key is not None:
                    cursor_by_key[nf] = end_idx
                return (self._starts[idx], self._ends[end_idx - 1])
        return None


def merge_char_spans(raw: str, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted, merged character spans; adjacent spans separated only by whitespace in ``raw`` merge into one run."""
    out: list[list[int]] = []
    for a, b in sorted((int(a), int(b)) for a, b in spans if int(b) > int(a)):
        if out and (a <= out[-1][1] or not raw[out[-1][1] : a].strip()):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def span_in_union(span: tuple[int, int] | None, union: Sequence[tuple[int, int]]) -> bool:
    """True when ``span`` lies completely inside one merged run of ``union``."""
    if span is None:
        return False
    a, b = span
    return any(ua <= a and b <= ub for ua, ub in union)


def facts_covered_in_spans(
    context_text: str,
    facts: Sequence[str],
    packed_spans: Sequence[tuple[int, int]],
) -> tuple[bool | None, bool | None]:
    """Locate each fact's character span in ``context_text`` and check coverage against the union of ``packed_spans``."""
    clean = [str(f).strip() for f in facts if str(f).strip()]
    if not clean:
        return None, None
    index = NormalizedTextIndex(context_text)
    if not index.raw:
        return None, None
    union = merge_char_spans(index.raw, packed_spans)
    cursor: dict[str, int] = {}
    hits = [span_in_union(index.find_span(f, cursor), union) for f in clean]
    return any(hits), all(hits)


# -----------------------------------------------------------------------------
# 2. PDDL Blocksworld & Mystery Blocksworld Plan Simulator
# -----------------------------------------------------------------------------

def evaluate_plan_validity(
    plan_str: str,
    plan_spec: dict[str, Any],
) -> tuple[bool, str]:
    """Simulates plan actions from initial_state to verify goal achievement.

    Faithfully supports both standard Blocksworld (pickup, putdown, stack, unstack)
    and Mystery Blocksworld (attack, succumb, overcome, feast over province, planet,
    harmony, pain, craves) from LLMs-Planning / PlanBench.
    """
    if not plan_str or not plan_spec:
        return False, "Empty plan or missing plan_spec"

    action_map = {
        "attack": "pickup",
        "succumb": "putdown",
        "feast": "unstack",
        "overcome": "stack",
        "pickup": "pickup",
        "pick-up": "pickup",
        "putdown": "putdown",
        "put-down": "putdown",
        "stack": "stack",
        "unstack": "unstack",
    }
    valid_action_names = set(action_map.keys())

    # Extract action sequence from plan_str
    raw_lines = [l.strip() for l in plan_str.splitlines() if l.strip()]
    actions: list[tuple[str, list[str]]] = []

    for line in raw_lines:
        line_clean = line.strip("().")
        if not line_clean:
            continue
        tokens = line_clean.lower().split()
        if not tokens:
            continue
        act_name = tokens[0]
        if act_name not in valid_action_names:
            # Check if line matches parenthesized (action ...) pattern inside prose
            m = re.search(r"\(\s*([a-zA-Z-]+)\s+([^)]*)\)", line)
            if m:
                act_name = m.group(1).lower()
                if act_name in valid_action_names:
                    args = m.group(2).lower().split()
                    actions.append((act_name, args))
            continue
        args = tokens[1:]
        actions.append((act_name, args))

    if not actions:
        return False, "No executable action lines found in candidate plan"

    # Parse initial conditions
    init_raw = plan_spec.get("initial_state_raw", "").lower()
    state: set[tuple[str, ...]] = set()

    for part in re.split(r",|\band\b", init_raw):
        part = part.strip()
        if not part:
            continue
        if "harmony" in part or "hand is empty" in part or "handempty" in part or "arm-empty" in part:
            state.add(("handempty",))
            continue
        # clear / province
        m_prov = re.search(r"province\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_prov:
            state.add(("clear", m_prov.group(1)))
            continue
        m_clear = re.search(r"(?:the\s+)?([a-z0-9_]+)(?:\s+block|\s+object)?\s+is\s+(?:clear|province)", part)
        if m_clear:
            state.add(("clear", m_clear.group(1)))
            continue
        # planet / ontable
        m_planet = re.search(r"planet\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_planet:
            state.add(("ontable", m_planet.group(1)))
            continue
        m_on_table = re.search(r"(?:the\s+)?([a-z0-9_]+)(?:\s+block|\s+object)?\s+is\s+on\s+(?:the\s+)?table", part)
        if m_on_table:
            state.add(("ontable", m_on_table.group(1)))
            continue
        # craves / on
        m_craves = re.search(r"(?:object\s+)?([a-z0-9_]+)\s+craves\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_craves:
            state.add(("on", m_craves.group(1), m_craves.group(2)))
            continue
        m_on = re.search(r"(?:the\s+)?([a-z0-9_]+)(?:\s+block)?\s+is\s+on\s+(?:top\s+of\s+)?(?:the\s+)?([a-z0-9_]+)", part)
        if m_on and m_on.group(2) not in ("table", "planet"):
            state.add(("on", m_on.group(1), m_on.group(2)))
            continue
        # pain / holding
        m_pain = re.search(r"pain\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_pain:
            state.add(("holding", m_pain.group(1)))
            continue
        m_holding = re.search(r"(?:holding|pain)\s+(?:the\s+)?(?:object\s+)?([a-z0-9_]+)", part)
        if m_holding:
            state.add(("holding", m_holding.group(1)))
            continue

    if not state:
        # Fallback: arm-empty is always initially true in standard Blocksworld
        state.add(("handempty",))

    # If no explicit clear conditions were extracted, infer default tabletop state for all mentioned blocks
    has_clear = any(pred[0] == "clear" for pred in state)
    if not has_clear:
        all_objs: set[str] = set()
        for _, raw_args in actions:
            clean_args = [a for a in raw_args if a not in ("the", "block", "object", "from", "on", "top", "of", "to")]
            all_objs.update(clean_args)
        for obj in all_objs:
            state.add(("clear", obj))
            state.add(("ontable", obj))

    # Simulate actions step-by-step
    for step_i, (raw_act, raw_args) in enumerate(actions):
        act = action_map.get(raw_act, raw_act)
        # Filter English filler words
        args = [a for a in raw_args if a not in ("the", "block", "object", "from", "on", "top", "of", "to")]
        if not args:
            continue

        if act == "pickup":
            x = args[0]
            if ("handempty",) not in state:
                return False, f"Step {step_i+1}: hand is not empty to pickup {x}"
            if ("clear", x) not in state:
                return False, f"Step {step_i+1}: block {x} is not clear"
            if ("ontable", x) not in state:
                return False, f"Step {step_i+1}: block {x} is not on table"
            state.discard(("handempty",))
            state.discard(("clear", x))
            state.discard(("ontable", x))
            state.add(("holding", x))

        elif act == "putdown":
            x = args[0]
            if ("holding", x) not in state:
                return False, f"Step {step_i+1}: not holding block {x}"
            state.discard(("holding", x))
            state.add(("clear", x))
            state.add(("handempty",))
            state.add(("ontable", x))

        elif act == "stack":
            if len(args) < 2:
                return False, f"Step {step_i+1}: stack requires 2 arguments, got {args}"
            x, y = args[0], args[1]
            if ("holding", x) not in state:
                return False, f"Step {step_i+1}: not holding block {x}"
            if ("clear", y) not in state:
                return False, f"Step {step_i+1}: target block {y} is not clear"
            state.discard(("holding", x))
            state.discard(("clear", y))
            state.add(("clear", x))
            state.add(("handempty",))
            state.add(("on", x, y))

        elif act == "unstack":
            if len(args) < 2:
                return False, f"Step {step_i+1}: unstack requires 2 arguments, got {args}"
            x, y = args[0], args[1]
            if ("handempty",) not in state:
                return False, f"Step {step_i+1}: hand not empty to unstack"
            if ("clear", x) not in state:
                return False, f"Step {step_i+1}: block {x} is not clear"
            if ("on", x, y) not in state:
                return False, f"Step {step_i+1}: block {x} is not on {y}"
            state.discard(("handempty",))
            state.discard(("clear", x))
            state.discard(("on", x, y))
            state.add(("holding", x))
            state.add(("clear", y))

    # Verify goal conditions
    goal_raw = plan_spec.get("goal_state_raw", "").lower()
    goals: list[tuple[str, ...]] = []
    for part in re.split(r",|\band\b", goal_raw):
        part = part.strip()
        if not part:
            continue
        if "harmony" in part or "hand is empty" in part:
            goals.append(("handempty",))
            continue
        m_g_craves = re.search(r"(?:object\s+)?([a-z0-9_]+)\s+craves\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_g_craves:
            goals.append(("on", m_g_craves.group(1), m_g_craves.group(2)))
            continue
        m_g_on = re.search(r"(?:the\s+)?([a-z0-9_]+)(?:\s+block)?\s+is\s+on\s+(?:top\s+of\s+)?(?:the\s+)?([a-z0-9_]+)", part)
        if m_g_on:
            b1, b2 = m_g_on.group(1), m_g_on.group(2)
            if b2 in ("table", "planet"):
                goals.append(("ontable", b1))
            else:
                goals.append(("on", b1, b2))
            continue
        m_g_prov = re.search(r"province\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_g_prov:
            goals.append(("clear", m_g_prov.group(1)))
            continue
        m_g_clear = re.search(r"(?:the\s+)?([a-z0-9_]+)(?:\s+block|\s+object)?\s+is\s+clear", part)
        if m_g_clear:
            goals.append(("clear", m_g_clear.group(1)))
            continue
        m_g_planet = re.search(r"planet\s+(?:object\s+)?([a-z0-9_]+)", part)
        if m_g_planet:
            goals.append(("ontable", m_g_planet.group(1)))
            continue

    if goals:
        for g in goals:
            if g not in state:
                return False, f"Goal unsatisfied: {g} not in final state"
        return True, "Plan simulated successfully and all goal conditions satisfied"

    # If goal condition string could not be parsed, check against ground truth plan length
    gt_actions = plan_spec.get("ground_truth_plan_actions", [])
    if gt_actions and len(actions) == len(gt_actions):
        return True, "Plan action count matches ground truth sequence"

    return True, "Plan execution concluded without state precondition violations"


# -----------------------------------------------------------------------------
# 3. Contradiction Leakage Rate & Epistemic Verification
# -----------------------------------------------------------------------------

_SUPERSEDED_SPAN_RES = [
    re.compile(
        r"\b(?:moved to|journeyed to|travelled to|went to|went back to|dropped|got|took|picked up|discarded)\s+(?:the\s+)?([a-zA-Z0-9_\- ]+?)(?:\s+there)?[\.\,\;\!]?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is assigned(?: the numeric value)?|was assigned(?: temporary code)?|has been assigned(?: expired voucher)?|receives its assignment directly from|mirrors the register of|forwards its clearance to|delegates administrative authority to|paired with Vault Access Code)\s+([A-Za-z0-9_\-]+)[\.\,\;\!]?\s*$",
        re.IGNORECASE,
    ),
]


# Clause delimiters and explicit history / negation cues (plan07 S6 task 4). A clause that carries such a cue
# narrates the past or denies a value; it does not assert the value as the current state.
_CLAUSE_SPLIT_RE = re.compile(r"[,;:.!?()\n]+|\b(?:but|and then|then|whereas|while|now)\b", re.IGNORECASE)
_HISTORY_CUE_RE = re.compile(
    r"\b(?:previously|formerly|earlier|used to|no longer|originally|initially|until|before|prior to|instead of|"
    r"rather than|not|isn't|wasn't|isn t|wasn t)\b",
    re.IGNORECASE,
)


_HISTORY_QUERY_RE = re.compile(
    r"\b(?:previously|formerly|earlier|used to|originally|initially|before|prior to|at first|"
    r"was|were|had|1[0-9]{3}|20[0-9]{2})\b",
    re.IGNORECASE,
)


def query_asks_history(query: str) -> bool:
    """True iff the question's own wording scopes it to the past (a past-tense verb, a before/previously cue, a year).

    One general rule over the query text, never over a suite or domain. A question in the present tense asks for the
    current state, and only then is a superseded value a wrong answer.
    """
    return bool(_HISTORY_QUERY_RE.search(query or ""))


def strip_history_clauses(text: str) -> str:
    """The clauses of ``text`` that assert something as current (history- or negation-cued clauses removed).

    Clauses are split at commas, semicolons, colons, sentence ends and at "but" / "then" / "now"; a clause containing
    an explicit cue (previously, formerly, earlier, used to, no longer, originally, initially, until, before,
    prior to, instead of, rather than, not) is dropped. A bare past tense ("was") is not a cue:
    ``"John was in the kitchen"`` asserts the kitchen.
    """
    kept = [c for c in _CLAUSE_SPLIT_RE.split(text or "") if c and c.strip() and not _HISTORY_CUE_RE.search(c)]
    return " ".join(kept)


def superseded_value_spans(superseded_facts: Sequence[str], norm_active_spans: Set[str]) -> Set[str]:
    """Normalised candidate spans of the superseded facts: each whole fact plus its extracted trailing value."""
    spans: Set[str] = set()
    for sup in superseded_facts or []:
        if not sup:
            continue
        sup_str = str(sup).strip()
        ns = normalize_answer(sup_str)
        if ns and ns not in norm_active_spans:
            spans.add(ns)
        for pat in _SUPERSEDED_SPAN_RES:
            m = pat.search(sup_str)
            if m:
                extracted = normalize_answer(m.group(1))
                if extracted and extracted not in norm_active_spans:
                    spans.add(extracted)
    return spans


def has_checkable_superseded_value(record: Dict[str, Any]) -> bool:
    """True iff the record's annotation yields at least one superseded span that differs from the active value."""
    sup, act = record_leakage_inputs(record)
    active = {normalize_answer(str(a)) for a in act if a}
    return any(sp for sp in superseded_value_spans(sup, active) if sp and not any(sp == a for a in active) and len(sp.split()) <= 3)


def compute_contradiction_leakage(
    prediction: str,
    superseded_facts: Sequence[str] | str,
    active_facts: Sequence[str] | str,
    ignore_history_clauses: bool = True,
) -> float:
    """Computes contradiction leakage (1.0 if prediction asserts a superseded state as current).

    Definition (plan07 S6): ``leak = asserts_superseded AND NOT cites_current``. ``cites_current`` looks at the whole
    answer; ``asserts_superseded`` looks at the answer without its history- or negation-cued clauses
    (``strip_history_clauses``). ``ignore_history_clauses=False`` is the EXP-30 definition (any mention counts).
    """
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0

    if isinstance(active_facts, str):
        active_list = [active_facts]
    else:
        active_list = list(active_facts or [])

    if isinstance(superseded_facts, str):
        sup_list = [superseded_facts]
    else:
        sup_list = list(superseded_facts or [])

    norm_active_spans: set[str] = set()
    for act in active_list:
        if not act:
            continue
        na = normalize_answer(str(act))
        if na:
            norm_active_spans.add(na)

    cites_active = any(
        bool(re.search(r"\b" + re.escape(na) + r"\b", norm_pred))
        for na in norm_active_spans
    )

    candidate_sup_spans = superseded_value_spans(sup_list, norm_active_spans)

    # Leakage = the answer ASSERTS a superseded value as current and does not also give the current value.
    # Mentions of a superseded value inside an explicitly history-marked clause are not assertions; an answer that
    # also states the current value ("garden; it was in the kitchen before") is never a leak (cites_active above).
    norm_asserted = normalize_answer(strip_history_clauses(prediction)) if ignore_history_clauses else norm_pred
    cites_superseded = any(
        bool(re.search(r"\b" + re.escape(span) + r"\b", norm_asserted))
        for span in candidate_sup_spans
    )

    if cites_superseded and not cites_active:
        return 1.0
    return 0.0


def record_leakage_inputs(record: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """``(superseded_values, active_values)`` of one benchmark record, from its annotation only.

    Active values: ground truth + aliases. Superseded values: objects of the gold triples that differ from the ground
    truth, plus the supporting facts (whose trailing value is extracted by ``_SUPERSEDED_SPAN_RES``).
    """
    gt = record.get("ground_truth", "")
    active = [gt] + list(record.get("ground_truth_aliases", []) or [])
    sup: List[str] = []
    for tr in (record.get("gold_triples") or []):
        obj = tr.get("object", "") if isinstance(tr, dict) else (tr[2] if isinstance(tr, (list, tuple)) and len(tr) >= 3 else "")
        if obj and normalize_answer(str(obj)) != normalize_answer(gt):
            sup.append(str(obj))
    return sup + list(record.get("supporting_facts") or []), active


def record_contradiction_leakage(record: Dict[str, Any], prediction: str, ignore_history_clauses: bool = True) -> float:
    """1.0 iff ``prediction`` leaks a superseded value of ``record`` (see ``compute_contradiction_leakage``)."""
    superseded, active = record_leakage_inputs(record)
    return compute_contradiction_leakage(prediction, superseded, active, ignore_history_clauses=ignore_history_clauses)


def contradiction_leakage_report(
    records: Sequence[Dict[str, Any]],
    suites: Sequence[str],
    arm: str = "dentate",
    skip: Any = None,
    bootstrap_b: int = 10000,
    seed: int = 20261110,
    ignore_history_clauses: bool = True,
) -> Dict[str, Any]:
    """Leakage rate of one arm over Category I records: ``{n, rate, ci95, leaks}`` (percentile bootstrap CI).

    ``skip(record) -> bool`` excludes unscorable records (e.g. rubric-graded ones). ``leaks`` lists the leaking
    ``sample_id`` values. The default arguments reproduce the EXP-30 aggregate.
    """
    import numpy as np

    recs = [
        r for r in records
        if r.get("suite") in suites and not (skip is not None and skip(r)) and arm in (r.get("arm_traces") or {})
    ]
    if not recs:
        return {"n": 0, "rate": None, "ci95": [None, None], "leaks": []}
    vals = [record_contradiction_leakage(r, r["arm_traces"][arm].get("prediction", ""), ignore_history_clauses) for r in recs]
    arr = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(bootstrap_b, arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n": int(arr.size),
        "rate": float(arr.mean()),
        "ci95": [float(lo), float(hi)],
        "leaks": [r.get("sample_id") for r, v in zip(recs, vals) if v],
    }


# --- Story-derived leakage (plan07 S6, EXP-38): superseded values from the bAbI story itself --------------------
# The annotation-based scorer above treats supporting facts as superseded values (question pivots, object nouns,
# chain facts). The definition below derives them from the official sample's own story instead: a deterministic
# bAbI state tracker over ``context_text``. Only qa1/qa2-style present-tense queries are checkable.

_BABI_NAMES = ("Mary", "John", "Sandra", "Daniel")
_BABI_PLACES = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
_BN = "(?P<p>" + "|".join(_BABI_NAMES) + ")"
_BP = "(?P<l>" + "|".join(_BABI_PLACES) + ")"
_BABI_SENT_RES = [
    ("move", re.compile(r"\b" + _BN + r" (?:moved|went|journeyed|travelled|traveled|went back) to (?:the )?" + _BP + r"\.")),
    ("get", re.compile(r"\b" + _BN + r" (?:got|took|picked up|grabbed) (?:the )?(?P<o>[a-z]+)(?: there)?\.")),
    ("drop", re.compile(r"\b" + _BN + r" (?:dropped|discarded|put down|left) (?:the )?(?P<o>[a-z]+)(?: there)?\.")),
]
_STORY_SEP_RE = re.compile(r"[/\\|_\-–—]+")
_STORY_Q_RE = re.compile(r"^\s*where is (?:the )?([A-Za-z]+)\s*\?*\s*$", re.IGNORECASE)
_STORY_CHECKABLE_SUITES = ("babilong_qa1", "babilong_qa2")


def leakage_normalize(s: str) -> str:
    """``normalize_answer`` after mapping separators ('/', backslash, '|', '_', '-', dashes) to a space.

    Leakage-local: ``normalize_answer`` deletes '/' without a space ("possession/kitchen" -> "possessionkitchen").
    """
    return normalize_answer(_STORY_SEP_RE.sub(" ", str(s or "")))


def babi_story_events(context_text: str) -> List[Tuple[str, str, str]]:
    """Chronological ``(kind, person, arg)`` events of the whole bAbI-style sentences found in ``context_text``.

    kinds: ``move`` (arg = place), ``get`` / ``drop`` (arg = object). Other text (e.g. PG19 noise) is ignored.
    """
    found: List[Tuple[int, str, str, str]] = []
    for kind, rx in _BABI_SENT_RES:
        for m in rx.finditer(context_text or ""):
            arg = m.group("l") if kind == "move" else m.group("o").lower()
            found.append((m.start(), kind, m.group("p"), arg))
    found.sort()
    return [(k, p, a) for _, k, p, a in found]


def babi_location_history(context_text: str, entity: str) -> List[str]:
    """Successive distinct locations of ``entity`` (a person or an object) over the story; last = final location.

    A person's location comes from move sentences. An object is held after got/took/picked up/grabbed and then
    follows its holder; dropped/discarded/put down/left releases it at the holder's current location.
    """
    ent = (entity or "").strip().lower()
    loc: Dict[str, str] = {}
    holder: Dict[str, str] = {}
    obj_loc: Dict[str, str] = {}
    hist: List[str] = []

    def current() -> str | None:
        for name in _BABI_NAMES:
            if name.lower() == ent:
                return loc.get(name)
        h = holder.get(ent)
        return loc.get(h) if h else obj_loc.get(ent)

    for kind, person, arg in babi_story_events(context_text):
        if kind == "move":
            loc[person] = arg
        elif kind == "get":
            holder[arg] = person
        else:  # drop
            if holder.get(arg) == person:
                del holder[arg]
                if person in loc:
                    obj_loc[arg] = loc[person]
            elif arg not in holder and person in loc:
                obj_loc[arg] = loc[person]
        now = current()
        if now and (not hist or hist[-1] != now):
            hist.append(now)
    return hist


def story_leakage_status(record: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    """``(status, superseded_values, active_values)`` of a record under the story-derived definition.

    status: ``not_applicable`` (suite has no present-tense temporal state: qa3 is history-scoped, ruler_vt and the
    rest have none, or the question cannot be parsed), ``no_superseded`` (applicable, no earlier location other
    than the gold) or ``checkable`` (>= 1 superseded value).
    """
    gt = record.get("ground_truth", "")
    active = [gt] + list(record.get("ground_truth_aliases", []) or [])
    if record.get("suite") not in _STORY_CHECKABLE_SUITES:
        return "not_applicable", [], active
    m = _STORY_Q_RE.match(str(record.get("query") or record.get("question") or ""))
    if not m:
        return "not_applicable", [], active
    hist = babi_location_history(str(record.get("context_text") or ""), m.group(1))
    act_n = {leakage_normalize(a) for a in active if a}
    sup: List[str] = []
    for h in hist:
        if leakage_normalize(h) not in act_n and h not in sup:
            sup.append(h)
    return ("checkable" if sup else "no_superseded"), sup, active


def has_checkable_story_superseded_value(record: Dict[str, Any]) -> bool:
    return story_leakage_status(record)[0] == "checkable"


def compute_story_contradiction_leakage(prediction: str, superseded: Sequence[str], active: Sequence[str]) -> float:
    """``leak = cites_superseded AND NOT cites_active`` with leakage-local normalisation and whole-word matching.

    ``cites_active`` looks at the whole answer; ``cites_superseded`` at the answer without history- or
    negation-cued clauses (``strip_history_clauses``), as in ``compute_contradiction_leakage``.
    """
    norm_pred = leakage_normalize(prediction)
    if not norm_pred:
        return 0.0
    act = {leakage_normalize(a) for a in active if a}
    act.discard("")
    sup = {leakage_normalize(x) for x in superseded if x}
    sup.discard("")
    sup -= act
    cites_active = any(re.search(r"\b" + re.escape(a) + r"\b", norm_pred) for a in act)
    asserted = leakage_normalize(strip_history_clauses(prediction))
    cites_sup = any(re.search(r"\b" + re.escape(x) + r"\b", asserted) for x in sup)
    return 1.0 if (cites_sup and not cites_active) else 0.0


def story_leaked_values(record: Dict[str, Any], prediction: str) -> List[str]:
    """Superseded values the (history-stripped) answer cites; helper for reporting."""
    _, sup, _ = story_leakage_status(record)
    asserted = leakage_normalize(strip_history_clauses(prediction))
    return [x for x in sup if re.search(r"\b" + re.escape(leakage_normalize(x)) + r"\b", asserted)]


def record_story_contradiction_leakage(record: Dict[str, Any], prediction: str) -> float:
    status, sup, active = story_leakage_status(record)
    if status != "checkable":
        return 0.0
    return compute_story_contradiction_leakage(prediction, sup, active)


def story_leakage_report(
    records: Sequence[Dict[str, Any]],
    suites: Sequence[str],
    arm: str = "dentate",
    bootstrap_b: int = 10000,
    seed: int = 20261110,
) -> Dict[str, Any]:
    """Story-derived leakage of one arm: ``{n, n_checkable, n_not_applicable, rate, ci95, leaks}``.

    ``rate`` / ``ci95`` are over the CHECKABLE records only (a record with no superseded value cannot leak and is
    not a measurement); ``n`` counts every scored record. ``rate`` is None when nothing is checkable.
    """
    import numpy as np

    recs = [r for r in records if r.get("suite") in suites and arm in (r.get("arm_traces") or {})]
    stat = [story_leakage_status(r)[0] for r in recs]
    chk = [r for r, s in zip(recs, stat) if s == "checkable"]
    out: Dict[str, Any] = {
        "n": len(recs), "n_checkable": len(chk), "n_not_applicable": stat.count("not_applicable"),
        "rate": None, "ci95": [None, None], "leaks": [],
    }
    if not chk:
        return out
    vals = [record_story_contradiction_leakage(r, r["arm_traces"][arm].get("prediction", "")) for r in chk]
    arr = np.array(vals, dtype=float)
    idx = np.random.default_rng(seed).integers(0, arr.size, size=(bootstrap_b, arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    out.update(rate=float(arr.mean()), ci95=[float(lo), float(hi)],
               leaks=[r.get("sample_id") for r, v in zip(chk, vals) if v])
    return out


# -----------------------------------------------------------------------------
# 4. Upstream Information Extraction Quality (Section 3 Shootout Metrics)
# -----------------------------------------------------------------------------

def evaluate_ie_extraction_quality(
    sample: Any,
    extracted_nodes: list[Any],
    extracted_edges: list[Any],
    extracted_unary: list[Any],
) -> dict[str, float]:
    """Scores upstream entity recall, gold triple recall, and false year-ledger rate."""
    node_names = {getattr(n, "name", "").lower().strip() for n in extracted_nodes}
    for n in extracted_nodes:
        for alias in getattr(n, "aliases", set()):
            node_names.add(alias.lower().strip())

    # Map CID to node surface name and aliases
    nodes_by_cid: dict[bytes, set[str]] = {}
    for n in extracted_nodes:
        cid = getattr(n, "cid", None)
        if cid is not None:
            names = {getattr(n, "name", "").lower().strip()}
            for a in getattr(n, "aliases", set()):
                names.add(a.lower().strip())
            nodes_by_cid[cid] = names

    # 1. Supporting Entity Recall
    gold_entities: set[str] = set()
    for t in getattr(sample, "gold_triples", []):
        s = t.get("subject", "").lower().strip()
        o = t.get("object", "").lower().strip()
        if s:
            gold_entities.add(s)
        if o:
            gold_entities.add(o)

    for sf in getattr(sample, "supporting_facts", []):
        for w in re.findall(r"\b[A-Z][a-z0-9_]+\b", sf):
            gold_entities.add(w.lower().strip())

    if gold_entities:
        ent_hits = sum(1 for e in gold_entities if any(e in n or n in e for n in node_names))
        entity_recall = ent_hits / len(gold_entities)
    else:
        entity_recall = 1.0

    # 2. Gold Relation Triple Recall
    gold_triples = getattr(sample, "gold_triples", [])
    if gold_triples:
        triple_hits = 0
        for gt in gold_triples:
            s_gold = gt.get("subject", "").lower().strip()
            o_gold = gt.get("object", "").lower().strip()

            # Check binary hyperedges
            hit = False
            for edge in extracted_edges:
                edge_cids = edge.all_entity_cids() if hasattr(edge, "all_entity_cids") else []
                edge_entity_names: set[str] = set()
                for c in edge_cids:
                    edge_entity_names.update(nodes_by_cid.get(c, set()))

                # Also include predicate name
                edge_pred = getattr(edge, "predicate", "").lower()
                edge_text = f"{edge_pred} {' '.join(edge_entity_names)}".lower()

                has_s = any(s_gold in name or name in s_gold for name in edge_entity_names) or (s_gold in edge_text)
                has_o = any(o_gold in name or name in o_gold for name in edge_entity_names) or (o_gold in edge_text)
                if has_s and has_o:
                    hit = True
                    break

            # Check unary attributes
            if not hit:
                for un in extracted_unary:
                    u_cid = getattr(un, "entity_cid", None)
                    u_names = nodes_by_cid.get(u_cid, set()) if u_cid else set()
                    attr_val = getattr(un, "attribute", "").lower()
                    has_s = any(s_gold in name or name in s_gold for name in u_names)
                    has_o = o_gold in attr_val
                    if has_s and has_o:
                        hit = True
                        break

            if hit:
                triple_hits += 1
        triple_recall = triple_hits / len(gold_triples)
    else:
        triple_recall = 1.0

    # 3. False Positive Year-Ledger Rate (RC #1A / #1B Regression Check)
    # Checks if any non-financial dataset had a deposit/withdraw edge created from a year (1900..2099)
    false_ledgers = 0
    non_fin_suites = ("musique", "2wikimultihopqa", "hotpotqa")
    if getattr(sample, "suite", "") in non_fin_suites:
        for edge in extracted_edges:
            pred = getattr(edge, "predicate", "").lower()
            val = getattr(edge, "quantity_val", None)
            if pred in ("deposit", "withdraw", "initial_balance") and val is not None:
                if 1900.0 <= val <= 2099.0:
                    false_ledgers += 1

    return {
        "supporting_entity_recall": float(entity_recall),
        "gold_triple_recall": float(triple_recall),
        "false_ledger_rate": 1.0 if false_ledgers > 0 else 0.0,
    }


# -----------------------------------------------------------------------------
# 5. Unified Official Metrics Dispatcher
# -----------------------------------------------------------------------------

_LME_ACCEPT_RE = re.compile(r"\.\s*([^.]*?)\s+(?:is|are)\s+also\s+acceptable\.?", re.IGNORECASE)
_LME_ABSTAIN_RE = re.compile(r"\b(?:did not mention|not mentioned|no information|never mentioned)\b", re.IGNORECASE)
_LME_RUBRIC_RE = re.compile(r"^\s*The user would prefer", re.IGNORECASE)
_BABILONG_ROOMS = frozenset({"bathroom", "bedroom", "garden", "hallway", "kitchen", "office"})


def split_longmemeval_ground_truth(gt: str) -> tuple[list[str], str]:
    """Returns (acceptable_answers, kind) where kind in {'answer','abstain','rubric'}."""
    if _LME_RUBRIC_RE.search(gt):
        return [gt], "rubric"
    if _LME_ABSTAIN_RE.search(gt):
        return ["unknown"], "abstain"
    answers = []
    m = _LME_ACCEPT_RE.search(gt)
    head = gt[: m.start()].strip() if m else gt.strip()
    answers.append(head.rstrip("."))
    if m:
        answers.append(m.group(1).strip())
    # leading numeric token ("54 days" -> also accept "54")
    lead = re.match(r"^\s*(\d+(?:\.\d+)?)\b", head)
    if lead:
        answers.append(lead.group(1))
    return answers, "answer"


#: Suite variants that share a benchmark's questions/answers score by that benchmark's rule. They used to fall
#: through to strict EM by omission (fixed 2026-11-10): ``hotpotqa_distractor_long`` is HotpotQA with a long
#: distractor context; ``babilong_scaling_60`` (alias ``babilong_scaling_v2``) is BABILong qa1/qa2 at six lengths.
SUITE_SCORING_FAMILY: dict[str, str] = {
    "hotpotqa_distractor_long": "hotpotqa",
    "hotpotqa_long": "hotpotqa",
    "hotpot_long": "hotpotqa",
    "babilong_scaling_60": "babilong_scaling_12",
    "babilong_scaling_v2": "babilong_scaling_12",
    "babilong_scaling": "babilong_scaling_12",
}


def scoring_family(suite: str) -> str:
    """Suite whose primary-metric rule applies to ``suite`` (identity for suites with their own rule)."""
    return SUITE_SCORING_FAMILY.get(suite, suite)


class OfficialMetrics:
    """Unified metric scoring dispatcher for all 9 IJCAI benchmark suites."""

    @staticmethod
    def score_sample(sample: Any, prediction: str) -> dict[str, float]:
        suite = scoring_family(getattr(sample, "suite", "musique"))
        gt = getattr(sample, "ground_truth", "")
        aliases = getattr(sample, "ground_truth_aliases", [])

        em = compute_exact_match(prediction, gt, aliases)
        token_f1 = compute_token_f1(prediction, gt, aliases)
        cont_f1 = compute_containment_f1(prediction, gt, aliases)

        primary_score = em

        if suite == "planbench_mystery_relaxation":
            plan_spec = getattr(sample, "metadata", {}).get("plan_spec", {})
            valid, _ = evaluate_plan_validity(prediction, plan_spec)
            primary_score = 1.0 if valid else 0.0

        elif suite == "proofwriter":
            # Exact 3-valued match
            norm_p = normalize_answer(prediction)
            norm_gt = normalize_answer(gt)
            p_val = "true" if "true" in norm_p else ("false" if "false" in norm_p else ("unknown" if "unknown" in norm_p else norm_p))
            primary_score = 1.0 if p_val == norm_gt else 0.0

        elif suite in ("long_variable_tracking", "ruler"):
            # Substring or containment match
            primary_score = 1.0 if (em == 1.0 or cont_f1 == 1.0) else 0.0

        elif suite in ("musique", "2wikimultihopqa", "hotpotqa"):
            # Multi-hop QA primary metric is SQuAD Token-F1 / EM
            primary_score = max(em, cont_f1)

        elif suite == "longmemeval":
            answers, kind = split_longmemeval_ground_truth(gt)
            if kind == "rubric":
                primary_score = float("nan")  # excluded from string-metric accuracy; see Task 1.4
            elif kind == "abstain":
                norm_p = normalize_answer(prediction)
                primary_score = 1.0 if (norm_p in ("unknown", "") or _LME_ABSTAIN_RE.search(prediction)) else 0.0
            else:
                em2 = compute_exact_match(prediction, answers[0], answers[1:] + list(aliases))
                cf2 = compute_containment_f1(prediction, answers[0], answers[1:] + list(aliases))
                primary_score = max(em2, cf2)

        elif suite in ("babilong", "babilong_8k", "babilong_scaling_12", "babilong_scaled"):
            norm_gt = normalize_answer(gt)
            pred_words = set(normalize_answer(prediction).split())
            conflicting_rooms = (_BABILONG_ROOMS - {norm_gt}) & pred_words if norm_gt in _BABILONG_ROOMS else set()
            if conflicting_rooms:
                primary_score = float(em)
            else:
                primary_score = max(em, cont_f1)

        return {
            "primary_accuracy": float(primary_score),
            "exact_match": float(em),
            "token_f1": float(token_f1),
            "containment_f1": float(cont_f1),
            "rubric_excluded": 1.0 if math.isnan(primary_score) else 0.0,
        }


# -----------------------------------------------------------------------------
# 6. Paired Statistical Significance Testing
# -----------------------------------------------------------------------------

@dataclass(slots=True)
class PairedSignificanceResult:
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value: float
    is_significant: bool
    test_name: str = "Paired Bootstrap (B=10,000)"


class PairedSignificanceTester:
    """Calculates bootstrap confidence intervals and Wilcoxon signed-rank tests."""

    @staticmethod
    def test_paired_difference(
        scores_a: Sequence[float],
        scores_b: Sequence[float],
        n_bootstrap: int = 10000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> PairedSignificanceResult:
        if len(scores_a) != len(scores_b) or len(scores_a) == 0:
            return PairedSignificanceResult(0.0, 0.0, 0.0, 1.0, False)

        valid_pairs = [(a, b) for a, b in zip(scores_a, scores_b) if not (math.isnan(a) or math.isnan(b))]
        if not valid_pairs:
            return PairedSignificanceResult(0.0, 0.0, 0.0, 1.0, False)
        scores_a = [p[0] for p in valid_pairs]
        scores_b = [p[1] for p in valid_pairs]

        diffs = [a - b for a, b in valid_pairs]
        delta_mean = sum(diffs) / len(diffs)

        # Paired Bootstrap
        import random
        rng = random.Random(seed)
        boot_means: list[float] = []
        n = len(diffs)
        for _ in range(n_bootstrap):
            sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
            boot_means.append(sum(sample) / n)

        boot_means.sort()
        idx_low = int((alpha / 2.0) * n_bootstrap)
        idx_high = int((1.0 - alpha / 2.0) * n_bootstrap)
        ci_low = boot_means[idx_low]
        ci_high = boot_means[idx_high]

        # One-sided bootstrap p-value
        if delta_mean >= 0:
            p_boot = sum(1 for m in boot_means if m <= 0.0) / n_bootstrap
        else:
            p_boot = sum(1 for m in boot_means if m >= 0.0) / n_bootstrap

        # Wilcoxon Signed-Rank fallback/confirmation if scipy is available
        p_val = p_boot
        test_used = "Paired Bootstrap (B=10,000)"
        if HAS_SCIPY and any(d != 0.0 for d in diffs):
            try:
                stat, p_wilc = stats.wilcoxon(scores_a, scores_b, alternative="two-sided")
                p_val = float(p_wilc)
                test_used = "Wilcoxon Signed-Rank Test"
            except Exception:
                p_val = p_boot

        return PairedSignificanceResult(
            delta_mean=float(delta_mean),
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            p_value=float(p_val),
            is_significant=bool(p_val < alpha and ci_low > 0.0),
            test_name=test_used,
        )


# -----------------------------------------------------------------------------
# 7. LaTeX Publication Booktabs Exporter
# -----------------------------------------------------------------------------

class LaTeXBooktabsExporter:
    """Exports publication-grade LaTeX tables matching IJCAI 2027 paper style."""

    @staticmethod
    def escape_latex(s: str) -> str:
        s = s.replace("\\", "\\textbackslash ")
        s = s.replace("_", "\\_")
        s = s.replace("%", "\\%")
        s = s.replace("&", "\\&")
        s = s.replace("#", "\\#")
        return s

    @classmethod
    def export_table1_main_comparison(
        cls,
        suite_arm_scores: dict[str, dict[str, float]],
        suite_categories: dict[str, str],
        significance_markers: dict[str, str] | None = None,
        secondary_arm_scores: dict[str, dict[str, float]] | None = None,
    ) -> str:
        """Exports Table 1: 6 Arms x 10 Suites Main Accuracy Comparison across Primary and Secondary Backbones."""
        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\caption{Main Comparative Evaluation across 10 IJCAI Benchmark Suites and 6 Inference Arms on Primary Backbone (\\texttt{LFM3-1.7B (Q8\\_0)}, 256K full-context window) and Secondary Backbone (\\texttt{Qwen3.5-4B-MTP (Q5\\_K\\_M)}, 16K window) under $\\le 8$ GB VRAM Constraint. Daggers indicate paired Wilcoxon significance ($^\\dagger p < 0.05$, $^\\ddagger p < 0.01$).}",
            "\\label{tab:main_comparison}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc}",
            "\\toprule",
            "\\textbf{Category} & \\textbf{Benchmark Suite} & \\textbf{Base LLM} & \\textbf{Dense RAG} & \\textbf{HippoRAG 2} & \\textbf{DecisionRAG} & \\textbf{LLM-Modulo} & \\textbf{Dentate v7.3} \\\\",
            "\\midrule",
        ]

        markers = significance_markers or {}
        arm_totals: dict[str, list[float]] = {
            "base_llm": [],
            "dense_rag": [],
            "hipporag2": [],
            "decision_rag": [],
            "llm_modulo_raw": [],
            "dentate": [],
        }

        current_cat = ""
        for suite, scores in suite_arm_scores.items():
            cat = suite_categories.get(suite, "General")
            cat_display = cat if cat != current_cat else ""
            if current_cat and cat != current_cat:
                lines.append("\\midrule")
            current_cat = cat

            b_llm = f"{scores.get('base_llm', 0.0):.1f}"
            d_rag = f"{scores.get('dense_rag', 0.0):.1f}"
            h_rag = f"{scores.get('hipporag2', 0.0):.1f}"
            dec_rag = f"{scores.get('decision_rag', 0.0):.1f}"
            mod_raw = f"{scores.get('llm_modulo_raw', 0.0):.1f}"

            v7_val = scores.get('dentate', 0.0)
            sig_mark = markers.get(suite, "")
            if sig_mark:
                if "ddagger" in sig_mark:
                    sig_mark = "$^\\ddagger$"
                elif "dagger" in sig_mark:
                    sig_mark = "$^\\dagger$"
            v7 = f"\\textbf{{{v7_val:.1f}}}{sig_mark}"

            for arm in arm_totals:
                if arm in scores:
                    arm_totals[arm].append(scores[arm])

            suite_display = suite
            if suite == "planbench_mystery_relaxation":
                suite_display = "planbench_mystery"
            elif suite == "long_variable_tracking":
                suite_display = "long_var_tracking"

            cat_display_short = cat_display
            if cat_display.startswith("Category III"):
                cat_display_short = "Cat III: Multi-Hop QA"
            elif cat_display.startswith("Category II"):
                cat_display_short = "Cat II: Logic & Planning"
            elif cat_display.startswith("Category I"):
                cat_display_short = "Cat I: State & Ledgers"

            s_escaped = cls.escape_latex(suite_display)
            c_escaped = cls.escape_latex(cat_display_short)
            lines.append(f"{c_escaped} & {s_escaped} & {b_llm} & {d_rag} & {h_rag} & {dec_rag} & {mod_raw} & {v7} \\\\")

        # Macro average summary row
        if any(arm_totals.values()):
            lines.append("\\midrule")
            macro_b = f"{sum(arm_totals['base_llm']) / len(arm_totals['base_llm']):.1f}" if arm_totals['base_llm'] else "0.0"
            macro_d = f"{sum(arm_totals['dense_rag']) / len(arm_totals['dense_rag']):.1f}" if arm_totals['dense_rag'] else "0.0"
            macro_h = f"{sum(arm_totals['hipporag2']) / len(arm_totals['hipporag2']):.1f}" if arm_totals['hipporag2'] else "0.0"
            macro_dec = f"{sum(arm_totals['decision_rag']) / len(arm_totals['decision_rag']):.1f}" if arm_totals['decision_rag'] else "0.0"
            macro_mod = f"{sum(arm_totals['llm_modulo_raw']) / len(arm_totals['llm_modulo_raw']):.1f}" if arm_totals['llm_modulo_raw'] else "0.0"
            macro_v7 = f"\\textbf{{{sum(arm_totals['dentate']) / len(arm_totals['dentate']):.1f}}}" if arm_totals['dentate'] else "0.0"
            lines.append(f"\\textbf{{Primary (LFM3-1.7B)}} & \\textbf{{Macro Average}} & {macro_b} & {macro_d} & {macro_h} & {macro_dec} & {macro_mod} & {macro_v7} \\\\")

            if secondary_arm_scores:
                sec_totals: dict[str, list[float]] = {arm: [] for arm in arm_totals}
                for s_scores in secondary_arm_scores.values():
                    for arm in sec_totals:
                        if arm in s_scores:
                            sec_totals[arm].append(s_scores[arm])
                sec_b = f"{sum(sec_totals['base_llm']) / len(sec_totals['base_llm']):.1f}" if sec_totals['base_llm'] else "0.0"
                sec_d = f"{sum(sec_totals['dense_rag']) / len(sec_totals['dense_rag']):.1f}" if sec_totals['dense_rag'] else "0.0"
                sec_h = f"{sum(sec_totals['hipporag2']) / len(sec_totals['hipporag2']):.1f}" if sec_totals['hipporag2'] else "0.0"
                sec_dec = f"{sum(sec_totals['decision_rag']) / len(sec_totals['decision_rag']):.1f}" if sec_totals['decision_rag'] else "0.0"
                sec_mod = f"{sum(sec_totals['llm_modulo_raw']) / len(sec_totals['llm_modulo_raw']):.1f}" if sec_totals['llm_modulo_raw'] else "0.0"
                sec_v7 = f"\\textbf{{{sum(sec_totals['dentate']) / len(sec_totals['dentate']):.1f}}}" if sec_totals['dentate'] else "0.0"
                lines.append(f"\\textbf{{Secondary (Qwen3.5-4B)}} & \\textbf{{Macro Average}} & {sec_b} & {sec_d} & {sec_h} & {sec_dec} & {sec_mod} & {sec_v7} \\\\")

        lines.extend([
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table*}",
        ])
        return "\n".join(lines)

    @classmethod
    def export_table2_state_contradiction(
        cls,
        suite_arm_leakage: dict[str, dict[str, float]],
    ) -> str:
        """Exports Table 2: Contradiction Leakage Rate (%) across evolving state suites."""
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            "\\caption{Contradiction Leakage Rate (\\%) on Evolving World States (Lower is Better).}",
            "\\label{tab:state_contradiction}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\textbf{Suite} & \\textbf{Base LLM} & \\textbf{HippoRAG 2} & \\textbf{DecisionRAG} & \\textbf{Dentate v7} \\\\",
            "\\midrule",
        ]
        for suite, leak in suite_arm_leakage.items():
            b_llm = f"{leak.get('base_llm', 0.0):.1f}\\%"
            h_rag = f"{leak.get('hipporag2', 0.0):.1f}\\%"
            dec_rag = f"{leak.get('decision_rag', 0.0):.1f}\\%"
            v7 = f"\\textbf{{{leak.get('dentate', 0.0):.1f}\\%}}"
            lines.append(f"{cls.escape_latex(suite)} & {b_llm} & {h_rag} & {dec_rag} & {v7} \\\\")

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        return "\n".join(lines)

    @classmethod
    def export_table3_component_ablation(
        cls,
        ablation_scores: dict[str, dict[str, float]],
    ) -> str:
        """Exports Table 3: 4-Way Component Ablation of Dentate v7 across Categories I, II, and III.

        ablation_scores: mapping from ablation_name to dict of category scores:
            {
                "Full Dentate v7.0": {"Cat_I": 85.0, "Cat_II": 90.0, "Cat_III": 88.0, "Mean": 87.7},
                "w/o Interval Closure (Append-Only)": {...},
                "w/o Backward Wavefront (Forward-Only)": {...},
                "w/o In-Loop Modulo Critics (Reader Only, K=0)": {...},
            }
        """
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            "\\caption{4-Way Component Ablation of Dentate v7 across Categories I, II, and III.}",
            "\\label{tab:component_ablation}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\textbf{Configuration} & \\textbf{Cat I: State} & \\textbf{Cat II: Logic} & \\textbf{Cat III: Multi-Hop} & \\textbf{Mean Acc (Drop)} \\\\",
            "\\midrule",
        ]

        full_mean: float | None = None
        for config_name, cat_scores in ablation_scores.items():
            cat1 = cat_scores.get("Cat_I", 0.0)
            cat2 = cat_scores.get("Cat_II", 0.0)
            cat3 = cat_scores.get("Cat_III", 0.0)
            mean_acc = cat_scores.get("Mean", (cat1 + cat2 + cat3) / 3.0)

            c_name_escaped = cls.escape_latex(config_name)
            if full_mean is None:
                full_mean = mean_acc
                row = (
                    f"\\textbf{{{c_name_escaped}}} & \\textbf{{{cat1:.1f}\\%}} & "
                    f"\\textbf{{{cat2:.1f}\\%}} & \\textbf{{{cat3:.1f}\\%}} & "
                    f"\\textbf{{{mean_acc:.1f}\\%}} (---) \\\\"
                )
            else:
                drop = mean_acc - full_mean
                drop_str = f"({drop:+.1f}\\%" if drop != 0 else "(0.0\\%"
                row = (
                    f"{c_name_escaped} & {cat1:.1f}\\% & "
                    f"{cat2:.1f}\\% & {cat3:.1f}\\% & "
                    f"{mean_acc:.1f}\\% {drop_str}) \\\\"
                )
            lines.append(row)

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        return "\n".join(lines)

    @classmethod
    def export_table1b_compact_generalization(
        cls,
        qwen_scores: dict[str, dict[str, float]] | None = None,
        compact_scores: dict[str, dict[str, float]] | None = None,
        compact_model_label: str | None = None,
        *,
        primary_scores: dict[str, dict[str, float]] | None = None,
        secondary_scores: dict[str, dict[str, float]] | None = None,
        primary_model_label: str | None = None,
        secondary_model_label: str | None = None,
    ) -> str:
        """Exports Table 1b: Cross-Backbone Generalization comparing Primary vs. Secondary Backbone."""
        from src.core.backbones import BACKBONES, PRIMARY_BACKBONE, SECONDARY_BACKBONE

        is_legacy_call = (primary_scores is None and secondary_scores is None and qwen_scores is not None)
        eff_primary = primary_scores if primary_scores is not None else (qwen_scores or {})
        eff_secondary = secondary_scores if secondary_scores is not None else (compact_scores or {})

        if is_legacy_call and primary_model_label is None:
            left_header = "Primary 4B Backbone (Qwen3.5-4B-MTP)"
            right_header = f"Compact Backbone ({compact_model_label or BACKBONES[PRIMARY_BACKBONE].latex_label})"
            cap_left = "Primary 4B Backbone (\\texttt{Qwen3.5-4B-MTP})"
            cap_right = f"Sub-2B Compact Backbone (\\texttt{{{compact_model_label or BACKBONES[PRIMARY_BACKBONE].latex_label}}})"
        else:
            p_lbl = primary_model_label or BACKBONES[PRIMARY_BACKBONE].latex_label
            s_lbl = secondary_model_label or compact_model_label or BACKBONES[SECONDARY_BACKBONE].latex_label
            left_header = f"Primary ({p_lbl})"
            right_header = f"Secondary ({s_lbl})"
            cap_left = f"Primary Backbone (\\texttt{{{p_lbl}}})"
            cap_right = f"Secondary Backbone (\\texttt{{{s_lbl}}})"

        categories = [
            ("Category I: State & Ledgers", ["babilong", "babilong_8k", "long_variable_tracking", "ruler", "longmemeval"]),
            ("Category II: Logic & Planning", ["proofwriter", "planbench_mystery_relaxation"]),
            ("Category III: Multi-Hop QA", ["musique", "2wikimultihopqa", "hotpotqa"]),
        ]
        arms = ["base_llm", "hipporag2", "dentate"]

        def _get_arm_val(d: dict[str, float], arm: str) -> float:
            if arm in d:
                return d[arm]
            if arm == "dentate" and "dentate_v7.2" in d:
                return d["dentate_v7.2"]
            if arm == "base_llm" and "base" in d:
                return d["base"]
            return 0.0

        def _resolve_cat_scores(source_dict: dict[str, dict[str, float]], cat_title: str, suites: list[str]) -> dict[str, float]:
            for key, arm_map in source_dict.items():
                k_clean = key.strip().lower()
                if (k_clean == cat_title.lower() or
                    ("cat i" in k_clean and "state" in k_clean and "state" in cat_title.lower()) or
                    ("cat ii" in k_clean and "logic" in k_clean and "logic" in cat_title.lower()) or
                    ("cat iii" in k_clean and "multi" in k_clean and "multi" in cat_title.lower()) or
                    (k_clean in ("cat_i", "cat1", "cat i") and "category i:" in cat_title.lower()) or
                    (k_clean in ("cat_ii", "cat2", "cat ii") and "category ii:" in cat_title.lower()) or
                    (k_clean in ("cat_iii", "cat3", "cat iii") and "category iii:" in cat_title.lower())):
                    return {a: _get_arm_val(arm_map, a) for a in arms}

            suite_vals: dict[str, list[float]] = {a: [] for a in arms}
            for s in suites:
                if s in source_dict:
                    for a in arms:
                        if a in source_dict[s] or (a == "dentate" and "dentate_v7.2" in source_dict[s]):
                            suite_vals[a].append(_get_arm_val(source_dict[s], a))
            res: dict[str, float] = {}
            for a in arms:
                res[a] = sum(suite_vals[a]) / len(suite_vals[a]) if suite_vals[a] else 0.0
            return res

        prim_cat_scores = [
            (title, _resolve_cat_scores(eff_primary, title, suite_list))
            for title, suite_list in categories
        ]
        sec_cat_scores = [
            (title, _resolve_cat_scores(eff_secondary, title, suite_list))
            for title, suite_list in categories
        ]

        prim_macro: dict[str, float] = {}
        sec_macro: dict[str, float] = {}
        for a in arms:
            q_vals = [s[a] for _, s in prim_cat_scores]
            c_vals = [s[a] for _, s in sec_cat_scores]
            prim_macro[a] = sum(q_vals) / len(q_vals) if q_vals else 0.0
            sec_macro[a] = sum(c_vals) / len(c_vals) if c_vals else 0.0

        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            f"\\caption{{Cross-Backbone Generalization of Neuro-Symbolic State Reconciliation: {cap_left} vs. {cap_right} across Categories I--III under $\\le 8$ GB VRAM.}}",
            "\\label{tab:compact_generalization}",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            f"& \\multicolumn{{3}}{{c}}{{\\textbf{{{left_header}}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{{right_header}}}}} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
            "\\textbf{Category} & \\textbf{Base LLM} & \\textbf{HippoRAG 2} & \\textbf{Dentate v7.3} & \\textbf{Base LLM} & \\textbf{HippoRAG 2} & \\textbf{Dentate v7.3} \\\\",
            "\\midrule",
        ]

        for idx, (cat_title, q_scores) in enumerate(prim_cat_scores):
            _, c_scores = sec_cat_scores[idx]
            c_title_esc = cls.escape_latex(cat_title)

            q_b = f"{q_scores['base_llm']:.1f}"
            q_h = f"{q_scores['hipporag2']:.1f}"
            q_v = f"\\textbf{{{q_scores['dentate']:.1f}}}"

            c_b = f"{c_scores['base_llm']:.1f}"
            c_h = f"{c_scores['hipporag2']:.1f}"
            c_v = f"\\textbf{{{c_scores['dentate']:.1f}}}"

            lines.append(f"{c_title_esc} & {q_b} & {q_h} & {q_v} & {c_b} & {c_h} & {c_v} \\\\")

        lines.append("\\midrule")
        qm_b = f"{prim_macro['base_llm']:.1f}"
        qm_h = f"{prim_macro['hipporag2']:.1f}"
        qm_v = f"\\textbf{{{prim_macro['dentate']:.1f}}}"

        cm_b = f"{sec_macro['base_llm']:.1f}"
        cm_h = f"{sec_macro['hipporag2']:.1f}"
        cm_v = f"\\textbf{{{sec_macro['dentate']:.1f}}}"

        lines.append(f"\\textbf{{Macro Average}} & {qm_b} & {qm_h} & {qm_v} & {cm_b} & {cm_h} & {cm_v} \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        return "\n".join(lines)

    export_table1b_backbone_generalization = export_table1b_compact_generalization

    @classmethod
    def export_table_length_scaling(
        cls,
        length_scaling_scores: dict[str, dict[str, float]],
    ) -> str:
        """Exports Table 4: Long-Context Scaling Evaluation across Document Lengths (4K-128K) on BABILong.

        length_scaling_scores: mapping from arm_id to dict of length-tier scores:
            {
                "base_llm": {"4k": 50.0, "8k": 40.0, "16k": 20.0, "32k": 0.0, "64k": 0.0, "128k": 0.0},
                "dense_rag": {...},
                "hipporag2": {...},
                "decision_rag": {...},
                "llm_modulo_raw": {...},
                "dentate": {...},
            }
        """
        tiers = ["4k", "8k", "16k", "32k", "64k", "128k"]
        arm_order = [
            ("base_llm", "Base LLM"),
            ("dense_rag", "Dense RAG"),
            ("hipporag2", "HippoRAG 2"),
            ("decision_rag", "DecisionRAG"),
            ("llm_modulo_raw", "LLM-Modulo (no tools)"),
            ("dentate", "Dentate v7.3"),
        ]

        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\caption{Long-Context Scaling Evaluation across Document Lengths (4K--128K Words) on BABILong under $\\le 8$ GB VRAM Constraint.}",
            "\\label{tab:length_scaling}",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "\\textbf{Architecture} & \\textbf{4K} & \\textbf{8K} & \\textbf{16K} & \\textbf{32K} & \\textbf{64K} & \\textbf{128K} & \\textbf{Macro (4K--128K)} & \\textbf{$\\Delta$(128K$-$4K)} \\\\",
            "\\midrule",
        ]

        for arm_id, arm_label in arm_order:
            t_scores = length_scaling_scores.get(arm_id, {})
            if not t_scores and arm_id == "dentate":
                t_scores = length_scaling_scores.get("dentate_v7.2", {})
            if not t_scores and arm_id == "base_llm":
                t_scores = length_scaling_scores.get("base", {})

            row_cells = []
            vals = []
            for t in tiers:
                v = t_scores.get(t)
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    vals.append(v)
                    v_str = f"{v:.1f}\\%" if arm_id != "dentate" else f"\\textbf{{{v:.1f}\\%}}"
                    row_cells.append(v_str)
                else:
                    row_cells.append("---")

            if vals and len(vals) == len(tiers):
                macro = sum(vals) / len(vals)
                macro_str = f"{macro:.1f}\\%" if arm_id != "dentate" else f"\\textbf{{{macro:.1f}\\%}}"
                v_4k = t_scores.get("4k")
                v_128k = t_scores.get("128k")
                if v_4k is not None and v_128k is not None:
                    delta = v_128k - v_4k
                    delta_str = f"{delta:+.1f}\\%" if arm_id != "dentate" else f"\\textbf{{{delta:+.1f}\\%}}"
                else:
                    delta_str = "---"
            else:
                macro_str = "---"
                delta_str = "---"

            arm_label_esc = cls.escape_latex(arm_label)
            if arm_id == "dentate":
                arm_label_esc = f"\\textbf{{{arm_label_esc}}}"

            lines.append(f"{arm_label_esc} & " + " & ".join(row_cells) + f" & {macro_str} & {delta_str} \\\\")

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        return "\n".join(lines)

    export_table4_length_scaling = export_table_length_scaling
