#!/usr/bin/env python
"""plan09 A.11 (E-A11): claim-aware paper checker.

    python scripts/verify_claims_plan09.py [--repo DIR] --claims-json FILE [--report-md FILE] [--main FILE]

The plan08 checker accepted any number that appeared anywhere in the report (README F19).  Here every number the
paper prints must carry an ANCHOR tying it to one report cell, and the checker compares value AND anchor.

Report side: one JSON file (``--claims-json``, default ``output/v9_runs/paper_claims.json``).  A cell is addressed by
a path: dotted keys and list selectors, e.g. ``main.longmemeval.dentate.acc``, ``tables.t4.rows[arm=hybrid].mean``
(``[n]`` = list index, ``[key=value]`` = the dict in a list whose ``key`` equals ``value``; keys must not contain
``.``, ``[`` or ``]``).  A cell is a JSON number stored in the unit the paper prints (percent points for percents).

Paper side (two anchor forms):
  * line anchor: a LaTeX comment ``% claim:<path>[,<path>...]`` on the line.  The k-th checkable number on the line
    (reading order) is bound to the k-th path; the counts must be equal (extra number, missing number, swapped
    numbers and orphan anchors are all errors).
  * macro anchor: ``\\claim{<path>}{<value>}``: the macro argument is the printed number and is bound to ``<path>``.
Checkable numbers are the plan08 ones: decimals, percents, thousands-separated numbers and integers >= 10 (years,
section/table/figure numbers and generated ``p8_*`` / ``p9_*`` tables and TikZ sources excepted); method constants are
NOT exempt: a constant needs an anchor, or the explicit ``\\methodconst{4096}`` macro (value must be in METHOD_CONSTANTS),
or a file whose name contains ``constants`` (\\input constants file).  Known limits: numbers spelled out in words, numbers
in figures/TikZ, and benchmark names spelled in ways the suffix / phrase / result-word rules do not see are not detected.

Match rule: the printed number, at the decimals it is printed with, equals the cell rounded half-up to those decimals;
an explicit sign in the paper must equal the sign of the cell (a paper without a sign matches either).

Open benchmark-name detection: a benchmark-like name (suffix Bench / QA / Eval, or ``<Name> benchmark|dataset|suite``)
that is not in ``KNOWN_BENCHMARKS`` is an error, so a new or misspelled benchmark cannot slip through.

Structural checks of plan08 (forbidden content, files, citations, baselines; with ``--report-md`` also contribution
tags, levers, provenance, suites, hypotheses) are reused from ``verify_claims_plan08``; only the number check is
replaced.  The plan08 checker itself is untouched.  Exit code 0 when the paper passes, 1 with a list of errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify_claims as vc  # noqa: E402
import verify_claims_plan08 as vc8  # noqa: E402

CLAIMS_JSON = Path("output") / "v9_runs" / "paper_claims.json"
claim_matches = vc8.claim_matches  # plan08 extraction, re-exported (unit-tested there)
tolerant = vc8.tolerant

#: Benchmarks the paper may name.  Anything else benchmark-like is flagged (open detection).
KNOWN_BENCHMARKS: tuple[str, ...] = tuple(vc8.KNOWN_BENCHMARKS) + (
    "StructMemEval", "MemoryAgentBench", "bAbI", "Boxes", "LongMemEval", "BABILong", "LongBench",
)
#: Words that look like benchmark names to the suffix rule but are not.
NOT_BENCHMARKS = frozenset(
    {"benchmark", "benchmarks", "benchmarking", "bench", "eval", "evals", "qa", "evaluation", "workbench", "testbench"}
)

ANCHOR_COMMENT_RE = re.compile(r"%\s*claim:\s*([^\s%]+)")
ANCHOR_MACRO_RE = re.compile(r"\\claim\{([^{}]+)\}\{([^{}]*)\}")
#: explicit method-constant macro: ``\\methodconst{4096}``; the value must be in plan08 METHOD_CONSTANTS
CONST_MACRO_RE = re.compile(r"\\methodconst\{([^{}]*)\}")
UNESCAPED_PCT_RE = re.compile(r"(?<!\\)%")
SUFFIX_NAME_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z0-9]*(?:Bench|QA|Eval)[A-Za-z0-9]*)(?![A-Za-z0-9])")
PHRASE_NAME_RES = (
    re.compile(r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)?)\s+(?:benchmark|dataset|suite)\b"),
    re.compile(r"\b(?:benchmark|dataset|suite)s?\s+(?:called|named)\s+([A-Z][A-Za-z0-9-]*)"),
)
PHRASE_STOP = frozenset({"The", "This", "That", "Each", "Our", "Another", "Any", "One", "Every", "A", "An", "Same", "New"})


# --------------------------------------------------------------------------------------------- report cells

def resolve_cell(report: object, path: str) -> object:
    """Resolve ``a.b[2].c`` / ``rows[arm=hybrid].mean`` in a loaded JSON report; ``KeyError`` when absent."""
    cur = report
    for tok in re.findall(r"\[[^\]]*\]|[^.\[\]]+", path):
        if tok.startswith("["):
            sel = tok[1:-1]
            if not isinstance(cur, list):
                raise KeyError(f"{path}: {tok} applied to a non-list")
            if "=" in sel:
                k, v = sel.split("=", 1)
                hits = [e for e in cur if isinstance(e, dict) and str(e.get(k)) == v]
                if len(hits) != 1:
                    raise KeyError(f"{path}: selector {tok} matches {len(hits)} rows")
                cur = hits[0]
            else:
                try:
                    cur = cur[int(sel)]
                except (ValueError, IndexError) as exc:
                    raise KeyError(f"{path}: bad index {tok}") from exc
        else:
            if not isinstance(cur, dict) or tok not in cur:
                raise KeyError(f"{path}: key {tok!r} not found")
            cur = cur[tok]
    return cur


def _decimals(num_text: str) -> int:
    return len(num_text.split(".", 1)[1]) if "." in num_text else 0


def parse_printed(text: str) -> tuple[float, int, int]:
    """Return ``(abs value, decimals, sign)`` of a printed number; sign is -1, +1 or 0 (none)."""
    t = text.strip().strip("$").replace("\\%", "").replace("%", "").replace("{,}", ",").replace("\\,", "").strip()
    sign = 0
    if t[:1] in ("-", "\u2212"):
        sign, t = -1, t[1:]
    elif t[:1] == "+":
        sign, t = 1, t[1:]
    t = t.replace(",", "").strip()
    if "e" in t.lower():
        d = Decimal(t)
        return float(d), max(0, -d.as_tuple().exponent), sign
    return float(t), _decimals(t), sign


def values_match(printed_abs: float, decimals: int, sign: int, cell: float) -> bool:
    q = Decimal(1).scaleb(-decimals)
    rounded = Decimal(repr(abs(cell))).quantize(q, rounding=ROUND_HALF_UP)
    if rounded != Decimal(repr(printed_abs)).quantize(q, rounding=ROUND_HALF_UP):
        return False
    if sign and cell != 0 and (cell < 0) != (sign < 0):
        return False
    return True


# --------------------------------------------------------------------------------------------- paper numbers

def _clean_code(line: str) -> str:
    """The plan08 ``claim_matches`` pre-processing, applied to one comment-free line."""
    t = vc.strip_latex(line)
    for extra in vc8.EXTRA_NAME_STRIP:
        t = t.replace(extra, "")
    t = t.replace("\\%", "%").replace("\\,", "").replace("{,}", ",")
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:url|href)\{[^}]*\}", "", t)
    return re.sub(r"arXiv[: ]\s*\d{4}\.\d{4,5}(?:v\d+)?", "", t)


NUM_RE = re.compile(
    r"(?<![\w.\\])"
    r"(?P<core>\d{1,3}(?:,\d{3})+(?!\d)|\d*\.?\d+[eE][+-]?\d+|\d*\.\d+|\d+)(?!\.\d)"
    r"(?P<suf>\s*%|[A-Za-z]{1,4})?(?![A-Za-z0-9])"
)
COMMA_DECIMAL_RE = re.compile(r"(?<![\w.,\\])\d+,\d{1,2}(?![\d,])")
#: a following word that makes a 1900-2100 integer a quantity (n=2000, 2048 tokens), not a year
UNIT_WORD_RE = re.compile(r"\s*(?:tokens?|samples?|items?|docs?|documents?|words?|chars?|characters?|questions?|queries|rows?|"
                          r"examples?|steps?|facts?|edges?|nodes?|passages?|sentences?|runs?|seeds?|k\b|K\b)")
SINGLE_DIGIT_UNITS = frozenset({"x", "pp", "ms"})


def numbers_in_order(code: str) -> list[tuple[str, str, str]]:
    """``(kind, printed token incl. sign, context)`` for every checkable number, in reading order.

    Beyond plan08: unit-suffixed numbers (12.5pp, 1.65x, 52.3ms, 1.5M, 12th), no-leading-zero decimals (.777),
    scientific notation (1e3), integers of any length, quantity-like years (n=2000, 2048 tokens), sentence-final
    decimals; a decimal comma (52,3) is reported with kind ``commadec`` (an error: write 52.3).
    """
    t = _clean_code(code)
    found: list[tuple[int, int, str, str]] = []  # (start, end, kind, token)
    for m in NUM_RE.finditer(t):
        core, suf = m.group("core"), (m.group("suf") or "")
        start, end = m.start("core"), m.end("core")
        if "e" in core.lower():
            kind = "sci"
        elif "." in core:
            kind = "decimals"
        elif "," in core:
            kind = "big"
        else:
            kind = "integers"
        if suf.strip() == "%":
            kind = "percents" if kind == "integers" else kind
        elif kind == "integers":
            digits = len(core)
            if suf and digits == 1 and suf not in SINGLE_DIGIT_UNITS:
                continue
            if digits < 2 and not suf:
                continue
            if t[max(0, start - 1): start] == "," or re.search(r"\w-$", t[max(0, start - 2): start]):
                continue
            if vc8.INT_CONTEXT_PREFIX.search(t[max(0, start - 14): start]):
                continue
            v = int(core)
            if 1900 <= v <= 2100 and not suf:
                quantity = re.search(r"=\s*$", t[max(0, start - 4): start]) or UNIT_WORD_RE.match(t, end)
                if not quantity:
                    continue
        found.append((start, end, kind, core))
    for m in COMMA_DECIMAL_RE.finditer(t):
        found.append((m.start(), m.end(), "commadec", m.group(0)))
    found.sort(key=lambda f: (f[0], -f[1]))  # at one start the longer match wins (52,3 beats 52)
    out: list[tuple[str, str, str]] = []
    last_end = -1
    for start, end, kind, tok in found:
        if start < last_end:
            continue
        last_end = end
        prev = t[start - 1] if start else ""
        before = t[start - 2] if start > 1 else ""
        sign = prev if prev and prev in "-\u2212+" and (not before or (not before.isalnum() and before not in "-\u2212")) else ""
        ctx = re.sub(r"\s+", " ", t[max(0, start - 28): end + 28]).strip()
        out.append((kind, sign + tok, ctx))
    return out


def extract_claims(text: str) -> list[dict]:
    """Per line: its anchored numbers and anchors.  Lines before ``\\begin{document}`` and dead blocks are skipped."""
    text = vc8.remove_dead_blocks(text)
    lines = text.split("\n")
    start = next((i + 1 for i, ln in enumerate(lines) if "\\begin{document}" in ln), 0)
    rows: list[dict] = []
    for i in range(start, len(lines)):
        raw = lines[i]
        m = UNESCAPED_PCT_RE.search(raw)
        code, comment = (raw[: m.start()], raw[m.start():]) if m else (raw, "")
        macros = [(mm.group(1).strip(), mm.group(2)) for mm in ANCHOR_MACRO_RE.finditer(code)]
        code = ANCHOR_MACRO_RE.sub(" ", code)
        const_errors: list[str] = []
        for cm in CONST_MACRO_RE.finditer(code):
            try:
                ok = round(float(cm.group(1).replace(",", "").replace("{,}", "")), 6) in vc.METHOD_CONSTANTS
            except ValueError:
                ok = False
            if not ok:
                const_errors.append(cm.group(1))
        code = CONST_MACRO_RE.sub(" ", code)
        anchors: list[str] = []
        for am in ANCHOR_COMMENT_RE.finditer(comment):
            anchors += [a for a in am.group(1).split(",") if a]
        nums = numbers_in_order(code)
        if nums or anchors or macros or const_errors:
            rows.append({"line": i + 1, "numbers": nums, "anchors": anchors, "macros": macros, "const_errors": const_errors})
    return rows


# --------------------------------------------------------------------------------------------- checks

def _cell_value(report: object, path: str) -> tuple[float | None, str | None]:
    try:
        v = resolve_cell(report, path)
    except KeyError as exc:
        return None, f"anchor {path!r} is not a report cell ({exc.args[0]})"
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None, f"anchor {path!r} is not a numeric report cell"
    return float(v), None


def _num_value(tok: str) -> float:
    return round(float(tok.lstrip("+-−").replace(",", "")), 6)


def check_claim_numbers(texts: dict[str, str], report: object, repo: Path = REPO) -> list[str]:
    old = vc8.plan07_numbers(repo)
    errors: list[str] = []
    for name, text in texts.items():
        if vc8.is_generated(name) or Path(name).name.startswith("p9_") or "constants" in Path(name).name:
            continue  # generated tables and an explicit constants file are exempt (documented limit)
        for row in extract_claims(text):
            ln = row["line"]
            where = f"{name}: line {ln}"
            for bad in row["const_errors"]:
                errors.append(f"{where}: \\methodconst{{{bad}}} is not a known method constant")
            for kind, tok, cx in row["numbers"]:
                if kind == "commadec":
                    errors.append(f"{name}: number {tok} (decimal comma) is unparseable, write it with a decimal point (line {ln})")
            row["numbers"] = [n for n in row["numbers"] if n[0] != "commadec"]
            for path, printed in row["macros"]:
                cell, err = _cell_value(report, path)
                if err:
                    errors.append(f"{where}: {err}")
                    continue
                try:
                    p_abs, dec, sign = parse_printed(printed)
                except ValueError:
                    errors.append(f"{where}: \\claim{{{path}}} argument {printed!r} is not a number")
                    continue
                if not values_match(p_abs, dec, sign, cell):
                    errors.append(f"{where}: number {printed} differs from claim {path} = {cell:g}")
            nums, anchors = row["numbers"], row["anchors"]
            if not nums and anchors:
                errors.append(f"{where}: orphan anchor(s) {anchors} but no checkable number on the line")
                continue
            if not anchors:
                seen: set[str] = set()
                for kind, tok, cx in nums:
                    if tok in seen:
                        continue
                    seen.add(tok)
                    errors.append(f"{name}: number {tok} ({kind}) has no claim anchor (line {ln}): ...{cx}...")
                continue
            if len(nums) != len(anchors):  # every checkable number is bound; there is no constants exemption outside \\methodconst
                errors.append(
                    f"{where}: {len(nums)} checkable number(s) {[n[1] for n in nums]} but {len(anchors)} anchor(s) {anchors}"
                )
                continue
            for (kind, tok, cx), path in zip(nums, anchors):
                cell, err = _cell_value(report, path)
                if err:
                    errors.append(f"{where}: {err}")
                    continue
                p_abs, dec, sign = parse_printed(tok)
                if not values_match(p_abs, dec, sign, cell):
                    tag = "stale plan07 number" if round(p_abs, 6) in old else "number"
                    errors.append(f"{name}: {tag} {tok} ({kind}) differs from claim {path} = {cell:g} (line {ln}): ...{cx}...")
    return errors


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-\\{}]", "", s).lower()


def _is_known_benchmark(token: str) -> bool:
    n = _norm(token)
    # exact name, optionally with a version / split suffix (LongBench v2, LongMemEval_S, ...) - never a longer name
    return any(re.fullmatch(re.escape(_norm(k)) + r"(?:v\d+)?s?", n) for k in KNOWN_BENCHMARKS)


RESULT_WORD_RE = re.compile(r"\b(?:win|wins|won|beats?|accuracy|accuracies|scores?|F1|EM|recall|exact[- ]match|points|pp)\b|%")
ON_NAME_RE = re.compile(r"(?<![A-Za-z])[Oo]n\s+(?:the\s+)?([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9+]+)*\+?)")
COMPOUND_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+(?:-[A-Za-z0-9+]+)*\+?|[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\+?)(?![A-Za-z0-9])"
)
#: methods, baselines, models and tools the paper names that are not benchmarks
NOT_BENCH_NAMES = frozenset(_n.lower().replace("-", "") for _n in (
    "Dentate", "HippoRAG", "Graphiti", "LLM-Modulo", "GLiNER", "GLiNER-Relex", "Hybrid", "Dense", "Base", "Zep", "LFM3",
    "Qwen", "FalkorDB", "LlamaIndex", "LangChain", "Kaggle", "LaTeX", "TikZ", "Small-Reader", "Reader", "Readers",
    "Stream", "Module", "LMStudio", "LM-Studio", "GitHub", "OpenAI", "Gemini", "Wiki", "Wikipedia",
))


def _result_adjacent(t: str, start: int, end: int, window: int = 40) -> bool:
    return bool(RESULT_WORD_RE.search(t[max(0, start - window): start] + " " + t[end: end + window]))


def check_benchmark_names(texts: dict[str, str]) -> list[str]:
    """Open detection: benchmark-like names that are not in ``KNOWN_BENCHMARKS``."""
    errors: list[str] = []
    for name, text in texts.items():
        if vc8.is_generated(name):
            continue
        t = vc8.strip_comments(text)
        t = t.split("\\begin{document}", 1)[-1]
        t = re.sub(r"\\(?:cite[a-z]*|ref|label|input|includegraphics|url|href|bibliography\w*)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", t)
        t = re.sub(r"\\(?:texttt|textsc|emph|textit|textbf|text)\{([^}]*)\}", r"\1", t)
        t = t.replace("\\_", "_").replace("~", " ")
        t = re.sub(r"\s+", " ", t)
        seen: set[str] = set()
        cands: list[str] = [m.group(1) for m in SUFFIX_NAME_RE.finditer(t)]
        for rx in PHRASE_NAME_RES:
            cands += [m.group(1) for m in rx.finditer(t) if m.group(1) not in PHRASE_STOP]
        for tok in cands:
            if tok in seen or tok.lower() in NOT_BENCHMARKS or _is_known_benchmark(tok):
                continue
            if tok.islower():
                continue  # plain lower-case word
            seen.add(tok)
            errors.append(f"{name}: unknown benchmark name {tok!r} (not in KNOWN_BENCHMARKS; add it deliberately or fix the spelling)")
    return errors


def check_result_adjacent_names(texts: dict[str, str]) -> list[str]:
    """Names next to result words (win, accuracy, score, %): ``On <Name>`` and CamelCase / hyphenated tokens."""
    errors: list[str] = []
    for name, text in texts.items():
        if vc8.is_generated(name):
            continue
        t = vc8.strip_comments(text).split("\\begin{document}", 1)[-1]
        t = re.sub(r"\\(?:cite[a-z]*|ref|label|input|includegraphics|url|href|bibliography\w*)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", t)
        t = re.sub(r"\\(?:texttt|textsc|emph|textit|textbf|text)\{([^}]*)\}", r"\1", t)
        t = t.replace("\\_", "_").replace("\\%", "%").replace("~", " ")
        t = re.sub(r"\s+", " ", t)
        for t_name in tuple(vc.NAME_STRIP) + tuple(vc8.EXTRA_NAME_STRIP):
            t = t.replace(t_name, " ")
        seen: set[str] = set()
        for rx in (ON_NAME_RE, COMPOUND_NAME_RE):
            for m in rx.finditer(t):
                tok = m.group(1)
                norm = _norm(tok)
                if tok in seen or norm in NOT_BENCH_NAMES or _is_known_benchmark(tok) or norm.rstrip("s") in NOT_BENCH_NAMES:
                    continue
                if tok in PHRASE_STOP or not _result_adjacent(t, m.start(1), m.end(1)):
                    continue
                seen.add(tok)
                errors.append(f"{name}: unknown benchmark name {tok!r} next to a result word (not in KNOWN_BENCHMARKS)")
    return errors


def run_checks(
    repo: Path = REPO,
    claims_json: Path | None = None,
    main_path: Path | None = None,
    report_md: Path | None = None,
) -> dict:
    claims_json = claims_json or (repo / CLAIMS_JSON)
    main_path = main_path or (repo / "paper" / "main.tex")
    if not claims_json.exists():
        return {"passed": False, "errors": [f"{claims_json} missing (the report-cell JSON the anchors point into)"]}
    if not main_path.exists():
        return {"passed": False, "errors": [f"{main_path} missing"]}
    try:
        report_cells = json.loads(claims_json.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"passed": False, "errors": [f"{claims_json} is not valid JSON: {exc}"]}
    texts = vc8.paper_files(repo, main_path)
    main_name = next((k for k in texts if k.endswith(main_path.name)), str(main_path))
    paper_dir = main_path.parent

    errors: list[str] = []
    errors += vc8.check_forbidden(texts)
    if report_md is not None:
        if not report_md.exists():
            errors.append(f"{report_md} missing")
        else:
            md = report_md.read_text(encoding="utf-8")
            errors += vc8.check_contributions(texts[main_name], main_name, md)
            errors += vc8.check_levers(texts[main_name], main_name)
            errors += vc8.check_benchmarks(texts, md)
            errors += vc8.check_suites(texts, md)
            errors += vc8.check_hypotheses_and_predictions(texts, md, repo, main_path)
    errors += vc8.check_baselines(texts, repo)
    errors += vc8.check_files(texts, paper_dir)
    cit_text = "\n".join(
        t for name, t in texts.items() if Path(name).name == main_path.name or Path(name).name.startswith("supp")
    )
    errors += vc8.check_citations(cit_text, paper_dir)
    errors += check_benchmark_names(texts)
    errors += check_result_adjacent_names(texts)
    errors += check_claim_numbers(texts, report_cells, repo)
    return {"passed": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan09 claim-aware paper check")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--claims-json", default=None)
    ap.add_argument("--report-md", default=None, help="markdown report for the plan08 structural checks (optional)")
    ap.add_argument("--main", default=None)
    ap.add_argument("--max-errors", type=int, default=0)
    args = ap.parse_args(argv)
    res = run_checks(
        Path(args.repo),
        Path(args.claims_json) if args.claims_json else None,
        Path(args.main) if args.main else None,
        Path(args.report_md) if args.report_md else None,
    )
    if res["passed"]:
        print("verify_claims_plan09: PASSED")
        return 0
    errs = res["errors"]
    print(f"verify_claims_plan09: FAILED ({len(errs)} problems)")
    for e in (errs[: args.max_errors] if args.max_errors else errs):
        print("  -", e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
