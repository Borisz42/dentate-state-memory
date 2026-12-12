#!/usr/bin/env python
"""plan08 S8 (EXP-48): automated claim and consistency check of the plan08 paper against ``output/v8_runs/final_report_EXP-47.md``.

    python scripts/verify_claims_plan08.py [--repo DIR] [--report FILE] [--main FILE] [--max-errors N]

Exit code 0 when the paper passes, 1 with a list of errors otherwise. Reuses ``verify_claims.py`` (``strip_latex``,
``report_numbers``, ``METHOD_CONSTANTS``, ``check_forbidden``, ``check_citations``) and ``verify_claims_plan07.py`` patterns.

Checks:
1. Numbers: every decimal, percentage, thousands-separated number and integer >= 10 in ``paper/main.tex``,
   ``paper/supplement.tex`` and non-generated input tables must appear in the report (generated ``paper/tables/p8_*.tex``
   are exempt). Numbers present only in the plan07 report (``output/v7_runs/final_report_EXP-40.md``) are flagged as
   stale plan07 numbers. Signed numbers (``$-9.1$``, ``−9.1``, ``+9.1``) match the report sign-insensitively.
2. Contribution tags: every ``\\item`` of the introduction's contribution list and every abstract sentence naming a
   contribution must carry ``%claim{letter}{H8.x,...}``; every cited hypothesis must have verdict HOLDS or PARTIAL in
   report section 12; abstract tags may only cite contribution letters validly tagged in the contribution list.
3. Levers: every adopted lever matches at least one regex in the Module method sections; no rejected lever matches in
   the Module method sections.
4. Forbidden content: plan07 forbidden list plus ``ASP Horn Logic``, ``VERIFIED SYMBOLIC DERIVATION``, ``pilot``, and
   Claude model names (``Claude``, ``Sonnet``, ``Haiku``, ``Opus``).
5. Benchmarks & suites: every benchmark named in the paper matches a row of the report's provenance table (section 17);
   every suite of the report's suite map appears in the paper.
6. Baselines: every baseline named in the paper has a spec file in ``docs/baselines/`` (including ``graphiti.md``);
   unspecced dropped arms may only appear in sentences saying they were dropped; paper points to ``docs/baselines``.
7. Hypotheses & predictions complete: every H8.1-H8.14 appears in the paper with its outcome word near its id;
   ``p8_predictions.tex`` and ``p8_hypotheses.tex`` are ``\\input`` in main or supplement; ``p8_predictions.tex`` row
   count equals report section 11's table row count.
8. Files & citations: every ``\\input`` and ``\\includegraphics`` target exists; every citation key has a verified row
   in ``paper/citation_check.md``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import verify_claims as vc  # noqa: E402  (plan06 rules, reused)

REPORT = REPO / "output" / "v8_runs" / "final_report_EXP-47.md"
PLAN07_REPORT_NAMES = ("final_report_EXP-40.md",)

CONTRIBUTIONS: dict[str, str] = {
    "A": "LLM-free temporal memory maintenance",
    "B": "derived state before decoding",
    "C": "small-Reader equal-budget evidence",
}
VALID_CONTRIBUTION_VERDICTS = frozenset({"HOLDS", "PARTIAL"})

ADOPTED_LEVERS: dict[str, list[str]] = {
    "RB2": [r"time-scoped"],
    "P8-K": [r"precedence"],
    "P8-C": [r"deduction"],
    "P8-M4": [r"list[- ]answer"],
    "T1": [r"LLM-free routing", r"wavefront"],
}
REJECTED_LEVERS: dict[str, list[str]] = {
    "I1-I8": [r"induced (relation )?labels?"],
    "RB1": [r"bi-temporal", r"bitemporal"],
    "RB6": [r"container move"],
    "U1": [r"content-aware chunk"],
    "§2d": [r"sufficiency gate"],
    "QP": [r"question pars"],
    "RB4": [r"fact-density"],
    "RB5": [r"co-occurrence edge"],
    "U2": [r"sparsity fallback"],
    "U4": [r"incremental re-ingest"],
    "I5/I6": [r"snapping", r"inferred update polic"],
    "S1-H": [r"S1-H"],
    "P8-M7": [r"P8-M7"],
}

#: suite id -> regexes of which at least one must occur in the paper. Kept in sync with export_paper_results_plan08.SUITE_MAP.
SUITE_PATTERNS: dict[str, tuple[str, ...]] = {
    "ruler_niah_multikey_3": (r"NIAH", r"multi-?key", r"niah_multikey"),
    "babilong_qa1": (r"\bqa\s?1\b", r"single supporting fact"),
    "babilong_qa2": (r"\bqa\s?2\b", r"two supporting facts"),
    "babilong_qa3": (r"\bqa\s?3\b", r"three supporting facts"),
    "ruler_vt": (r"variable tracking", r"\bVT\b", r"variable[- ]chain"),
    "musique_corpus": (r"MuSiQue",),
    "2wikimultihopqa_corpus": (r"2Wiki",),
    "hotpotqa_corpus": (r"HotpotQA",),
    "babilong_qa15": (r"\bqa\s?15\b", r"basic deduction"),
    "babilong_qa16": (r"\bqa\s?16\b", r"basic induction"),
    "planbench_blocksworld_t1": (r"PlanBench",),
    "planbench_mystery_blocksworld_t1": (r"Mystery",),
    "longmemeval_s": (r"LongMemEval",),
    "ruler_fwe": (r"\bFWE\b", r"frequent[- ]words?"),
    "narrativeqa": (r"NarrativeQA",),
    "longbench_v2": (r"LongBench",),
    "babilong_qa1_scaling": (r"\b1\s?M\b", r"scaling", r"1,048,576"),
}
KNOWN_BENCHMARKS: dict[str, str] = {
    "RULER": "ruler", "BABILong": "babilong", "MuSiQue": "musique", "2WikiMultihopQA": "2wikimultihopqa", "2Wiki": "2wikimultihopqa",
    "HotpotQA": "hotpotqa", "PlanBench": "planbench", "LongMemEval": "longmemeval", "NarrativeQA": "narrativeqa",
    "LongBench": "longbench", "InfiniteBench": "infinitebench", "ProofWriter": "proofwriter", "LoCoMo": "locomo", "HELMET": "helmet",
    "LV-Eval": "lv-eval", "NoCha": "nocha", "SQuAD": "squad", "Pointer-Chain": "pointer-chain",
}
REFERENCED_ONLY = ("HELMET",)
#: baseline mention (regex) -> spec file stem in docs/baselines
BASELINE_SPECS: dict[str, str] = {
    r"Base LLM|\bBase \(|Base \+ critics": "base_llm",
    r"\bDense\b": "dense_rag",
    r"Hybrid": "hybrid_rag",
    r"HippoRAG": "hipporag2",
    r"LLM-Modulo|LLM Modulo": "llm_modulo",
    r"\bGraphiti\b": "graphiti",
}
#: arms without a spec file (dropped); naming one is allowed only in a sentence that says it was dropped
UNSPECCED_ARMS = (r"DecisionRAG", r"\bDecR\b", r"RAPTOR")
DROPPED_WORDS = re.compile(r"dropp|omit|left out|leave|not (?:used|included|run)|no longer|excluded|removed", re.I)

PLAN06_HEADLINE = (r"effective context extension", r"effective[- ]context")
LEGACY_SIGNIFICANCE = (r"\\dagger", r"\\ddagger", r"\\textdagger")
PLAN08_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"ASP\s+Horn\s+Logic", "legacy term 'ASP Horn Logic' (rename to forward-chaining fixpoint)"),
    (r"VERIFIED\s+SYMBOLIC\s+DERIVATION", "legacy marker 'VERIFIED SYMBOLIC DERIVATION'"),
    (r"\bpilot\b", "forbidden 'pilot' label (plan08 results are full-run)"),
    (r"\b(?:Claude|Sonnet|Haiku|Opus)\b", "forbidden Claude model name (judges are Gemini; Claude is never benchmarked)"),
)
CLAIM_TAG_RE = re.compile(r"%claim\{([^}]*)\}\{([^}]*)\}")
ABSTRACT_CONTRIB_NAME_RE = re.compile(
    r"\bcontributions?\b|\bcontribute[sd]?\b|LLM-free temporal memory|derived state before decoding|small[- ]Reader equal[- ]budget",
    re.I,
)
ITEM_LABEL_RE = re.compile(r"\s*\[\s*(?:\\textbf\{)?\s*([A-Za-z])\s*\.?\s*\}?\s*\]")
TABLE_INPUT_RE = re.compile(r"\\input\{([^}]*)\}")
GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}")
INT_CONTEXT_PREFIX = re.compile(
    r"(?:Section|Sec\.|Table|Figure|Fig\.|Appendix|Eq\.|Equation|§|\bL|\bR|\bW|\bH|\bqa|\bp\.|pp\.|\bk=|\bB\s?=\s?)\s*$",
    re.I,
)
EXTRA_NAME_STRIP = ("Qwen3.5-9B", "Qwen3-Embedding-0.6B", "GLiNER-Relex", "Apache-2.0")


# --------------------------------------------------------------------------------------------- helpers

def remove_dead_blocks(text: str) -> str:
    """Drop ``\\iffalse ... \\fi`` and ``\\begin{comment} ... \\end{comment}`` blocks (LaTeX never typesets them)."""
    text = re.sub(r"\\iffalse\b.*?\\fi\b", "", text, flags=re.S)
    return re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", text, flags=re.S)


def strip_comments(text: str) -> str:
    return remove_dead_blocks(re.sub(r"(?<!\\)%.*", "", text))


def strip_non_claim_comments(text: str) -> str:
    """Strip LaTeX comments except ``%claim{...}{...}`` tags, and dead ``\\iffalse`` / ``comment`` blocks."""
    return remove_dead_blocks(re.sub(r"(?<!\\)%(?!claim\{).*", "", text))


def tolerant(pattern: str) -> str:
    """Make a literal-words regex tolerant to whitespace, ``~`` and hyphen variants (outside character classes).

    A space becomes ``[\\s~-]+``; a hyphen between alphanumerics becomes ``[\\s~-]*`` (so ``bi-temporal`` also matches
    ``bitemporal`` and ``bi temporal``); ``\\s+`` becomes ``[\\s~]+``.
    """
    out: list[str] = []
    in_class = False
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            if not in_class and pattern[i + 1] == "s" and pattern[i + 2: i + 3] == "+":
                out.append(r"[\s~]+")
                i += 3
                continue
            out.append(pattern[i: i + 2])
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            out.append(ch)
        elif ch == "[":
            in_class = True
            out.append(ch)
        elif ch == " ":
            out.append(r"[\s~-]+")
        elif ch == "-" and 0 < i < len(pattern) - 1 and pattern[i - 1].isalnum() and pattern[i + 1].isalnum():
            out.append(r"[\s~-]*")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def paper_files(repo: Path, main: Path) -> dict[str, str]:
    """Return ``relative_path -> text`` for main.tex, supplement files, and every ``\\input`` table file."""
    texts: dict[str, str] = {}
    paper_dir = main.parent
    mains = [main] + sorted(p for p in paper_dir.glob("supp*.tex") if p != main)
    for m in mains:
        if m.exists():
            texts[str(m.resolve().relative_to(repo.resolve())).replace("\\", "/")] = remove_dead_blocks(m.read_text(encoding="utf-8"))
    for text in list(texts.values()):
        for ref in TABLE_INPUT_RE.findall(strip_comments(text)):
            p = paper_dir / (ref if ref.endswith(".tex") else ref + ".tex")
            key = str(p.resolve().relative_to(repo.resolve())).replace("\\", "/") if p.exists() else None
            if key and key not in texts:
                texts[key] = remove_dead_blocks(p.read_text(encoding="utf-8"))
    return texts


def is_generated(name: str) -> bool:
    """Generated p8 tables, and TikZ figure sources (their numbers are drawing coordinates, not results)."""
    n = Path(name).name
    return n.startswith("p8_") or n.endswith("_tikz.tex")


def report_numbers(text: str) -> set[float]:
    """Numeric tokens plus thousands-separated integers read as one number (e.g. ``262,144`` -> 262144)."""
    out = set(vc.report_numbers(text))
    for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?![\d])", text):
        out.add(round(float(m.group(1).replace(",", "")), 6))
    return out


def plan07_numbers(repo: Path) -> set[float]:
    for n in PLAN07_REPORT_NAMES:
        p = repo / "output" / "v7_runs" / n
        if p.exists():
            return report_numbers(p.read_text(encoding="utf-8"))
    return set()


def claim_matches(text: str) -> list[tuple[str, str, str]]:
    """Return ``(kind, number_str, context)`` for every checkable number in a LaTeX text."""
    t = vc.strip_latex(text)
    for extra in EXTRA_NAME_STRIP:
        t = t.replace(extra, "")
    t = remove_dead_blocks(t)
    t = t.replace("\\%", "%").replace("\\,", "").replace("{,}", ",")
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    t = re.sub(r"\\url\{[^}]*\}", "", t)
    t = re.sub(r"\\href\{[^}]*\}", "", t)
    t = re.sub(r"arXiv[: ]\s*\d{4}\.\d{4,5}(?:v\d+)?", "", t)
    out: list[tuple[str, str, str]] = []

    def ctx(m: re.Match) -> str:
        return re.sub(r"\s+", " ", t[max(0, m.start() - 28): m.end() + 28]).strip()

    for m in re.finditer(r"(?<![\w.\\])(\d+\.\d+)(?![\w.])", t):
        out.append(("decimals", m.group(1), ctx(m)))
    for m in re.finditer(r"(?<![\w.])(\d+)\s*%", t):
        out.append(("percents", m.group(1), ctx(m)))
    for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?![\d])", t):
        out.append(("big", m.group(1).replace(",", ""), ctx(m)))
    for m in re.finditer(r"(?<![\w.,\\])(?<!\w-)(\d{2,7})(?![\w%]|[.,]\d)", t):
        v = int(m.group(1))
        if 1900 <= v <= 2100:
            continue
        if INT_CONTEXT_PREFIX.search(t[max(0, m.start() - 14): m.start()]):
            continue
        if re.match(r"\s*%", t[m.end(): m.end() + 3]):
            continue
        out.append(("integers", m.group(1), ctx(m)))
    return out


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", re.sub(r"\s+", " ", text)) if s]


def section_text(report: str, section_num: int) -> str:
    """Extract the markdown body of ``## <section_num>. ...`` up to the next top-level ``## `` heading."""
    lines: list[str] = []
    in_sec = False
    pat_start = re.compile(rf"^##\s+{section_num}(?:\.|\b)")
    for line in report.splitlines():
        if not in_sec:
            if pat_start.match(line):
                in_sec = True
            continue
        if line.startswith("## "):
            break
        lines.append(line)
    return "\n".join(lines)


def _extract_balanced_braces(text: str, open_idx: int) -> tuple[str, int]:
    """Given ``open_idx`` at ``{``, return ``(inner_text, close_idx)`` handling nested braces."""
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1: i], i
    return text[open_idx + 1:], len(text) - 1


def latex_sections(main_text: str) -> list[tuple[str, str]]:
    """Return ``[(section_title, section_text_including_header), ...]`` from comment-stripped LaTeX."""
    code = strip_comments(main_text)
    headers: list[tuple[int, str]] = []
    for m in re.finditer(r"\\section\*?\s*\{", code):
        title, _ = _extract_balanced_braces(code, m.end() - 1)
        headers.append((m.start(), title))
    out: list[tuple[str, str]] = []
    for idx, (start, title) in enumerate(headers):
        end = headers[idx + 1][0] if idx + 1 < len(headers) else len(code)
        for stopper in (r"\clearpage", r"\end{document}", r"\bibliographystyle"):
            pos = code.find(stopper, start, end)
            if pos != -1:
                end = min(end, pos)
        out.append((title, code[start:end]))
    return out


# --------------------------------------------------------------------------------------------- parsers

VERDICT_VOCAB = ("HOLDS", "FAILS", "PARTIAL", "INCONCLUSIVE", "NOT TESTED")


def has_section(report: str, section_num: int) -> bool:
    return any(re.match(rf"^##\s+{section_num}(?:\.|\b)", line) for line in report.splitlines())


def hypothesis_verdicts(report: str) -> dict[str, str]:
    """Parse the report's ``## 12.`` section table into ``{H8.x: VERDICT}`` (upper-case). Empty if the heading is absent."""
    out: dict[str, str] = {}
    for line in section_text(report, 12).splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"H8\.\d+", cells[0]):
            out[cells[0]] = re.sub(r"\s+", " ", cells[-1].strip().strip("*`").strip()).upper()
    return out


def hypothesis_report_errors(report: str) -> list[str]:
    """Fail-closed report checks: section 12 present, parsed rows non-empty, every verdict in the 5-word vocabulary."""
    if not has_section(report, 12):
        return ["report has no '## 12.' hypotheses section heading"]
    verdicts = hypothesis_verdicts(report)
    if not verdicts:
        return ["report section 12 has no hypothesis table rows"]
    return [
        f"report section 12: {hid} has verdict {v!r}, not one of {', '.join(VERDICT_VOCAB)}"
        for hid, v in verdicts.items()
        if v not in VERDICT_VOCAB
    ]


def provenance_names(report: str) -> list[str]:
    """Parse benchmark names from section 17 (both ``## 17.`` table and ``### Benchmark names in provenance``)."""
    names: list[str] = []
    sec17 = section_text(report, 17)
    # 1. Section 17 main provenance table: | Row | Benchmark | Data | ...
    in_main_tbl = False
    for line in sec17.splitlines():
        s = line.strip()
        if s.startswith("### "):
            break
        if s.startswith("| Row | Benchmark"):
            in_main_tbl = True
            continue
        if in_main_tbl:
            if not s.startswith("|"):
                if names:
                    break
                continue
            if re.match(r"^\|\s*:?-{2,}", s):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) >= 2 and cells[1]:
                names.append(cells[1])
    # 2. ### Benchmark names in provenance: | name | data set | source |
    sect = False
    for line in report.splitlines():
        if line.startswith("### Benchmark names in provenance"):
            sect = True
            continue
        if sect and line.startswith("#"):
            break
        if sect and line.startswith("| ") and not line.startswith("| name") and not line.startswith("| :"):
            names.append(line.strip("| ").split(" | ")[0].strip())
    return names


def suite_map_suites(report: str) -> list[str]:
    out: list[str] = []
    sect = False
    for line in report.splitlines():
        if line.startswith("### Suite map"):
            sect = True
            continue
        if sect and line.startswith("#"):
            break
        m = re.match(r"\| `([^`]+)` \|", line) if sect else None
        if m:
            out.append(m.group(1))
    return out


def section11_prediction_count(report: str) -> int:
    """Count data rows in the section 11 pre-registered predictions table."""
    sec = section_text(report, 11)
    count = 0
    saw_sep = False
    for line in sec.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            if saw_sep:
                break
            continue
        if re.match(r"^\|\s*:?-{2,}", s):
            saw_sep = True
            continue
        if saw_sep:
            count += 1
    return count


def count_tex_table_rows(tex: str) -> int:
    """Count data rows in a LaTeX table (between ``\\midrule`` and ``\\bottomrule``, or fallback)."""
    code = strip_comments(tex)
    m = re.search(r"\\midrule(.*?)\\bottomrule", code, re.S)
    if m:
        body = m.group(1)
        return len(re.findall(r"\\\\", body))
    tab = re.search(r"\\begin\{tabular\*?\}(?:\[[^\]]*\])?(?:\{[^}]*\})+(.*?)\\end\{tabular\*?\}", code, re.S)
    body = tab.group(1) if tab else code
    rows = [r.strip() for r in re.split(r"\\\\", body) if "&" in r]
    if "\\hline" in body and rows:
        # Assume first row with & before/after first \hline is header when booktabs is absent.
        return max(0, len(rows) - 1)
    return len(rows)


# --------------------------------------------------------------------------------------------- checks

def check_numbers(texts: dict[str, str], report: str, repo: Path = REPO) -> list[str]:
    known = report_numbers(report)
    old = plan07_numbers(repo) - known
    errors: list[str] = []
    for name, text in texts.items():
        if is_generated(name):
            continue
        seen: set[tuple[str, str]] = set()
        for kind, v, cx in claim_matches(text):
            f = round(float(v), 6)
            if f in known or f in vc.METHOD_CONSTANTS or (kind, v) in seen:
                continue
            seen.add((kind, v))
            tag = "stale plan07 number" if f in old else "number"
            errors.append(f"{name}: {tag} {v} ({kind}) not found in the plan08 results report: ...{cx}...")
    return errors


def _validate_claim_tag(
    main_name: str,
    where: str,
    letter: str,
    raw_hids: str,
    verdicts: dict[str, str],
) -> tuple[list[str], bool]:
    errors: list[str] = []
    if letter not in CONTRIBUTIONS:
        errors.append(f"{main_name}: {where} uses unknown contribution letter {letter!r}")
        return errors, False
    hids = [h.strip() for h in raw_hids.split(",") if h.strip()]
    if not hids:
        errors.append(f"{main_name}: contribution {letter} ({CONTRIBUTIONS[letter]}) in {where} has an empty hypothesis list")
        return errors, False
    all_valid = True
    for hid in hids:
        v = verdicts.get(hid)
        if v is None:
            errors.append(f"{main_name}: contribution {letter} ({CONTRIBUTIONS[letter]}) cites unknown hypothesis {hid}")
            all_valid = False
        elif v not in VALID_CONTRIBUTION_VERDICTS:
            errors.append(f"{main_name}: contribution {letter} ({CONTRIBUTIONS[letter]}) cites {hid} = {v}")
            all_valid = False
    return errors, all_valid


def check_contributions(main_text: str, main_name: str, report: str) -> list[str]:
    """Check introduction contribution list and abstract sentences against section 12 verdicts."""
    verdicts = hypothesis_verdicts(report)
    if not verdicts:
        return ["report section 12 has no hypothesis table"]
    errors: list[str] = []
    code = strip_non_claim_comments(main_text)

    # 1. Introduction contribution list
    intro_m = re.search(r"\\section\*?\{\s*Introduction\s*\}(.*?)(?=\\section\*?\{|\\end\{document\}|\Z)", code, re.S | re.I)
    valid_intro_letters: set[str] = set()
    if not intro_m:
        errors.append(f"{main_name}: missing Introduction section")
    else:
        intro = intro_m.group(1)
        kw_m = re.search(r"\bcontributions?\b", intro, re.I)
        list_m = (
            re.search(r"\\begin\{(itemize|enumerate)\}(.*?)\\end\{\1\}", intro[kw_m.end():], re.S)
            if kw_m else None
        )
        if not list_m:
            errors.append(f"{main_name}: Introduction has no itemize/enumerate contribution list after the word 'contribution'")
        else:
            items = [it.strip() for it in re.split(r"\\item\b", list_m.group(2))[1:]]
            if not items:
                errors.append(f"{main_name}: contribution list has no \\item entries")
            for idx, item in enumerate(items, 1):
                tags = list(CLAIM_TAG_RE.finditer(item))
                if not tags:
                    errors.append(f"{main_name}: contribution item {idx} has no %claim{{letter}}{{H8.x}} tag")
                    continue
                label = ITEM_LABEL_RE.match(item)
                for tm in tags:
                    if label and label.group(1).upper() != tm.group(1).strip().upper():
                        errors.append(
                            f"{main_name}: contribution item {idx} is labelled {label.group(1)} but its tag says "
                            f"{tm.group(1).strip()}"
                        )
                    errs, ok = _validate_claim_tag(
                        main_name, f"contribution item {idx}", tm.group(1).strip(), tm.group(2).strip(), verdicts
                    )
                    errors.extend(errs)
                    if ok:
                        valid_intro_letters.add(tm.group(1).strip())

    # 2. Abstract
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", code, re.S)
    if not abs_m:
        errors.append(f"{main_name}: missing abstract")
    else:
        abs_body = abs_m.group(1).strip()
        if not CLAIM_TAG_RE.search(abs_body):
            errors.append(f"{main_name}: abstract has no %claim{{letter}}{{H8.x}} tag at all")
        marked = re.sub(r"(%claim\{[^}]*\}\{[^}]*\})[ \t]*(?:\n|$)", lambda m: m.group(1) + "\x00", abs_body)
        marked = re.sub(r"\n\s*\n", "\x00", marked)
        marked = re.sub(r"\s+", " ", marked)
        abs_sents = [
            s.strip()
            for s in re.split(r"\x00|(?<=[.!?])\s+(?!%claim\{)", marked)
            if s.strip()
        ]
        for sent in abs_sents:
            tags = list(CLAIM_TAG_RE.finditer(sent))
            if tags:
                for tm in tags:
                    letter = tm.group(1).strip()
                    errs, _ = _validate_claim_tag(
                        main_name, "abstract", letter, tm.group(2).strip(), verdicts
                    )
                    errors.extend(errs)
                    if letter in CONTRIBUTIONS and letter not in valid_intro_letters:
                        errors.append(
                            f"{main_name}: abstract tags contribution {letter} ({CONTRIBUTIONS[letter]}) "
                            "which has no valid tag in the introduction contribution list"
                        )
            elif ABSTRACT_CONTRIB_NAME_RE.search(sent):
                snippet = re.sub(r"\s+", " ", sent)[:100]
                errors.append(
                    f"{main_name}: abstract sentence names a contribution without a %claim{{letter}}{{H8.x}} tag: ...{snippet}..."
                )
    return errors


def check_levers(main_text: str, main_name: str) -> list[str]:
    """Adopted levers must match in Module sections; rejected levers must not match in Module sections."""
    secs = latex_sections(main_text)
    module_texts = [body for title, body in secs if "module" in title.lower()]
    if not module_texts:
        return [f"{main_name}: no \\section with 'Module' in its title found"]
    method_text = "\n\n".join(module_texts)
    errors: list[str] = []
    for lever, pats in ADOPTED_LEVERS.items():
        if not any(re.search(tolerant(p), method_text, re.I) for p in pats):
            errors.append(f"{main_name}: adopted lever {lever} missing from Module sections (expected one of {pats})")
    for lever, pats in REJECTED_LEVERS.items():
        for p in pats:
            m = re.search(tolerant(p), method_text, re.I)
            if m:
                errors.append(f"{main_name}: rejected lever {lever} matched {m.group(0)!r} in Module sections")
                break
    return errors


def abstract_and_title(main_text: str) -> str:
    body = strip_comments(main_text)
    m = re.search(r"\\title\{(.*?)\}\s*(?:\\author|\\iffalse|\\begin\{document\})", body, re.S)
    title = m.group(1) if m else ""
    a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    return title + "\n" + (a.group(1) if a else "")


def check_forbidden(texts: dict[str, str]) -> list[str]:
    non_gen = {k: v for k, v in texts.items() if not is_generated(k)}
    errors = vc.check_forbidden(non_gen)
    main_name = next((k for k in texts if k.endswith("main.tex")), None)
    for name, text in non_gen.items():
        code = strip_comments(text)
        for pat in LEGACY_SIGNIFICANCE:
            if re.search(pat, code):
                errors.append(f"{name}: legacy significance dagger {pat!r}")
                break
        for pat, why in PLAN08_FORBIDDEN_PATTERNS:
            m = re.search(tolerant(pat), code, re.I)
            if m:
                errors.append(f"{name}: forbidden {m.group(0)!r} ({why})")
    if main_name:
        head = abstract_and_title(texts[main_name])
        for pat in PLAN06_HEADLINE:
            m = re.search(pat, head, re.I)
            if m:
                errors.append(f"{main_name}: plan06 headline claim {m.group(0)!r} in the title or abstract")
    return errors


def check_benchmarks(texts: dict[str, str], report: str) -> list[str]:
    names = [n.lower() for n in provenance_names(report)]
    if not names:
        return ["report has no provenance benchmark names in section 17"]
    paper = "\n".join(strip_comments(v) for k, v in texts.items() if not is_generated(k))
    errors: list[str] = []
    for bench, token in KNOWN_BENCHMARKS.items():
        if re.search(r"(?<![A-Za-z])" + re.escape(bench) + r"(?![A-Za-z])", paper):
            if bench in REFERENCED_ONLY and "helmet" in report.lower():
                continue
            if not any(token in n.replace(" ", "").replace("_", "") or token in n for n in names):
                errors.append(f"benchmark {bench!r} is named in the paper but has no row in the provenance table")
    return errors


def check_suites(texts: dict[str, str], report: str) -> list[str]:
    suites = suite_map_suites(report)
    if not suites:
        return ["report has no 'Suite map (S3.0)' table"]
    paper = "\n".join(strip_comments(v) for v in texts.values())
    errors: list[str] = []
    for su in suites:
        pats = SUITE_PATTERNS.get(su)
        if pats is None:
            errors.append(f"suite {su} of the S3.0 map has no name pattern in verify_claims_plan08 (update SUITE_PATTERNS)")
        elif not any(re.search(p, paper, re.I if p.islower() else 0) for p in pats):
            errors.append(f"suite {su} of the S3.0 map does not appear in the paper (expected one of {list(pats)})")
    return errors


def check_baselines(texts: dict[str, str], repo: Path) -> list[str]:
    spec_dir = repo / "docs" / "baselines"
    paper = "\n".join(strip_comments(v) for v in texts.values())
    errors: list[str] = []
    for pat, stem in BASELINE_SPECS.items():
        if re.search(pat, paper) and not (spec_dir / f"{stem}.md").exists():
            errors.append(f"baseline matching {pat!r} is named in the paper but docs/baselines/{stem}.md does not exist")
    for pat in UNSPECCED_ARMS:
        for s in sentences(paper):
            if re.search(pat, s) and not DROPPED_WORDS.search(s):
                errors.append(f"arm {pat!r} is named without a spec file in docs/baselines/ and not as a dropped arm: ...{s[:120]}...")
                break
    if not re.search(r"docs/baselines", paper):
        errors.append("the paper does not point to docs/baselines/ (baseline fidelity paragraph)")
    return errors


OUTCOME_WORDS: dict[str, str] = {
    "HOLDS": r"hold(?:s|ing)?|held",
    "FAILS": r"fail(?:s|ed|ing)?",
    "PARTIAL": r"partial(?:ly)?",
    "INCONCLUSIVE": r"inconclusive",
    "NOT TESTED": r"not[\s~]+tested|untested",
}
_OUTCOME_ANY = re.compile(
    r"(?<![\w-])(?:" + "|".join(f"(?P<g{i}>{pat})" for i, pat in enumerate(OUTCOME_WORDS.values())) + r")(?![\w-])", re.I
)
_OUTCOME_KEYS = list(OUTCOME_WORDS)
HID_RE = re.compile(r"(?<![A-Za-z0-9.])H8\.(\d+)(?![A-Za-z0-9]|\.\d)")
_SENT_END = re.compile(r"[.!?](?=\s+[A-Z\\$])")
_RUN_GAP = re.compile(r"^(?:\s|,|;|/|&|--|-|\band\b|\bor\b)*$", re.I)


def _verdict_regex(verdict: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w-])(?:" + OUTCOME_WORDS[verdict] + r")(?![\w-])", re.I)


def _strip_parens(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\([^()]*\)", "", s)
    return s


def _first_outcome(zone: str) -> str | None:
    """First outcome class named in ``zone``: outside parentheses first, then inside them."""
    for cand in (_strip_parens(zone), zone):
        m = _OUTCOME_ANY.search(cand)
        if m:
            for i, key in enumerate(_OUTCOME_KEYS):
                if m.group(f"g{i}"):
                    return key
    return None


def prose_outcomes(code: str) -> list[tuple[str, str | None]]:
    """For every ``H8.x`` mention in prose return ``(hid, outcome class or None)``.

    The outcome zone starts AT the end of the mention and ends at the next unrelated ``H8.y`` mention or the sentence
    end. A run of ids joined by commas / 'and' (parenthetical glosses skipped) shares the outcome word that follows
    the last id of the run. Table rows (lines containing ``&``) are not prose.
    """
    out: list[tuple[str, str | None]] = []
    code = re.sub(r"\\(?:emph|textbf|textit|texttt)\{([^}]*)\}", r"\1", code)
    for para in re.split(r"\n\s*\n", code):
        plain = re.sub(r"\s+", " ", " ".join(ln for ln in para.splitlines() if "&" not in ln))
        ms = list(HID_RE.finditer(plain))
        i = 0
        while i < len(ms):
            j = i
            while j + 1 < len(ms) and _RUN_GAP.match(_strip_parens(plain[ms[j].end(): ms[j + 1].start()])):
                j += 1
            start = ms[j].end()
            end = min(len(plain), start + 300)
            if j + 1 < len(ms):
                end = min(end, ms[j + 1].start())
            se = _SENT_END.search(plain[start:end])
            if se:
                end = start + se.start() + 1
            outcome = _first_outcome(plain[start:end])
            for k in range(i, j + 1):
                out.append((f"H8.{ms[k].group(1)}", outcome))
            i = j + 1
    return out


def table_rows(code: str) -> dict[str, str]:
    """``{hid: row text}`` of table rows ``H8.x & ...`` (row text up to ``\\\\`` or the next row)."""
    rows: dict[str, str] = {}
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        m = re.match(r"^\s*H8\.(\d+)\s*&", line)
        if not m:
            continue
        buf = [line]
        k = idx
        while "\\\\" not in lines[k] and k + 1 < len(lines) and not re.match(r"^\s*H8\.\d+\s*&", lines[k + 1]):
            k += 1
            buf.append(lines[k])
        rows[f"H8.{m.group(1)}"] = " ".join(buf)
    return rows


def check_hypothesis_outcomes(hid: str, verdict: str, texts: dict[str, str]) -> list[str]:
    """Errors for one hypothesis: a contradicting prose outcome, or no stating text at all."""
    errors: list[str] = []
    satisfied = False
    v_re = _verdict_regex(verdict)
    for name, text in texts.items():
        code = strip_comments(text)
        row = table_rows(code).get(hid)
        if row is not None and v_re.search(row):
            satisfied = True
        for h, outcome in prose_outcomes(code):
            if h != hid or outcome is None:
                continue
            if outcome == verdict:
                satisfied = True
            else:
                errors.append(f"{hid}: {name} states outcome {outcome!r} near {hid} but the report verdict is {verdict!r}")
    if not satisfied and not errors:
        errors.append(f"{hid}: outcome {verdict!r} not stated near {hid} in main, supplement, or input tables")
    return list(dict.fromkeys(errors))


def check_hypotheses_and_predictions(
    texts: dict[str, str],
    report: str,
    repo: Path,
    main_path: Path,
) -> list[str]:
    errors: list[str] = []
    rep_errs = hypothesis_report_errors(report)
    if rep_errs:
        return rep_errs
    verdicts = hypothesis_verdicts(report)

    # Every H8.1..H8.14 in report section 12 must appear in the paper with its outcome word, matching the verdict
    expected_ids = [f"H8.{i}" for i in range(1, 15)]
    for hid in expected_ids:
        if hid not in verdicts:
            errors.append(f"report section 12 missing {hid}")
            continue
        errors.extend(check_hypothesis_outcomes(hid, verdicts[hid], texts))

    # p8_predictions.tex and p8_hypotheses.tex must be \input in main or supplement
    paper_dir = main_path.parent
    main_and_supp = [
        text for name, text in texts.items()
        if Path(name).name == main_path.name or Path(name).name.startswith("supp")
    ]
    input_refs: list[str] = []
    for t in main_and_supp:
        input_refs.extend(TABLE_INPUT_RE.findall(strip_comments(t)))
    input_stems = {Path(r).stem for r in input_refs}
    for req in ("p8_predictions", "p8_hypotheses"):
        if req not in input_stems:
            errors.append(f"{req}.tex is not \\input in main.tex or supplement.tex")

    # Predictions table row count must equal report section 11 row count
    report_rows = section11_prediction_count(report)
    if report_rows == 0:
        errors.append("report section 11 has no predictions table")
    else:
        pred_tex_path = None
        for r in input_refs:
            if Path(r).stem == "p8_predictions":
                cand = paper_dir / (r if r.endswith(".tex") else r + ".tex")
                if cand.exists():
                    pred_tex_path = cand
                    break
        if pred_tex_path is None:
            cand = paper_dir / "tables" / "p8_predictions.tex"
            if cand.exists():
                pred_tex_path = cand
        if pred_tex_path is not None:
            tex_rows = count_tex_table_rows(pred_tex_path.read_text(encoding="utf-8"))
            if tex_rows != report_rows:
                errors.append(
                    f"{pred_tex_path.relative_to(repo).as_posix()} has {tex_rows} rows, expected {report_rows} from report section 11"
                )
    return errors


CITE_RE = re.compile(r"\\(?:no)?cite[A-Za-z]*\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}")
BIB_KEY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")


def check_citations(cit_text: str, paper_dir: Path) -> list[str]:
    """Every cite, citep[..] and nocite key needs a verified row in citation_check.md and an entry in the .bib."""
    rows, flagged = vc.parse_citation_check(paper_dir / "citation_check.md")
    code = strip_comments(cit_text)
    keys: set[str] = set()
    for m in CITE_RE.finditer(code):
        keys.update(k.strip() for k in m.group(1).split(",") if k.strip())
    bib_names = [b.strip() for m in re.finditer(r"\bibliography\{([^}]*)\}", code) for b in m.group(1).split(",")] or ["references"]
    bib_keys: set[str] = set()
    missing_bibs: list[str] = []
    for b in bib_names:
        bp = paper_dir / (b if b.endswith(".bib") else b + ".bib")
        if bp.exists():
            bib_keys.update(BIB_KEY_RE.findall(bp.read_text(encoding="utf-8", errors="replace")))
        else:
            missing_bibs.append(bp.name)
    errors: list[str] = [f"bibliography file {n} does not exist" for n in missing_bibs]
    for k in sorted(keys):
        if not re.search(r"https?://", rows.get(k, "")):
            errors.append(f"cite key {k} has no verification URL in citation_check.md")
        if not missing_bibs and k not in bib_keys:
            errors.append(f"cite key {k} has no entry in the .bib file")
    errors += [f"citation_check.md marks {k} as unverified" for k in flagged]
    return errors


def check_files(texts: dict[str, str], paper_dir: Path) -> list[str]:
    errors: list[str] = []
    for name, text in texts.items():
        code = strip_comments(text)
        for ref in TABLE_INPUT_RE.findall(code):
            p = paper_dir / (ref if ref.endswith(".tex") else ref + ".tex")
            if not p.exists():
                errors.append(f"{name}: \\input{{{ref}}} target does not exist")
        for ref in GRAPHICS_RE.findall(code):
            cands = [paper_dir / ref] + [paper_dir / (ref + ext) for ext in (".pdf", ".png", ".jpg")]
            if not any(c.exists() for c in cands):
                errors.append(f"{name}: \\includegraphics{{{ref}}} target does not exist")
    return errors


def run_checks(repo: Path = REPO, report_path: Path | None = None, main_path: Path | None = None) -> dict:
    report_path = report_path or (repo / "output" / "v8_runs" / "final_report_EXP-47.md")
    main_path = main_path or (repo / "paper" / "main.tex")
    if not report_path.exists():
        return {"passed": False, "errors": [f"{report_path} missing (run scripts/export_paper_results_plan08.py)"]}
    if not main_path.exists():
        return {"passed": False, "errors": [f"{main_path} missing"]}
    report = report_path.read_text(encoding="utf-8")
    texts = paper_files(repo, main_path)
    main_name = next((k for k in texts if k.endswith(main_path.name)), str(main_path))
    main_text = texts[main_name]
    paper_dir = main_path.parent

    errors: list[str] = []
    errors += check_forbidden(texts)
    errors += check_contributions(main_text, main_name, report)
    errors += check_levers(main_text, main_name)
    errors += check_benchmarks(texts, report)
    errors += check_suites(texts, report)
    errors += check_baselines(texts, repo)
    errors += check_hypotheses_and_predictions(texts, report, repo, main_path)
    errors += check_files(texts, paper_dir)
    cit_text = "\n".join(
        t for name, t in texts.items()
        if Path(name).name == main_path.name or Path(name).name.startswith("supp")
    )
    errors += check_citations(cit_text, paper_dir)
    errors += check_numbers(texts, report, repo)  # last: usually the longest list
    return {"passed": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan08 claims and consistency check of the paper")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--report", default=None)
    ap.add_argument("--main", default=None)
    ap.add_argument("--max-errors", type=int, default=0, help="print at most N errors (0 = all)")
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    res = run_checks(
        repo,
        Path(args.report) if args.report else None,
        Path(args.main) if args.main else None,
    )
    if res["passed"]:
        print("verify_claims_plan08: PASSED")
        return 0
    errs = res["errors"]
    n_num = sum(1 for e in errs if re.search(r": (?:stale plan07 )?number ", e))
    print(f"verify_claims_plan08: FAILED ({len(errs)} problems: {len(errs) - n_num} structural, {n_num} numbers)")
    for e in (errs[: args.max_errors] if args.max_errors else errs):
        print("  -", e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
