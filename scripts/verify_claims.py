#!/usr/bin/env python
"""Task 9.7 (EXP-32): automated claims and consistency check for the paper.

Checks (exit code 1 if any fails):

1. Every decimal number, integer percentage and large integer in ``paper/main.tex`` and ``paper/tables/*.tex`` matches a number in
   ``output/v7_runs/final_report_EXP-32.md`` (or is a documented method constant).
2. Forbidden strings and patterns (legacy vocabulary, internal IDs, retracted claims, absolute phrases).
3. Scaling is stated as the measured Delta(128K-4K) with its 95% CI.
4. The gates files of EXP-24..EXP-27 and EXP-29..EXP-31 exist, EXP-28 is never referenced, and every hypothesis that does not hold
   (or holds only on point estimates / not significantly) is stated in the results or limitations text.
5. Every ``\\cite`` key has a row with a verification URL in ``paper/citation_check.md`` and no row is marked unverified.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPORT = REPO / "output" / "v7_runs" / "final_report_EXP-32.md"
LEGACY_REPORT = REPO / "output" / "v7_runs" / "final_v8_0_ijcai_report.md"  # read-time alias for the pre-plan07 name


def resolve_report(repo: Path) -> Path:
    new = repo / "output" / "v7_runs" / "final_report_EXP-32.md"
    old = repo / "output" / "v7_runs" / "final_v8_0_ijcai_report.md"
    return new if new.exists() or not old.exists() else old
MAIN = REPO / "paper" / "main.tex"
TABLE_DIR = REPO / "paper" / "tables"
CITATION_CHECK = REPO / "paper" / "citation_check.md"
REQUIRED_GATE_EXPS = ("EXP-24", "EXP-25", "EXP-26", "EXP-27", "EXP-29", "EXP-30", "EXP-31")

FORBIDDEN_STRINGS = (
    "Stage 4A", "Stage 4B", "Stage 5A", "Stage 5B", "DV-", "HARN", "LFM3-1.78", "McNeela", "2502.14959",
    "v7.0", "v7.1", "v7.2", "v7.3", "1,105", "bounded thinking", "truncation cliff", "16K-token context window",
    "table_budget_sweep", "4K--64K", "perfectly invariant", "zero degradation", "reviewer-proof", "EXP-28",
)
FORBIDDEN_REGEX = (
    (r"\bC[1-7]\b", "configuration label C1-C7"),
    (r"\bStage\s+[1-5][AB]?\b", "legacy 'Stage N' vocabulary"),
    (r"\bEXP-\d+", "internal experiment ID"),
    (r"\bG(?:10|[1-9])\b", "internal guardrail ID"),
    (r"\bRC-\d", "internal root-cause ID"),
    (r"\bv7\.\d", "legacy version string"),
)
#: Method hyperparameters and protocol constants (set in code, not results): they need not appear in the results report.
METHOD_CONSTANTS = {
    0.15, 2.5, 1.5, 0.35, 1.2, 0.6, 1.7, 3.5, 5.5, 4.0, 0.5, 0.01, 0.05, 0.001, 1.0, 2.0, 3.0, 8.0, 10.0, 10000.0, 7800.0, 256.0, 150.0,
    5.0, 95.0, 2.0, 100.0, 25.0, 90.0, 8.0, 16.0, 128.0, 4.0, 32.0, 64.0, 600.0, 1024.0, 512.0, 2048.0, 4096.0, 8192.0, 500.0,
}
#: Hypotheses that do not hold or hold weakly must appear in the text with these phrases (after LaTeX normalisation).
LIMITATION_PHRASES = {
    "H6.1": r"not significant at 5%",
    "H6.2": r"free-thinking accuracy",
    "H6.3": r"indistinguishable",
    "H7.2": r"2% leakage target",
    "H7.3": r"Only the verification module",
    "H8.2": r"recall hypothesis at 1,024",
    "H8.3": r"holds only partly",
}
NAME_STRIP = ("LFM3-1.7B", "Qwen3.5-4B-MTP", "Qwen3.5-4B", "qwen3-embedding-0.6b", "Q5\\_K\\_M", "Q8\\_0", "IJCAI--27", "IJCAI.2027.0",
              "i5-12400F", "RTX 3070", "ISO 21838")


def strip_latex(text: str) -> str:
    body = text.split("\\begin{document}", 1)[-1]
    body = re.sub(r"(?<!\\)%.*", "", body)
    body = re.sub(r"\\(?:cite|ref|label|input|bibliographystyle|bibliography)\{[^}]*\}", "", body)
    body = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", "", body)
    body = re.sub(r"\\texttt\{[^}]*\}", "", body)
    body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", body)
    body = re.sub(r"\\begin\{(?:tabular\*?|minipage)\}(?:\[[^\]]*\])?(?:\{[^}]*\})+", "", body)
    body = re.sub(r"\\textwidth|\\columnwidth|\\linewidth", "", body)
    for name in NAME_STRIP:
        body = body.replace(name, "")
    return body


def normalise_text(text: str) -> str:
    t = strip_latex(text)
    t = re.sub(r"\\text(?:bf|it|sc)?\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:emph|textbf|textit)\{([^}]*)\}", r"\1", t)
    t = t.replace("\\%", "%").replace("\\,", "").replace("~", " ").replace("$", "").replace("\\Delta", "Δ").replace("\\ge", ">=").replace("\\le", "<=")
    t = t.replace("$-", "-").replace("--", "-").replace("\\ ", " ")
    t = re.sub(r"\s+", " ", t)
    return t


def report_numbers(report_text: str) -> set[float]:
    out: set[float] = set()
    for m in re.finditer(r"(?<![\w.])\d[\d]*(?:\.\d+)?", report_text):
        out.add(round(float(m.group(0)), 6))
    return out


def extract_claims(text: str) -> dict[str, list[str]]:
    """Numbers in the paper text that must be traceable to the report."""
    t = strip_latex(text)
    t = t.replace("\\%", "%").replace("\\,", "")
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    decimals = re.findall(r"(?<![\w.\\])(\d+\.\d+)(?![\w])", t)
    percents = re.findall(r"(?<![\w.])(\d+)\s*%", t)
    big = [x.replace(",", "") for x in re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?![\d])", t)]
    return {"decimals": decimals, "percents": percents, "big": big}


def check_numbers(texts: dict[str, str], report: str) -> list[str]:
    errors: list[str] = []
    known = report_numbers(report)
    for name, text in texts.items():
        claims = extract_claims(text)
        for kind, vals in claims.items():
            for v in vals:
                f = round(float(v), 6)
                if f in known or f in METHOD_CONSTANTS:
                    continue
                errors.append(f"{name}: number {v} ({kind}) not found in the results report")
    return errors


def check_forbidden(texts: dict[str, str]) -> list[str]:
    errors: list[str] = []
    for name, text in texts.items():
        code = re.sub(r"(?<!\\)%.*", "", text)
        for s in FORBIDDEN_STRINGS:
            if s in code:
                errors.append(f"{name}: forbidden string {s!r}")
        for pat, why in FORBIDDEN_REGEX:
            m = re.search(pat, code)
            if m:
                errors.append(f"{name}: forbidden pattern {m.group(0)!r} ({why})")
        for m in re.finditer(r"matches or exceeds", code):
            window = code[max(0, m.start() - 200): m.end() + 200]
            if "OpenIE" in window:
                errors.append(f"{name}: 'matches or exceeds' in connection with OpenIE")
    return errors


def check_scaling(main_text: str, report: str) -> list[str]:
    t = normalise_text(main_text)
    if not re.search(r"Δ\(128K-4K\)\s*=\s*-?\d+\.\d\s*pp,\s*CI \[-?\d+\.\d, -?\d+\.\d\]", t):
        return ["scaling must be stated as the measured Delta(128K-4K) with its 95% CI"]
    return []


def check_gates_and_hypotheses(repo: Path, main_text: str, report: str) -> list[str]:
    errors: list[str] = []
    for exp in REQUIRED_GATE_EXPS:
        if not (repo / "output" / "v7_runs" / exp / "gates.json").exists():
            errors.append(f"{exp}: gates.json missing")
    t = normalise_text(main_text)
    if "EXP-28" in main_text or "EXP-28" in report:
        errors.append("EXP-28 is referenced in the paper or the report")
    labelled = dict(re.findall(r"### (H\d\.\d):.*?-> \*\*(.*?)\*\*", report))
    for hid, phrase in LIMITATION_PHRASES.items():
        if hid not in labelled:
            errors.append(f"{hid} missing from the results report")
            continue
        if phrase not in t:
            errors.append(f"{hid}: outcome not stated in the paper (expected phrase {phrase!r})")
    for hid, label in labelled.items():
        if label.startswith("does not hold") and hid not in LIMITATION_PHRASES:
            errors.append(f"{hid} does not hold but has no required limitation phrase")
    return errors


def parse_citation_check(path: Path) -> tuple[dict[str, str], list[str]]:
    rows: dict[str, str] = {}
    flagged: list[str] = []
    if not path.exists():
        return rows, ["citation_check.md missing"]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line.startswith("| Key") or line.startswith("| :--"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        rows[cells[0]] = cells[2]
        if "UNVERIFIED" in line:
            flagged.append(cells[0])
    return rows, flagged


def check_citations(main_text: str, citation_path: Path) -> tuple[list[str], int]:
    rows, flagged = parse_citation_check(citation_path)
    keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\{([^}]*)\}", re.sub(r"(?<!\\)%.*", "", main_text)):
        keys.update(k.strip() for k in m.group(1).split(","))
    bad: list[str] = []
    for k in sorted(keys):
        url = rows.get(k, "")
        if not re.search(r"https?://", url):
            bad.append(f"cite key {k} has no verification URL in citation_check.md")
    for k in flagged:
        bad.append(f"citation_check.md marks {k} as unverified")
    return bad, len({b.split()[2] if b.startswith('cite key') else b.split()[2] for b in bad})


def run_checks(repo: Path = REPO) -> dict:
    main_text = (repo / "paper" / "main.tex").read_text(encoding="utf-8")
    texts = {"paper/main.tex": main_text}
    for p in sorted((repo / "paper" / "tables").glob("*.tex")):
        texts[f"paper/tables/{p.name}"] = p.read_text(encoding="utf-8")
    report_path = resolve_report(repo)
    if not report_path.exists():
        return {"passed": False, "errors": [f"{report_path} missing (run scripts/export_paper_results.py)"], "unverified_citations": 0}
    report = report_path.read_text(encoding="utf-8")
    errors: list[str] = []
    errors += check_numbers(texts, report)
    errors += check_forbidden(texts)
    errors += check_scaling(main_text, report)
    errors += check_gates_and_hypotheses(repo, main_text, report)
    cit_errors, n_unverified = check_citations(main_text, repo / "paper" / "citation_check.md")
    errors += cit_errors
    return {"passed": not errors, "errors": errors, "unverified_citations": n_unverified}


def main() -> int:
    res = run_checks()
    if res["passed"]:
        print("verify_claims: PASSED")
        return 0
    print(f"verify_claims: FAILED ({len(res['errors'])} problems)")
    for e in res["errors"]:
        print("  -", e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
