"""Full-Codebase Hardcoding & Regex Audit (Task 3.1, EXP-26, Guardrail G8).

Audits src/ingestion/, src/retrieval/, src/verification/, and src/pipeline/ for:
- Category 1: Universal Lexical / Structural Normalization (KEEP & DOCUMENT)
- Category 2: Offline Unit-Test Stubs (strictly inside MockSpanRelationAdapter)
- Category 3: Benchmark-Specific Ingestion Regexes & Domain Whitelists (PURGE: exit 1 on --enforce)

G14 (plan07): no Dentate module may contain a suite name, a domain vocabulary list, or a task-type
switch keyed on a suite name. A critic gets its domain from the input, never from code. The G14 checks
(``run_g14``) are AST/tokenize based; see the "G14" block below.

Usage:
    python scripts/audit_hardcoded_heuristics.py [--enforce] [--report-path PATH] [--out PATH]

``--out PATH`` writes the G14 report to PATH (and does not touch the legacy EXP-26 report unless
``--report-path`` is also given).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import datetime as dt
import io
from pathlib import Path
import re
import sys
import tokenize
from typing import Any, Sequence

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

AUDIT_DIRS = [
    WORKSPACE_ROOT / "src" / "ingestion",
    WORKSPACE_ROOT / "src" / "retrieval",
    WORKSPACE_ROOT / "src" / "verification",
    WORKSPACE_ROOT / "src" / "pipeline",
]

DEFAULT_REPORT_PATH = WORKSPACE_ROOT / "output" / "v7_runs" / "EXP-26" / "hardcoding_audit_report.md"

# Known Category 3 forbidden strings / tokens (case-insensitive)
CATEGORY3_KEYWORDS = [
    "financial ledger event",
    "treasury_alpha",
    "vault_beta",
    "reserve_gamma",
    "escrow_delta",
    "liquidity_epsilon",
    "state pointer update",
    "variable declaration",
    "internal register",
    "system log",
    "confidential intelligence record",
    "security registry directive",
    "standard bureaucracy",
    "archive log",
]

# Patterns specifically identifying benchmark synthetic regexes (e.g. bAbI 6-room translocation)
CATEGORY3_REGEX_SIGNATURES = [
    re.compile(r"bathroom.*bedroom.*kitchen.*hallway.*garden.*office", re.IGNORECASE),
    re.compile(r"_INDOOR_ROOM_LOCATIONS", re.IGNORECASE),
    re.compile(r"_INDOOR_ROOM_CIDS", re.IGNORECASE),
    re.compile(r"financial\s+ledger\s+event", re.IGNORECASE),
    re.compile(r"state\s+pointer\s+update", re.IGNORECASE),
    re.compile(r"variable\s+declaration", re.IGNORECASE),
    re.compile(r"project\s+codename.*delegates", re.IGNORECASE),
    re.compile(r"security\s+registry\s+directive", re.IGNORECASE),
    re.compile(r"standard\s+bureaucracy", re.IGNORECASE),
    re.compile(r"archive\s+log", re.IGNORECASE),
]


@dataclass
class AuditFinding:
    category: int  # 1, 2, or 3
    file_path: Path
    line_number: int
    matched_text: str
    description: str


class CodebaseAuditor:
    """Scans and classifies regexes and domain whitelists across Dentate codebase."""

    def __init__(self, directories: Sequence[Path] | None = None) -> None:
        self.directories = directories or AUDIT_DIRS
        self.findings: list[AuditFinding] = []

    def audit(self) -> list[AuditFinding]:
        self.findings.clear()
        for audit_dir in self.directories:
            if not audit_dir.exists():
                continue
            for py_file in audit_dir.rglob("*.py"):
                self._audit_file(py_file)
        return self.findings

    def _is_inside_mock_adapter(self, file_path: Path, line_no: int) -> bool:
        """Check if line is inside MockSpanRelationAdapter in span_relation_models.py."""
        if file_path.name != "span_relation_models.py":
            return False
        try:
            content = file_path.read_text(encoding="utf-8")
        except Exception:
            return False

        lines = content.splitlines()
        in_mock = False
        mock_indent = 0
        for idx, line in enumerate(lines, start=1):
            if "class MockSpanRelationAdapter" in line or "class OfflineGLiNERStubAdapter" in line:
                in_mock = True
                mock_indent = len(line) - len(line.lstrip())
                continue
            if in_mock:
                stripped = line.strip()
                if stripped.startswith("class ") and (len(line) - len(line.lstrip())) <= mock_indent:
                    in_mock = False
            if idx == line_no:
                return in_mock
        return False

    def _audit_file(self, file_path: Path) -> None:
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return

        lines = content.splitlines()
        rel_path = file_path.relative_to(WORKSPACE_ROOT)

        for line_no, line in enumerate(lines, start=1):
            line_str = line.strip()
            if not line_str or line_str.startswith("#"):
                continue

            is_mock_line = self._is_inside_mock_adapter(file_path, line_no)

            # Check for Category 3 keywords
            matched_cat3 = None
            line_lower = line.lower()
            for kw in CATEGORY3_KEYWORDS:
                if kw in line_lower:
                    matched_cat3 = f"Keyword match: '{kw}'"
                    break

            if not matched_cat3:
                for pat in CATEGORY3_REGEX_SIGNATURES:
                    if pat.search(line):
                        matched_cat3 = f"Regex signature match: '{pat.pattern}'"
                        break

            if matched_cat3:
                if is_mock_line:
                    self.findings.append(
                        AuditFinding(
                            category=2,
                            file_path=rel_path,
                            line_number=line_no,
                            matched_text=line_str,
                            description=f"Category 2: Offline test stub in MockSpanRelationAdapter ({matched_cat3})",
                        )
                    )
                else:
                    self.findings.append(
                        AuditFinding(
                            category=3,
                            file_path=rel_path,
                            line_number=line_no,
                            matched_text=line_str,
                            description=f"Category 3 FORBIDDEN: Benchmark-specific heuristic ({matched_cat3})",
                        )
                    )
                continue

            # Check if this line defines or uses re.* patterns
            if re.search(r"\bre\.(compile|search|match|findall|finditer|sub|split)\s*\(", line):
                if is_mock_line:
                    self.findings.append(
                        AuditFinding(
                            category=2,
                            file_path=rel_path,
                            line_number=line_no,
                            matched_text=line_str,
                            description="Category 2: Mock regex in MockSpanRelationAdapter",
                        )
                    )
                else:
                    self.findings.append(
                        AuditFinding(
                            category=1,
                            file_path=rel_path,
                            line_number=line_no,
                            matched_text=line_str,
                            description="Category 1: Universal lexical/syntactic normalization pattern",
                        )
                    )

    def generate_report(self, output_path: Path) -> str:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cat1 = [f for f in self.findings if f.category == 1]
        cat2 = [f for f in self.findings if f.category == 2]
        cat3 = [f for f in self.findings if f.category == 3]

        timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status = "PASSED (Zero Category 3 Heuristics Detected)" if len(cat3) == 0 else f"FAILED ({len(cat3)} Violations Found)"

        lines = [
            "# Full-Codebase Hardcoding & Heuristic Audit Report (EXP-26)",
            "",
            f"- **Audit Execution Date:** {timestamp}",
            f"- **Target Directories:** `src/ingestion`, `src/retrieval`, `src/verification`, `src/pipeline`",
            f"- **Enforcement Status:** **{status}**",
            "",
            "## Summary Table",
            "",
            "| Category | Classification | Count | Status |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Category 1** | Universal Lexical/Syntactic Normalization (Permitted) | {len(cat1)} | Verified |",
            f"| **Category 2** | Offline Unit-Test Stubs in `MockSpanRelationAdapter` (Permitted) | {len(cat2)} | Isolated |",
            f"| **Category 3** | Benchmark-Specific Ingestion Regexes & Whitelists (Forbidden) | **{len(cat3)}** | {'PASS' if len(cat3) == 0 else 'FAIL'} |",
            "",
            "---",
            "",
            "## Category 3 Violations (Target: 0)",
            "",
        ]

        if not cat3:
            lines.append("No Category 3 benchmark-specific heuristics or whitelists detected in real ingestion or retrieval code. Zero violations found.")
        else:
            lines.append(f"**Found {len(cat3)} Category 3 violations:**")
            lines.append("")
            for f in cat3:
                lines.append(f"- **`{f.file_path}:{f.line_number}`**: {f.description}")
                lines.append(f"  ```python\n  {f.matched_text}\n  ```")

        lines.extend([
            "",
            "---",
            "",
            f"## Category 2 Isolated Offline Stubs (`MockSpanRelationAdapter`, N={len(cat2)})",
            "",
            "Patterns strictly isolated inside `MockSpanRelationAdapter` for deterministic unit testing without PyTorch/CUDA:",
            "",
        ])
        for f in cat2[:15]:
            lines.append(f"- `{f.file_path}:{f.line_number}`: `{f.matched_text[:80]}`")
        if len(cat2) > 15:
            lines.append(f"- ... and {len(cat2) - 15} more isolated offline stub lines.")

        lines.extend([
            "",
            "---",
            "",
            f"## Category 1 Universal Lexical/Syntactic Patterns (N={len(cat1)})",
            "",
            "Legitimate universal text normalization (article stripping, sentence segmentation, copula/auxiliary trimming, numeric parsing, ISO dates, PDDL tuples):",
            "",
        ])
        for f in cat1[:20]:
            lines.append(f"- `{f.file_path}:{f.line_number}`: `{f.matched_text[:80]}`")
        if len(cat1) > 20:
            lines.append(f"- ... and {len(cat1) - 20} more universal normalization lines.")

        report_content = "\n".join(lines) + "\n"
        output_path.write_text(report_content, encoding="utf-8")
        return report_content


# ---------------------------------------------------------------------------------------------------
# G14: no suite names, no domain vocabulary lists, no suite-keyed switches in Dentate modules
# ---------------------------------------------------------------------------------------------------

G14_DENTATE_TARGETS: list[Path] = [
    WORKSPACE_ROOT / "src" / "ingestion",
    WORKSPACE_ROOT / "src" / "retrieval",
    WORKSPACE_ROOT / "src" / "verification",
    WORKSPACE_ROOT / "src" / "pipeline",
    WORKSPACE_ROOT / "src" / "core" / "prompts.py",
]
G14_S4_TARGETS: list[Path] = [
    WORKSPACE_ROOT / "src" / "evaluation" / "literature_baselines.py",
    WORKSPACE_ROOT / "src" / "retrieval",
]

# Labelled domain-specific tools (plan07 rule D3 outcome, EXP-36/d3_check.md): exactly this file holds the hard-coded
# Blocksworld / Mystery Blocksworld action schemas, outside the Dentate modules, and results using it are labelled
# "domain-specific solver". It is excluded from the G14 scan by name only (never a directory, never a pattern).
G14_LABELLED_DOMAIN_TOOLS: tuple[str, ...] = ("src/tools/domain_specific_solver.py",)

_G14_EXTRA_SUITE_TOKENS = (
    "babilong", "babi", "ruler", "longmemeval", "planbench", "blocksworld", "mystery",
    "musique", "2wiki", "2wikimultihopqa", "hotpotqa", "hotpot", "narrativeqa", "infbench",
    "longbench", "proofwriter",
)
# Registry-name parts that are generic words, not suite names.
_G14_GENERIC_PARTS = {
    "long", "corpus", "oracle", "scaling", "scaled", "distractor", "tracking", "variable", "relaxation",
    "synthetic", "pointer", "chain", "replacement", "primary",
}


def build_suite_tokens() -> list[str]:
    """Suite names and family tokens, built from the plan06 and plan07 registries (plus aliases)."""
    names: set[str] = set(_G14_EXTRA_SUITE_TOKENS)
    try:
        sys.path.insert(0, str(WORKSPACE_ROOT))
        from src.evaluation import benchmarks as _bm
        from src.evaluation.plan07_suites.registry import PLAN07_SUITES

        names.update(_bm.ALL_V7_SUITES)
        names.update(_bm.SUITE_ALIASES)
        names.update(_bm.SUITE_ALIASES.values())
        names.update(_bm.SUITE_CATEGORY_MAP)
        # structmemeval_* are extra rows (README section 3; measurement only), not main suites
        names.update(k for k in PLAN07_SUITES if not k.startswith("structmemeval"))
    except Exception as exc:  # a failed registry import must not silently weaken the audit
        print(f"[AUDIT] WARNING: could not import suite registries ({exc}); using the built-in token list", file=sys.stderr)
    tokens: set[str] = set()
    for n in names:
        n = n.lower()
        tokens.add(n)
        for part in n.split("_"):
            if len(part) >= 5 and part.isalpha() and part not in _G14_GENERIC_PARTS:
                tokens.add(part)
    return sorted((t for t in tokens if len(t) >= 4), key=len, reverse=True)


# Domain vocabulary lexicon: Blocksworld / Mystery Blocksworld, bAbI rooms/objects/verbs, F20 words.
G14_DOMAIN_LEXICON: frozenset[str] = frozenset({
    "pick up", "pickup", "pick-up", "put down", "putdown", "put-down", "stack", "unstack", "ontable",
    "on-table", "on table", "handempty", "hand-empty", "holding", "clear", "block", "blocks",
    "attack", "feast", "succumb", "overcome", "paltry", "sip", "clip", "wrap", "unwrap", "carve",
    "craves", "harmony", "planet", "province", "pain", "sovereign", "vase", "cascade", "collect",
    "quantum", "fragile", "next to", "texture",
    "bathroom", "bedroom", "kitchen", "hallway", "garden", "office", "john", "mary", "sandra", "daniel",
    "football", "apple", "milk", "journeyed",
    "war", "battle", "conflict", "civil",
    # rule-reasoning (ProofWriter-style) animals, attributes and verb forms
    "bear", "cat", "cow", "dog", "lion", "mouse", "rabbit", "squirrel", "tiger", "big", "cold", "kind",
    "nice", "rough", "round", "young", "furry", "smart", "quiet",
    "chase", "chases", "chasing", "chased", "needs", "needing", "needed", "sees", "seeing", "saw", "seen",
    "likes", "liking", "liked", "visits", "visiting", "visited", "eats", "eating", "ate", "eaten",
})
G14_LEXICON_MIN_HITS = 4
# The F20 words are flagged earlier: two of them in one collection literal is already a domain list.
G14_F20_WORDS: frozenset[str] = frozenset({"war", "battle", "conflict", "civil"})
G14_F20_MIN_HITS = 2

# Attribute reads that tie code to the benchmark sample (loader/registry/store-path uses need an allowlist entry).
G14_GOLD_PREFIXES = ("ground_truth", "gold")
G14_SAMPLE_ATTRS = {"suite", "suite_name", "dataset", "dataset_name"}
G14_COMPARE_NAMES = {"suite", "suite_name", "dataset", "dataset_name", "task_type", "sample_id", "ground_truth"}

# G14 decision (orchestrator, plan07 S4): the PlanBench one-shot layout cues are input-format cues, not
# domain knowledge. Exactly this named constant block is allowlisted; nothing broader.
G14_ALLOWED_CONSTANT_BLOCKS: dict[str, tuple[str, ...]] = {
    "src/verification/strips_domain.py": (
        "STATEMENT_CUE", "PLAN_CUE", "PLAN_END_CUE", "INIT_CUE", "GOAL_CUE", "PLAN_INTRO_CUE",
    ),
}
# Prompt-text findings that the audit work must not edit (prompt text is frozen): reported as DEFER, not FAIL,
# so they stay visible in every report until the orchestrator rewrites the prompt.
G14_DEFERRED_PROMPT_FINDINGS: dict[tuple[str, str], str] = {
}
# Per-line allowlist: (relative path, stripped source line) -> reason. Everything else is a finding.
G14_LINE_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "src/evaluation/literature_baselines.py",
        'store_path = Path(stores_dir) / extractor_id / sample.suite / store_filename(sample.sample_id)',
    ): "store-path use: the pre-materialized store cache is laid out per suite on disk (loader, no behaviour keyed on it)",
    (
        "src/evaluation/literature_baselines.py",
        'f"Dentate cached store not found for suite={sample.suite}, sample_id={sample.sample_id} at {store_path} under require_cache=True"  # noqa: E501',
    ): "store-path use: error message naming the missing cache entry (diagnostic only)",
    (
        "src/evaluation/literature_baselines.py",
        "for k in [k for k in self._items if k[0] == sample_id]:",
    ): "cache-key invalidation by sample id (identity of a cache entry, not a task switch)",
}


@dataclass
class G14Finding:
    severity: str  # "FAIL" | "WARN"
    check: str  # "a" | "b" | "c"
    file_path: str
    line_number: int
    text: str
    detail: str


def _norm_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _iter_py(targets: Sequence[Path]) -> list[Path]:
    out: list[Path] = []
    for t in targets:
        if t.is_file():
            out.append(t)
        elif t.is_dir():
            out.extend(p for p in sorted(t.rglob("*.py")) if "__pycache__" not in p.parts)
    return [p for p in out if _norm_rel(p) not in G14_LABELLED_DOMAIN_TOOLS]


def _suite_regex(tokens: Sequence[str]) -> re.Pattern[str]:
    alt = "|".join(re.escape(t) for t in tokens)
    return re.compile(r"(?<![A-Za-z0-9])(" + alt + r")(?![A-Za-z0-9])", re.IGNORECASE)


class _G14Visitor(ast.NodeVisitor):
    def __init__(self, rel: str, lines: list[str], suite_re: re.Pattern[str], skip_lines: set[int]) -> None:
        self.rel = rel
        self.lines = lines
        self.suite_re = suite_re
        self.skip = skip_lines
        self.findings: list[G14Finding] = []
        self.doc_ids: set[int] = set()
        # gold/ground-truth reads are a G14/G2 finding inside Dentate modules (evaluation code may pass gold to metrics)
        self.gold_check = not rel.startswith("src/evaluation/")

    def _line(self, n: int) -> str:
        return self.lines[n - 1].strip() if 0 < n <= len(self.lines) else ""

    def _add(self, sev: str, check: str, line: int, detail: str) -> None:
        if line in self.skip:
            return
        text = self._line(line)
        if (self.rel, text) in G14_LINE_ALLOWLIST:
            return
        if sev == "FAIL" and (self.rel, text) in G14_DEFERRED_PROMPT_FINDINGS:
            sev = "DEFER"
        self.findings.append(G14Finding(sev, check, self.rel, line, text[:160], detail))

    def _mark_docstring(self, node: ast.AST) -> None:
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            self.doc_ids.add(id(body[0].value))

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._mark_docstring(node)
        self._check_def_name(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._mark_docstring(node)
        self._check_def_name(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def _check_def_name(self, node: Any) -> None:
        for m in self.suite_re.finditer(node.name):
            self._add("FAIL", "a", node.lineno, f"suite token {m.group(1)!r} in definition name {node.name!r}")

    # (a) suite names in string literals / identifiers
    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            is_doc = id(node) in self.doc_ids
            for m in self.suite_re.finditer(node.value):
                line = node.lineno + node.value.count("\n", 0, m.start())
                if is_doc:
                    self._add("WARN", "a", line, f"suite token {m.group(1)!r} in docstring")
                else:
                    self._add("FAIL", "a", line, f"suite token {m.group(1)!r} in string literal")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        for m in self.suite_re.finditer(node.id):
            self._add("FAIL", "a", node.lineno, f"suite token {m.group(1)!r} in identifier {node.id!r}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        for m in self.suite_re.finditer(node.attr):
            self._add("FAIL", "a", node.lineno, f"suite token {m.group(1)!r} in attribute {node.attr!r}")
        if node.attr.lower() in G14_SAMPLE_ATTRS or (self.gold_check and node.attr.lower().startswith(G14_GOLD_PREFIXES)):
            self._add("FAIL", "b", node.lineno, f"use of benchmark-sample field '.{node.attr}'")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self.gold_check and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)                 and node.slice.value.lower().startswith(G14_GOLD_PREFIXES):
            self._add("FAIL", "b", node.lineno, f"read of gold/ground-truth key {node.slice.value!r}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.gold_check
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "pop", "setdefault")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.lower().startswith(G14_GOLD_PREFIXES)
        ):
            self._add("FAIL", "b", node.lineno, f"read of gold/ground-truth key {node.args[0].value!r}")
        self.generic_visit(node)

    # (b) comparisons / switches on suite-ish names
    @staticmethod
    def _subject_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return node.slice.value
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            return node.args[0].value
        return None

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        for op_node in operands:
            name = self._subject_name(op_node)
            if name and name.lower() in G14_COMPARE_NAMES:
                others = [o for o in operands if o is not op_node]
                # existence checks (`x is None`, `x == ""`) are not switches
                if all(isinstance(o, ast.Constant) and (o.value is None or o.value == "") for o in others):
                    continue
                if name.lower() == "task_type":
                    suiteish = any(
                        isinstance(c, ast.Constant) and isinstance(c.value, str) and self.suite_re.search(c.value)
                        for o in others
                        for c in ast.walk(o)
                    )
                    if not suiteish:
                        continue
                self._add("FAIL", "b", node.lineno, f"comparison on {name!r}")
                break
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        name = self._subject_name(node.subject)
        if name and name.lower() in G14_COMPARE_NAMES:
            self._add("FAIL", "b", node.lineno, f"match/switch on {name!r}")
        self.generic_visit(node)

    # (c) domain vocabulary literals
    def _check_collection(self, node: ast.AST, elts: Sequence[ast.AST | None]) -> None:
        strs = [e.value for e in elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        hits = [s for s in strs if s.strip().lower() in G14_DOMAIN_LEXICON]
        f20 = {h.strip().lower() for h in hits} & G14_F20_WORDS
        if len(hits) >= G14_LEXICON_MIN_HITS or len(f20) >= G14_F20_MIN_HITS:
            self._add(
                "FAIL", "c", node.lineno,
                f"domain vocabulary literal ({len(hits)} lexicon words: {sorted(set(hits))[:6]})",
            )

    def visit_List(self, node: ast.List) -> None:
        self._check_collection(node, node.elts)
        self.generic_visit(node)

    visit_Set = visit_List  # type: ignore[assignment]
    visit_Tuple = visit_List  # type: ignore[assignment]

    def visit_Dict(self, node: ast.Dict) -> None:
        self._check_collection(node, [*node.keys, *node.values])
        self.generic_visit(node)


def _allowlisted_lines(rel: str, tree: ast.AST) -> set[int]:
    names = G14_ALLOWED_CONSTANT_BLOCKS.get(rel)
    if not names:
        return set()
    skip: set[int] = set()
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in stmt.targets):
            skip.update(range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1))
    return skip


def audit_g14_file(path: Path, suite_re: re.Pattern[str]) -> list[G14Finding]:
    rel = _norm_rel(path)
    src = path.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [G14Finding("FAIL", "a", rel, exc.lineno or 0, "", f"cannot parse: {exc.msg}")]
    skip = _allowlisted_lines(rel, tree)
    visitor = _G14Visitor(rel, lines, suite_re, skip)
    visitor.visit(tree)
    findings = list(visitor.findings)
    try:  # comments -> WARN
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT and tok.start[0] not in skip:
                text = lines[tok.start[0] - 1].strip() if tok.start[0] <= len(lines) else ""
                if (rel, text) in G14_LINE_ALLOWLIST:
                    continue
                for m in suite_re.finditer(tok.string):
                    findings.append(
                        G14Finding("WARN", "a", rel, tok.start[0], text[:160], f"suite token {m.group(1)!r} in comment")
                    )
    except (tokenize.TokenError, IndentationError):
        pass
    seen: set[tuple[str, str, int, str]] = set()
    uniq: list[G14Finding] = []
    for f in sorted(findings, key=lambda x: (x.file_path, x.line_number, x.check)):
        key = (f.severity, f.file_path, f.line_number, f.detail)
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def run_g14(targets: Sequence[Path] | None = None) -> list[G14Finding]:
    suite_re = _suite_regex(build_suite_tokens())
    out: list[G14Finding] = []
    for p in _iter_py(targets if targets is not None else G14_DENTATE_TARGETS):
        out.extend(audit_g14_file(p, suite_re))
    return out


def write_g14_report(path: Path, dentate: list[G14Finding], s4: list[G14Finding]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)

    def counts(fs: list[G14Finding]) -> tuple[int, int]:
        return sum(f.severity == "FAIL" for f in fs), sum(f.severity == "WARN" for f in fs)

    def section(title: str, fs: list[G14Finding]) -> list[str]:
        fail, warn = counts(fs)
        defer = sum(f.severity == "DEFER" for f in fs)
        out = [f"## {title}", "", f"FAIL: **{fail}**, DEFER (frozen prompt text): {defer}, WARN: {warn}", ""]
        for f in fs:
            out.append(f"- **{f.severity}** ({f.check}) `{f.file_path}:{f.line_number}`: {f.detail}")
            if f.text:
                out.append(f"  - `{f.text}`")
        out.append("")
        return out

    df, _ = counts(dentate)
    sf, _ = counts(s4)
    lines = [
        "# G14 audit (plan07): no suite names, domain vocabulary lists or suite switches in Dentate modules",
        "",
        f"- Date: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Dentate modules: {', '.join(_norm_rel(t) for t in G14_DENTATE_TARGETS)}",
        f"- S4 task 8 targets: {', '.join(_norm_rel(t) for t in G14_S4_TARGETS)}",
        f"- Labelled domain-specific tools (excluded by name, results labelled 'domain-specific solver'): "
        f"{', '.join(f'`{t}`' for t in G14_LABELLED_DOMAIN_TOOLS)}",
        f"- Result: **{'PASSED' if df == 0 and sf == 0 else 'FAILED'}** (Dentate FAIL={df}, S4 FAIL={sf})",
        "",
        "Checks: (a) suite name/family token (FAIL in code and strings, WARN in comments and docstrings); "
        "(b) comparison or switch on suite/dataset/task_type==suite-ish/sample_id/ground_truth; "
        f"(c) collection literal with >= {G14_LEXICON_MIN_HITS} domain-lexicon words (or >= {G14_F20_MIN_HITS} of war/battle/conflict/civil).",
        "",
        "Allowlisted constant blocks (input-format cues, orchestrator decision): "
        + "; ".join(f"`{k}`: {', '.join(v)}" for k, v in G14_ALLOWED_CONSTANT_BLOCKS.items()),
        "",
    ]
    if G14_DEFERRED_PROMPT_FINDINGS:
        lines.append("Deferred prompt-text findings (reported as DEFER, not counted as FAIL):")
        for (rel, text), reason in G14_DEFERRED_PROMPT_FINDINGS.items():
            lines.append(f"- `{rel}`: `{text}` -- {reason}")
        lines.append("")
    if G14_LINE_ALLOWLIST:
        lines.append("Per-line allowlist:")
        for (rel, text), reason in G14_LINE_ALLOWLIST.items():
            lines.append(f"- `{rel}`: `{text}` -- {reason}")
        lines.append("")
    lines += section("Dentate modules", dentate)
    lines += section("S4 task 8: literature_baselines.py and src/retrieval/*", s4)
    content = "\n".join(lines) + "\n"
    path.write_text(content, encoding="utf-8")
    return content


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Codebase Hardcoding & Heuristics Audit CLI")
    parser.add_argument("--enforce", action="store_true", help="Exit code 1 if any Category 3 pattern or G14 FAIL is found")
    parser.add_argument("--report-path", type=str, default=None, help="Path for the legacy EXP-26 markdown report")
    parser.add_argument("--out", type=str, default=None, help="Path for the G14 markdown report")
    args = parser.parse_args(argv)

    auditor = CodebaseAuditor()
    findings = auditor.audit()
    if args.report_path is not None or args.out is None:
        report_path = Path(args.report_path or DEFAULT_REPORT_PATH)
        auditor.generate_report(report_path)
    else:
        report_path = None

    g14_dentate = run_g14(G14_DENTATE_TARGETS)
    g14_s4 = run_g14(G14_S4_TARGETS)
    g14_fail = [f for f in [*g14_dentate, *g14_s4] if f.severity == "FAIL"]
    g14_warn = [f for f in [*g14_dentate, *g14_s4] if f.severity == "WARN"]
    if args.out is not None:
        write_g14_report(Path(args.out), g14_dentate, g14_s4)

    cat3 = [f for f in findings if f.category == 3]
    cat1 = [f for f in findings if f.category == 1]
    cat2 = [f for f in findings if f.category == 2]

    print(f"[AUDIT] Completed audit across {len(AUDIT_DIRS)} directories.")
    print(f"[AUDIT] Category 1 (Universal Normalization): {len(cat1)}")
    print(f"[AUDIT] Category 2 (Offline Test Stubs):      {len(cat2)}")
    print(f"[AUDIT] Category 3 (Benchmark-Specific):     {len(cat3)}")
    if report_path is not None:
        print(f"[AUDIT] Report generated at: {report_path}")
    print(f"[AUDIT] G14 FAIL: {len(g14_fail)}  WARN: {len(g14_warn)}  (Dentate modules + literature_baselines/retrieval)")
    if args.out is not None:
        print(f"[AUDIT] G14 report generated at: {args.out}")

    rc = 0
    if args.enforce and len(cat3) > 0:
        print(f"\n[ENFORCE_ERROR] Found {len(cat3)} Category 3 benchmark-specific heuristics in production code:", file=sys.stderr)
        for f in cat3:
            print(f"  - {f.file_path}:{f.line_number}: {f.matched_text}", file=sys.stderr)
        rc = 1
    if args.enforce and g14_fail:
        print(f"\n[ENFORCE_ERROR] G14: {len(g14_fail)} FAIL findings:", file=sys.stderr)
        for f in g14_fail:
            print(f"  - {f.file_path}:{f.line_number} ({f.check}) {f.detail}: {f.text}", file=sys.stderr)
        rc = 1
    if rc == 0:
        print("[AUDIT] ENFORCE CHECK: PASSED (Zero Category 3 patterns, zero G14 FAILs)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
