"""Registry of the plan07 official suites: jsonl path, score function, metric, capability row, provenance flag.

``score_plan07`` returns the primary metric normalised to [0, 1]; ``score_plan07_all`` returns every metric the
family scorer produces (also normalised to [0, 1]).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.core.paths import data_path
from src.evaluation.plan07_suites.babilong import score_babilong, score_babilong_lemma
from src.evaluation.plan07_suites.longmemeval import score_longmemeval
from src.evaluation.plan07_suites.multihop import score_multihop
from src.evaluation.plan07_suites.planbench import score_planbench
from src.evaluation.plan07_suites.ruler import score_ruler
from src.evaluation.plan07_suites.structmemeval import STRUCTMEMEVAL_SUITES, score_structmemeval
from src.evaluation.plan07_suites.weakness import primary_metric as _weakness_primary
from src.evaluation.plan07_suites.weakness import score_weakness

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN07_DIR = data_path("plan07_benchmarks")


def _entry(
    score_fn: Callable[..., Any], metric: str, row: str, role: str = "primary", official: bool = True
) -> dict[str, Any]:
    """row: S3.0 capability-map row (R1-R6, W1-W3, scaling). role: primary | replacement (D2 order) |
    distractor (per-question R3 setting, appendix) | sanity (LongMemEval oracle)."""
    return {"score_fn": score_fn, "metric": metric, "row": row, "role": role, "official": official}


_SPEC: dict[str, dict[str, Any]] = {
    "ruler_niah_multikey_3": _entry(score_ruler, "ruler_string_match", "R1"),
    "ruler_niah_multikey_2": _entry(score_ruler, "ruler_string_match", "R1", "replacement"),
    "ruler_vt": _entry(score_ruler, "ruler_string_match_all", "R2"),
    "ruler_cwe": _entry(score_ruler, "ruler_string_match_all", "W1"),
    "ruler_fwe": _entry(score_ruler, "ruler_string_match_all", "W1", "replacement"),
    "babilong_qa1": _entry(score_babilong, "babilong_compare_answers", "R1"),
    "babilong_qa2": _entry(score_babilong, "babilong_compare_answers", "R2"),
    "babilong_qa3": _entry(score_babilong, "babilong_compare_answers", "R2"),
    "babilong_qa15": _entry(score_babilong, "babilong_compare_answers", "R4"),
    "babilong_qa16": _entry(score_babilong, "babilong_compare_answers", "R4"),
    "babilong_qa1_scaling": _entry(score_babilong, "babilong_compare_answers", "scaling"),
    "babilong_qa1_10m": _entry(score_babilong, "babilong_compare_answers", "scaling"),  # descriptive, not in the split
    "musique": _entry(score_multihop, "em", "R3", "distractor"),
    "2wikimultihopqa": _entry(score_multihop, "em", "R3", "distractor"),
    "hotpotqa": _entry(score_multihop, "em", "R3", "distractor"),
    "musique_corpus": _entry(score_multihop, "em", "R3"),
    "2wikimultihopqa_corpus": _entry(score_multihop, "em", "R3"),
    "hotpotqa_corpus": _entry(score_multihop, "em", "R3"),
    "planbench_blocksworld_t1": _entry(score_planbench, "val_valid_plan", "R5"),
    "planbench_mystery_blocksworld_t1": _entry(score_planbench, "val_valid_plan", "R5"),
    "longmemeval_s": _entry(score_longmemeval, "em", "R6"),
    "longmemeval_oracle": _entry(score_longmemeval, "em", "R6", "sanity"),
    "narrativeqa": _entry(score_weakness, "rouge_l", "W2"),
    "infbench_en_qa": _entry(score_weakness, "f1", "W2", "replacement"),
    "infbench_en_mc": _entry(score_weakness, "em", "W2", "replacement"),
    "longbench_v2": _entry(score_weakness, "em", "W3"),
}

# plan09 S.7: StructMemEval is an EXTRA row (README section 3), measurement only: role "extra" keeps it out of the C4
# candidate list, it has no plan07 dev/test split entry (its own case-level split is data/splits/plan09_structmemeval_split.json)
# and no plan07 provenance file, so the provenance report skips ``role == "extra"``.
_SPEC.update(
    {name: _entry(score_structmemeval, spec["metric"], spec["row"], "extra") for name, spec in STRUCTMEMEVAL_SUITES.items()}
)

PLAN07_SUITES: dict[str, dict[str, Any]] = {
    name: {"jsonl": PLAN07_DIR / f"{name}.jsonl", **spec} for name, spec in _SPEC.items()
}

# Test-only addenda: suite -> extra jsonl whose rows are appended to the suite's TEST list only (never dev). See
# docs/plan07_test_addenda.md. Kept next to the suite paths; the runner has no suite names of its own.
TEST_ADDENDA: dict[str, Path] = {"narrativeqa": PLAN07_DIR / "narrativeqa_addendum.jsonl"}


def is_plan07_suite(name: str) -> bool:
    return name in PLAN07_SUITES


def _norm(value: Any) -> float:
    return float(max(0.0, min(1.0, float(value))))


def score_plan07_all(suite: str, prediction: str, sample: Any) -> dict[str, float]:
    """All metrics of the suite's scorer, each in [0, 1]."""
    if suite not in PLAN07_SUITES:
        raise KeyError(f"Unknown plan07 suite {suite!r}")
    fn = PLAN07_SUITES[suite]["score_fn"]
    raw = fn(prediction, sample)
    if fn is score_ruler:
        return {PLAN07_SUITES[suite]["metric"]: _norm(raw / 100.0)}
    if fn is score_babilong:
        return {
            PLAN07_SUITES[suite]["metric"]: _norm(raw),
            "babilong_lemma": _norm(score_babilong_lemma(prediction, sample)),
        }
    if isinstance(raw, dict):
        return {k: _norm(v) for k, v in raw.items()}
    return {PLAN07_SUITES[suite]["metric"]: _norm(raw)}


def score_plan07(suite: str, prediction: str, sample: Any) -> float:
    """Primary metric of ``suite`` in [0, 1] (RULER 0-100 is divided by 100)."""
    scores = score_plan07_all(suite, prediction, sample)
    metric = PLAN07_SUITES[suite]["metric"]
    if metric in scores:
        return scores[metric]
    if suite in ("narrativeqa", "infbench_en_qa", "infbench_en_mc", "longbench_v2"):
        return scores[_weakness_primary(suite)]
    return scores["em"]
