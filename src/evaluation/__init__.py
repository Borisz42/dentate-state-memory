"""Evaluation module for Dentate v7.0.

Provides:
- Canonical IJCAI benchmark suite loaders and verified local caches in data/v7_benchmarks/
- Official downstream metrics (EM, Token-F1, Containment-F1, PDDL plan simulator validity, contradiction leakage)
- Upstream information extraction metrics (supporting entity recall, gold triple recall, false ledger rate)
- Paired statistical significance testing (Bootstrap B=10,000 + Wilcoxon signed-rank)
- LaTeX booktabs publication table exporter
- V7ForensicTraceLogger and V7MasterExecutionLogger for streaming diagnostic autopsies
- Literature Baselines: BaseLLM, DenseRAG, HippoRAG 2, DecisionRAG, LLM-Modulo Raw, Dentate v7
"""

from __future__ import annotations

from src.evaluation.benchmarks import (
    ALL_9_V7_SUITES,
    ALL_V7_SUITES,
    BABILONG_SCALING_TIERS,
    BABI_ACTION_PATTERN,
    SUITE_CATEGORY_MAP,
    BenchmarkSample,
    CanonicalIJCAISuiteLoader,
    verify_v7_benchmark_caches,
)
from src.evaluation.metrics import (
    LaTeXBooktabsExporter,
    OfficialMetrics,
    PairedSignificanceResult,
    PairedSignificanceTester,
    compute_containment_f1,
    compute_contradiction_leakage,
    compute_exact_match,
    compute_token_f1,
    evaluate_ie_extraction_quality,
    evaluate_plan_validity,
    normalize_answer,
)
from src.evaluation.forensic_logger import (
    SampleArmTrace,
    SixArmSampleTraceRecord,
    V7ForensicTraceLogger,
    V7MasterExecutionLogger,
    V7RootCauseCategory,
    classify_v7_root_cause,
)
from src.evaluation.literature_baselines import (
    ALL_ARMS,
    ArmSampleResult,
    BaseLLMArm,
    DecisionRAGArm,
    DenseRAGArm,
    DentateV7Arm,
    EvaluationArm,
    HippoRAG2Arm,
    LLMModuloRawArm,
    create_evaluation_arm,
)

__all__ = [
    "ALL_V7_SUITES",
    "ALL_9_V7_SUITES",
    "BABILONG_SCALING_TIERS",
    "BABI_ACTION_PATTERN",
    "SUITE_CATEGORY_MAP",
    "BenchmarkSample",
    "CanonicalIJCAISuiteLoader",
    "verify_v7_benchmark_caches",
    "OfficialMetrics",
    "LaTeXBooktabsExporter",
    "PairedSignificanceResult",
    "PairedSignificanceTester",
    "compute_containment_f1",
    "compute_contradiction_leakage",
    "compute_exact_match",
    "compute_token_f1",
    "evaluate_ie_extraction_quality",
    "evaluate_plan_validity",
    "normalize_answer",
    "SampleArmTrace",
    "SixArmSampleTraceRecord",
    "V7ForensicTraceLogger",
    "V7MasterExecutionLogger",
    "V7RootCauseCategory",
    "classify_v7_root_cause",
    "ALL_ARMS",
    "ArmSampleResult",
    "BaseLLMArm",
    "DecisionRAGArm",
    "DenseRAGArm",
    "DentateV7Arm",
    "EvaluationArm",
    "HippoRAG2Arm",
    "LLMModuloRawArm",
    "create_evaluation_arm",
]
