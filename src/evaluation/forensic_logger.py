"""Forensic Trace Logger, Discrepancy Autopsy Engine & Master Execution Logger for Dentate v7.0.

Provides:
1. 7-Bucket Root Cause Classification:
   - PARITY_PASS: Dentate and baselines all passed
   - REGRESSION_EXTRACTION_MISS: Gold entity/triple was missed during neural span/relation ingestion
   - REGRESSION_RECONSOLIDATION_ERROR: Superseded historical state leaked or active interval closed prematurely
   - REGRESSION_WAVEFRONT_RETRIEVAL_MISS: Gold chunk/hyperpath existed in store but was missed by wavefront PPR
   - REGRESSION_CRITIC_BACKPROMPT_CORRUPTION: Round 0 LLM answer was correct, but critic back-prompt corrupted it
   - REGRESSION_READER_EXTRACTION_ERROR: Gold fact present in assembled context, but Reader LLM failed to extract it
   - IMPROVEMENT_DENTATE_WIN: Dentate v7 passed where Base LLM or HippoRAG 2 failed

2. Timestamped Run Directory Archiver:
   output/benchmark_runs/run_YYYYMMDD_HHMMSS_<tag>_<model_slug>/
   ├── run_config.json
   ├── forensic_traces/
   │   ├── sample_traces.jsonl
   │   └── failed_and_divergent_samples.jsonl
   ├── discrepancy_autopsy_<ts>.md
   ├── paired_benchmark_report_<ts>.md
   └── paired_scorecard_<ts>.csv

3. Master Execution Ledger:
   output/benchmark_runs/MASTER_EXECUTION_LOG.md & master_execution_log.jsonl
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field, fields
import datetime as dt
from enum import Enum
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.arm_ids import canonicalize_arm_ids

logger = logging.getLogger("dentate.evaluation.forensic_logger")


class V7RootCauseCategory(str, Enum):
    PARITY_PASS = "PARITY_PASS"
    REGRESSION_EXTRACTION_MISS = "REGRESSION_EXTRACTION_MISS"
    REGRESSION_RECONSOLIDATION_ERROR = "REGRESSION_RECONSOLIDATION_ERROR"
    REGRESSION_WAVEFRONT_RETRIEVAL_MISS = "REGRESSION_WAVEFRONT_RETRIEVAL_MISS"
    REGRESSION_CRITIC_BACKPROMPT_CORRUPTION = "REGRESSION_CRITIC_BACKPROMPT_CORRUPTION"
    REGRESSION_READER_EXTRACTION_ERROR = "REGRESSION_READER_EXTRACTION_ERROR"
    IMPROVEMENT_DENTATE_WIN = "IMPROVEMENT_DENTATE_WIN"


@dataclass(slots=True)
class SampleArmTrace:
    """Detailed telemetry and diagnostics for one evaluation arm on one sample."""

    arm_id: str
    passed: bool
    prediction: str
    raw_completion: str = ""
    thinking_text: str = ""
    ingestion_ms: float = 0.0
    retrieval_ms: float = 0.0
    critic_ms: float = 0.0
    generation_ms: float = 0.0
    reader_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    thinking_truncated: bool = False
    cache_hit: bool = False
    retrieved_chunks: list[str] = field(default_factory=list)
    retrieved_paths: list[str] = field(default_factory=list)
    critic_verdicts: list[dict[str, Any]] = field(default_factory=list)
    derivation_injected: str = ""
    backprompt_rounds: int = 0
    golden_recall_at_b: float = 0.0
    # EXP-29 / G9 schema-constrained reasoning telemetry (defaults = no schema contract)
    config_id: str = ""
    schema_valid: bool | None = None
    reasoning_chars: int = 0
    reasoning_tokens: int = 0
    n_steps: int = 0
    answer_chars: int = 0
    output_chars: int = 0
    output_hit_ceiling: bool = False
    max_tokens: int = 0
    finish_reason: str = ""
    # G10 arm-fidelity record (src/evaluation/arm_fidelity.py) and EXP-30 bookkeeping
    retrieval_source: str = ""
    ranking_hash: str = ""
    ranking_chunk_ids: list[str] = field(default_factory=list)
    ranking_positions: list[int] = field(default_factory=list)
    kendall_tau_vs_doc_order: float | None = None
    n_chunks_total: int = 0
    top_k: int = 0
    fallback_events: list[str] = field(default_factory=list)
    reasoning_config: str = ""
    truncated_by_design: bool = False

    def __post_init__(self) -> None:
        if self.reader_ms == 0.0 and self.generation_ms > 0.0:
            self.reader_ms = self.generation_ms
        elif self.generation_ms == 0.0 and self.reader_ms > 0.0:
            self.generation_ms = self.reader_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SixArmSampleTraceRecord:
    """Complete multi-arm execution trace for one benchmark sample."""

    sample_id: str
    suite: str
    query: str
    ground_truth: str
    supporting_facts: list[str] = field(default_factory=list)
    gold_triples: list[dict[str, str]] = field(default_factory=list)
    arm_traces: dict[str, SampleArmTrace] = field(default_factory=dict)
    root_cause_category: str = V7RootCauseCategory.PARITY_PASS.value
    divergence_explanation: str = ""
    timestamp_iso: str = field(default_factory=lambda: dt.datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        # Top-level config_id / schema_valid let the run watchdog scan trace lines directly.
        cfg_ids = sorted({t.config_id for t in self.arm_traces.values() if t.config_id})
        flags = [t.schema_valid for t in self.arm_traces.values() if t.schema_valid is not None]
        extra: dict[str, Any] = {}
        if cfg_ids:
            extra["config_id"] = cfg_ids[0]
        if flags:
            extra["schema_valid"] = all(flags)
        return {
            **extra,
            "sample_id": self.sample_id,
            "suite": self.suite,
            "query": self.query,
            "ground_truth": self.ground_truth,
            "supporting_facts": self.supporting_facts,
            "gold_triples": self.gold_triples,
            "arm_traces": {k: v.to_dict() for k, v in self.arm_traces.items()},
            "root_cause_category": self.root_cause_category,
            "divergence_explanation": self.divergence_explanation,
            "timestamp_iso": self.timestamp_iso,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SixArmSampleTraceRecord:
        traces = {}
        trace_field_names = {f.name for f in fields(SampleArmTrace)}
        for arm_id, tr_data in d.get("arm_traces", {}).items():
            filtered = {k: v for k, v in tr_data.items() if k in trace_field_names}
            traces[arm_id] = SampleArmTrace(**filtered)
        return cls(
            sample_id=d["sample_id"],
            suite=d["suite"],
            query=d["query"],
            ground_truth=d["ground_truth"],
            supporting_facts=d.get("supporting_facts", []),
            gold_triples=d.get("gold_triples", []),
            arm_traces=traces,
            root_cause_category=d.get("root_cause_category", V7RootCauseCategory.PARITY_PASS.value),
            divergence_explanation=d.get("divergence_explanation", ""),
            timestamp_iso=d.get("timestamp_iso", ""),
        )


def classify_v7_root_cause(
    sample: Any,
    arm_traces: dict[str, SampleArmTrace],
) -> tuple[V7RootCauseCategory, str]:
    """Automated root-cause classifier categorizing performance across all 6 arms."""
    dentate_trace = arm_traces.get("dentate")
    base_trace = arm_traces.get("base_llm")
    hippo_trace = arm_traces.get("hipporag2")

    dentate_passed = dentate_trace.passed if dentate_trace else False

    # Collect outcomes of baselines that were actually evaluated
    baseline_outcomes: list[bool] = []
    if base_trace is not None:
        baseline_outcomes.append(base_trace.passed)
    if hippo_trace is not None:
        baseline_outcomes.append(hippo_trace.passed)

    # Check for Dentate Win: dentate passed and at least one evaluated baseline failed
    if dentate_passed and baseline_outcomes and any(not p for p in baseline_outcomes):
        return (
            V7RootCauseCategory.IMPROVEMENT_DENTATE_WIN,
            "Dentate v7 stateful hypergraph or wavefront PPR succeeded where baseline failed.",
        )

    # Check for Parity Pass: dentate passed and all evaluated baselines passed
    if dentate_passed and (not baseline_outcomes or all(baseline_outcomes)):
        return V7RootCauseCategory.PARITY_PASS, "All evaluated arms passed."

    # If Dentate Failed, diagnose the exact failure bottleneck
    if not dentate_passed and dentate_trace is not None:
        # 1. Critic Backprompt Corruption: Round 0 was right, back-prompt broke it
        if dentate_trace.backprompt_rounds > 0:
            for v in dentate_trace.critic_verdicts:
                if v.get("passed") is False and v.get("round_0_matched_gt"):
                    return (
                        V7RootCauseCategory.REGRESSION_CRITIC_BACKPROMPT_CORRUPTION,
                        f"Critic {v.get('critic_name')} rejected valid Round 0 draft: {v.get('conflict_explanation')}",
                    )

        # 2. Contradiction Leakage / Reconsolidation Error
        suite = getattr(sample, "suite", "")
        if suite in ("babilong", "babilong_8k", "babilong_scaling_12", "babilong_scaled", "longmemeval", "long_variable_tracking"):
            gt_lower = str(getattr(sample, "ground_truth", "")).lower()
            pred_lower = dentate_trace.prediction.lower()
            if any(sup.lower() in pred_lower for sup in getattr(sample, "supporting_facts", []) if sup.lower() != gt_lower):
                return (
                    V7RootCauseCategory.REGRESSION_RECONSOLIDATION_ERROR,
                    "Superseded historical fact leaked into Reader LLM generation.",
                )

        # 3. Wavefront Retrieval Miss: Gold fact missing from retrieved chunks/paths
        gold_facts = getattr(sample, "supporting_facts", [])
        retrieved_text = " ".join(dentate_trace.retrieved_chunks + dentate_trace.retrieved_paths).lower()
        if gold_facts and not any(sf.lower() in retrieved_text for sf in gold_facts if len(sf) > 5):
            return (
                V7RootCauseCategory.REGRESSION_WAVEFRONT_RETRIEVAL_MISS,
                "Gold supporting facts were not retrieved in top-K wavefront hyperpaths/chunks.",
            )

        # 4. Reader Reasoning / Extraction Error: Context had the answer, reader failed
        gt_norm = getattr(sample, "ground_truth", "").lower().strip()
        if gt_norm and gt_norm in retrieved_text:
            return (
                V7RootCauseCategory.REGRESSION_READER_EXTRACTION_ERROR,
                f"Gold answer '{gt_norm}' present in assembled context, but Reader generated '{dentate_trace.prediction}'.",
            )

        # 5. Extraction Miss: Gold entity/triple was never extracted
        return (
            V7RootCauseCategory.REGRESSION_EXTRACTION_MISS,
            "Gold entity or relation was missing from the extracted hypergraph.",
        )

    return V7RootCauseCategory.PARITY_PASS, "Default state."


# -----------------------------------------------------------------------------
# 8. V7 Forensic Trace Logger
# -----------------------------------------------------------------------------

class V7ForensicTraceLogger:
    """Manages timestamped run folders, streaming traces, and autopsy markdown reports."""

    def __init__(
        self,
        output_root: Path | str = "output/benchmark_runs",
        tag: str = "default",
        model_name: str = "qwen3.5-4b",
        config_dict: Optional[dict[str, Any]] = None,
        existing_run_dir: Optional[Path | str] = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.tag = tag
        self.model_slug = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", model_name)

        if existing_run_dir:
            self.run_dir = Path(existing_run_dir)
            self.run_id = self.run_dir.name
            parts = self.run_id.split("_")
            self.ts_slug = f"{parts[1]}_{parts[2]}" if len(parts) >= 3 else dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        else:
            self.ts_slug = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_id = f"run_{self.ts_slug}_{self.tag}_{self.model_slug}"
            self.run_dir = self.output_root / self.run_id

        self.traces_dir = self.run_dir / "forensic_traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)

        self.sample_traces_file = self.traces_dir / "sample_traces.jsonl"
        self.failed_traces_file = self.traces_dir / "failed_and_divergent_samples.jsonl"

        self.records: list[SixArmSampleTraceRecord] = []

        # If existing run directory, reload existing sample traces
        if existing_run_dir and self.sample_traces_file.exists():
            try:
                for line in self.sample_traces_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        self.records.append(SixArmSampleTraceRecord.from_dict(canonicalize_arm_ids(json.loads(line))))
                logger.info("Resumed run %s with %d existing sample records.", self.run_id, len(self.records))
            except Exception as e:
                logger.warning("Failed reloading traces from %s: %s", self.sample_traces_file, e)

        # Write initial run_config.json
        self.config_dict = config_dict or {}
        if not existing_run_dir or not (self.run_dir / "run_config.json").exists():
            self._write_run_config()

    def _get_git_commit(self) -> str:
        try:
            res = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
            return res.strip()
        except Exception:
            return "unknown"

    def _write_run_config(self) -> None:
        cfg = {
            "run_id": self.run_id,
            "timestamp": self.ts_slug,
            "tag": self.tag,
            "model": self.model_slug,
            "git_commit": self._get_git_commit(),
            "config": self.config_dict,
        }
        cfg_file = self.run_dir / "run_config.json"
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @staticmethod
    def _is_rubric_excluded(r: SixArmSampleTraceRecord) -> bool:
        from src.evaluation.metrics import split_longmemeval_ground_truth
        return r.suite == "longmemeval" and split_longmemeval_ground_truth(r.ground_truth)[1] == "rubric"

    def log_sample_trace(self, record: SixArmSampleTraceRecord) -> None:
        """Appends or updates a trace record in streaming JSONL files with immediate fsync."""
        existing_idx = next(
            (i for i, r in enumerate(self.records) if r.sample_id == record.sample_id and r.query == record.query),
            None,
        )
        if existing_idx is None:
            existing_idx = next(
                (i for i, r in enumerate(self.records) if r.sample_id == record.sample_id and not r.query),
                None,
            )
        if existing_idx is not None:
            # Merge arm traces into existing record
            existing = self.records[existing_idx]
            existing.arm_traces.update(record.arm_traces)
            existing.root_cause_category = record.root_cause_category
            existing.divergence_explanation = record.divergence_explanation
            existing.timestamp_iso = record.timestamp_iso
            # Rewrite jsonl streams to maintain consistency
            self._rewrite_trace_files()
        else:
            self.records.append(record)
            rec_json = json.dumps(record.to_dict(), ensure_ascii=False)

            with open(self.sample_traces_file, "a", encoding="utf-8") as f:
                f.write(rec_json + "\n")
                f.flush()
                os.fsync(f.fileno())

            if record.root_cause_category != V7RootCauseCategory.PARITY_PASS.value:
                with open(self.failed_traces_file, "a", encoding="utf-8") as f:
                    f.write(rec_json + "\n")
                    f.flush()
                    os.fsync(f.fileno())

    def _rewrite_trace_files(self) -> None:
        """Rewrites the JSONL streaming trace files from the active in-memory records."""
        with open(self.sample_traces_file, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        with open(self.failed_traces_file, "w", encoding="utf-8") as f:
            for r in self.records:
                if r.root_cause_category != V7RootCauseCategory.PARITY_PASS.value:
                    f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def generate_discrepancy_autopsy(self) -> Path:
        """Generates human-readable Markdown autopsy grouping divergences into 7 buckets."""
        autopsy_file = self.run_dir / f"discrepancy_autopsy_{self.ts_slug}.md"
        scored_records = [r for r in self.records if not self._is_rubric_excluded(r)]
        lines = [
            f"# Dentate v7.0 Forensic Discrepancy Autopsy (`{self.run_id}`)",
            "",
            f"- **Timestamp:** `{dt.datetime.now().isoformat()}`",
            f"- **Total Evaluated Samples:** `{len(scored_records)}/{len(self.records)}` (scored/total)",
            f"- **Git Commit:** `{self._get_git_commit()}`",
            "",
            "## Diagnostic Root Cause Summary",
            "",
            "| Root Cause Category | Count | % of Evaluated |",
            "| :--- | :---: | :---: |",
        ]

        by_category: dict[str, list[SixArmSampleTraceRecord]] = {}
        for cat in V7RootCauseCategory:
            by_category[cat.value] = []

        for r in scored_records:
            by_category.setdefault(r.root_cause_category, []).append(r)

        tot = max(1, len(scored_records))
        for cat_name, cat_records in by_category.items():
            pct = (len(cat_records) / tot) * 100.0
            lines.append(f"| **`{cat_name}`** | {len(cat_records)} | {pct:.1f}% |")

        lines.extend(["", "---", "", "## Detailed Divergence Autopsies", ""])

        for cat_name, cat_records in by_category.items():
            if not cat_records or cat_name == V7RootCauseCategory.PARITY_PASS.value:
                continue

            lines.extend([
                f"### {cat_name} ({len(cat_records)} samples)",
                "",
            ])

            for r in cat_records[:10]:  # Cap at top 10 per category for readability
                lines.extend([
                    f"#### Sample `{r.sample_id}` (Suite: `{r.suite}`)",
                    f"- **Query:** {r.query}",
                    f"- **Ground Truth:** `{r.ground_truth}`",
                    f"- **Diagnosis:** {r.divergence_explanation}",
                    "",
                    "| Arm | Passed | Prediction | Latency | Tokens |",
                    "| :--- | :---: | :--- | :---: | :---: |",
                ])
                for arm_id, tr in r.arm_traces.items():
                    pass_str = "PASS" if tr.passed else "FAIL"
                    pred_clean = tr.prediction.replace("\n", " ")[:60]
                    lines.append(f"| `{arm_id}` | {pass_str} | `{pred_clean}` | {tr.total_latency_ms:.1f}ms | {tr.prompt_tokens}tok |")

                if r.arm_traces.get("dentate") and r.arm_traces["dentate"].retrieved_paths:
                    lines.append("\n**Retrieved HyperPaths (Dentate v7):**")
                    for p in r.arm_traces["dentate"].retrieved_paths[:3]:
                        lines.append(f"- {p}")

                lines.append("\n---\n")

        autopsy_file.write_text("\n".join(lines), encoding="utf-8")
        return autopsy_file

    def generate_scorecard_csv(self) -> Path:
        """Exports 6-arm x 9-suite evaluation scorecard to CSV."""
        csv_file = self.run_dir / f"paired_scorecard_{self.ts_slug}.csv"
        fieldnames = ["suite", "sample_count"]

        # Collect all arm IDs
        arm_ids: list[str] = []
        for r in self.records:
            for a in r.arm_traces.keys():
                if a not in arm_ids:
                    arm_ids.append(a)

        for a in arm_ids:
            fieldnames.extend([f"{a}_em", f"{a}_f1", f"{a}_latency_ms"])

        # Group by suite
        by_suite: dict[str, list[SixArmSampleTraceRecord]] = {}
        for r in self.records:
            by_suite.setdefault(r.suite, []).append(r)

        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for suite, recs in by_suite.items():
                scored_recs = [r for r in recs if not self._is_rubric_excluded(r)]
                row: dict[str, Any] = {"suite": suite, "sample_count": len(scored_recs)}
                for a in arm_ids:
                    passed = sum(1 for r in scored_recs if r.arm_traces.get(a) and r.arm_traces[a].passed)
                    lats = [r.arm_traces[a].total_latency_ms for r in scored_recs if r.arm_traces.get(a)]
                    row[f"{a}_em"] = round((passed / len(scored_recs)) * 100.0, 1) if scored_recs else 0.0
                    row[f"{a}_latency_ms"] = round(sum(lats) / len(lats), 1) if lats else 0.0
                writer.writerow(row)

        return csv_file

    def generate_paired_benchmark_report(self) -> Path:
        """Generates comprehensive markdown report with paired bootstrap significance and 6-arm analysis."""
        from src.evaluation.metrics import PairedSignificanceTester

        by_suite: dict[str, list[SixArmSampleTraceRecord]] = {}
        for r in self.records:
            by_suite.setdefault(r.suite, []).append(r)

        scored_records = [r for r in self.records if not self._is_rubric_excluded(r)]
        suite_counts_str = ", ".join(
            f"`{s}`: `{sum(1 for r in recs if not self._is_rubric_excluded(r))}/{len(recs)}`"
            for s, recs in by_suite.items()
        )

        report_file = self.run_dir / f"paired_benchmark_report_{self.ts_slug}.md"
        lines = [
            f"# Dentate v7.0 Paired Benchmark Report (`{self.run_id}`)",
            "",
            f"- **Timestamp:** `{dt.datetime.now().isoformat()}`",
            f"- **Tag:** `{self.tag}`",
            f"- **Model Slug:** `{self.model_slug}`",
            f"- **Git Commit:** `{self._get_git_commit()}`",
            f"- **Total Evaluated Samples (`N_scored/N_total`):** `{len(scored_records)}/{len(self.records)}`",
            f"- **Per-Suite `N_scored/N_total`:** {suite_counts_str}",
            "",
            "## 1. 6-Arm Overall Performance Summary",
            "",
            "| Arm ID | Primary Acc (%) | Mean Latency (ms) | Mean Tokens | Evaluated |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]

        arm_ids: list[str] = []
        for r in self.records:
            for a in r.arm_traces.keys():
                if a not in arm_ids:
                    arm_ids.append(a)

        arm_accs: dict[str, list[float]] = {a: [] for a in arm_ids}
        arm_lats: dict[str, list[float]] = {a: [] for a in arm_ids}
        arm_toks: dict[str, list[int]] = {a: [] for a in arm_ids}

        for r in scored_records:
            for a in arm_ids:
                if a in r.arm_traces:
                    tr = r.arm_traces[a]
                    arm_accs[a].append(1.0 if tr.passed else 0.0)
                    arm_lats[a].append(tr.total_latency_ms)
                    arm_toks[a].append(tr.prompt_tokens + tr.completion_tokens)

        for a in arm_ids:
            acc_list = arm_accs[a]
            mean_acc = (sum(acc_list) / len(acc_list) * 100.0) if acc_list else 0.0
            lat_list = arm_lats[a]
            mean_lat = (sum(lat_list) / len(lat_list)) if lat_list else 0.0
            tok_list = arm_toks[a]
            mean_tok = (sum(tok_list) / len(tok_list)) if tok_list else 0.0
            highlight = "**" if a == "dentate" else ""
            lines.append(
                f"| `{a}` | {highlight}{mean_acc:.1f}%{highlight} | {mean_lat:.1f}ms | {mean_tok:.0f} | {len(acc_list)} |"
            )

        lines.extend([
            "",
            "## 2. Suite-by-Suite Primary Accuracy Breakdown (%)",
            "",
            "| Benchmark Suite (`N_scored/N_total`) | " + " | ".join(f"`{a}`" for a in arm_ids) + " |",
            "| :--- | " + " | ".join(":---:" for _ in arm_ids) + " |",
        ])

        for suite, recs in by_suite.items():
            scored_recs = [r for r in recs if not self._is_rubric_excluded(r)]
            row_cols = [f"`{suite}` (`{len(scored_recs)}/{len(recs)}`)"]
            for a in arm_ids:
                passed = sum(1 for r in scored_recs if r.arm_traces.get(a) and r.arm_traces[a].passed)
                acc = (passed / len(scored_recs) * 100.0) if scored_recs else 0.0
                if a == "dentate":
                    row_cols.append(f"**{acc:.1f}%**")
                else:
                    row_cols.append(f"{acc:.1f}%")
            lines.append("| " + " | ".join(row_cols) + " |")

        lines.extend([
            "",
            "## 3. Paired Statistical Significance Analysis (Dentate v7 vs. Baselines)",
            "",
            "| Comparison (Dentate v7 vs.) | Delta Acc (%) | 95% Bootstrap CI | p-value | Significant (p < 0.05) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])

        v7_scores = arm_accs.get("dentate", [])
        if v7_scores:
            for a in arm_ids:
                if a == "dentate":
                    continue
                base_scores = arm_accs.get(a, [])
                if len(base_scores) == len(v7_scores) and len(v7_scores) > 0:
                    sig_res = PairedSignificanceTester.test_paired_difference(v7_scores, base_scores)
                    delta_pct = sig_res.delta_mean * 100.0
                    ci_str = f"[{sig_res.ci_low * 100.0:.1f}%, {sig_res.ci_high * 100.0:.1f}%]"
                    sig_str = "**YES**" if sig_res.is_significant else "No"
                    lines.append(
                        f"| vs. `{a}` | **{delta_pct:+.1f}%** | {ci_str} | {sig_res.p_value:.4f} | {sig_str} |"
                    )

        report_file.write_text("\n".join(lines), encoding="utf-8")
        return report_file


# -----------------------------------------------------------------------------
# 9. V7 Master Execution Logger
# -----------------------------------------------------------------------------

class V7MasterExecutionLogger:
    """Maintains persistent append-only Markdown and JSONL ledgers in output/benchmark_runs/."""

    def __init__(self, log_dir: Path | str = "output/benchmark_runs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.master_md = self.log_dir / "MASTER_EXECUTION_LOG.md"
        self.master_jsonl = self.log_dir / "master_execution_log.jsonl"

    def record_run_completion(
        self,
        logger_instance: V7ForensicTraceLogger,
        summary_metrics: dict[str, Any],
    ) -> None:
        """Appends a completed run entry to master logs with all 6 arms, Backbone, and Truncation Errors."""
        from src.evaluation.literature_baselines import ALL_ARMS

        backbone_label = str(summary_metrics.get("backbone", logger_instance.model_slug))
        trunc_errors = int(summary_metrics.get("truncation_errors", 0))

        entry = {
            "run_id": logger_instance.run_id,
            "timestamp": logger_instance.ts_slug,
            "tag": logger_instance.tag,
            "backbone": backbone_label,
            "model": logger_instance.model_slug,
            "total_samples": len(logger_instance.records),
            "truncation_errors": trunc_errors,
            "summary_metrics": summary_metrics,
            "run_dir": str(logger_instance.run_dir),
        }

        with open(self.master_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        arm_headers = {
            "base_llm": "Base LLM",
            "dense_rag": "Dense RAG",
            "hipporag2": "HippoRAG 2",
            "decision_rag": "DecisionRAG",
            "llm_modulo_raw": "LLM-Modulo",
            "dentate": "Dentate v7",
        }
        v73_header = (
            "| Run ID | Tag | Backbone | Date | Samples | "
            + " | ".join(arm_headers.get(a, a) for a in ALL_ARMS)
            + " | Delta | Truncation Errors | Artifacts |"
        )
        v73_sep = (
            "| :--- | :--- | :---: | :---: | :---: | "
            + " | ".join(":---:" for _ in ALL_ARMS)
            + " | :---: | :---: | :--- |"
        )

        # Update MASTER_EXECUTION_LOG.md
        md_exists = self.master_md.exists()
        lines: list[str] = []
        if not md_exists:
            lines = [
                "# Dentate v7.3 Master Execution Log",
                "",
                "Historical record of all experimental runs, benchmark evaluations, and forensic autopsies.",
                "",
                v73_header,
                v73_sep,
            ]
        else:
            lines = self.master_md.read_text(encoding="utf-8").splitlines()
            if not any("Truncation Errors" in ln for ln in lines):
                lines.extend(["", "## v7.3 6-Arm Master Execution Ledger", "", v73_header, v73_sep])

        # Determine arms present in the run (ordered by ALL_ARMS)
        present_arms = {a for r in logger_instance.records for a in r.arm_traces.keys()}
        arm_cells: list[str] = []
        for a in ALL_ARMS:
            key = f"{a}_acc"
            val = summary_metrics.get(key)
            if val is None and a not in present_arms:
                arm_cells.append("—")
            elif val is None:
                arm_cells.append("—")
            else:
                if a == "dentate":
                    arm_cells.append(f"**{float(val):.1f}%**")
                else:
                    arm_cells.append(f"{float(val):.1f}%")

        b_em = summary_metrics.get("base_llm_acc")
        v7_em = summary_metrics.get("dentate_acc")
        if b_em is not None and v7_em is not None:
            delta = float(v7_em) - float(b_em)
            delta_str = f"+{delta:.1f}%" if delta >= 0 else f"{delta:.1f}%"
        else:
            delta_str = "—"

        rel_dir = f"{logger_instance.run_id}"
        art_links = f"[Autopsy]({rel_dir}/discrepancy_autopsy_{logger_instance.ts_slug}.md) · [Scorecard]({rel_dir}/paired_scorecard_{logger_instance.ts_slug}.csv)"

        row = (
            f"| `{logger_instance.run_id}` | `{logger_instance.tag}` | `{backbone_label}` | {logger_instance.ts_slug} | "
            f"{len(logger_instance.records)} | "
            + " | ".join(arm_cells)
            + f" | {delta_str} | {trunc_errors} | {art_links} |"
        )
        lines.append(row)
        self.master_md.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Updated %s with run %s", self.master_md, logger_instance.run_id)
