"""EXP-30 (Section 7): aggregation of the three campaign runs into ``gates.json`` and ``campaign_summary.md``.

The three runs (``run_v7_experiments.py --exp EXP-30``) are identified by their tags::

    primary    v8_1_primary_lfm3        10 suites x 20 samples x 6 arms (+ 3 ablations)   LFM3-1.7B
    secondary  v8_1_secondary_qwen4b    10 suites x 20 samples x 6 arms                   Qwen3.5-4B-MTP
    scaling    v8_1_scaling_60_lfm3     babilong_scaling_60 (10 per tier) x 6 arms        LFM3-1.7B

``analyze_exp30`` reads whatever exists on disk (it never calls LM Studio) and always writes the *aggregate*
``output/v7_runs/EXP-30/gates.json``: a missing or partial run makes its gates fail, so a single run can never
leave a misleading ``all_passed: true`` behind (G6, G11). Gates check that the campaign is *valid*; whether
Dentate beats a baseline is reported as hypotheses H7.1-H7.4 (G7, G11) with paired bootstrap 95% CIs and
Wilcoxon p-values, and never gates anything.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.core.arm_ids import canonicalize_arm_ids
from src.core.gates import GateVerifier
from src.evaluation.arm_fidelity import (
    DISTINCT_CHECK_ARMS,
    RETRIEVAL_ARMS,
    arms_distinct_ok,
    arms_distinct_report,
    doc_order_rankings_ok,
    doc_order_report,
    fallback_event_count,
)
from src.evaluation.metrics import (
    OfficialMetrics,
    contradiction_leakage_report,
    split_longmemeval_ground_truth,
)

EXP_ID = "EXP-30"
RUN_TAGS: dict[str, str] = {
    "primary": "v8_1_primary_lfm3",
    "secondary": "v8_1_secondary_qwen4b",
    "scaling": "v8_1_scaling_60_lfm3",
}
RUN_BACKBONE: dict[str, str] = {"primary": "lfm3-1.7b", "secondary": "qwen3.5-4b", "scaling": "lfm3-1.7b"}
ARMS: tuple[str, ...] = ("base_llm", "dense_rag", "hipporag2", "decision_rag", "llm_modulo_raw", "dentate")
SUITES: tuple[str, ...] = (
    "babilong", "babilong_8k", "long_variable_tracking", "ruler", "longmemeval",
    "proofwriter", "planbench_mystery_relaxation", "musique", "2wikimultihopqa", "hotpotqa",
)
CAT1_SUITES: tuple[str, ...] = ("babilong", "babilong_8k", "long_variable_tracking", "ruler", "longmemeval")
SCALING_SUITE = "babilong_scaling_60"
TIERS: tuple[str, ...] = ("4k", "8k", "16k", "32k", "64k", "128k")
EXPECTED_MAIN_SAMPLES = 200
EXPECTED_SCALING_SAMPLES = 60
VRAM_CAP_MB = 7800.0
ABLATIONS: dict[str, str] = {
    "M": "w/o Interval Closure (Module M)",
    "R": "w/o Backward Wavefront & Yen's Search (Module R)",
    "V": "w/o In-Loop Critics (Module V)",
}
PROMPT_TRUNC_KINDS = frozenset({"PROMPT_TRUNCATED", "INPUT_CONTEXT_TRUNCATED", "LMSTUDIO_CONTEXT_OVERFLOW"})
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20261110


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(canonicalize_arm_ids(json.loads(line)))  # legacy 'dentate_v7' traces load as 'dentate'
        except json.JSONDecodeError:
            continue
    return out


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return canonicalize_arm_ids(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return {}


def find_run_dir(tag: str, runs_root: Path) -> Path | None:
    """Latest run directory for a campaign tag (the same rule ``--resume`` uses)."""
    matches = sorted(p for p in Path(runs_root).glob(f"run_*_{tag}_*") if p.is_dir())
    return matches[-1] if matches else None


def load_run(role: str, runs_root: Path, sample_lookup: Any = None, rescore: bool = True) -> dict[str, Any] | None:
    tag = RUN_TAGS[role]
    run_dir = find_run_dir(tag, runs_root)
    if run_dir is None:
        return None
    records = _read_jsonl(run_dir / "forensic_traces" / "sample_traces.jsonl")
    abl_latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _read_jsonl(run_dir / "ablation_traces.jsonl"):
        abl_latest[(str(row.get("ablation")), str(row.get("sample_id")))] = row
    run: dict[str, Any] = {
        "role": role,
        "tag": tag,
        "run_dir": run_dir,
        "config": (_read_json(run_dir / "run_config.json").get("config") or {}),
        "records": records,
        "truncation_events": _read_jsonl(run_dir / "truncation_errors.jsonl"),
        "ablation_rows": list(abl_latest.values()),
        "summary": _read_json(run_dir / "run_summary.json"),
    }
    if rescore:
        rescore_run(run, sample_lookup or frozen_sample_lookup)
    return run


# ---------------------------------------------------------------------------------------------
# Rescoring from stored predictions (no re-run, traces on disk are never modified)
# ---------------------------------------------------------------------------------------------

def frozen_sample_lookup(suite: str) -> dict[str, Any]:
    """``sample_id -> BenchmarkSample`` of ``suite`` from the frozen benchmark caches (never rebuilds them)."""
    from src.evaluation.benchmarks import CanonicalIJCAISuiteLoader

    n = EXPECTED_SCALING_SAMPLES if suite == SCALING_SUITE else EXPECTED_MAIN_SAMPLES // len(SUITES)
    try:
        loader = CanonicalIJCAISuiteLoader(offline_mode=True, allow_rebuild=False)
        return {s.sample_id: s for s in loader.load_suite(suite, max_samples=n)[:n]}
    except Exception:
        return {}


def _rescored_passed(sample: Any, prediction: str) -> bool | None:
    prim = OfficialMetrics.score_sample(sample, prediction)["primary_accuracy"]
    return None if prim != prim else bool(prim == 1.0)  # NaN (rubric-only) stays unscored


def rescore_run(run: dict[str, Any], sample_lookup: Any = frozen_sample_lookup) -> dict[str, Any]:
    """Recompute every ``passed`` in memory from the stored ``prediction`` with the current ``score_sample``.

    The stored value is kept as ``passed_stored``; trace files on disk are never touched, so the aggregate stays a
    pure function of traces + scorer. A trace is rescored only when its frozen-cache sample exists *and* has the
    stored ground truth (otherwise the stored ``passed`` is kept and counted as ``unmatched``).
    """
    lookups: dict[str, dict[str, Any]] = {}

    def sample_for(suite: str, sample_id: str, gt: str | None) -> Any | None:
        if suite not in lookups:
            lookups[suite] = sample_lookup(suite)
        smp = lookups[suite].get(sample_id)
        if smp is None or (gt is not None and str(smp.ground_truth) != str(gt)):
            return None
        return smp

    stats: dict[tuple[str, str], dict[str, int]] = {}

    def apply(holder: dict[str, Any], suite: str, sample_id: str, gt: str | None, label: str) -> None:
        st = stats.setdefault((suite, label), {"n": 0, "unmatched": 0, "changed": 0, "stored_pass": 0, "rescored_pass": 0})
        stored = holder.get("passed")
        holder["passed_stored"] = stored
        st["n"] += 1
        st["stored_pass"] += 1 if stored else 0
        smp = sample_for(suite, sample_id, gt)
        if smp is None:
            st["unmatched"] += 1
            st["rescored_pass"] += 1 if stored else 0
            return
        new = _rescored_passed(smp, str(holder.get("prediction", "")))
        if new is None:
            st["rescored_pass"] += 1 if stored else 0
            return
        holder["passed"] = new
        st["changed"] += 1 if bool(stored) != new else 0
        st["rescored_pass"] += 1 if new else 0

    for r in run["records"]:
        if not is_complete(r) or _is_rubric(r):
            continue
        for arm, tr in (r.get("arm_traces") or {}).items():
            apply(tr, r["suite"], r["sample_id"], r.get("ground_truth"), arm)
    for row in run.get("ablation_rows", []):
        if row.get("passed") is not None:
            apply(row, row["suite"], row["sample_id"], None, "ablation:" + str(row.get("ablation")))

    per_suite: dict[str, Any] = {}
    for (suite, label), st in sorted(stats.items()):
        per_suite.setdefault(suite, {})[label] = {
            **st, "stored_acc_pct": 100.0 * st["stored_pass"] / st["n"], "rescored_acc_pct": 100.0 * st["rescored_pass"] / st["n"]}
    summary = {
        "scorer": "src.evaluation.metrics.OfficialMetrics.score_sample (current)",
        "suites_rescored": sorted(s for s, arms in per_suite.items() if any(v["n"] > v["unmatched"] for v in arms.values())),
        "suites_with_changed_outcomes": sorted(s for s, arms in per_suite.items() if any(v["changed"] for v in arms.values())),
        "unmatched_traces": sum(v["unmatched"] for arms in per_suite.values() for v in arms.values()),
        "changed_traces": sum(v["changed"] for arms in per_suite.values() for v in arms.values()),
        "per_suite_arm": per_suite,
    }
    run["rescoring"] = summary
    return summary


def is_complete(rec: dict[str, Any], arms: Iterable[str] = ARMS) -> bool:
    traces = rec.get("arm_traces") or {}
    return all(a in traces for a in arms)


def completed_records(run: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [r for r in (run or {}).get("records", []) if is_complete(r)]


def _is_rubric(rec: dict[str, Any]) -> bool:
    return rec.get("suite") == "longmemeval" and split_longmemeval_ground_truth(rec.get("ground_truth", ""))[1] == "rubric"


def scored_correct(records: list[dict[str, Any]], arm: str) -> dict[str, dict[str, int]]:
    """suite -> sample_id -> 0/1 for one arm (rubric-only LongMemEval samples are not scored)."""
    out: dict[str, dict[str, int]] = {}
    for r in records:
        tr = (r.get("arm_traces") or {}).get(arm)
        if tr is None or _is_rubric(r):
            continue
        out.setdefault(r["suite"], {})[r["sample_id"]] = 1 if tr.get("passed") else 0
    return out


def ablation_correct(run: dict[str, Any], ablation_name: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for row in run.get("ablation_rows", []):
        if row.get("ablation") == ablation_name and row.get("passed") is not None:
            out.setdefault(row["suite"], {})[row["sample_id"]] = 1 if row.get("passed") else 0
    return out


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------

def macro_accuracy(correct: dict[str, dict[str, int]], suites: Iterable[str] = SUITES) -> float | None:
    accs = [100.0 * sum(v.values()) / len(v) for s in suites if (v := correct.get(s))]
    return float(np.mean(accs)) if accs else None


def _wilcoxon_p(diffs: np.ndarray) -> float | None:
    if diffs.size == 0:
        return None
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        from scipy import stats

        return float(stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return None


def paired_macro_diff(
    a: dict[str, dict[str, int]],
    b: dict[str, dict[str, int]],
    suites: Iterable[str] = SUITES,
) -> dict[str, Any]:
    """Macro accuracy a - b in pp: paired bootstrap 95% CI (resampling within suites) and Wilcoxon p."""
    arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for s in suites:
        ids = sorted(set(a.get(s, {})) & set(b.get(s, {})))
        if ids:
            arrays.append((np.array([a[s][i] for i in ids], float), np.array([b[s][i] for i in ids], float)))
    if not arrays:
        return {"n_pairs": 0, "diff_pp": None, "ci95_pp": [None, None], "wilcoxon_p": None}
    point = float(np.mean([100.0 * (x.mean() - y.mean()) for x, y in arrays]))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    reps = np.zeros(BOOTSTRAP_B)
    for x, y in arrays:
        n = len(x)
        idx = rng.integers(0, n, size=(BOOTSTRAP_B, n))
        reps += 100.0 * (x[idx].mean(axis=1) - y[idx].mean(axis=1))
    reps /= len(arrays)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    diffs = np.concatenate([x - y for x, y in arrays])
    return {"n_pairs": int(diffs.size), "diff_pp": point, "ci95_pp": [float(lo), float(hi)], "wilcoxon_p": _wilcoxon_p(diffs)}


def macro_ci(correct: dict[str, dict[str, int]], suites: Iterable[str] = SUITES) -> list[float | None]:
    arrays = [np.array(list(v.values()), float) for s in suites if (v := correct.get(s))]
    if not arrays:
        return [None, None]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    reps = np.zeros(BOOTSTRAP_B)
    for x in arrays:
        idx = rng.integers(0, len(x), size=(BOOTSTRAP_B, len(x)))
        reps += 100.0 * x[idx].mean(axis=1)
    reps /= len(arrays)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return [float(lo), float(hi)]


def paired_diff_simple(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Paired bootstrap 95% CI and Wilcoxon for mean(x) - mean(y) in pp (single stratum)."""
    if x.size == 0:
        return {"n_pairs": 0, "diff_pp": None, "ci95_pp": [None, None], "wilcoxon_p": None}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, x.size, size=(BOOTSTRAP_B, x.size))
    reps = 100.0 * (x[idx].mean(axis=1) - y[idx].mean(axis=1))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"n_pairs": int(x.size), "diff_pp": float(100.0 * (x.mean() - y.mean())),
            "ci95_pp": [float(lo), float(hi)], "wilcoxon_p": _wilcoxon_p(x - y)}


def tier_of(sample_id: str) -> str | None:
    m = re.match(r"babilong_(\d+k)_", sample_id)
    return m.group(1) if m else None


def _tier_suffix(sample_id: str) -> str:
    return re.sub(r"^babilong_\d+k_", "", sample_id)


# ---------------------------------------------------------------------------------------------
# Per-run validity counts
# ---------------------------------------------------------------------------------------------

def run_counts(run: dict[str, Any]) -> dict[str, Any]:
    from src.core import backbones

    records = run["records"]
    default_cfg = backbones.DEFAULT_REASONING_CONFIG_BY_BACKBONE.get(RUN_BACKBONE[run["role"]]) or backbones.DEFAULT_REASONING_CONFIG
    by_design = {
        r["sample_id"] for r in records
        if ((r.get("arm_traces") or {}).get("base_llm") or {}).get("truncated_by_design")
    }
    think = sum(1 for e in run["truncation_events"] if e.get("kind") == "THINKING_TRUNCATED")
    prompt = 0
    excluded_by_design = 0
    for e in run["truncation_events"]:
        if e.get("kind") in PROMPT_TRUNC_KINDS:
            if e.get("arm_id") == "base_llm" and e.get("sample_id") in by_design:
                excluded_by_design += 1
            else:
                prompt += 1
    trace_think = trace_prompt = 0
    schema_viol: dict[str, int] = {a: 0 for a in ARMS}
    config_ids: set[str] = set()
    ceiling_hits = 0
    for r in records:
        for arm, tr in (r.get("arm_traces") or {}).items():
            if tr.get("thinking_truncated"):
                trace_think += 1
            if tr.get("finish_reason") == "prompt_truncated" and not (arm == "base_llm" and tr.get("truncated_by_design")):
                trace_prompt += 1
            if tr.get("output_hit_ceiling"):
                ceiling_hits += 1
            cid = str(tr.get("config_id") or "")
            config_ids.add(cid)
            if tr.get("schema_valid") is not True or cid != default_cfg:
                schema_viol[arm] = schema_viol.get(arm, 0) + 1
    # Ablation turns are Reader turns too (G9): same schema contract, same truncation accounting.
    for row in run.get("ablation_rows", []):
        if row.get("thinking_truncated"):
            trace_think += 1
        if row.get("output_hit_ceiling"):
            ceiling_hits += 1
        cid = str(row.get("config_id") or "")
        config_ids.add(cid)
        if row.get("schema_valid") is not True or cid != default_cfg:
            schema_viol["dentate"] = schema_viol.get("dentate", 0) + 1
    return {
        "default_reasoning_config": default_cfg,
        "thinking_truncated_count": think + trace_think,
        "prompt_truncated_count": prompt + trace_prompt,
        "truncated_by_design_samples": len(by_design),
        "by_design_prompt_events_excluded": excluded_by_design,
        "schema_violation_count": schema_viol,
        "trace_config_ids": sorted(config_ids),
        "output_hit_ceiling_count": ceiling_hits,
    }


# ---------------------------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------------------------

def build_gates(runs: dict[str, dict[str, Any] | None], verifier: GateVerifier) -> dict[str, Any]:
    """Write the Required Gates of Section 7 into ``verifier``. Missing runs make their gates fail."""
    from src.core import backbones

    info: dict[str, Any] = {"counts": {}, "fidelity": {}}

    def missing(name: str, role: str) -> None:
        verifier.check_bool(name, False, f"run '{RUN_TAGS[role]}' not found on disk (or incomplete): gate cannot pass")

    for role in ("primary", "secondary", "scaling"):
        run = runs.get(role)
        if run is not None:
            info["counts"][role] = run_counts(run)

    # 1/2/4. samples completed (+ truncation counts)
    for role, expected in (("primary", EXPECTED_MAIN_SAMPLES), ("secondary", EXPECTED_MAIN_SAMPLES), ("scaling", EXPECTED_SCALING_SAMPLES)):
        run = runs.get(role)
        name = f"{role}_samples_completed"
        if run is None:
            missing(name, role)
        else:
            done = completed_records(run)
            verifier.check(name, len(done), "==", expected,
                           f"{RUN_TAGS[role]}: {len(done)}/{expected} samples completed across all 6 arms")
        if role == "scaling":
            if run is None:
                missing("scaling_samples_per_tier", role)
            else:
                per_tier = {t: 0 for t in TIERS}
                for r in completed_records(run):
                    t = tier_of(r["sample_id"])
                    if t in per_tier:
                        per_tier[t] += 1
                verifier.check("scaling_samples_per_tier", per_tier, "==", {t: 10 for t in TIERS},
                               "10 samples per tier across 4K, 8K, 16K, 32K, 64K, 128K")
            continue
        for key, label in (("thinking_truncated_count", "thinking"), ("prompt_truncated_count", "prompt")):
            gname = f"{role}_{key}"
            if run is None:
                missing(gname, role)
            else:
                extra = ""
                if key == "prompt_truncated_count" and role == "secondary":
                    c = info["counts"][role]
                    extra = f" (excluding {c['truncated_by_design_samples']} truncated_by_design base_llm samples, reported separately)"
                verifier.check(gname, info["counts"][role][key], "==", 0, f"{label} truncations in {RUN_TAGS[role]}{extra}")

    # 3. reasoning_config == DEFAULT_REASONING_CONFIG and schema_violation_count == 0 for every arm (both backbones)
    for role in ("primary", "secondary", "scaling"):
        run = runs.get(role)
        gname = f"reasoning_config_{role}"
        if run is None:
            missing(gname, role)
            for arm in ARMS:
                missing(f"schema_violation_count_{role}_{arm}", role)
            continue
        c = info["counts"][role]
        cfg = run["config"]
        recorded = cfg.get("resolved_reasoning_config") or cfg.get("reasoning_config")
        default_cfg = c["default_reasoning_config"]
        ok = (recorded == default_cfg == backbones.DEFAULT_REASONING_CONFIG) and c["trace_config_ids"] == [default_cfg]
        verifier.check_bool(
            gname, ok,
            f"run_config reasoning_config={recorded!r}, trace config_ids={c['trace_config_ids']}, "
            f"DEFAULT_REASONING_CONFIG={backbones.DEFAULT_REASONING_CONFIG!r}",
        )
        for arm in ARMS:
            verifier.check(f"schema_violation_count_{role}_{arm}", c["schema_violation_count"].get(arm, 0), "==", 0,
                           f"{RUN_TAGS[role]} / {arm}: traces with schema_valid != True or config_id != {default_cfg}")

    # 5. arm fidelity (G10) across all runs
    all_roles = ("primary", "secondary", "scaling")
    present = {r: runs[r] for r in all_roles if runs.get(r) is not None}
    all_present = len(present) == len(all_roles)
    fb_total = sum(fallback_event_count(completed_records(run)) for run in present.values())
    fb_total += sum(
        1 for run in present.values() for r in run["records"] if not is_complete(r)
        for tr in (r.get("arm_traces") or {}).values()
        if str(tr.get("raw_completion") or "").startswith("EXCEPTION:")
    )
    if all_present:
        verifier.check("fallback_event_count", fb_total, "==", 0, "explicit fallback events, arm exceptions and retrieval traces without a real source")
    else:
        verifier.check_bool("fallback_event_count", False, f"runs missing: {[r for r in all_roles if r not in present]}")
    doc_reports = {r: doc_order_report(completed_records(run)) for r, run in present.items()}
    dist_reports = {r: arms_distinct_report(completed_records(run)) for r, run in present.items()}
    info["fidelity"] = {"doc_order": doc_reports, "arms_distinct": dist_reports, "fallback_event_count": fb_total}
    doc_ok = all_present and all(rep["ok"] for rep in doc_reports.values())
    dist_ok = all_present and all(rep["ok"] for rep in dist_reports.values())
    doc_detail = "; ".join(
        f"{r}: " + ", ".join(a + "=" + format(v["fraction"], ".2f") for a, v in rep["per_arm"].items())
        for r, rep in doc_reports.items()
    )
    dist_detail = "; ".join(
        f"{r}: " + ", ".join(k + "=" + format(v["fraction"], ".2f") for k, v in rep["pairs"].items() if v["gated"])
        for r, rep in dist_reports.items()
    )
    verifier.check("doc_order_rankings_ok", doc_ok, "==", True,
                   "tau vs document order < 0.9 on >= 90% of evaluable samples, every retrieval arm, every run: " + doc_detail)
    verifier.check("arms_distinct_ok", dist_ok, "==", True,
                   "top-k chunk sets identical on < 10% of samples for every pair of retrieval arms (llm_modulo_raw shares "
                   "Dense RAG's retrieval by construction and is reported, not gated): " + dist_detail)

    # 6. VRAM and reader residency
    peaks = [run["summary"].get("peak_vram_mb") for run in present.values()]
    if all_present and all(isinstance(p, (int, float)) and p > 0 for p in peaks):
        verifier.check("peak_vram_mb", float(max(peaks)), "<", VRAM_CAP_MB, f"per-run peaks {peaks}")
    else:
        verifier.check_bool("peak_vram_mb", False, f"peak VRAM not recorded for all three runs (peaks: {peaks}); need all runs finished")
    readers = [run["summary"].get("max_concurrent_readers") for run in present.values()]
    if all_present and all(isinstance(x, int) for x in readers):
        verifier.check("max_concurrent_readers", int(max(readers)), "==", 1, f"per-run maxima {readers}")
    else:
        verifier.check_bool("max_concurrent_readers", False, f"reader residency not recorded for all three runs ({readers})")
    return info


# ---------------------------------------------------------------------------------------------
# Hypotheses H7.1-H7.4 (outcomes, never gates)
# ---------------------------------------------------------------------------------------------

def _label(holds: bool | None) -> str:
    return "n/a (insufficient data)" if holds is None else ("holds" if holds else "does not hold")


def category1_leakage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Dentate's Category I contradiction leakage; the definition and scorer live in ``src.evaluation.metrics``."""
    rep = contradiction_leakage_report(
        records, CAT1_SUITES, arm="dentate", skip=_is_rubric, bootstrap_b=BOOTSTRAP_B, seed=BOOTSTRAP_SEED
    )
    return {k: rep[k] for k in ("n", "rate", "ci95")}


def hypotheses(runs: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    prim = runs.get("primary")
    sec = runs.get("secondary")

    # H7.1 Dentate > Base LLM macro accuracy (primary), p < 0.001
    h1: dict[str, Any] = {"statement": "Dentate macro accuracy > Base LLM macro accuracy on the primary backbone (p < 0.001)",
                          "criterion": "paired diff > 0 and Wilcoxon p < 0.001 (95% bootstrap CI reported)"}
    if prim and completed_records(prim):
        recs = completed_records(prim)
        d = scored_correct(recs, "dentate")
        b = scored_correct(recs, "base_llm")
        h1.update(paired_macro_diff(d, b))
        h1["dentate_macro_pp"], h1["base_llm_macro_pp"] = macro_accuracy(d), macro_accuracy(b)
        h1["holds"] = bool(h1["diff_pp"] is not None and h1["diff_pp"] > 0 and h1["wilcoxon_p"] is not None and h1["wilcoxon_p"] < 0.001)
    else:
        h1["holds"] = None
    out["H7.1"] = h1

    # H7.2 Category I contradiction leakage <= 2%
    h2: dict[str, Any] = {"statement": "Dentate Category I contradiction leakage <= 2%", "criterion": "leakage rate <= 0.02 (95% bootstrap CI reported; single-arm rate, no paired test)"}
    if prim and completed_records(prim):
        h2.update(category1_leakage(completed_records(prim)))
        h2["holds"] = None if h2["rate"] is None else bool(h2["rate"] <= 0.02)
    else:
        h2["holds"] = None
    out["H7.2"] = h2

    # H7.3 Each ablated module lowers Dentate's macro accuracy
    h3: dict[str, Any] = {"statement": "Each ablated module (M, R, V) lowers Dentate's macro accuracy",
                          "criterion": "Full - ablated macro accuracy > 0 for each of M, R, V (CI and Wilcoxon p reported per module)",
                          "modules": {}}
    if prim and completed_records(prim):
        full = scored_correct(completed_records(prim), "dentate")
        flags = []
        for key, name in ABLATIONS.items():
            abl = ablation_correct(prim, name)
            res = paired_macro_diff(full, abl)
            res["ablated_macro_pp"] = macro_accuracy(abl)
            res["full_macro_pp_on_same_samples"] = macro_accuracy({s: {i: v for i, v in full.get(s, {}).items() if i in abl.get(s, {})} for s in abl})
            h3["modules"][key] = res
            flags.append(None if res["diff_pp"] is None else res["diff_pp"] > 0)
        h3["holds"] = None if any(f is None for f in flags) else bool(all(flags))
    else:
        h3["holds"] = None
    out["H7.3"] = h3

    # H7.4 direction holds on Qwen
    h4: dict[str, Any] = {"statement": "The Dentate vs. Base LLM direction holds on Qwen", "criterion": "paired diff > 0 on the secondary backbone (CI and Wilcoxon p reported)"}
    if sec and completed_records(sec):
        recs = completed_records(sec)
        d = scored_correct(recs, "dentate")
        b = scored_correct(recs, "base_llm")
        h4.update(paired_macro_diff(d, b))
        h4["dentate_macro_pp"], h4["base_llm_macro_pp"] = macro_accuracy(d), macro_accuracy(b)
        h4["holds"] = bool(h4["diff_pp"] is not None and h4["diff_pp"] > 0)
    else:
        h4["holds"] = None
    out["H7.4"] = h4
    return out


# ---------------------------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------------------------

def scaling_analysis(run: dict[str, Any] | None, stored: bool = False) -> dict[str, Any]:
    """Per-tier accuracy of the scaling run; ``stored=True`` uses the ``passed`` values recorded at run time
    (before the 2026-11-10 scorer-family fix) instead of the rescored ones."""
    if run is None:
        return {}
    recs = [r for r in completed_records(run) if r.get("suite") == SCALING_SUITE]
    res: dict[str, Any] = {"tier_accuracy": {}, "delta_128k_minus_4k": {}, "dentate_minus_base": {}}
    table: dict[str, dict[str, dict[str, int]]] = {a: {t: {} for t in TIERS} for a in ARMS}
    for r in recs:
        t = tier_of(r["sample_id"])
        if t is None:
            continue
        for a in ARMS:
            tr = (r.get("arm_traces") or {}).get(a)
            if tr is not None:
                key = "passed_stored" if stored and "passed_stored" in tr else "passed"
                table[a][t][r["sample_id"]] = 1 if tr.get(key) else 0
    for a in ARMS:
        res["tier_accuracy"][a] = {t: (100.0 * sum(v.values()) / len(v) if (v := table[a][t]) else None) for t in TIERS}
        res["tier_accuracy"][a]["n"] = {t: len(table[a][t]) for t in TIERS}
        lo_tier, hi_tier = table[a]["4k"], table[a]["128k"]
        by_suffix_lo = {_tier_suffix(k): v for k, v in lo_tier.items()}
        by_suffix_hi = {_tier_suffix(k): v for k, v in hi_tier.items()}
        common = sorted(set(by_suffix_lo) & set(by_suffix_hi))
        if common:
            x = np.array([by_suffix_hi[c] for c in common], float)
            y = np.array([by_suffix_lo[c] for c in common], float)
            res["delta_128k_minus_4k"][a] = paired_diff_simple(x, y)
        else:
            res["delta_128k_minus_4k"][a] = {"n_pairs": 0, "diff_pp": None, "ci95_pp": [None, None], "wilcoxon_p": None}
    for t in TIERS:
        ids = sorted(set(table["dentate"][t]) & set(table["base_llm"][t]))
        x = np.array([table["dentate"][t][i] for i in ids], float)
        y = np.array([table["base_llm"][t][i] for i in ids], float)
        res["dentate_minus_base"][t] = paired_diff_simple(x, y)
    return res


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def _f(v: Any, nd: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _ci(res: dict[str, Any]) -> str:
    lo, hi = res.get("ci95_pp", [None, None])
    return f"[{_f(lo)}, {_f(hi)}]"


def _p(v: Any) -> str:
    if v is None:
        return "n/a"
    return "< 0.001" if v < 0.001 else f"{v:.4f}"


def render_summary(runs: dict[str, dict[str, Any] | None], gates: dict[str, Any], info: dict[str, Any],
                   hyps: dict[str, Any], scaling: dict[str, Any], rescoring: dict[str, Any] | None = None) -> str:
    L: list[str] = ["# EXP-30 Campaign Summary (Section 7)", ""]
    L.append(f"Gates: **{'ALL PASSED' if gates['all_passed'] else 'FAILED'}** ({gates['passed_gates']}/{gates['total_gates']}). "
             "Gates check validity only; hypotheses H7.1-H7.4 are outcomes and never gate (G11).")
    L += ["", "## Runs", "", "| Role | Tag | Run dir | Samples (all 6 arms) | Peak VRAM (MB) | Max readers | Reasoning config |", "|:--|:--|:--|--:|--:|--:|:--|"]
    for role in ("primary", "secondary", "scaling"):
        run = runs.get(role)
        if run is None:
            L.append(f"| {role} | {RUN_TAGS[role]} | MISSING | 0 | n/a | n/a | n/a |")
            continue
        s = run["summary"]
        cfg = run["config"]
        L.append(f"| {role} | {RUN_TAGS[role]} | {run['run_dir'].name} | {len(completed_records(run))} | {_f(s.get('peak_vram_mb'), 0)} | "
                 f"{s.get('max_concurrent_readers', 'n/a')} | {cfg.get('resolved_reasoning_config') or cfg.get('reasoning_config')} |")
    L += ["", "## Gates", "", "| Gate | Passed | Actual | Threshold | Details |", "|:--|:--:|:--|:--|:--|"]
    for g in gates["gates"]:
        det = str(g.get("details", "")).replace("|", "/")
        L.append(f"| {g['name']} | {'yes' if g['passed'] else '**NO**'} | {json.dumps(g['actual'])[:60]} | {g['operator']} {json.dumps(g['threshold'])[:40]} | {det[:200]} |")

    for role, title in (("primary", "Primary backbone (LFM3-1.7B)"), ("secondary", "Secondary backbone (Qwen3.5-4B-MTP)")):
        run = runs.get(role)
        L += ["", f"## Accuracy per suite and arm: {title}", ""]
        if run is None or not completed_records(run):
            L.append("_run missing or no completed samples_")
            continue
        recs = completed_records(run)
        per_arm = {a: scored_correct(recs, a) for a in ARMS}
        L.append("| Suite | n | " + " | ".join(ARMS) + " |")
        L.append("|:--|--:|" + "--:|" * len(ARMS))
        for s in SUITES:
            n = len(per_arm["base_llm"].get(s, {}))
            row = [(_f(100.0 * sum(per_arm[a][s].values()) / len(per_arm[a][s])) if per_arm[a].get(s) else "n/a") for a in ARMS]
            L.append(f"| {s} | {n} | " + " | ".join(row) + " |")
        macro = [f"{_f(macro_accuracy(per_arm[a]))} {_ci(dict(ci95_pp=macro_ci(per_arm[a])))}" for a in ARMS]
        L.append("| **Macro (95% CI)** | | " + " | ".join(macro) + " |")
        c = info["counts"].get(role, {})
        if role == "secondary":
            L.append("")
            L.append(f"base_llm samples `truncated_by_design` (head_tail window): {c.get('truncated_by_design_samples', 0)} (reported separately, excluded from prompt_truncated_count).")

    L += ["", "## Component ablations (primary backbone, Dentate macro accuracy)", ""]
    prim = runs.get("primary")
    if prim and completed_records(prim):
        full = scored_correct(completed_records(prim), "dentate")
        L.append("| Configuration | n | Macro acc. (%) | Full - ablated (pp) | 95% CI | Wilcoxon p |")
        L.append("|:--|--:|--:|--:|:--|:--|")
        L.append(f"| Full Dentate | {sum(len(v) for v in full.values())} | {_f(macro_accuracy(full))} | | | |")
        for key, name in ABLATIONS.items():
            abl = ablation_correct(prim, name)
            res = hyps["H7.3"]["modules"].get(key, {})
            L.append(f"| {name} | {sum(len(v) for v in abl.values())} | {_f(macro_accuracy(abl))} | {_f(res.get('diff_pp'), 2)} | {_ci(res)} | {_p(res.get('wilcoxon_p'))} |")
    else:
        L.append("_primary run missing_")

    L += ["", "## Long-context scaling (babilong_scaling_60, LFM3-1.7B, accuracy % per tier, n = 10 per tier)", ""]
    if scaling:
        L.append("| Arm | " + " | ".join(t.upper() for t in TIERS) + " | Delta(128K-4K) pp | 95% CI | Wilcoxon p |")
        L.append("|:--|" + "--:|" * len(TIERS) + "--:|:--|:--|")
        for a in ARMS:
            d = scaling["delta_128k_minus_4k"][a]
            L.append(f"| {a} | " + " | ".join(_f(scaling["tier_accuracy"][a][t]) for t in TIERS) + f" | {_f(d['diff_pp'])} | {_ci(d)} | {_p(d['wilcoxon_p'])} |")
        L += ["", "Dentate minus Base LLM per tier (paired, pp):", "", "| Tier | diff | 95% CI | Wilcoxon p |", "|:--|--:|:--|:--|"]
        for t in TIERS:
            d = scaling["dentate_minus_base"][t]
            L.append(f"| {t.upper()} | {_f(d['diff_pp'])} | {_ci(d)} | {_p(d['wilcoxon_p'])} |")
    else:
        L.append("_scaling run missing_")

    if rescoring:
        L += ["", "## Rescoring from stored predictions (scorer-family fix 2026-11-10; no re-run, traces unmodified)", "",
              rescoring.get("note", ""), ""]
        for role, rs in (rescoring.get("runs") or {}).items():
            L.append(f"* {role}: suites rescored {rs['suites_rescored']}; outcomes changed in {rs['suites_with_changed_outcomes']} "
                     f"({rs['changed_traces']} traces changed, {rs['unmatched_traces']} unmatched and kept as stored)")
        sb = rescoring.get("scaling_before_fix") or {}
        if sb:
            L += ["", "babilong_scaling_60 accuracy % per tier BEFORE the fix (strict EM, as stored):", "",
                  "| Arm | " + " | ".join(t.upper() for t in TIERS) + " |", "|:--|" + "--:|" * len(TIERS)]
            for a in ARMS:
                L.append(f"| {a} | " + " | ".join(_f(sb["tier_accuracy"][a][t]) for t in TIERS) + " |")

    L += ["", "## Pre-registered hypotheses (paired bootstrap 95% CI, Wilcoxon signed-rank; reported whether or not they hold, G7/G11)", ""]
    for hid in ("H7.1", "H7.2", "H7.3", "H7.4"):
        h = hyps[hid]
        L.append(f"### {hid}: {h['statement']}: **{_label(h['holds'])}**")
        L.append(f"- Criterion: {h['criterion']}")
        if hid in ("H7.1", "H7.4"):
            L.append(f"- Dentate {_f(h.get('dentate_macro_pp'))}% vs Base LLM {_f(h.get('base_llm_macro_pp'))}%; diff {_f(h.get('diff_pp'), 2)} pp, "
                     f"95% CI {_ci(h)}, Wilcoxon p {_p(h.get('wilcoxon_p'))} (n = {h.get('n_pairs', 0)} pairs)")
        elif hid == "H7.2":
            ci = h.get("ci95") or [None, None]
            pct = lambda v: None if v is None else 100 * v  # noqa: E731
            L.append(f"- Leakage {_f(pct(h.get('rate')), 2)}% (n = {h.get('n', 0)}), 95% CI [{_f(pct(ci[0]), 2)}, {_f(pct(ci[1]), 2)}] %")
        else:
            for key, res in h.get("modules", {}).items():
                L.append(f"- Module {key}: full - ablated {_f(res.get('diff_pp'), 2)} pp, 95% CI {_ci(res)}, Wilcoxon p {_p(res.get('wilcoxon_p'))} (n = {res.get('n_pairs', 0)})")
        L.append("")
    L.append("Note: `llm_modulo_raw` uses Dense RAG's retrieval by construction; it is excluded from the pairwise-distinct-retrieval gate and listed in the fidelity details of `campaign_results.json`.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------

def macro_before_after(runs: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """Macro accuracy per arm (primary/secondary) with stored vs rescored ``passed``."""
    out: dict[str, Any] = {}
    for role in ("primary", "secondary"):
        run = runs.get(role)
        if not run or not completed_records(run):
            continue
        recs = completed_records(run)
        out[role] = {}
        for a in ARMS:
            after = scored_correct(recs, a)
            before: dict[str, dict[str, int]] = {}
            for r in recs:
                tr = (r.get("arm_traces") or {}).get(a)
                if tr is not None and not _is_rubric(r):
                    before.setdefault(r["suite"], {})[r["sample_id"]] = 1 if tr.get("passed_stored", tr.get("passed")) else 0
            out[role][a] = {"before_pp": macro_accuracy(before), "after_pp": macro_accuracy(after)}
    return out


def analyze_exp30(
    runs_root: Path | str = Path("output/benchmark_runs"),
    out_dir: Path | str = Path("output/v7_runs") / EXP_ID,
    sample_lookup: Any = None,
) -> dict[str, Any]:
    """Read the three campaign runs and write the aggregate gates.json, campaign_summary.md and campaign_results.json."""
    runs_root, out_dir = Path(runs_root), Path(out_dir)
    runs = {role: load_run(role, runs_root, sample_lookup) for role in RUN_TAGS}
    verifier = GateVerifier(EXP_ID, output_dir=out_dir)
    info = build_gates(runs, verifier)
    gates = verifier.write_json()
    verifier.print_summary()
    hyps = hypotheses(runs)
    scaling = scaling_analysis(runs.get("scaling"))
    rescoring = {
        "note": "Correctness is recomputed in memory from stored predictions with the current score_sample (scorer-family fix "
                "2026-11-10: hotpotqa_distractor_long -> hotpotqa rule, babilong_scaling_60/_v2 -> babilong rule). "
                "Trace files are never modified; no run was repeated.",
        "runs": {r: v.get("rescoring") for r, v in runs.items() if v},
        "macro_before_after": macro_before_after(runs),
        "scaling_before_fix": scaling_analysis(runs.get("scaling"), stored=True),
    }
    (out_dir / "campaign_summary.md").write_text(render_summary(runs, gates, info, hyps, scaling, rescoring), encoding="utf-8")
    results = {"runs": {r: (str(v["run_dir"]) if v else None) for r, v in runs.items()}, "hypotheses": hyps,
               "scaling": scaling, "validity": info, "rescoring": rescoring}
    (out_dir / "campaign_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return {"all_passed": bool(gates["all_passed"]), "gates": gates, "hypotheses": hyps, "scaling": scaling, "info": info,
            "rescoring": rescoring}


# ---------------------------------------------------------------------------------------------
# Reader residency (G5) helpers used by the runner
# ---------------------------------------------------------------------------------------------

#: Expected LM Studio residency per run role: reader id, unified context, parallel slots.
RESIDENCY: dict[str, dict[str, Any]] = {
    "primary": {"reader": "lfm3-1.7b", "context": 262144, "parallel": 6, "kv": None},
    "scaling": {"reader": "lfm3-1.7b", "context": 262144, "parallel": 6, "kv": None},
    "secondary": {"reader": "qwen3.5-4b-mtp@q5_k_m", "context": 57344, "parallel": 4, "kv": "q8_0"},
    # D12 / plan08 S6: opt-in Qwen3.5-9B-MTP (Q3_K_M), window 32768. parallel=1 is a PLACEHOLDER: the S6 timing run
    # replaces it per D15. Not a run role (no RUN_BACKBONE entry); looked up by backbone key.
    "qwen3.5-9b": {"reader": "qwen3.5-9b-mtp", "context": 32768, "parallel": 4, "kv": "q8_0"},  # D12/D15 (EXP-46 9b/timing.md)
}


def _is_embedder(ident: str) -> bool:
    return "embed" in ident.lower()


def residency_violations(expected: dict[str, Any], loaded: dict[str, dict[str, Any]], need_embedder: bool = True) -> list[str]:
    """Differences between ``lms ps`` output and the expected profile (empty list = exactly as expected)."""
    out: list[str] = []
    readers = {k: v for k, v in loaded.items() if not _is_embedder(k)}
    if expected["reader"] not in readers:
        out.append(f"reader {expected['reader']} not resident (resident: {sorted(readers)})")
    for ident in readers:
        if ident != expected["reader"]:
            out.append(f"unexpected model resident: {ident}")
    info = readers.get(expected["reader"])
    if info:
        if info.get("context") != expected["context"]:
            out.append(f"reader context {info.get('context')} != {expected['context']}")
        if info.get("parallel") not in (None, expected["parallel"]):
            out.append(f"reader parallel {info.get('parallel')} != {expected['parallel']}")
    if need_embedder and not any(_is_embedder(k) for k in loaded):
        out.append("GPU embedder not resident")
    return out


class ResidencyMonitor:
    """Background poll of ``lms ps``: records the peak number of simultaneously resident readers (G5)."""

    def __init__(self, manager: Any, interval_sec: float = 20.0) -> None:
        import threading

        self.manager = manager
        self.interval_sec = interval_sec
        self.max_readers = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _poll(self) -> None:
        try:
            loaded = self.manager.get_loaded_models()
        except Exception:
            return
        if not loaded:
            return
        self.samples += 1
        self.max_readers = max(self.max_readers, sum(1 for k in loaded if not _is_embedder(k)))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._poll()
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self._poll()
        self._thread.start()

    def stop(self) -> int:
        self._poll()
        self._stop.set()
        return self.max_readers
