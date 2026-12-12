"""plan09 steps 4.2 / 4.3 (E-P1, E-S7 test): Test-split report tables (G16: report-only).

Reads:
  - Step 4.2 run dirs: ``output/benchmark_runs/run_*_t42_<group>_<arm>``
    (groups: syn, ctl, lme; 14 arms)
  - Step 4.3 run dirs: ``output/benchmark_runs/run_*_t43_<arm>``
    (StructMemEval state/ledger/tree; 5 equal-budget arms)
  - Test split IDs: ``data/splits/plan08_main_ids_lfm3.json``

Outputs:
  - ``output/v9_runs/EXP-68/reports/test_tables.{json,md}``
  - ``output/v9_runs/EXP-69/reports/E-S7_test.{json,md}`` (when ``t43_*`` dirs exist)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plan09 import a4_a6_decide, s3_decide, s31_judge, sme_report  # noqa: E402
from scripts.plan09_rules import common, e_p1, stats  # noqa: E402
from src.evaluation.plan07_suites.longmemeval import score_longmemeval  # noqa: E402

DEFAULT_BENCHMARK_DIR = ROOT / "output" / "benchmark_runs"
DEFAULT_TEST_IDS_PATH = ROOT / "data" / "splits" / "plan08_main_ids_lfm3.json"
DEFAULT_LME_DATA_PATH = ROOT / "data" / "raw" / "longmemeval" / "longmemeval_s_cleaned.json"
DEFAULT_OUT_DIR = ROOT / "output" / "v9_runs" / "EXP-68" / "reports"
DEFAULT_SME_OUT_DIR = ROOT / "output" / "v9_runs" / "EXP-69" / "reports"

ARM_DENTATE = "dentate"
EQUAL_BUDGET_BASELINES: tuple[str, ...] = (
    "hybrid_rag",
    "base_llm_window",
    "dense_rag",
    "llm_modulo_tools",
    "hipporag2",
)
ORACLE_ARMS: tuple[str, ...] = ("oracle_evidence",)
S8_S9_A6_CONTROL_ARMS: tuple[str, ...] = (
    "esr_render_matched",
    "binary_flag",
    "supersession_filter",
    "edgemem_style",
    "date_recency_hybrid",
    "hybrid_rag_tm",
    "dense_rag_tm",
)
SEPARATE_COMPARISON_ARMS: tuple[str, ...] = ORACLE_ARMS + S8_S9_A6_CONTROL_ARMS
ALL_ARMS: tuple[str, ...] = (ARM_DENTATE,) + EQUAL_BUDGET_BASELINES + SEPARATE_COMPARISON_ARMS
EXCLUDED_FROM_BEST: frozenset[str] = frozenset(SEPARATE_COMPARISON_ARMS)

LME_SUITE = "longmemeval_s"
LME_STATE_TYPES: frozenset[str] = frozenset({"knowledge-update", "temporal-reasoning"})

BABILONG_SUITES: tuple[str, ...] = (
    "babilong_qa1",
    "babilong_qa2",
    "babilong_qa3",
    "babilong_qa15",
    "babilong_qa16",
)
STATE_SYNTHETIC_ROWS: tuple[str, ...] = BABILONG_SUITES + ("ruler_vt",)
STATE_NATURAL_ROWS: tuple[str, ...] = ("longmemeval_ku_tr",)
CONTROLS_ROWS: tuple[str, ...] = (
    "ruler_niah_multikey_3",
    "musique_corpus",
    "2wikimultihopqa_corpus",
    "hotpotqa_corpus",
    "longmemeval_other",
)
ALL_TABLE_ROWS: tuple[str, ...] = STATE_SYNTHETIC_ROWS + STATE_NATURAL_ROWS + CONTROLS_ROWS
ROW_GROUPS: dict[str, list[str]] = {
    "state_synthetic": list(STATE_SYNTHETIC_ROWS),
    "state_natural": list(STATE_NATURAL_ROWS),
    "controls": list(CONTROLS_ROWS),
}

# Plan08 seven-row macro: babilong (qa1,2,3,15,16 pooled), ruler_vt, 4 control suites, longmemeval_s.
PLAN08_SEVEN_ROWS: tuple[str, ...] = (
    "babilong_qa1-3_15-16",
    "ruler_vt",
    "ruler_niah_multikey_3",
    "musique_corpus",
    "2wikimultihopqa_corpus",
    "hotpotqa_corpus",
    "longmemeval_s",
)

_T42_DIR_RE = re.compile(r"^run_\d+_\d+_t42_(syn|ctl|lme)_(.+)$")
_T43_DIR_RE = re.compile(r"^run_\d+_\d+_t43_(.+)$")


def load_test_ids(path: Path | None) -> dict[str, set[str]] | None:
    """Load test sample IDs per suite from plan08_main_ids_lfm3.json."""
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    raw = data.get("sample_ids") or data.get("all_r1_r4_dev_ids") or {}
    out: dict[str, set[str]] = {}
    for suite, ids in raw.items():
        if isinstance(ids, list):
            out[str(suite)] = {str(x) for x in ids}
        elif isinstance(ids, Mapping):
            s_ids = {str(x) for x in (ids.get("test") or ids.get("dev") or [])}
            out[str(suite)] = s_ids
    return out


def discover_t42_run_dirs(benchmark_dir: Path, prefix: str = "t42_") -> dict[str, list[Path]]:
    """Discover non-smoke ``run_*_<prefix><group>_<arm>`` directories grouped by arm.

    ``prefix`` defaults to the R_dev block ``t42_``; extra Reader blocks (step 4.6) use
    ``t46_<reader>_`` (for example ``t46_qwen3.5-4b_``), same group names and arm names.
    """
    pattern = (
        _T42_DIR_RE
        if prefix == "t42_"
        else re.compile(rf"^run_\d+_\d+_{re.escape(prefix)}(syn|ctl|lme)_(.+)$")
    )
    by_arm: dict[str, list[Path]] = collections.defaultdict(list)
    if not benchmark_dir.is_dir():
        return {}
    for child in sorted(benchmark_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("smoke"):
            continue
        m = pattern.match(child.name)
        if m:
            arm = m.group(2)
            by_arm[arm].append(child)
    return dict(by_arm)


def discover_t43_run_dirs(benchmark_dir: Path) -> dict[str, list[Path]]:
    """Discover non-smoke ``run_*_t43_<arm>`` directories grouped by arm."""
    by_arm: dict[str, list[Path]] = collections.defaultdict(list)
    if not benchmark_dir.is_dir():
        return {}
    for child in sorted(benchmark_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("smoke"):
            continue
        m = _T43_DIR_RE.match(child.name)
        if m:
            arm = m.group(1)
            by_arm[arm].append(child)
    return dict(by_arm)


def load_lme_question_types(lme_data_path: Path | None) -> dict[str, str]:
    """Load ``question_id -> question_type`` from LongMemEval JSON if present."""
    if lme_data_path is None or not lme_data_path.is_file():
        return {}
    entries = json.loads(lme_data_path.read_text(encoding="utf8"))
    return {str(e["question_id"]): str(e["question_type"]) for e in entries if e.get("question_id") and e.get("question_type")}


def _parse_judge_label_value(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return 1.0 if float(raw) >= 0.5 else 0.0
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("yes", "correct", "1", "true"):
            return 1.0
        if s in ("no", "incorrect", "0", "false"):
            return 0.0
    return None


def load_lme_judge_labels(path: Path | None) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Load LongMemEval judge labels keyed by item_id and optionally (arm, sample_id)."""
    by_item: dict[str, float] = {}
    by_arm_sid: dict[tuple[str, str], float] = {}
    if path is None or not path.is_file():
        return by_item, by_arm_sid
    for line in path.read_text(encoding="utf8").split("\n"):
        if not line.strip():
            continue
        rec = json.loads(line)
        val = _parse_judge_label_value(rec.get("label") if "label" in rec else rec.get("score"))
        if val is None:
            continue
        iid = rec.get("id") or rec.get("item_id")
        if iid is not None:
            by_item[str(iid)] = val
        if rec.get("arm") is not None and rec.get("sample_id") is not None:
            by_arm_sid[(str(rec["arm"]), str(rec["sample_id"]))] = val
    return by_item, by_arm_sid


def _extract_question_type(
    rec: Mapping[str, Any],
    full_rec: Mapping[str, Any] | None,
    lme_qtypes: Mapping[str, str],
) -> str | None:
    for src in (rec, full_rec):
        if isinstance(src, Mapping):
            if src.get("question_type"):
                return str(src["question_type"])
            md = src.get("metadata")
            if isinstance(md, Mapping) and md.get("question_type"):
                return str(md["question_type"])
    sid = str(rec.get("sample_id") or "")
    return lme_qtypes.get(sid)


def table_row_for_sample(suite: str, question_type: str | None) -> str:
    """Map (suite, question_type) to its E-P1 table row name."""
    if suite == LME_SUITE:
        return "longmemeval_ku_tr" if question_type in LME_STATE_TYPES else "longmemeval_other"
    return suite


def _load_arm_traces(
    run_dirs: Sequence[Path],
    arm: str,
    test_ids: Mapping[str, set[str]] | None,
    lme_qtypes: Mapping[str, str],
    lme_labels_by_item: Mapping[str, float],
    lme_labels_by_arm_sid: Mapping[tuple[str, str], float],
    extract_fired: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load trace rows for one arm keyed by (suite, sample_id)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        if rdir.name.startswith("smoke"):
            continue
        st_path, sf_path, cfg_path = s3_decide._resolve_trace_paths(rdir)
        if st_path is None and sf_path is None:
            continue
        compact_rows = s3_decide._read_jsonl(st_path) if st_path is not None else []
        full_rows = s3_decide._read_jsonl(sf_path) if sf_path is not None else []
        base_rows = compact_rows if compact_rows else full_rows
        cells = s3_decide._current_cell_hashes(base_rows, cfg_path)

        full_by_rowid: dict[str, dict[str, Any]] = {}
        full_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for fr in full_rows:
            if fr.get("row_id"):
                full_by_rowid[str(fr["row_id"])] = fr
            if fr.get("suite") and fr.get("sample_id"):
                fr_arm = str(fr.get("arm_id") or arm)
                full_by_key[(str(fr["suite"]), fr_arm, str(fr["sample_id"]))] = fr

        for rec in base_rows:
            suite = str(rec.get("suite") or "")
            if not suite:
                continue
            rec_arm = str(rec.get("arm_id") or arm)
            if rec_arm != arm:
                continue
            ch = rec.get("cell_hash")
            if ch and (suite, rec_arm) in cells and str(ch) != cells[(suite, rec_arm)]:
                continue
            sid = str(rec.get("sample_id") or "")
            if not sid:
                continue
            if test_ids is not None and suite in test_ids and sid not in test_ids[suite]:
                continue

            full_rec = None
            if rec.get("row_id") and str(rec["row_id"]) in full_by_rowid:
                full_rec = full_by_rowid[str(rec["row_id"])]
            elif (suite, rec_arm, sid) in full_by_key:
                full_rec = full_by_key[(suite, rec_arm, sid)]

            pred = "" if rec.get("prediction") is None else str(rec.get("prediction"))
            qtype = _extract_question_type(rec, full_rec, lme_qtypes)
            row_name = table_row_for_sample(suite, qtype)

            raw_score = rec.get("score")
            score: float | None = float(raw_score) if raw_score is not None else None
            if suite == LME_SUITE:
                item_id = s31_judge.iid(sid, pred)
                if item_id in lme_labels_by_item:
                    score = lme_labels_by_item[item_id]
                elif (arm, sid) in lme_labels_by_arm_sid:
                    score = lme_labels_by_arm_sid[(arm, sid)]
                elif score is None:
                    gt = rec.get("ground_truth")
                    if gt is not None:
                        score = score_longmemeval(
                            pred,
                            {"sample_id": sid, "metadata": {"question_id": sid}, "ground_truth": gt},
                        )["em"]
            if score is None:
                continue

            entry: dict[str, Any] = {
                "suite": suite,
                "row": row_name,
                "sample_id": sid,
                "arm": arm,
                "question_type": qtype,
                "score": score,
                "prompt_key": s3_decide._extract_prompt_key(rec, full_rec),
            }
            if extract_fired:
                entry["fired"] = {
                    mod: a4_a6_decide.module_fired(mod, rec, full_rec)
                    for mod in a4_a6_decide.A4_MODULES
                }
            out[(suite, sid)] = entry
    return out


def _pair_records(
    arm_data: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    arm_a: str,
    arm_b: str,
    rows_filter: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build paired records for ``arm_b - arm_a`` (stats.row_diffs computes b - a)."""
    map_a = arm_data.get(arm_a, {})
    map_b = arm_data.get(arm_b, {})
    allowed = set(rows_filter) if rows_filter is not None else None
    recs: list[dict[str, Any]] = []
    for key in sorted(set(map_a) & set(map_b)):
        ra = map_a[key]
        rb = map_b[key]
        row = str(rb["row"])
        if allowed is not None and row not in allowed:
            continue
        rec: dict[str, Any] = {
            "row": row,
            "id": str(rb["sample_id"]),
            "a": float(ra["score"]),
            "b": float(rb["score"]),
        }
        if ra.get("prompt_key") is not None and rb.get("prompt_key") is not None:
            rec["prompt_a"] = str(ra["prompt_key"])
            rec["prompt_b"] = str(rb["prompt_key"])
        recs.append(rec)
    return recs


def _paired_ci_block(
    arm_data: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    arm_a: str,
    arm_b: str,
    rows_filter: Sequence[str],
) -> dict[str, Any]:
    """Compute pooled and per-row paired 95% bootstrap CI for ``arm_b - arm_a``."""
    recs = _pair_records(arm_data, arm_a, arm_b, rows_filter)
    if not recs:
        return {"pooled": {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}, "rows": {}}
    diffs, _ = stats.row_diffs(recs, zero_identical=True, rows=rows_filter)
    res = stats.pooled_vs_per_row(diffs)
    return {
        "pooled": common.ci_pp(res["pooled"]),
        "rows": {r: common.ci_pp(ci) for r, ci in sorted(res["rows"].items())},
    }


def _select_best_baseline_per_row(
    arm_data: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    rows: Sequence[str],
) -> dict[str, str]:
    """Pick the highest-accuracy equal-budget baseline per row (excluding oracle and S.8/S.9/A.6 arms)."""
    dentate_map = arm_data.get(ARM_DENTATE, {})
    best: dict[str, str] = {}
    for row in rows:
        dentate_n = sum(1 for v in dentate_map.values() if v["row"] == row)
        complete_candidates: list[tuple[float, str]] = []
        fallback_candidates: list[tuple[float, str]] = []
        for arm in EQUAL_BUDGET_BASELINES:
            if arm in EXCLUDED_FROM_BEST:
                continue
            vals = [float(v["score"]) for v in arm_data.get(arm, {}).values() if v["row"] == row]
            if not vals:
                continue
            mean_acc = sum(vals) / len(vals)
            entry = (-mean_acc, arm)
            if dentate_n > 0 and len(vals) >= dentate_n:
                complete_candidates.append(entry)
            else:
                fallback_candidates.append(entry)
        pool = complete_candidates if complete_candidates else fallback_candidates
        if pool:
            best[row] = sorted(pool)[0][1]
    return best


def _e_p1_records(
    arm_data: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    present_rows: Sequence[str],
    best_per_row: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Build E-P1 spec records for Dentate vs best equal-budget baseline per row."""
    dentate_map = arm_data.get(ARM_DENTATE, {})
    records: list[dict[str, Any]] = []
    for key in sorted(dentate_map):
        dr = dentate_map[key]
        row = str(dr["row"])
        if row not in present_rows or row not in best_per_row:
            continue
        best_arm = best_per_row[row]
        br = arm_data.get(best_arm, {}).get(key)
        if br is None:
            continue
        rec: dict[str, Any] = {
            "row": row,
            "id": str(dr["sample_id"]),
            "dentate": float(dr["score"]),
            "baselines": {best_arm: float(br["score"])},
        }
        if dr.get("prompt_key") is not None:
            rec["prompt_b"] = str(dr["prompt_key"])
        if br.get("prompt_key") is not None:
            rec["prompt_baselines"] = {best_arm: str(br["prompt_key"])}
        records.append(rec)
    return records


def compute_seven_row_macro(
    arm_data: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    arms: Sequence[str],
) -> dict[str, Any]:
    """Compute the plan08 seven-row macro (unweighted mean of the 7 row accuracies) per arm."""
    out: dict[str, Any] = {}
    for arm in arms:
        amap = arm_data.get(arm, {})
        if not amap:
            continue
        row_acc: dict[str, float | None] = {}
        row_n: dict[str, int] = {}

        babi_vals = [float(v["score"]) for v in amap.values() if v["suite"] in BABILONG_SUITES]
        row_n["babilong_qa1-3_15-16"] = len(babi_vals)
        row_acc["babilong_qa1-3_15-16"] = (sum(babi_vals) / len(babi_vals)) if babi_vals else None

        for rname in PLAN08_SEVEN_ROWS[1:]:
            vals = [float(v["score"]) for v in amap.values() if v["suite"] == rname]
            row_n[rname] = len(vals)
            row_acc[rname] = (sum(vals) / len(vals)) if vals else None

        valid = [v for v in row_acc.values() if v is not None]
        out[arm] = {
            "macro": (sum(valid) / len(valid)) if len(valid) == len(PLAN08_SEVEN_ROWS) else None,
            "macro_available": (sum(valid) / len(valid)) if valid else None,
            "n_rows_present": len(valid),
            "row_acc": row_acc,
            "row_n": row_n,
        }
    return out


def compute_dentate_fire_rates(
    dentate_map: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-row and pooled Dentate module fire rates from trace metadata."""
    by_row: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for rec in dentate_map.values():
        if "fired" in rec:
            by_row[str(rec["row"])].append(rec)

    out: dict[str, Any] = {"pooled": {}, "per_row": {}}
    all_recs = [rec for recs in by_row.values() for rec in recs]
    for mod in a4_a6_decide.A4_MODULES:
        n_tot = len(all_recs)
        n_fired = sum(1 for r in all_recs if r["fired"].get(mod))
        out["pooled"][mod] = {
            "n_fired": n_fired,
            "n_total": n_tot,
            "fire_rate": (n_fired / n_tot) if n_tot else None,
        }
    for row in sorted(by_row):
        recs = by_row[row]
        n_tot = len(recs)
        out["per_row"][row] = {
            mod: {
                "n_fired": sum(1 for r in recs if r["fired"].get(mod)),
                "n_total": n_tot,
                "fire_rate": (sum(1 for r in recs if r["fired"].get(mod)) / n_tot) if n_tot else None,
            }
            for mod in a4_a6_decide.A4_MODULES
        }
    return out


def build_test_tables(
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    test_ids_path: Path | None = DEFAULT_TEST_IDS_PATH,
    lme_data_path: Path | None = DEFAULT_LME_DATA_PATH,
    lme_judge_labels_path: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    tag_prefix: str = "t42_",
) -> dict[str, Any]:
    """Build E-P1 test tables from ``<tag_prefix>*`` run dirs and write ``test_tables.{json,md}``.

    ``tag_prefix`` is ``t42_`` for R_dev; ``t46_<reader>_`` builds the table of one extra Reader block
    (arms absent from the block are simply not in the table; best baseline is picked among the arms present).
    """
    t42_dirs = discover_t42_run_dirs(benchmark_dir, tag_prefix)
    if ARM_DENTATE not in t42_dirs:
        raise FileNotFoundError(f"No run_*_{tag_prefix}*_dentate directories found in {benchmark_dir}")

    test_ids = load_test_ids(test_ids_path)
    lme_qtypes = load_lme_question_types(lme_data_path)
    lme_by_item, lme_by_arm_sid = load_lme_judge_labels(lme_judge_labels_path)
    lme_judged = lme_judge_labels_path is not None and lme_judge_labels_path.is_file()
    lme_metric_label = "judge" if lme_judged else "EM (judge pending)"

    ordered_arms = [a for a in ALL_ARMS if a in t42_dirs] + sorted(a for a in t42_dirs if a not in ALL_ARMS)
    arm_data: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for arm in ordered_arms:
        loaded = _load_arm_traces(
            t42_dirs[arm],
            arm,
            test_ids,
            lme_qtypes,
            lme_by_item,
            lme_by_arm_sid,
            extract_fired=(arm == ARM_DENTATE),
        )
        if loaded:
            arm_data[arm] = loaded

    present_arms = [a for a in ordered_arms if a in arm_data]
    present_rows = sorted({v["row"] for v in arm_data[ARM_DENTATE].values()})
    active_groups = {
        gname: [r for r in rows if r in present_rows]
        for gname, rows in ROW_GROUPS.items()
    }

    best_per_row = _select_best_baseline_per_row(arm_data, present_rows)
    ep1_recs = _e_p1_records(arm_data, present_rows, best_per_row)
    ep1_verdict = (
        e_p1.evaluate({"records": ep1_recs, "groups": active_groups})
        if ep1_recs and best_per_row
        else {"details": {}, "clauses": {}}
    )

    # Per-arm x row accuracies
    per_row_acc: dict[str, dict[str, dict[str, Any]]] = {}
    for row in present_rows:
        per_row_acc[row] = {}
        for arm in present_arms:
            vals = [float(v["score"]) for v in arm_data[arm].values() if v["row"] == row]
            per_row_acc[row][arm] = {
                "n": len(vals),
                "acc": (sum(vals) / len(vals)) if vals else None,
            }

    # Row-group summaries: accuracy per arm + paired CI of Dentate - each other arm + E-P1 reading
    row_groups_out: dict[str, Any] = {}
    for gname, grows in active_groups.items():
        g_arms: dict[str, Any] = {}
        for arm in present_arms:
            vals = [float(v["score"]) for v in arm_data[arm].values() if v["row"] in grows]
            acc = (sum(vals) / len(vals)) if vals else None
            dentate_minus_arm = (
                _paired_ci_block(arm_data, arm, ARM_DENTATE, grows)
                if arm != ARM_DENTATE and grows
                else None
            )
            g_arms[arm] = {
                "n": len(vals),
                "acc": acc,
                "is_equal_budget_baseline": arm in EQUAL_BUDGET_BASELINES,
                "is_separate_comparison": arm in SEPARATE_COMPARISON_ARMS,
                "dentate_minus_arm": dentate_minus_arm,
            }

        ep1_det = ep1_verdict.get("details", {}).get(gname, {})
        ep1_pooled = ep1_det.get("pooled") or {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}
        ep1_rows = ep1_det.get("rows") or {}

        if gname == "controls":
            row_readings: dict[str, Any] = {}
            for rname in grows:
                rci = ep1_rows.get(rname, {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None})
                lo = rci.get("ci_low_pp")
                passed = stats.non_inferior(lo, e_p1.PER_ROW_MARGIN_PP)
                row_readings[rname] = {
                    **rci,
                    "best_baseline": best_per_row.get(rname),
                    "margin_pp": e_p1.PER_ROW_MARGIN_PP,
                    "pass": passed,
                    "reading": f"{'PASS' if passed else 'FAIL'} (report-only, bound >= {e_p1.PER_ROW_MARGIN_PP:+.1f}pp)",
                }
            pooled_lo = ep1_pooled.get("ci_low_pp")
            pooled_pass = stats.non_inferior(pooled_lo, e_p1.POOLED_MARGIN_PP)
            all_rows_pass = all(v["pass"] for v in row_readings.values()) if row_readings else False
            overall_pass = pooled_pass and all_rows_pass
            ep1_reading = {
                "type": "non_inferiority",
                "report_only": True,
                "pooled": {
                    **ep1_pooled,
                    "margin_pp": e_p1.POOLED_MARGIN_PP,
                    "pass": pooled_pass,
                    "reading": f"{'PASS' if pooled_pass else 'FAIL'} (report-only, bound >= {e_p1.POOLED_MARGIN_PP:+.1f}pp)",
                },
                "rows": row_readings,
                "overall_reading": f"{'PASS' if overall_pass else 'FAIL'} (report-only)",
            }
        else:
            row_readings = {
                rname: {
                    **(ep1_rows.get(rname) or {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}),
                    "best_baseline": best_per_row.get(rname),
                }
                for rname in grows
            }
            ep1_reading = {
                "type": "difference_ci",
                "report_only": True,
                "pooled": ep1_pooled,
                "rows": row_readings,
            }

        row_groups_out[gname] = {
            "rows": grows,
            "best_baseline_per_row": {r: best_per_row[r] for r in grows if r in best_per_row},
            "arms": g_arms,
            "e_p1": ep1_reading,
        }

    report = {
        "split": "test",
        "tag_prefix": tag_prefix,
        "report_only": True,
        "lme_metric": lme_metric_label,
        "bootstrap_resamples": stats.N_BOOT,
        "bootstrap_seed": stats.SEED,
        "arms": present_arms,
        "equal_budget_baselines": [a for a in EQUAL_BUDGET_BASELINES if a in present_arms],
        "separate_comparison_arms": [a for a in SEPARATE_COMPARISON_ARMS if a in present_arms],
        "best_baseline_per_row": best_per_row,
        "row_groups": row_groups_out,
        "per_row_accuracy": per_row_acc,
        "plan08_seven_row_macro": compute_seven_row_macro(arm_data, present_arms),
        "dentate_module_fire_rates": compute_dentate_fire_rates(arm_data[ARM_DENTATE]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_tables.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )
    (out_dir / "test_tables.md").write_text(_render_test_tables_md(report), encoding="utf8")
    return report


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def _fmt_pp_ci(ci: Mapping[str, Any] | None) -> str:
    if not ci or ci.get("mean_pp") is None:
        return "-"
    return f"{ci['mean_pp']:+.2f} [{ci['ci_low_pp']:+.2f}, {ci['ci_high_pp']:+.2f}] (n={ci['n']})"


def _render_test_tables_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# Plan 09 Test Tables (Step 4.2, E-P1, Report-Only)",
        "",
        f"- **LongMemEval_S metric**: {report['lme_metric']}",
        f"- **Bootstrap**: {report['bootstrap_resamples']} resamples, seed {report['bootstrap_seed']} (paired 95% CI, Dentate - arm)",
        "- **Best baseline**: highest-accuracy equal-budget baseline per row (excludes `oracle_evidence` and S.8/S.9/A.6 control arms)",
        "",
    ]

    for gname in ("state_synthetic", "state_natural", "controls"):
        g = report["row_groups"][gname]
        lines.extend([f"## Row Group: `{gname}`", ""])
        ep1 = g["e_p1"]
        if ep1["type"] == "controls" or gname == "controls":
            lines.append(
                f"- **E-P1 Controls Pooled**: {_fmt_pp_ci(ep1['pooled'])} -> **{ep1['pooled']['reading']}**"
            )
            for rname, rinfo in ep1["rows"].items():
                lines.append(
                    f"  - `{rname}` (best={rinfo.get('best_baseline')}): {_fmt_pp_ci(rinfo)} -> **{rinfo['reading']}**"
                )
        else:
            lines.append(f"- **E-P1 Pooled (Dentate - best baseline)**: {_fmt_pp_ci(ep1['pooled'])}")
            for rname, rinfo in ep1["rows"].items():
                lines.append(
                    f"  - `{rname}` (best={rinfo.get('best_baseline')}): {_fmt_pp_ci(rinfo)}"
                )
        lines.extend(
            [
                "",
                "| Arm | Role | n | Acc | Dentate - arm (95% CI, pp) |",
                "|---|---|--:|--:|---:|",
            ]
        )
        for arm in report["arms"]:
            ad = g["arms"].get(arm)
            if not ad:
                continue
            role = (
                "dentate"
                if arm == ARM_DENTATE
                else ("equal-budget" if ad["is_equal_budget_baseline"] else "separate-comparison")
            )
            ci_str = "-" if arm == ARM_DENTATE else _fmt_pp_ci((ad.get("dentate_minus_arm") or {}).get("pooled"))
            lines.append(f"| {arm} | {role} | {ad['n']} | {_fmt_pct(ad['acc'])} | {ci_str} |")
        lines.append("")

    lines.extend(
        [
            "## Per-Row Accuracies",
            "",
            "| Row | Best Baseline | " + " | ".join(report["arms"]) + " |",
            "|---|---|" + "|".join("--:" for _ in report["arms"]) + "|",
        ]
    )
    for row, arm_map in sorted(report["per_row_accuracy"].items()):
        best = report["best_baseline_per_row"].get(row, "-")
        cells = [_fmt_pct((arm_map.get(a) or {}).get("acc")) for a in report["arms"]]
        lines.append(f"| {row} | {best} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.extend(
        [
            "## Supplement: Plan08 Seven-Row Macro",
            "",
            "| Arm | Rows | Seven-Row Macro |",
            "|---|--:|--:|",
        ]
    )
    for arm in report["arms"]:
        md = report["plan08_seven_row_macro"].get(arm)
        if not md:
            continue
        lines.append(
            f"| {arm} | {md['n_rows_present']}/{len(PLAN08_SEVEN_ROWS)} | {_fmt_pct(md['macro_available'])} |"
        )
    lines.append("")

    fire = report["dentate_module_fire_rates"]
    lines.extend(
        [
            "## Dentate Module Fire Rates",
            "",
            "| Module | n_fired | n_total | Fire Rate |",
            "|---|--:|--:|--:|",
        ]
    )
    for mod, info in fire["pooled"].items():
        lines.append(f"| {mod} | {info['n_fired']} | {info['n_total']} | {_fmt_pct(info['fire_rate'])} |")
    lines.append("")
    return "\n".join(lines)


def _load_sme_arm_from_dirs(
    run_dirs: Sequence[Path],
    judge_labels: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rdir in run_dirs:
        if rdir.name.startswith("smoke"):
            continue
        st_path = rdir / "sample_traces.jsonl"
        if not st_path.is_file():
            continue
        for line in st_path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = f"sme_{r['sample_id']}_{hashlib.sha1(str(r['prediction']).encode('utf8')).hexdigest()[:8]}"
            scores = {k: float(v) for k, v in (r.get("scores_all") or {}).items()}
            if "em" not in scores and r.get("score") is not None:
                scores["em"] = float(r["score"])
            if iid in judge_labels:
                scores["judge"] = judge_labels[iid]
            out[str(r["sample_id"])] = {"suite": str(r["suite"]), **scores}
    return out


def build_sme_test_report(
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    sme_judge_labels_path: Path | None = None,
    out_dir: Path = DEFAULT_SME_OUT_DIR,
) -> dict[str, Any] | None:
    """Build E-S7 StructMemEval test report from ``t43_*`` dirs, reusing ``sme_report``."""
    t43_dirs = discover_t43_run_dirs(benchmark_dir)
    if ARM_DENTATE not in t43_dirs:
        return None

    judge_labels: dict[str, float] = {}
    if sme_judge_labels_path is not None and sme_judge_labels_path.is_file():
        for line in sme_judge_labels_path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            val = _parse_judge_label_value(j.get("label"))
            if val is not None and (j.get("item_id") or j.get("id")):
                judge_labels[str(j.get("item_id") or j.get("id"))] = val

    arms = [a for a in sme_report.ARMS if a in t43_dirs]
    data = {arm: _load_sme_arm_from_dirs(t43_dirs[arm], judge_labels) for arm in arms}
    has_judge = bool(judge_labels) and all(
        "judge" in row for row in data[ARM_DENTATE].values()
    )
    metrics_base = tuple(m for m in sme_report.METRICS if m != "judge" or has_judge)

    report: dict[str, Any] = {
        "split": "test",
        "report_only": True,
        "judge_status": "judged" if has_judge else "judge pending",
        "seed": sme_report.SEED,
        "n_boot": sme_report.N_BOOT,
        "arms": arms,
        "suites": {},
    }
    for suite in sme_report.SUITES:
        ids = sorted(i for i, r in data[ARM_DENTATE].items() if r["suite"] == suite)
        if not ids:
            continue
        entry: dict[str, Any] = {"n": len(ids), "n_cases": len({sme_report.case_of(i) for i in ids}), "arms": {}}
        suite_metrics = metrics_base + (("settlement_set_match",) if suite.endswith("ledger") else ())
        for arm in arms:
            ids_a = [i for i in ids if i in data[arm]]
            row: dict[str, Any] = {"n": len(ids_a)}
            for m in suite_metrics:
                if not all(m in data[arm][i] for i in ids_a):
                    continue
                rng = random.Random(sme_report.SEED)
                by_case: dict[str, list[float]] = {}
                for i in ids_a:
                    by_case.setdefault(sme_report.case_of(i), []).append(data[arm][i][m])
                mean, lo, hi = sme_report.boot_ci(by_case, rng)
                row[m] = {"mean": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)]}
                if arm != ARM_DENTATE and all(m in data[ARM_DENTATE][i] for i in ids_a):
                    rng = random.Random(sme_report.SEED)
                    diff: dict[str, list[float]] = {}
                    for i in ids_a:
                        diff.setdefault(sme_report.case_of(i), []).append(
                            data[ARM_DENTATE][i][m] - data[arm][i][m]
                        )
                    dm, dlo, dhi = sme_report.boot_ci(diff, rng)
                    row[m]["dentate_minus_arm"] = {"mean": round(dm, 4), "ci": [round(dlo, 4), round(dhi, 4)]}
            entry["arms"][arm] = row
        report["suites"][suite] = entry

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "E-S7_test.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n",
        encoding="utf8",
    )
    primary = "judge" if has_judge else "contains"
    md_lines = [
        "# E-S7 StructMemEval test report (report-only, G16)",
        "",
        f"Test split; judge status: **{report['judge_status']}**; primary metric in table: `{primary}`.",
        "CIs: case-clustered bootstrap (2000 resamples, seed 20261123).",
        "",
    ]
    for suite, e in report["suites"].items():
        md_lines.extend(
            [
                f"## {suite} (n = {e['n']}, cases = {e['n_cases']})",
                "",
                "| arm | judge | em | contains | Dentate - arm (primary) |",
                "|---|---|---|---|---|",
            ]
        )
        for arm, r in e["arms"].items():
            def _f(m: str) -> str:
                x = r.get(m)
                return "-" if not x else f"{100 * x['mean']:.1f} [{100 * x['ci'][0]:.1f}, {100 * x['ci'][1]:.1f}]"

            def _d(m: str) -> str:
                x = (r.get(m) or {}).get("dentate_minus_arm")
                return "-" if not x else f"{100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"

            md_lines.append(f"| {arm} | {_f('judge')} | {_f('em')} | {_f('contains')} | {_d(primary)} |")
        md_lines.append("")
    (out_dir / "E-S7_test.md").write_text("\n".join(md_lines), encoding="utf8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build plan09 test-split E-P1 and E-S7 report tables")
    ap.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    ap.add_argument("--test-ids", type=Path, default=DEFAULT_TEST_IDS_PATH)
    ap.add_argument("--lme-data", type=Path, default=DEFAULT_LME_DATA_PATH)
    ap.add_argument("--lme-judge-labels", type=Path, default=None)
    ap.add_argument("--sme-judge-labels", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sme-out-dir", type=Path, default=DEFAULT_SME_OUT_DIR)
    ap.add_argument(
        "--tag-prefix",
        default="t42_",
        help="run-dir tag prefix: t42_ (R_dev, default) or t46_<reader>_ (extra Reader block, e.g. t46_qwen3.5-4b_); "
        "a non-default prefix skips the StructMemEval report",
    )
    args = ap.parse_args(argv)

    build_test_tables(
        benchmark_dir=args.benchmark_dir,
        test_ids_path=args.test_ids,
        lme_data_path=args.lme_data,
        lme_judge_labels_path=args.lme_judge_labels,
        out_dir=args.out_dir,
        tag_prefix=args.tag_prefix,
    )
    if args.tag_prefix == "t42_":
        build_sme_test_report(
            benchmark_dir=args.benchmark_dir,
            sme_judge_labels_path=args.sme_judge_labels,
            out_dir=args.sme_out_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
