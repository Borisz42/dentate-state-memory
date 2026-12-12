"""plan09 E-S8 / E-S9: render-matched, binary-flag, and cheap-baseline dev decision pipeline (step 3.8, report-only).

Rules (plans/plan09/rules.md, verbatim binding):
  E-S8: Report-only, pre-registered: render term and mechanism residual with paired 95 % CIs,
    per question class (current / provenance) and pooled. Mechanism residual CI above 0 ->
    "the interval / functional-slot mechanism adds accuracy beyond presentation"; CI spans 0 ->
    H1 fallback wording; the binary-flag arm decides whether intervals matter for provenance questions.
  E-S9: Report-only; predictions committed first. All three arms join the main tables with paired
    CIs against Dentate. If the supersession filter is within the CI of Dentate on the state rows,
    the paper may not claim that stating the current value adds anything beyond filtering stale
    evidence; if date-recency Hybrid is within the CI on LongMemEval KU + TR, the paper attributes
    the KU / TR gain to the dates (S.1), not to the store; if EdgeMem-style is within the CI on
    the state-natural rows, the paper says state tracking does not help there.

Subcommands:
  build   - pair Dentate, Hybrid, and the 5 S.8/S.9 arms on dev_ids, reuse EXP-53/judge31 labels
            for already-judged (sample_id, prediction) pairs (G44), and write unique unlabelled
            LongMemEval_S items to output/v9_runs/EXP-54/judge_s89/items.jsonl.
  judge   - run scripts/judge/harness.py over judge_s89/items.jsonl (resumable).
  analyze - compute per-arm per-suite/pooled accuracy + CIs, E-S8 contrasts, E-S9 contrasts,
            and integrity checks; write output/v9_runs/EXP-54/reports/E-S8_E-S9.{json,md}.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.judge import harness  # noqa: E402
from scripts.plan09 import s3_decide  # noqa: E402
from scripts.plan09_rules import common, stats  # noqa: E402
from src.evaluation.layer3 import row_group  # noqa: E402
from src.evaluation.plan07_suites.longmemeval import is_abstention_id  # noqa: E402

E_S8_RULE_TEXT = (
    "Report-only, pre-registered: render term and mechanism residual with paired 95 % CIs, "
    "per question class (current / provenance) and pooled. Mechanism residual CI above 0 -> "
    "\"the interval / functional-slot mechanism adds accuracy beyond presentation\"; CI spans 0 -> "
    "H1 fallback wording; the binary-flag arm decides whether intervals matter for provenance questions."
)
E_S9_RULE_TEXT = (
    "Report-only; predictions committed first. All three arms join the main tables with paired CIs "
    "against Dentate. If the supersession filter is within the CI of Dentate on the state rows, "
    "the paper may not claim that stating the current value adds anything beyond filtering stale "
    "evidence; if date-recency Hybrid is within the CI on LongMemEval KU + TR, the paper attributes "
    "the KU / TR gain to the dates (S.1), not to the store; if EdgeMem-style is within the CI on "
    "the state-natural rows, the paper says state tracking does not help there."
)

ARM_DENTATE = s3_decide.ARM_DENTATE
ARM_HYBRID = s3_decide.ARM_HYBRID
LME_SUITE = s3_decide.LME_SUITE
ALL_SUITES = s3_decide.ALL_SUITES
STATE_SYNTHETIC_SUITES = s3_decide.STATE_SYNTHETIC_SUITES
CONTROLS_SUITES = s3_decide.CONTROLS_SUITES

S8_ARMS: tuple[str, ...] = ("esr_render_matched", "binary_flag")
S9_ARMS: tuple[str, ...] = ("supersession_filter", "edgemem_style", "date_recency_hybrid")
NEW_ARMS: tuple[str, ...] = S8_ARMS + S9_ARMS
ALL_ARMS: tuple[str, ...] = ("dentate", "hybrid") + NEW_ARMS

STATE_NATURAL_SUITES: tuple[str, ...] = ("babilong_qa1", "babilong_qa2", "babilong_qa3")
LME_STATE_TYPES: frozenset[str] = frozenset({"knowledge-update", "temporal-reasoning"})

LENGTH_FAILURE_SUITE = "babilong_qa3"
LENGTH_FAILURE_ID = "babilong_qa3_qa3_128k_037"
LENGTH_FAILURE_SHORT_ID = "qa3_128k_037"
LENGTH_FAILURE_ARMS: tuple[str, ...] = ("supersession_filter", "date_recency_hybrid")

BOOTSTRAP_SEED = stats.SEED
BOOTSTRAP_RESAMPLES = stats.N_BOOT

DEFAULT_BENCHMARK_DIR = ROOT / "output/benchmark_runs"
DEFAULT_DATA_PATH = ROOT / "data/raw/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_DEV_IDS_PATH = ROOT / "output/v9_runs/dev_ids.json"
DEFAULT_BASE_JUDGE_DIR = ROOT / "output/v9_runs/EXP-53/judge31"
DEFAULT_EXP_DIR = ROOT / "output/v9_runs/EXP-54"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "judge_s89"
DEFAULT_REPORTS_DIR = DEFAULT_EXP_DIR / "reports"
DEFAULT_JUDGE_MODEL = harness.DEFAULT_MODEL
DEFAULT_PROTOCOL = "longmemeval_yesno"

_RUN_DIR_RE = re.compile(r"^run_\d+_\d+_(.+)$")

QUESTION_CLASS_MAPPING_NOTE = (
    "No suite in src/evaluation/plan07_suites or sample_traces.jsonl carries a 'current' vs 'provenance' "
    "question-class field (only longmemeval_s carries question_type). Per G33 (no invented keyword lists), "
    "question_class is derived strictly from existing row metadata (suite, question_type): "
    "'current' = babilong_qa1, babilong_qa2, babilong_qa3, plus longmemeval_s rows with question_type in "
    "{'knowledge-update', 'temporal-reasoning'} (the state-natural / qa1-3 rows named in the rules); "
    "'other' = all remaining rows (babilong_qa15, babilong_qa16, ruler_vt, remaining longmemeval_s types, "
    "and controls). Because no provenance class field exists in metadata, 'provenance' is not separately "
    "identifiable without a keyword list."
)


def _discover_runs_by_suffix(benchmark_dir: Path, suffix: str) -> list[Path]:
    """Find run_*_<suffix> directories in benchmark_dir, strictly excluding smoke_* runs."""
    if not benchmark_dir.is_dir():
        return []
    matches: list[Path] = []
    for child in sorted(benchmark_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if child.name.startswith("smoke"):
            continue
        m = _RUN_DIR_RE.match(child.name)
        if m and m.group(1) == suffix:
            matches.append(child)
    return matches


def discover_s89_run_dirs(benchmark_dir: Path = DEFAULT_BENCHMARK_DIR) -> dict[str, list[Path]]:
    """Discover baseline and S.8/S.9 run directories under benchmark_dir (never smoke_s89_*)."""
    mapping: dict[str, list[Path]] = {
        "dentate_cal": _discover_runs_by_suffix(benchmark_dir, "cal_dentate"),
        "dentate_lme": _discover_runs_by_suffix(benchmark_dir, "lme_dentate"),
        "hybrid_cal": _discover_runs_by_suffix(benchmark_dir, "cal_hybrid_rag"),
        "hybrid_lme": _discover_runs_by_suffix(benchmark_dir, "lme_hybrid_rag"),
    }
    for arm in NEW_ARMS:
        mapping[arm] = _discover_runs_by_suffix(benchmark_dir, f"s89_{arm}")
    missing = [k for k, v in mapping.items() if not v]
    if missing:
        raise FileNotFoundError(f"Missing run_* directories in {benchmark_dir} for: {', '.join(missing)}")
    return mapping


def _load_traces_flexible(
    run_dirs: Sequence[Path],
    dev_ids: Mapping[str, set[str]],
    *,
    arm: str | None = None,
    include_suites: set[str] | None = None,
    exclude_suites: set[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load dev trace rows keyed by (suite, sample_id), optionally filtering by arm and suite."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        if rdir.name.startswith("smoke"):
            raise ValueError(f"Refusing to load smoke run directory: {rdir.name}")
        st_path, sf_path, cfg_path = s3_decide._resolve_trace_paths(rdir)
        if st_path is None and sf_path is None:
            raise FileNotFoundError(f"Neither sample_traces.jsonl nor sample_traces_full.jsonl found in {rdir}")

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
                fr_arm = str(fr.get("arm_id") or arm or "")
                full_by_key[(str(fr["suite"]), fr_arm, str(fr["sample_id"]))] = fr

        for rec in base_rows:
            suite = str(rec.get("suite") or "")
            if not suite:
                continue
            if include_suites is not None and suite not in include_suites:
                continue
            if exclude_suites is not None and suite in exclude_suites:
                continue
            rec_arm = str(rec.get("arm_id") or arm or "")
            if arm is not None and rec_arm != arm:
                continue
            ch = rec.get("cell_hash")
            if ch and (suite, rec_arm) in cells and str(ch) != cells[(suite, rec_arm)]:
                continue
            sid = str(rec.get("sample_id") or "")
            allowed = dev_ids.get(suite)
            if allowed is not None and sid not in allowed:
                continue

            full_rec = None
            if rec.get("row_id") and str(rec["row_id"]) in full_by_rowid:
                full_rec = full_by_rowid[str(rec["row_id"])]
            elif (suite, rec_arm, sid) in full_by_key:
                full_rec = full_by_key[(suite, rec_arm, sid)]

            gt = rec.get("ground_truth")
            if gt is None and full_rec is not None:
                gt = full_rec.get("ground_truth")
            pred = "" if rec.get("prediction") is None else str(rec.get("prediction"))

            out[(suite, sid)] = {
                "suite": suite,
                "sample_id": sid,
                "arm_id": rec_arm,
                "run": rdir.name if rdir.is_dir() else rdir.parent.name,
                "prediction": pred,
                "score": float(rec["score"]) if rec.get("score") is not None else None,
                "ground_truth": gt,
                "question_type": rec.get("question_type"),
                "prompt_key": s3_decide._extract_prompt_key(rec, full_rec),
            }
    return out


def classify_question(suite: str, question_type: str | None) -> str:
    """Derive E-S8 question class strictly from existing row metadata (never a keyword list)."""
    if suite in STATE_NATURAL_SUITES:
        return "current"
    if suite == LME_SUITE and question_type in LME_STATE_TYPES:
        return "current"
    return "other"


def is_state_natural_row(suite: str, question_type: str | None) -> bool:
    """State-natural rows (layer3 convention, E-S9): LongMemEval_S knowledge-update + temporal-reasoning ONLY."""
    return suite == LME_SUITE and question_type in LME_STATE_TYPES


def is_state_synthetic_row(suite: str) -> bool:
    """State-synthetic rows (layer3 convention): babilong qa1/2/3/15/16 and ruler_vt."""
    return suite in STATE_SYNTHETIC_SUITES


def is_state_row(suite: str, question_type: str | None) -> bool:
    """'The state rows' of E-S9 (supersession filter): state-synthetic + state-natural."""
    return is_state_synthetic_row(suite) or is_state_natural_row(suite, question_type)


def is_lme_ku_tr_row(suite: str, question_type: str | None) -> bool:
    return suite == LME_SUITE and question_type in LME_STATE_TYPES


def _load_known_base_items(
    base_rows_path: Path,
    base_judge_dir: Path | None,
) -> tuple[dict[tuple[str, str], str], set[str]]:
    """Return ((arm, sample_id) -> item_id for condition=='new', set of labelled item_ids)."""
    by_arm_sid: dict[tuple[str, str], str] = {}
    new_row_items: set[str] = set()
    if base_rows_path.is_file():
        for r in s3_decide._read_jsonl(base_rows_path):
            if r.get("condition") == "new":
                iid_val = str(r["item"])
                by_arm_sid[(str(r.get("arm") or ""), str(r["sample_id"]))] = iid_val
                new_row_items.add(iid_val)

    labelled_items: set[str] = set()
    if base_judge_dir is not None and base_judge_dir.is_dir() and harness._key_file(base_judge_dir).is_file():
        raw_recs, _ = harness._load_parsed_records(base_judge_dir, include_anchors=False)
        labelled_items = {str(r["id"]) for r in raw_recs if r.get("label") in ("yes", "no")}
    return by_arm_sid, (labelled_items if labelled_items else new_row_items)


def _parse_arm_override(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--arm-dir must be ARM=PATH, got {raw!r}")
    arm, path_str = raw.split("=", 1)
    arm = arm.strip()
    if arm not in NEW_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {', '.join(NEW_ARMS)}")
    return arm, Path(path_str.strip())


def build(
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    dentate_cal_dirs: Sequence[Path] | None = None,
    dentate_lme_dirs: Sequence[Path] | None = None,
    hybrid_cal_dirs: Sequence[Path] | None = None,
    hybrid_lme_dirs: Sequence[Path] | None = None,
    arm_dirs: Mapping[str, Sequence[Path]] | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
    dev_ids_path: Path = DEFAULT_DEV_IDS_PATH,
    base_rows_path: Path = DEFAULT_BASE_JUDGE_DIR / "rows.jsonl",
    base_judge_dir: Path = DEFAULT_BASE_JUDGE_DIR / "run",
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Pair Dentate, Hybrid, and all 5 S.8/S.9 arms on dev_ids; emit unlabelled LME judge items."""
    discovered = discover_s89_run_dirs(benchmark_dir) if any(
        x is None for x in (dentate_cal_dirs, dentate_lme_dirs, hybrid_cal_dirs, hybrid_lme_dirs)
    ) or arm_dirs is None else {}

    d_cal = list(dentate_cal_dirs) if dentate_cal_dirs is not None else discovered["dentate_cal"]
    d_lme = list(dentate_lme_dirs) if dentate_lme_dirs is not None else discovered["dentate_lme"]
    h_cal = list(hybrid_cal_dirs) if hybrid_cal_dirs is not None else discovered["hybrid_cal"]
    h_lme = list(hybrid_lme_dirs) if hybrid_lme_dirs is not None else discovered["hybrid_lme"]
    resolved_arms: dict[str, list[Path]] = {
        arm: list(arm_dirs[arm]) if (arm_dirs is not None and arm in arm_dirs) else discovered[arm]
        for arm in NEW_ARMS
    }

    dev_ids = s3_decide._load_dev_ids(dev_ids_path)
    lme_data: dict[str, dict[str, Any]] = {}
    if data_path.is_file():
        lme_data = {str(e["question_id"]): e for e in json.loads(data_path.read_text(encoding="utf8"))}

    arm_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    d_map = _load_traces_flexible(d_cal, dev_ids, arm=ARM_DENTATE, exclude_suites={LME_SUITE})
    d_map.update(_load_traces_flexible(d_lme, dev_ids, arm=ARM_DENTATE, include_suites={LME_SUITE}))
    arm_maps["dentate"] = d_map

    h_map = _load_traces_flexible(h_cal, dev_ids, arm=ARM_HYBRID, exclude_suites={LME_SUITE})
    h_map.update(_load_traces_flexible(h_lme, dev_ids, arm=ARM_HYBRID, include_suites={LME_SUITE}))
    arm_maps["hybrid"] = h_map

    for arm in NEW_ARMS:
        arm_maps[arm] = _load_traces_flexible(resolved_arms[arm], dev_ids, arm=None)

    expected_keys = sorted(
        (suite, sid)
        for suite, ids in dev_ids.items()
        if suite in ALL_SUITES
        for sid in ids
    )
    key_sets = {arm: set(arm_maps[arm].keys()) for arm in ALL_ARMS}
    common_keys = sorted(set.intersection(*key_sets.values()))
    if not common_keys:
        raise ValueError("No overlapping dev (suite, sample_id) rows across all 7 arms")

    base_by_arm_sid, known_labelled = _load_known_base_items(base_rows_path, base_judge_dir)

    rows: list[dict[str, Any]] = []
    items: dict[str, dict[str, Any]] = {}
    reused_labels = 0

    def _maybe_add_lme_item(sid: str, pred: str, gt_fallback: Any) -> tuple[str, bool]:
        item_id = s3_decide.iid(sid, pred)
        if item_id in known_labelled:
            return item_id, True
        if item_id not in items and sid in lme_data:
            e = lme_data[sid]
            items[item_id] = {
                "id": item_id,
                "arm": "u",
                "question_type": str(e["question_type"]),
                "abstention": is_abstention_id(sid),
                "question": e["question"],
                "answer": str(e["answer"] if e.get("answer") is not None else gt_fallback or ""),
                "response": pred,
            }
        return item_id, False

    for suite, sid in common_keys:
        dr = arm_maps["dentate"][(suite, sid)]
        qtype = dr.get("question_type")
        if suite == LME_SUITE and sid in lme_data:
            qtype = lme_data[sid].get("question_type", qtype)
        gt = dr.get("ground_truth")
        if gt is None and suite == LME_SUITE and sid in lme_data:
            gt = lme_data[sid].get("answer")

        qclass = classify_question(suite, str(qtype) if qtype is not None else None)
        row: dict[str, Any] = {
            "suite": suite,
            "sample_id": sid,
            "qtype": qtype,
            "row_group": row_group(suite, str(qtype) if qtype is not None else None),
            "question_class": qclass,
            "state_natural": is_state_natural_row(suite, str(qtype) if qtype is not None else None),
            "state_synthetic": is_state_synthetic_row(suite),
            "state_row": is_state_row(suite, str(qtype) if qtype is not None else None),
            "lme_ku_tr": is_lme_ku_tr_row(suite, str(qtype) if qtype is not None else None),
            "abs": is_abstention_id(sid) if suite == LME_SUITE else False,
            "ground_truth": gt,
        }

        for arm in ALL_ARMS:
            rec = arm_maps[arm][(suite, sid)]
            pred = rec["prediction"]
            row[f"{arm}_pred"] = pred
            row[f"{arm}_score"] = rec["score"]
            row[f"{arm}_prompt"] = rec["prompt_key"]
            row[f"{arm}_run"] = rec["run"]

            if suite == LME_SUITE:
                if arm == "dentate":
                    item_id = base_by_arm_sid.get((ARM_DENTATE, sid)) or s3_decide.iid(sid, pred)
                    if item_id not in known_labelled:
                        item_id, _ = _maybe_add_lme_item(sid, pred, gt)
                elif arm == "hybrid":
                    item_id = base_by_arm_sid.get((ARM_HYBRID, sid)) or s3_decide.iid(sid, pred)
                    if item_id not in known_labelled:
                        item_id, _ = _maybe_add_lme_item(sid, pred, gt)
                else:
                    item_id, reused = _maybe_add_lme_item(sid, pred, gt)
                    if reused:
                        reused_labels += 1
                row[f"{arm}_item"] = item_id

        rows.append(row)

    integrity_meta = {
        "expected_dev_count": len(expected_keys),
        "arm_counts": {arm: len(arm_maps[arm]) for arm in ALL_ARMS},
        "paired_count": len(rows),
        "all_ids_match_expected": all(key_sets[arm] == set(expected_keys) for arm in ALL_ARMS),
        "all_ids_identical_across_arms": all(key_sets[arm] == key_sets["dentate"] for arm in ALL_ARMS),
        "runs_used": {
            arm: sorted({r["run"] for r in arm_maps[arm].values()})
            for arm in ALL_ARMS
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(items.values(), key=lambda x: x["id"])
    s3_decide._write_jsonl(out_dir / "rows.jsonl", rows)
    s3_decide._write_jsonl(out_dir / "items.jsonl", sorted_items)
    (out_dir / "build_meta.json").write_text(
        json.dumps(integrity_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    summary = {
        "n_paired": len(rows),
        "n_lme_paired": sum(1 for r in rows if r["suite"] == LME_SUITE),
        "n_reused_lme_predictions": reused_labels,
        "n_items": len(sorted_items),
        "integrity": integrity_meta,
        "out_dir": str(out_dir),
    }
    print(
        f"build: paired={len(rows)} lme={summary['n_lme_paired']} "
        f"reused_lme={reused_labels} unique_items={len(sorted_items)} out={out_dir}"
    )
    return summary


def judge(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    items_path: Path | None = None,
    judge_dir: Path | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    protocol: str = DEFAULT_PROTOCOL,
    parallel: int = 4,
    per_call: int = 8,
    seed: int = 0,
    max_attempts: int = harness.DEFAULT_MAX_ATTEMPTS,
    max_prompt_chars: int = harness.MAX_PROMPT_CHARS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the judge harness over judge_s89/items.jsonl (re-using s3_decide.judge)."""
    return s3_decide.judge(
        out_dir=out_dir,
        items_path=items_path,
        judge_dir=judge_dir,
        model=model,
        protocol=protocol,
        parallel=parallel,
        per_call=per_call,
        seed=seed,
        max_attempts=max_attempts,
        max_prompt_chars=max_prompt_chars,
        overwrite=overwrite,
    )


def _load_all_judge_labels(
    judge_dir: Path,
    base_judge_dir: Path,
    judge_model: str | None,
) -> tuple[str | None, dict[str, int]]:
    """Load baseline + new-arm judge labels, enforcing a single judge model."""
    selected_model, base_label, new_label = s3_decide._load_judge_labels(
        judge_dir, base_judge_dir, judge_model
    )
    merged = dict(base_label)
    merged.update(new_label)
    return selected_model, merged


def _resolve_arm_acc(
    row: Mapping[str, Any],
    arm: str,
    labels: Mapping[str, int],
) -> float | None:
    if row["suite"] != LME_SUITE:
        sc = row.get(f"{arm}_score")
        return float(sc) if sc is not None else None
    item_id = row.get(f"{arm}_item")
    lbl = labels.get(str(item_id)) if item_id is not None else None
    return float(lbl) if lbl is not None else None


def _build_pair_records(
    enriched: Sequence[Mapping[str, Any]],
    a_arm: str,
    b_arm: str,
) -> list[dict[str, Any]]:
    """Build records for b_arm - a_arm (stats.row_diffs computes b - a)."""
    recs: list[dict[str, Any]] = []
    for r in enriched:
        va = r.get(f"{a_arm}_acc")
        vb = r.get(f"{b_arm}_acc")
        if va is None or vb is None:
            continue
        rec: dict[str, Any] = {
            "row": str(r["suite"]),
            "id": str(r["sample_id"]),
            "a": float(va),
            "b": float(vb),
        }
        pa = r.get(f"{a_arm}_prompt")
        pb = r.get(f"{b_arm}_prompt")
        if pa is not None and pb is not None:
            rec["prompt_a"] = str(pa)
            rec["prompt_b"] = str(pb)
        recs.append(rec)
    return recs


def _paired_ci_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pooled (stratified by suite) and per-suite paired 95% bootstrap CIs (b - a)."""
    if not records:
        return {
            "pooled": {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None, "contains_zero": None},
            "per_suite": {},
        }
    diffs, counts = stats.row_diffs(records, zero_identical=True)
    pooled_ci = stats.pooled_bootstrap_ci(diffs, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    pooled_pp = common.ci_pp(pooled_ci)
    pooled_pp["contains_zero"] = _ci_contains_zero(pooled_pp)
    pooled_pp["above_zero"] = stats.ci_above_zero(pooled_pp["ci_low_pp"])

    per_suite: dict[str, Any] = {}
    for suite in sorted(diffs):
        sci = stats.paired_bootstrap_ci(diffs[suite], n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        spp = common.ci_pp(sci)
        spp["contains_zero"] = _ci_contains_zero(spp)
        spp["counts"] = counts.get(suite, {})
        per_suite[suite] = spp

    return {"pooled": pooled_pp, "per_suite": per_suite}


def _ci_contains_zero(ci_pp_dict: Mapping[str, Any]) -> bool | None:
    lo = ci_pp_dict.get("ci_low_pp")
    hi = ci_pp_dict.get("ci_high_pp")
    if lo is None or hi is None:
        return None
    return bool(lo <= 0.0 <= hi)


def _subset_pooled_ci(
    enriched: Sequence[Mapping[str, Any]],
    a_arm: str,
    b_arm: str,
) -> dict[str, Any]:
    recs = _build_pair_records(enriched, a_arm, b_arm)
    if not recs:
        return {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None, "contains_zero": None, "above_zero": False}
    diffs, counts = stats.row_diffs(recs, zero_identical=True)
    ci = stats.pooled_bootstrap_ci(diffs, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    out = common.ci_pp(ci)
    out["contains_zero"] = _ci_contains_zero(out)
    out["above_zero"] = stats.ci_above_zero(out["ci_low_pp"])
    out["n_changed_prompts"] = sum(c.get("changed", 0) for c in counts.values())
    return out


def _per_arm_summary(enriched: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in enriched:
        by_suite[str(r["suite"])].append(r)

    out: dict[str, Any] = {}
    for arm in ALL_ARMS:
        all_vals = [float(r[f"{arm}_acc"]) for r in enriched if r.get(f"{arm}_acc") is not None]
        per_suite_acc: dict[str, Any] = {}
        for suite in sorted(by_suite):
            vals = [float(r[f"{arm}_acc"]) for r in by_suite[suite] if r.get(f"{arm}_acc") is not None]
            per_suite_acc[suite] = {
                "n": len(vals),
                "acc": (sum(vals) / len(vals)) if vals else None,
            }

        vs_dentate = _paired_ci_summary(_build_pair_records(enriched, "dentate", arm))
        vs_hybrid = _paired_ci_summary(_build_pair_records(enriched, "hybrid", arm))
        out[arm] = {
            "pooled_n": len(all_vals),
            "pooled_acc": (sum(all_vals) / len(all_vals)) if all_vals else None,
            "per_suite_acc": per_suite_acc,
            "minus_dentate": vs_dentate,
            "minus_hybrid": vs_hybrid,
        }
    return out


def _e_s8_section(enriched: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    contrasts = {
        "render_term": ("hybrid", "esr_render_matched", "esr_render_matched - hybrid"),
        "mechanism_residual": ("esr_render_matched", "dentate", "dentate - esr_render_matched"),
        "binary_flag_minus_esr_render_matched": ("esr_render_matched", "binary_flag", "binary_flag - esr_render_matched"),
        "dentate_minus_binary_flag": ("binary_flag", "dentate", "dentate - binary_flag"),
    }
    by_class: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in enriched:
        by_class[str(r.get("question_class") or "other")].append(r)

    results: dict[str, Any] = {}
    for cname, (a_arm, b_arm, formula) in contrasts.items():
        results[cname] = {
            "formula": formula,
            "pooled": _subset_pooled_ci(enriched, a_arm, b_arm),
            "per_question_class": {
                qcls: _subset_pooled_ci(by_class[qcls], a_arm, b_arm)
                for qcls in sorted(by_class)
            },
        }

    mech_pooled = results["mechanism_residual"]["pooled"]
    mech_above = bool(mech_pooled.get("above_zero"))
    if mech_above:
        mech_wording = "the interval / functional-slot mechanism adds accuracy beyond presentation"
    else:
        mech_wording = (
            "H1 fallback wording applies: mechanism residual CI spans 0, so derived views / presentation "
            "carry the gain without statistically separating the interval / functional-slot mechanism beyond presentation"
        )

    bin_vs_render = results["binary_flag_minus_esr_render_matched"]["pooled"]
    dent_vs_bin = results["dentate_minus_binary_flag"]["pooled"]
    if dent_vs_bin.get("above_zero"):
        bin_wording = "Dentate > binary_flag (CI above 0): intervals add accuracy beyond a binary current/stale flag."
    else:
        bin_wording = "Dentate - binary_flag CI spans 0 (or <= 0): intervals do not separate from a binary flag on this slice."

    return {
        "rule": "E-S8",
        "rule_text": E_S8_RULE_TEXT,
        "question_class_mapping": QUESTION_CLASS_MAPPING_NOTE,
        "contrasts": results,
        "mechanism_residual_ci_above_zero": mech_above,
        "mechanism_wording": mech_wording,
        "binary_flag_vs_render_pooled_above_zero": bool(bin_vs_render.get("above_zero")),
        "binary_flag_wording": bin_wording,
    }


def _e_s9_section(enriched: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    state_natural_rows = [r for r in enriched if r.get("state_natural")]
    state_synthetic_rows = [r for r in enriched if r.get("state_synthetic")]
    state_rows = [r for r in enriched if r.get("state_row")]
    lme_ku_tr_rows = [r for r in enriched if r.get("lme_ku_tr")]

    # rule E-S9: the supersession filter is judged on "the state rows" (state-synthetic + state-natural); the two parts are
    # reported separately below (descriptive). EdgeMem-style is judged on the state-natural rows (LongMemEval KU + TR).
    sup_ci = _subset_pooled_ci(state_rows, "dentate", "supersession_filter")
    sup_ci_synth = _subset_pooled_ci(state_synthetic_rows, "dentate", "supersession_filter")
    sup_ci_nat = _subset_pooled_ci(state_natural_rows, "dentate", "supersession_filter")
    edge_ci_synth = _subset_pooled_ci(state_synthetic_rows, "dentate", "edgemem_style")
    sup_within = bool(sup_ci.get("contains_zero"))
    sup_wording = (
        "Supersession filter is within the CI of Dentate on the state rows: the paper may not claim "
        "that stating the current value adds anything beyond filtering stale evidence."
        if sup_within
        else "Supersession filter is outside the CI of Dentate on the state rows: stating the current "
        "value differs from filtering stale evidence."
    )

    date_ci = _subset_pooled_ci(lme_ku_tr_rows, "dentate", "date_recency_hybrid")
    date_within = bool(date_ci.get("contains_zero"))
    date_wording = (
        "Date-recency Hybrid is within the CI on LongMemEval KU + TR: the paper attributes the KU / TR "
        "gain to the dates (S.1), not to the store."
        if date_within
        else "Date-recency Hybrid is outside the CI on LongMemEval KU + TR: the store differs from "
        "dates (S.1) alone on KU + TR."
    )

    edge_ci = _subset_pooled_ci(state_natural_rows, "dentate", "edgemem_style")
    edge_within = bool(edge_ci.get("contains_zero"))
    edge_wording = (
        "EdgeMem-style is within the CI on the state-natural rows: the paper says state tracking does not help there."
        if edge_within
        else "EdgeMem-style is outside the CI on the state-natural rows: Dentate state tracking differs from EdgeMem-style there."
    )

    return {
        "rule": "E-S9",
        "rule_text": E_S9_RULE_TEXT,
        "state_natural_definition": "longmemeval_s (knowledge-update, temporal-reasoning) only (layer3 convention)",
        "state_rows_definition": "state-synthetic (babilong_qa1, qa2, qa3, qa15, qa16, ruler_vt) + state-natural",
        "lme_ku_tr_definition": "longmemeval_s (knowledge-update, temporal-reasoning)",
        "descriptive_extras": {
            "supersession_filter_vs_dentate_state_synthetic": {"formula": "supersession_filter - dentate", "ci": sup_ci_synth},
            "supersession_filter_vs_dentate_state_natural": {"formula": "supersession_filter - dentate", "ci": sup_ci_nat},
            "edgemem_style_vs_dentate_state_synthetic": {"formula": "edgemem_style - dentate", "ci": edge_ci_synth},
        },
        "comparisons": {
            "supersession_filter_vs_dentate_state_rows": {
                "formula": "supersession_filter - dentate",
                "ci": sup_ci,
                "within_ci": sup_within,
                "permitted_wording": sup_wording,
            },
            "date_recency_hybrid_vs_dentate_lme_ku_tr": {
                "formula": "date_recency_hybrid - dentate",
                "ci": date_ci,
                "within_ci": date_within,
                "permitted_wording": date_wording,
            },
            "edgemem_style_vs_dentate_state_natural": {
                "formula": "edgemem_style - dentate",
                "ci": edge_ci,
                "within_ci": edge_within,
                "permitted_wording": edge_wording,
            },
        },
    }


def _integrity_section(
    rows: Sequence[Mapping[str, Any]],
    build_meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    id_list = [(str(r["suite"]), str(r["sample_id"])) for r in rows]
    per_arm_non_null = {
        arm: sum(1 for r in rows if r.get(f"{arm}_pred") is not None)
        for arm in ALL_ARMS
    }

    length_failure_row: dict[str, Any] | None = None
    for r in rows:
        sid = str(r["sample_id"])
        suite = str(r["suite"])
        if sid == LENGTH_FAILURE_ID or (suite == LENGTH_FAILURE_SUITE and sid == LENGTH_FAILURE_SHORT_ID):
            length_failure_row = {
                "suite": suite,
                "sample_id": sid,
                "kept": True,
                "arms": {
                    arm: {
                        "prediction": r.get(f"{arm}_pred"),
                        "empty_prediction": (r.get(f"{arm}_pred") == ""),
                        "score": r.get(f"{arm}_score"),
                        "scored_incorrect": (r.get(f"{arm}_score") == 0.0),
                    }
                    for arm in LENGTH_FAILURE_ARMS
                },
            }
            break
    if length_failure_row is None:
        length_failure_row = {
            "suite": LENGTH_FAILURE_SUITE,
            "sample_id": LENGTH_FAILURE_ID,
            "kept": False,
            "arms": {},
        }

    return {
        "n_paired_rows": len(rows),
        "n_unique_ids": len(set(id_list)),
        "per_arm_row_counts": per_arm_non_null,
        "all_ids_identical_to_baselines": (
            bool(build_meta.get("all_ids_identical_across_arms")) if build_meta else True
        ),
        "all_ids_match_expected_dev": (
            bool(build_meta.get("all_ids_match_expected")) if build_meta else None
        ),
        "runs_used": (build_meta.get("runs_used") if build_meta else {}),
        "length_failure_row": length_failure_row,
    }


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def _fmt_pp(val: float | None) -> str:
    return "-" if val is None else f"{val:+.2f}pp"


def _fmt_ci(ci: Mapping[str, Any]) -> str:
    return f"{_fmt_pp(ci.get('mean_pp'))} [{_fmt_pp(ci.get('ci_low_pp'))}, {_fmt_pp(ci.get('ci_high_pp'))}] (n={ci.get('n', 0)})"


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# E-S8 / E-S9: Render-Matched, Binary-Flag, and Baseline Comparison Report",
        "",
        f"- **Judge model**: `{report['judge_model']}`",
        f"- **Paired dev rows**: {report['integrity']['n_paired_rows']}",
        f"- **Bootstrap**: {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED} (stratified by suite)",
        "",
        "## 1. Per-Arm Accuracy & Paired Differences (vs Dentate, vs Hybrid)",
        "",
        "| arm | pooled acc | Δ vs Dentate (95% CI) | Δ vs Hybrid (95% CI) |",
        "|---|--:|---:|---:|",
    ]
    for arm in ALL_ARMS:
        ad = report["per_arm"][arm]
        lines.append(
            f"| {arm} | {_fmt_pct(ad['pooled_acc'])} | "
            f"{_fmt_ci(ad['minus_dentate']['pooled'])} | "
            f"{_fmt_ci(ad['minus_hybrid']['pooled'])} |"
        )

    lines.extend(["", "### Per-Suite Accuracy", ""])
    header = "| suite | " + " | ".join(ALL_ARMS) + " |"
    sep = "|---|" + "|".join("--:" for _ in ALL_ARMS) + "|"
    lines.extend([header, sep])
    for suite in sorted(report["per_arm"]["dentate"]["per_suite_acc"]):
        vals = " | ".join(_fmt_pct(report["per_arm"][arm]["per_suite_acc"][suite]["acc"]) for arm in ALL_ARMS)
        lines.append(f"| {suite} | {vals} |")

    s8 = report["e_s8"]
    lines.extend([
        "",
        "## 2. E-S8: Render vs Mechanism",
        "",
        f"> **Question-class mapping**: {s8['question_class_mapping']}",
        "",
        "| contrast | formula | pooled (95% CI) | class=`current` | class=`other` |",
        "|---|---|---:|---:|---:|",
    ])
    for cname, cd in s8["contrasts"].items():
        p_str = _fmt_ci(cd["pooled"])
        c_str = _fmt_ci(cd["per_question_class"].get("current", {}))
        o_str = _fmt_ci(cd["per_question_class"].get("other", {}))
        lines.append(f"| {cname} | `{cd['formula']}` | {p_str} | {c_str} | {o_str} |")
    lines.extend([
        "",
        f"- **Mechanism residual CI > 0**: `{s8['mechanism_residual_ci_above_zero']}` -> {s8['mechanism_wording']}",
        f"- **Binary-flag note**: {s8['binary_flag_wording']}",
    ])

    s9 = report["e_s9"]
    lines.extend([
        "",
        "## 3. E-S9: Cheap Baselines vs Dentate",
        "",
        "| comparison | scope | Δ (95% CI) | within CI (contains 0) | permitted paper wording |",
        "|---|---|---:|:---:|---|",
    ])
    for cname, cd in s9["comparisons"].items():
        scope = "LME KU+TR" if "lme_ku_tr" in cname else ("state rows (synthetic + natural)" if "state_rows" in cname else "state-natural (LME KU+TR)")
        lines.append(
            f"| `{cd['formula']}` | {scope} | {_fmt_ci(cd['ci'])} | "
            f"`{cd['within_ci']}` | {cd['permitted_wording']} |"
        )
    lines.extend(["", "Descriptive (not a rule clause): state-synthetic and state-natural parts reported separately.", "",
                  "| comparison | scope | Δ (95% CI) |", "|---|---|---:|"])
    for xname, xd in s9.get("descriptive_extras", {}).items():
        lines.append(f"| `{xd['formula']}` | {xname.rsplit('_vs_dentate_', 1)[-1]} | {_fmt_ci(xd['ci'])} |")

    integ = report["integrity"]
    lf = integ["length_failure_row"]
    lines.extend([
        "",
        "## 4. Integrity",
        "",
        f"- **Paired row count**: {integ['n_paired_rows']} (unique IDs: {integ['n_unique_ids']})",
        f"- **IDs identical across all 7 arms**: `{integ['all_ids_identical_to_baselines']}`",
        f"- **IDs match expected dev_ids**: `{integ['all_ids_match_expected_dev']}`",
        f"- **Length-failure row (`{lf['sample_id']}` in `{lf['suite']}`)**: kept=`{lf['kept']}`",
    ])
    for arm, ad in lf.get("arms", {}).items():
        lines.append(
            f"  - `{arm}`: empty_prediction=`{ad['empty_prediction']}`, score=`{ad['score']}` (scored_incorrect=`{ad['scored_incorrect']}`)"
        )
    return "\n".join(lines) + "\n"


def analyze(
    *,
    rows_path: Path = DEFAULT_OUT_DIR / "rows.jsonl",
    judge_dir: Path = DEFAULT_OUT_DIR / "run",
    base_judge_dir: Path = DEFAULT_BASE_JUDGE_DIR / "run",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Run E-S8 / E-S9 paired analysis and write E-S8_E-S9.{json,md} (no timestamps, no absolute paths)."""
    rows = s3_decide._read_jsonl(rows_path)
    meta_path = rows_path.parent / "build_meta.json"
    build_meta = json.loads(meta_path.read_text(encoding="utf8")) if meta_path.is_file() else None

    selected_model, labels = _load_all_judge_labels(judge_dir, base_judge_dir, judge_model)

    enriched: list[dict[str, Any]] = []
    for r in rows:
        rec = dict(r)
        for arm in ALL_ARMS:
            rec[f"{arm}_acc"] = _resolve_arm_acc(rec, arm, labels)
        enriched.append(rec)

    report = {
        "experiment": "EXP-54",
        "step": "3.8",
        "report_only": True,
        "judge_model": selected_model,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "per_arm": _per_arm_summary(enriched),
        "e_s8": _e_s8_section(enriched),
        "e_s9": _e_s9_section(enriched),
        "integrity": _integrity_section(rows, build_meta),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "E-S8_E-S9.json"
    md_path = reports_dir / "E-S8_E-S9.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    md_path.write_text(_render_markdown(report), encoding="utf8")
    print(f"analyze: rows={len(enriched)} model={selected_model} -> {json_path.name}, {md_path.name}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan09 E-S8 / E-S9 paired dev analysis pipeline (report-only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Pair Dentate, Hybrid, and S.8/S.9 arms; emit LME judge items")
    p_build.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    p_build.add_argument("--dentate-cal", type=Path, nargs="+", default=None)
    p_build.add_argument("--dentate-lme", type=Path, nargs="+", default=None)
    p_build.add_argument("--hybrid-cal", type=Path, nargs="+", default=None)
    p_build.add_argument("--hybrid-lme", type=Path, nargs="+", default=None)
    p_build.add_argument("--arm-dir", action="append", default=[], help="Override ARM=DIR (repeatable)")
    p_build.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_build.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    p_build.add_argument("--base-rows", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "rows.jsonl")
    p_build.add_argument("--base-judge-dir", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "run")
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    p_judge = sub.add_parser("judge", help="Run judge harness over judge_s89/items.jsonl (resumable)")
    p_judge.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_judge.add_argument("--items", type=Path, default=None)
    p_judge.add_argument("--judge-dir", type=Path, default=None)
    p_judge.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    p_judge.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    p_judge.add_argument("--parallel", type=int, default=4)
    p_judge.add_argument("--per-call", type=int, default=8)
    p_judge.add_argument("--seed", type=int, default=0)
    p_judge.add_argument("--max-attempts", type=int, default=harness.DEFAULT_MAX_ATTEMPTS)
    p_judge.add_argument("--overwrite", action="store_true")

    p_ana = sub.add_parser("analyze", help="Compute E-S8/E-S9 metrics and write E-S8_E-S9.{json,md}")
    p_ana.add_argument("--rows", type=Path, default=DEFAULT_OUT_DIR / "rows.jsonl")
    p_ana.add_argument("--judge-dir", type=Path, default=DEFAULT_OUT_DIR / "run")
    p_ana.add_argument("--base-judge-dir", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "run")
    p_ana.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p_ana.add_argument("--judge-model", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        arm_overrides: dict[str, list[Path]] = collections.defaultdict(list)
        for spec in args.arm_dir:
            arm, p = _parse_arm_override(spec)
            arm_overrides[arm].append(p)
        build(
            benchmark_dir=args.benchmark_dir,
            dentate_cal_dirs=args.dentate_cal,
            dentate_lme_dirs=args.dentate_lme,
            hybrid_cal_dirs=args.hybrid_cal,
            hybrid_lme_dirs=args.hybrid_lme,
            arm_dirs=dict(arm_overrides) if arm_overrides else None,
            data_path=args.data,
            dev_ids_path=args.dev_ids,
            base_rows_path=args.base_rows,
            base_judge_dir=args.base_judge_dir,
            out_dir=args.out_dir,
        )
    elif args.cmd == "judge":
        judge(
            out_dir=args.out_dir,
            items_path=args.items,
            judge_dir=args.judge_dir,
            model=args.model,
            protocol=args.protocol,
            parallel=args.parallel,
            per_call=args.per_call,
            seed=args.seed,
            max_attempts=args.max_attempts,
            overwrite=args.overwrite,
        )
    elif args.cmd == "analyze":
        analyze(
            rows_path=args.rows,
            judge_dir=args.judge_dir,
            base_judge_dir=args.base_judge_dir,
            reports_dir=args.reports_dir,
            judge_model=args.judge_model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
