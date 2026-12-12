"""plan09 step 3.1 (S.1, E-S1 (i)(ii)): paired old-vs-new LongMemEval_S LLM judge pipeline.

Subcommands:
  build   - collect unique (sample_id, prediction) items from run_*_cal_<arm> (old) and
            run_*_lme_<arm> (new) sample_traces.jsonl for suite longmemeval_s; write
            output/v9_runs/EXP-53/judge31/{items.jsonl,rows.jsonl}.
  spot    - rebuild the 60-item dev spot batch of step 1.5 from output/v9_runs/EXP-53/spot
            so it can be judged by the current default judge (gemini-4-hydrogen-low).
  analyze - compute per-arm paired old-vs-new judge accuracy (one judge model), pull EM
            old/new from step3_1_em_old_new.json, split abstention rows via is_abstention_id,
            compute spot agreement & Cohen's kappa vs blind Opus labels (gate kappa >= 0.75),
            and write output/v9_runs/EXP-53/reports/E-S1_3_1.{json,md}.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.judge import harness  # noqa: E402
from src.evaluation.plan07_suites.longmemeval import (  # noqa: E402
    is_abstention_id,
    score_longmemeval,
)

DEFAULT_ARMS: tuple[str, ...] = (
    "dentate",
    "hybrid_rag",
    "base_llm_window",
    "dense_rag",
    "llm_modulo_tools",
    "oracle_evidence",
)
DEFAULT_BENCHMARK_DIR = ROOT / "output/benchmark_runs"
DEFAULT_DATA_PATH = ROOT / "data/raw/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_EXP_DIR = ROOT / "output/v9_runs/EXP-53"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "judge31"
DEFAULT_SPOT_DIR = DEFAULT_EXP_DIR / "spot"
DEFAULT_DEV_ITEMS_PATH = DEFAULT_EXP_DIR / "judge/items_dev.jsonl"
DEFAULT_EM_JSON = DEFAULT_EXP_DIR / "step3_1_em_old_new.json"
DEFAULT_REPORTS_DIR = DEFAULT_EXP_DIR / "reports"
DEFAULT_JUDGE_MODEL = harness.DEFAULT_MODEL
KAPPA_GATE = 0.75


def iid(sample_id: str, pred: str) -> str:
    """Deterministic item ID for a (sample_id, prediction) pair (identical to s1_rescore.iid)."""
    return f"lme_{sample_id}_{hashlib.sha1(pred.encode('utf8')).hexdigest()[:8]}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf8").split(chr(10))
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    path.write_text((text + "\n") if text else "", encoding="utf8")


def _select_trace_file(benchmark_dir: Path, pattern: str, arm: str) -> Path | None:
    """Pick the best matching sample_traces.jsonl (most longmemeval_s rows for arm, latest tie-break)."""
    candidates = sorted(benchmark_dir.glob(f"{pattern}/sample_traces.jsonl"))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    best_path: Path | None = None
    best_key: tuple[int, str] = (-1, "")
    for cand in candidates:
        count = 0
        with cand.open(encoding="utf8") as fh:
            for line in fh:
                if "longmemeval_s" not in line:
                    continue
                rec = json.loads(line)
                if rec.get("suite") != "longmemeval_s":
                    continue
                if "arm_id" in rec and rec["arm_id"] != arm:
                    continue
                count += 1
        key = (count, cand.parent.name)
        if key > best_key:
            best_key = key
            best_path = cand
    return best_path


def build(
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    data_path: Path = DEFAULT_DATA_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    arms: Sequence[str] = DEFAULT_ARMS,
) -> dict[str, Any]:
    """Build unique (sample_id, prediction) judge items and row table for step 3.1 old vs new runs."""
    data = {e["question_id"]: e for e in json.loads(data_path.read_text(encoding="utf8"))}
    rows: list[dict[str, Any]] = []
    items: dict[str, dict[str, Any]] = {}
    selected_runs: dict[str, dict[str, str | None]] = {}

    for arm in arms:
        selected_runs[arm] = {}
        for condition, glob_pat in (("old", f"run_*_cal_{arm}"), ("new", f"run_*_lme_{arm}")):
            trace_path = _select_trace_file(benchmark_dir, glob_pat, arm)
            selected_runs[arm][condition] = trace_path.parent.name if trace_path else None
            if trace_path is None:
                continue
            run_name = trace_path.parent.name
            with trace_path.open(encoding="utf8") as fh:
                for line in fh:
                    if "longmemeval_s" not in line:
                        continue
                    r = json.loads(line)
                    if r.get("suite") != "longmemeval_s":
                        continue
                    if "arm_id" in r and r["arm_id"] != arm:
                        continue
                    sid = str(r["sample_id"])
                    pred = str(r.get("prediction") or "")
                    e = data[sid]
                    smp = {
                        "sample_id": sid,
                        "metadata": {"question_id": sid},
                        "ground_truth": r.get("ground_truth", e["answer"]),
                        "ground_truth_aliases": [],
                    }
                    em_val = score_longmemeval(pred, smp)["em"]
                    item_id = iid(sid, pred)
                    is_abs = is_abstention_id(sid)
                    rows.append(
                        {
                            "condition": condition,
                            "run": run_name,
                            "arm": arm,
                            "split": str(r.get("split") or ""),
                            "budget": str(r.get("budget")),
                            "sample_id": sid,
                            "qtype": e["question_type"],
                            "abs": is_abs,
                            "item": item_id,
                            "pred": pred,
                            "score": r.get("score"),
                            "em": em_val,
                        }
                    )
                    items[item_id] = {
                        "id": item_id,
                        "arm": "u",
                        "question_type": e["question_type"],
                        "abstention": is_abs,
                        "question": e["question"],
                        "answer": str(e["answer"]),
                        "response": pred,
                    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(items.values(), key=lambda x: x["id"])
    _write_jsonl(out_dir / "rows.jsonl", rows)
    _write_jsonl(out_dir / "items.jsonl", sorted_items)
    summary = {
        "n_rows": len(rows),
        "n_items": len(sorted_items),
        "arms": list(arms),
        "runs": selected_runs,
        "out_dir": str(out_dir),
    }
    print(f"build: rows={len(rows)} unique_items={len(sorted_items)} out={out_dir}")
    return summary


def spot(
    *,
    spot_dir: Path = DEFAULT_SPOT_DIR,
    dev_items_path: Path = DEFAULT_DEV_ITEMS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Rebuild the 60-item dev spot batch of step 1.5 so it can be judged by the current default judge."""
    spot_key_path = spot_dir / "spot_key.json"
    spot_key = json.loads(spot_key_path.read_text(encoding="utf8"))
    dev_items = {row["id"]: row for row in _read_jsonl(dev_items_path)}

    rebuilt: list[dict[str, Any]] = []
    for entry in spot_key:
        item_id = entry["item"]
        spot_id = entry["spot_id"]
        if item_id not in dev_items:
            raise KeyError(f"Spot item {item_id!r} ({spot_id}) not found in {dev_items_path}")
        src = dev_items[item_id]
        rebuilt.append(
            {
                "id": spot_id,
                "arm": "",
                "item": item_id,
                "spot_type": entry.get("type", ""),
                "question_type": src["question_type"],
                "abstention": bool(src["abstention"]),
                "question": src["question"],
                "answer": str(src["answer"]),
                "response": str(src["response"]),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "spot_items.jsonl"
    _write_jsonl(out_path, rebuilt)
    summary = {
        "n_spot_items": len(rebuilt),
        "out_path": str(out_path),
        "default_judge_model": DEFAULT_JUDGE_MODEL,
    }
    print(f"spot: items={len(rebuilt)} out={out_path}")
    return summary


def _select_single_model(
    records: Sequence[Mapping[str, Any]],
    judge_dir: Path,
    requested_model: str | None,
) -> tuple[str | None, list[Mapping[str, Any]]]:
    """Ensure all comparisons use exactly ONE judge model."""
    models = sorted({str(r["judge_model"]) for r in records if r.get("judge_model")})
    if requested_model is not None:
        filtered = [r for r in records if r.get("judge_model") == requested_model]
        return requested_model, filtered
    if not models:
        return None, []
    if len(models) == 1:
        return models[0], list(records)
    meta_path = judge_dir / "meta.json"
    if meta_path.is_file():
        meta_model = json.loads(meta_path.read_text(encoding="utf8")).get("model")
        if meta_model in models:
            return str(meta_model), [r for r in records if r.get("judge_model") == meta_model]
    raise ValueError(
        f"Multiple judge models found in {judge_dir}: {models}; specify --judge-model to enforce a single model."
    )


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _analyze_spot(
    *,
    spot_judge_dir: Path,
    opus_labels_path: Path,
    spot_key_path: Path,
    judge_model: str | None,
) -> dict[str, Any]:
    key_file = harness._key_file(spot_judge_dir)
    if not spot_judge_dir.is_dir() or not key_file.is_file():
        return {
            "status": "not_run",
            "judge_model": judge_model,
            "reference_model": "opus_blind",
            "n": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "pearson_r": None,
            "n_disagreements": None,
            "gate_kappa_ge_0_75": False,
            "by_type": {},
        }

    raw_records = harness.parse(spot_judge_dir)
    selected_model, filtered = _select_single_model(raw_records, spot_judge_dir, judge_model)
    opus_rows = _read_jsonl(opus_labels_path)

    spot_key: list[dict[str, Any]] = (
        json.loads(spot_key_path.read_text(encoding="utf8")) if spot_key_path.is_file() else []
    )
    item_to_spot = {e["item"]: e["spot_id"] for e in spot_key}
    spot_to_type = {e["spot_id"]: e.get("type", "unknown") for e in spot_key}

    norm_judge: list[dict[str, Any]] = []
    for r in filtered:
        rid = str(r["id"])
        sid = item_to_spot.get(rid, rid)
        norm_judge.append({"id": sid, "arm": "", "label": r["label"]})

    norm_opus = [{"id": str(r["id"]), "arm": "", "label": r["label"]} for r in opus_rows]
    agg = harness.agreement(norm_judge, norm_opus)

    j_map = {r["id"]: r["label"] for r in norm_judge}
    o_map = {r["id"]: r["label"] for r in norm_opus}
    shared = sorted(set(j_map) & set(o_map))
    n_dis = sum(1 for sid in shared if j_map[sid] != o_map[sid])

    by_type_ids: dict[str, list[str]] = collections.defaultdict(list)
    for sid in shared:
        by_type_ids[spot_to_type.get(sid, "unknown")].append(sid)

    by_type: dict[str, Any] = {}
    for tname, sids in sorted(by_type_ids.items()):
        sub_j = [{"id": s, "arm": "", "label": j_map[s]} for s in sids]
        sub_o = [{"id": s, "arm": "", "label": o_map[s]} for s in sids]
        sub_agg = harness.agreement(sub_j, sub_o)
        by_type[tname] = {
            "n": sub_agg["n"],
            "percent_agreement": sub_agg["percent_agreement"],
            "cohens_kappa": sub_agg["cohens_kappa"],
        }

    kappa = agg["cohens_kappa"]
    return {
        "status": "ok" if agg["n"] > 0 else "empty",
        "judge_model": selected_model,
        "reference_model": "opus_blind",
        "n": agg["n"],
        "percent_agreement": agg["percent_agreement"],
        "cohens_kappa": kappa,
        "pearson_r": agg["pearson_r"],
        "n_disagreements": n_dis,
        "gate_kappa_ge_0_75": bool(kappa is not None and kappa >= KAPPA_GATE),
        "by_type": by_type,
    }


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def _fmt_delta(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:+.1f}pp"


def _render_markdown(report: Mapping[str, Any]) -> str:
    spot_info = report["spot"]
    lines: list[str] = [
        "# E-S1 Step 3.1: Paired Old vs New LongMemEval_S Judge Evaluation",
        "",
        f"- **Judge model**: `{report['judge_model']}`",
        f"- **Total rows**: {report['summary']['total_rows']} | "
        f"**Unique items**: {report['summary']['total_unique_items']} | "
        f"**Judged items**: {report['summary']['n_judged_items']}",
        "",
        "## E-S1 (i) Dev Spot-Check vs Blind Opus Labels",
        "",
    ]
    if spot_info["n"]:
        kappa_str = f"{spot_info['cohens_kappa']:.3f}" if spot_info["cohens_kappa"] is not None else "n/a"
        gate_str = "PASS" if spot_info["gate_kappa_ge_0_75"] else "FAIL"
        lines.append(
            f"- **Spot judge**: `{spot_info['judge_model']}` vs `{spot_info['reference_model']}` "
            f"(n={spot_info['n']}, agreement={_fmt_pct(spot_info['percent_agreement'])}, "
            f"Cohen's kappa={kappa_str}, disagreements={spot_info['n_disagreements']}, "
            f"gate kappa >= {KAPPA_GATE:.2f}: **{gate_str}**)"
        )
    else:
        lines.append(f"- **Spot check**: `{spot_info['status']}` (gate kappa >= {KAPPA_GATE:.2f}: **FAIL**)")

    lines.extend(
        [
            "",
            "## Per-Arm Paired Results (Old vs New)",
            "",
            "| arm | n_paired | EM old | EM new | EM Δ | judge old | judge new | judge Δ | judge W/L (new/old) | non-abs judge old->new (n) | abs judge old->new (n) |",
            "|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|",
        ]
    )
    for arm, d in report["arms"].items():
        wl = f"{d['judge_wins_new']}/{d['judge_wins_old']}"
        non_abs_s = f"{_fmt_pct(d['non_abstention']['judge_old'])}->{_fmt_pct(d['non_abstention']['judge_new'])} ({d['non_abstention']['n_judged']})"
        abs_s = f"{_fmt_pct(d['abstention']['judge_old'])}->{_fmt_pct(d['abstention']['judge_new'])} ({d['abstention']['n_judged']})"
        lines.append(
            f"| {arm} | {d['n_paired']} | {_fmt_pct(d['em_old'])} | {_fmt_pct(d['em_new'])} | "
            f"{_fmt_delta(d['em_delta'])} | {_fmt_pct(d['judge_old'])} | {_fmt_pct(d['judge_new'])} | "
            f"{_fmt_delta(d['judge_delta'])} | {wl} | {non_abs_s} | {abs_s} |"
        )

    lines.extend(
        [
            "",
            "## Abstention Subset (`is_abstention_id`)",
            "",
            "| arm | n_abs | abs EM old | abs EM new | abs judge old | abs judge new | abs judge Δ |",
            "|---|--:|--:|--:|--:|--:|--:|",
        ]
    )
    for arm, d in report["arms"].items():
        ab = d["abstention"]
        lines.append(
            f"| {arm} | {ab['n_paired']} | {_fmt_pct(ab['em_old'])} | {_fmt_pct(ab['em_new'])} | "
            f"{_fmt_pct(ab['judge_old'])} | {_fmt_pct(ab['judge_new'])} | {_fmt_delta(ab['judge_delta'])} |"
        )
    return "\n".join(lines) + "\n"


def analyze(
    *,
    rows_path: Path = DEFAULT_OUT_DIR / "rows.jsonl",
    judge_dir: Path = DEFAULT_OUT_DIR / "run",
    spot_judge_dir: Path = DEFAULT_OUT_DIR / "spot_run",
    opus_labels_path: Path = DEFAULT_SPOT_DIR / "opus_labels.jsonl",
    spot_key_path: Path = DEFAULT_SPOT_DIR / "spot_key.json",
    em_json_path: Path = DEFAULT_EM_JSON,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Analyze paired old-vs-new judge accuracy, EM, abstention subset, and dev spot kappa."""
    rows = _read_jsonl(rows_path)
    raw_judge = harness.parse(judge_dir)
    selected_model, judged_records = _select_single_model(raw_judge, judge_dir, judge_model)
    label_by_item = {str(r["id"]): (1 if r["label"] == "yes" else 0) for r in judged_records}

    em_data: dict[str, Any] = (
        json.loads(em_json_path.read_text(encoding="utf8")) if em_json_path.is_file() else {}
    )

    by_arm_cond: dict[str, dict[str, dict[str, dict[str, Any]]]] = collections.defaultdict(
        lambda: {"old": {}, "new": {}}
    )
    for r in rows:
        cond = r["condition"]
        if cond in ("old", "new"):
            by_arm_cond[r["arm"]][cond][str(r["sample_id"])] = r

    arm_order = [a for a in DEFAULT_ARMS if a in by_arm_cond] + sorted(
        a for a in by_arm_cond if a not in DEFAULT_ARMS
    )

    arms_out: dict[str, Any] = {}
    for arm in arm_order:
        old_map = by_arm_cond[arm]["old"]
        new_map = by_arm_cond[arm]["new"]
        paired_sids = sorted(set(old_map) & set(new_map))
        judged_sids = [
            s
            for s in paired_sids
            if old_map[s]["item"] in label_by_item and new_map[s]["item"] in label_by_item
        ]

        old_j = [label_by_item[old_map[s]["item"]] for s in judged_sids]
        new_j = [label_by_item[new_map[s]["item"]] for s in judged_sids]
        j_old = _mean_or_none(old_j)
        j_new = _mean_or_none(new_j)
        j_delta = (j_new - j_old) if (j_old is not None and j_new is not None) else None

        wins_new = sum(1 for o, n in zip(old_j, new_j) if n == 1 and o == 0)
        wins_old = sum(1 for o, n in zip(old_j, new_j) if o == 1 and n == 0)
        ties = sum(1 for o, n in zip(old_j, new_j) if o == n)

        abs_paired = [s for s in paired_sids if is_abstention_id(s)]
        abs_judged = [s for s in judged_sids if is_abstention_id(s)]
        non_abs_paired = [s for s in paired_sids if not is_abstention_id(s)]
        non_abs_judged = [s for s in judged_sids if not is_abstention_id(s)]

        abs_j_old = _mean_or_none([label_by_item[old_map[s]["item"]] for s in abs_judged])
        abs_j_new = _mean_or_none([label_by_item[new_map[s]["item"]] for s in abs_judged])
        non_abs_j_old = _mean_or_none([label_by_item[old_map[s]["item"]] for s in non_abs_judged])
        non_abs_j_new = _mean_or_none([label_by_item[new_map[s]["item"]] for s in non_abs_judged])

        if arm in em_data:
            em_old = em_data[arm].get("em_old")
            em_new = em_data[arm].get("em_new")
        else:
            em_old = _mean_or_none([float(old_map[s]["em"]) for s in paired_sids])
            em_new = _mean_or_none([float(new_map[s]["em"]) for s in paired_sids])
        em_delta = (em_new - em_old) if (em_old is not None and em_new is not None) else None

        by_type_sids: dict[str, list[str]] = collections.defaultdict(list)
        for s in paired_sids:
            by_type_sids[old_map[s]["qtype"]].append(s)
        by_type: dict[str, Any] = {}
        em_by_type = em_data.get(arm, {}).get("by_type", {})
        for qtype, sids in sorted(by_type_sids.items()):
            js = [s for s in sids if old_map[s]["item"] in label_by_item and new_map[s]["item"] in label_by_item]
            tj_old = _mean_or_none([label_by_item[old_map[s]["item"]] for s in js])
            tj_new = _mean_or_none([label_by_item[new_map[s]["item"]] for s in js])
            by_type[qtype] = {
                "n_paired": len(sids),
                "n_judged": len(js),
                "judge_old": tj_old,
                "judge_new": tj_new,
                "judge_delta": (tj_new - tj_old) if (tj_old is not None and tj_new is not None) else None,
                "em_old": em_by_type.get(qtype, {}).get("em_old"),
                "em_new": em_by_type.get(qtype, {}).get("em_new"),
            }

        arms_out[arm] = {
            "n_old": len(old_map),
            "n_new": len(new_map),
            "n_paired": len(paired_sids),
            "n_judged_paired": len(judged_sids),
            "em_old": em_old,
            "em_new": em_new,
            "em_delta": em_delta,
            "judge_old": j_old,
            "judge_new": j_new,
            "judge_delta": j_delta,
            "judge_wins_new": wins_new,
            "judge_wins_old": wins_old,
            "judge_ties": ties,
            "abstention": {
                "n_paired": len(abs_paired),
                "n_judged": len(abs_judged),
                "em_old": _mean_or_none([float(old_map[s]["em"]) for s in abs_paired]),
                "em_new": _mean_or_none([float(new_map[s]["em"]) for s in abs_paired]),
                "judge_old": abs_j_old,
                "judge_new": abs_j_new,
                "judge_delta": (abs_j_new - abs_j_old) if (abs_j_old is not None and abs_j_new is not None) else None,
            },
            "non_abstention": {
                "n_paired": len(non_abs_paired),
                "n_judged": len(non_abs_judged),
                "em_old": _mean_or_none([float(old_map[s]["em"]) for s in non_abs_paired]),
                "em_new": _mean_or_none([float(new_map[s]["em"]) for s in non_abs_paired]),
                "judge_old": non_abs_j_old,
                "judge_new": non_abs_j_new,
                "judge_delta": (
                    (non_abs_j_new - non_abs_j_old)
                    if (non_abs_j_old is not None and non_abs_j_new is not None)
                    else None
                ),
            },
            "by_type": by_type,
        }

    spot_summary = _analyze_spot(
        spot_judge_dir=spot_judge_dir,
        opus_labels_path=opus_labels_path,
        spot_key_path=spot_key_path,
        judge_model=judge_model or selected_model,
    )

    unique_items = {r["item"] for r in rows}
    report = {
        "judge_model": selected_model,
        "arms": arms_out,
        "spot": spot_summary,
        "summary": {
            "n_arms": len(arms_out),
            "total_rows": len(rows),
            "total_unique_items": len(unique_items),
            "n_judged_items": len(label_by_item),
            "spot_kappa": spot_summary["cohens_kappa"],
            "spot_gate_pass": spot_summary["gate_kappa_ge_0_75"],
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "E-S1_3_1.json"
    md_path = reports_dir / "E-S1_3_1.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    md_path.write_text(_render_markdown(report), encoding="utf8")
    print(f"analyze: model={selected_model} arms={len(arms_out)} spot_kappa={spot_summary['cohens_kappa']} -> {json_path}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan09 step 3.1 LongMemEval_S judge pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build unique judge items and row table from old/new runs")
    p_build.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    p_build.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_build.add_argument("--arms", default=",".join(DEFAULT_ARMS))

    p_spot = sub.add_parser("spot", help="Rebuild the 60-item dev spot batch from step 1.5")
    p_spot.add_argument("--spot-dir", type=Path, default=DEFAULT_SPOT_DIR)
    p_spot.add_argument("--dev-items", type=Path, default=DEFAULT_DEV_ITEMS_PATH)
    p_spot.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    p_ana = sub.add_parser("analyze", help="Analyze paired old-vs-new judge accuracy and dev spot kappa")
    p_ana.add_argument("--rows", type=Path, default=DEFAULT_OUT_DIR / "rows.jsonl")
    p_ana.add_argument("--judge-dir", type=Path, default=DEFAULT_OUT_DIR / "run")
    p_ana.add_argument("--spot-judge-dir", type=Path, default=DEFAULT_OUT_DIR / "spot_run")
    p_ana.add_argument("--opus-labels", type=Path, default=DEFAULT_SPOT_DIR / "opus_labels.jsonl")
    p_ana.add_argument("--spot-key", type=Path, default=DEFAULT_SPOT_DIR / "spot_key.json")
    p_ana.add_argument("--em-json", type=Path, default=DEFAULT_EM_JSON)
    p_ana.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p_ana.add_argument("--judge-model", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
        build(
            benchmark_dir=args.benchmark_dir,
            data_path=args.data,
            out_dir=args.out_dir,
            arms=arms,
        )
    elif args.cmd == "spot":
        spot(
            spot_dir=args.spot_dir,
            dev_items_path=args.dev_items,
            out_dir=args.out_dir,
        )
    elif args.cmd == "analyze":
        analyze(
            rows_path=args.rows,
            judge_dir=args.judge_dir,
            spot_judge_dir=args.spot_judge_dir,
            opus_labels_path=args.opus_labels,
            spot_key_path=args.spot_key,
            em_json_path=args.em_json,
            reports_dir=args.reports_dir,
            judge_model=args.judge_model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
