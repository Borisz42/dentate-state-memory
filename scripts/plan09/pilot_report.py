"""plan09 step 4.4: aggregate ``t44_<reader>_<arm>`` pilot traces into ``pilot_4_4.{json,md}``.

    python scripts/plan09/pilot_report.py [--runs-dir output/benchmark_runs] [--out-dir output/v9_runs/EXP-70/reports]

Computes per-(Reader, arm) timing (median, p90, wall total), descriptive accuracy (never ranked, G39),
G42 serving record, anomalies (truncations, errors, schema violations), and projected full-block hours
for n in {740, 370, 148, 74} (full 14-arm set and reduced 5-arm set, plus per-row-group syn/ctl/lme split).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO_ROOT / "output" / "benchmark_runs"
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "v9_runs" / "EXP-70" / "reports"

READERS: tuple[str, ...] = ("qwen3.5-4b", "qwen3.5-9b", "lfm3-1.7b")
MAIN_ARMS: tuple[str, ...] = (
    "dentate", "hybrid_rag", "base_llm_window", "dense_rag", "llm_modulo_tools", "oracle_evidence", "hipporag2",
    "esr_render_matched", "binary_flag", "supersession_filter", "edgemem_style", "date_recency_hybrid",
    "hybrid_rag_tm", "dense_rag_tm",
)
REDUCED_ARMS: tuple[str, ...] = ("dentate", "hybrid_rag", "dense_rag", "base_llm_window", "llm_modulo_tools")
N_OPTIONS: tuple[int, ...] = (740, 370, 148, 74)
ROW_GROUPS: dict[str, tuple[str, ...]] = {
    "syn": (
        "ruler_niah_multikey_3", "ruler_vt",
        "babilong_qa1", "babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16",
    ),
    "ctl": ("musique_corpus", "2wikimultihopqa_corpus", "hotpotqa_corpus"),
    "lme": ("longmemeval_s",),
}
FULL_GROUP_COUNTS: dict[str, int] = {"syn": 340, "ctl": 300, "lme": 100}
SUITE_TO_GROUP: dict[str, str] = {su: grp for grp, suites in ROW_GROUPS.items() for su in suites}


def _percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (matches numpy default) without requiring numpy."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def find_latest_run_dir(runs_dir: Path, tag: str) -> Path | None:
    if not runs_dir.exists():
        return None
    matches = sorted(p for p in runs_dir.glob(f"run_*_{tag}") if p.is_dir())
    return matches[-1] if matches else None


def _extract_g42(run_cfg: dict[str, Any]) -> dict[str, Any]:
    serving = run_cfg.get("serving") or {}
    residency = run_cfg.get("residency") or {}
    backbone = run_cfg.get("backbone") or {}
    ctx = serving.get("context_length") or residency.get("context")
    slots = serving.get("slots") or residency.get("parallel")
    eff_ctx = (int(ctx) // int(slots)) if (ctx and slots and int(slots) > 0) else ctx
    return {
        "reader_id": serving.get("reader_model") or backbone.get("lmstudio_id"),
        "ctx": int(ctx) if ctx is not None else None,
        "slots": int(slots) if slots is not None else None,
        "effective_per_slot_ctx": int(eff_ctx) if eff_ctx is not None else None,
        "mtp": serving.get("reader_mtp"),
        "server_version": serving.get("server_version"),
        "serving_profile": serving.get("serving_profile"),
    }


def _summarize_run_dir(run_dir: Path | None) -> dict[str, Any]:
    if run_dir is None:
        return {
            "present": False,
            "run_dir": None,
            "n": 0,
            "seconds_per_row_median": None,
            "seconds_per_row_p90": None,
            "wall_total_sec": 0.0,
            "accuracy_descriptive": None,
            "anomalies": {"truncations": 0, "errors": 0, "schema_violations": 0},
            "g42": None,
            "by_group": {},
        }

    raw_traces = _read_jsonl(run_dir / "sample_traces.jsonl")
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in raw_traces:
        dedup[(str(r.get("suite", "")), str(r.get("sample_id", "")))] = r
    rows = list(dedup.values())

    error_rows = _read_jsonl(run_dir / "errors.jsonl")
    wall_secs: list[float] = []
    scores: list[float] = []
    by_group_walls: dict[str, list[float]] = {g: [] for g in ROW_GROUPS}

    truncations = 0
    schema_violations = 0
    trace_errors = 0

    for r in rows:
        w = float(r.get("wall_ms") or 0.0) / 1000.0
        wall_secs.append(w)
        grp = SUITE_TO_GROUP.get(str(r.get("suite", "")))
        if grp is not None:
            by_group_walls[grp].append(w)

        if r.get("score") is not None:
            scores.append(float(r["score"]))
        elif r.get("passed") is not None:
            scores.append(1.0 if r["passed"] else 0.0)

        if r.get("finish_reason") == "error":
            trace_errors += 1
        if (
            bool(r.get("truncated_input"))
            or bool(r.get("truncation_error"))
            or bool(r.get("output_hit_ceiling"))
            or r.get("finish_reason") == "length"
        ):
            truncations += 1
        if r.get("schema_valid") is False:
            schema_violations += 1

    by_group_stats = {
        g: {
            "n": len(vals),
            "seconds_per_row_median": _percentile(vals, 50.0),
            "seconds_per_row_p90": _percentile(vals, 90.0),
        }
        for g, vals in by_group_walls.items()
    }

    run_cfg = _read_json(run_dir / "run_config.json")
    return {
        "present": True,
        "run_dir": run_dir.name,
        "n": len(rows),
        "seconds_per_row_median": _percentile(wall_secs, 50.0),
        "seconds_per_row_p90": _percentile(wall_secs, 90.0),
        "wall_total_sec": round(sum(wall_secs), 3),
        "accuracy_descriptive": (sum(scores) / len(scores)) if scores else None,
        "anomalies": {
            "truncations": truncations,
            "errors": len(error_rows) + trace_errors,
            "schema_violations": schema_violations,
        },
        "g42": _extract_g42(run_cfg) if run_cfg else None,
        "by_group": by_group_stats,
    }


def _project_hours(arm_summaries: dict[str, dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
    p90_rates = [
        arm_summaries[a]["seconds_per_row_p90"]
        for a in arms
        if a in arm_summaries and arm_summaries[a]["seconds_per_row_p90"] is not None
    ]
    missing_arms = [a for a in arms if a not in arm_summaries or arm_summaries[a]["seconds_per_row_p90"] is None]
    sum_p90_sec_per_row = sum(p90_rates) if p90_rates else None

    by_n: dict[str, Any] = {}
    for n in N_OPTIONS:
        total_h = round((sum_p90_sec_per_row * n * 1.2) / 3600.0, 2) if sum_p90_sec_per_row is not None else None
        group_split: dict[str, Any] = {}
        for grp, full_n in FULL_GROUP_COUNTS.items():
            grp_n = round(full_n * (n / 740.0))
            grp_rates = [
                arm_summaries[a]["by_group"][grp]["seconds_per_row_p90"]
                for a in arms
                if a in arm_summaries
                and grp in arm_summaries[a].get("by_group", {})
                and arm_summaries[a]["by_group"][grp]["seconds_per_row_p90"] is not None
            ]
            grp_h = round((sum(grp_rates) * grp_n * 1.2) / 3600.0, 2) if grp_rates else None
            group_split[grp] = {"n": grp_n, "p90_hours": grp_h}
        by_n[str(n)] = {"n": n, "p90_hours": total_h, "by_group": group_split}

    return {
        "arms": list(arms),
        "arms_measured": len(p90_rates),
        "arms_missing": missing_arms,
        "sum_p90_sec_per_row": round(sum_p90_sec_per_row, 3) if sum_p90_sec_per_row is not None else None,
        "options": by_n,
    }


def build_report(
    runs_dir: Path,
    *,
    readers: tuple[str, ...] = READERS,
    arms: tuple[str, ...] = MAIN_ARMS,
    tag_prefix: str = "t44_",
) -> dict[str, Any]:
    """Build the step 4.4 pilot report dictionary (descriptive only; never ranks readers by accuracy)."""
    per_reader: dict[str, Any] = {}
    for reader in readers:
        arm_map: dict[str, dict[str, Any]] = {}
        g42_records: list[dict[str, Any]] = []
        total_anomalies = {"truncations": 0, "errors": 0, "schema_violations": 0}
        wall_block_sec = 0.0

        for arm in arms:
            tag = f"{tag_prefix}{reader}_{arm}"
            rdir = find_latest_run_dir(runs_dir, tag)
            summary = _summarize_run_dir(rdir)
            arm_map[arm] = summary
            wall_block_sec += float(summary["wall_total_sec"])
            for k in total_anomalies:
                total_anomalies[k] += int(summary["anomalies"][k])
            if summary["g42"] is not None:
                g42_records.append(summary["g42"])

        g42 = g42_records[0] if g42_records else None
        per_reader[reader] = {
            "g42_serving": g42,
            "wall_block_sec": round(wall_block_sec, 3),
            "anomalies_total": total_anomalies,
            "arms": arm_map,
            "projections": {
                "all_arms": _project_hours(arm_map, arms),
                "reduced_arms": _project_hours(arm_map, REDUCED_ARMS),
            },
        }

    return {
        "step": "4.4",
        "policy": "G39: descriptive timing and n options only; readers are NOT ranked by accuracy.",
        "projection_formula": "(seconds_per_row_p90 * rows * 1.2) / 3600",
        "n_options": list(N_OPTIONS),
        "reduced_arms": list(REDUCED_ARMS),
        "readers": per_reader,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Plan09 Step 4.4 Pilot Report",
        "",
        f"> **Policy (G39):** {report['policy']}",
        f"> **Projection formula:** `{report['projection_formula']}`",
        "",
    ]
    for reader, rdata in report["readers"].items():
        lines.append(f"## Reader: `{reader}`")
        lines.append("")
        g42 = rdata.get("g42_serving")
        if g42:
            lines.append(
                f"- **G42 Serving:** id=`{g42.get('reader_id')}`, ctx=`{g42.get('ctx')}`, "
                f"slots=`{g42.get('slots')}`, effective_per_slot_ctx=`{g42.get('effective_per_slot_ctx')}`, "
                f"mtp=`{g42.get('mtp')}`, server=`{g42.get('server_version')}`"
            )
        else:
            lines.append("- **G42 Serving:** no run_config.json found")
        anom = rdata["anomalies_total"]
        lines.append(
            f"- **Pilot wall total:** {rdata['wall_block_sec']:.1f} s | "
            f"**Anomalies:** truncations={anom['truncations']}, errors={anom['errors']}, "
            f"schema_violations={anom['schema_violations']}"
        )
        lines.append("")
        lines.append("### Per-Arm Timing (Descriptive)")
        lines.append("")
        lines.append("| Arm | n | Median (s/row) | p90 (s/row) | Wall (s) | Acc (desc.) | Trunc | Err | SchemaViol |")
        lines.append("| :--- | --: | --: | --: | --: | --: | --: | --: | --: |")
        for arm, adata in rdata["arms"].items():
            med = f"{adata['seconds_per_row_median']:.2f}" if adata["seconds_per_row_median"] is not None else "-"
            p90 = f"{adata['seconds_per_row_p90']:.2f}" if adata["seconds_per_row_p90"] is not None else "-"
            acc = f"{adata['accuracy_descriptive'] * 100:.1f}%" if adata["accuracy_descriptive"] is not None else "-"
            an = adata["anomalies"]
            lines.append(
                f"| `{arm}` | {adata['n']} | {med} | {p90} | {adata['wall_total_sec']:.1f} | {acc} | "
                f"{an['truncations']} | {an['errors']} | {an['schema_violations']} |"
            )
        lines.append("")
        lines.append("### Projected Full-Block Hours (p90 x 1.2)")
        lines.append("")
        lines.append("| Arm Set | n=740 (full) | n=370 (1/2) | n=148 (1/5) | n=74 (1/10) | syn/ctl/lme @ n=740 (h) |")
        lines.append("| :--- | --: | --: | --: | --: | :--- |")
        for key, label in (("all_arms", "All 14 arms"), ("reduced_arms", "Reduced 5 arms")):
            proj = rdata["projections"][key]
            opts = proj["options"]
            vals = [f"{opts[str(n)]['p90_hours']:.2f} h" if opts[str(n)]["p90_hours"] is not None else "-" for n in N_OPTIONS]
            g740 = opts["740"]["by_group"]
            gs_str = " / ".join(
                f"{g}:{g740[g]['p90_hours']:.2f}" if g740[g]["p90_hours"] is not None else f"{g}:-"
                for g in ("syn", "ctl", "lme")
            )
            lines.append(f"| {label} ({proj['arms_measured']}/{len(proj['arms'])}) | {' | '.join(vals)} | {gs_str} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--tag-prefix", default="t44_")
    args = ap.parse_args(argv)

    report = build_report(Path(args.runs_dir), tag_prefix=args.tag_prefix)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "pilot_4_4.json"
    md_path = out_dir / "pilot_4_4.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
