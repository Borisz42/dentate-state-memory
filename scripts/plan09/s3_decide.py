"""plan09 E-S3: S.3 CV paired R1-R4 + LongMemEval_S dev judge + analysis pipeline.

Rule (plans/plan09/rules.md E-S3):
  "On all R1-R4 dev + LongMemEval_S dev: (i) authority precision (share of authority-marked
   Stream 1 values equal to the gold-consistent value, plan08 A.5 T2 protocol) rises;
   (ii) pooled accuracy non-inferior (lower bound of the paired 95 % CI >= -0.5 pp);
   (iii) qa1 + qa2 + qa3 accuracy drops <= 2 pp (E21a changed-prompt clause). Adopt if all
   three hold. Render variant: (b) 'uncertified omitted' is chosen unless (a) beats (b) on
   the state rows with a paired 95 % CI above 0 (fewer tokens and the by-construction
   fallback win ties). (iv) Reported, not deciding: the same comparison on the LFM3-1.7B
   and Qwen3.5-4B slices, Dentate - Hybrid with and without S.3."

Subcommands:
  build   - pair baseline (Dentate -S1), --s3-a, and --s3-b (plus optional --slice runs) on
            dev_ids, reuse baseline judge31 labels for byte-identical LongMemEval_S
            predictions (G44), and write unique changed-prediction items to items.jsonl.
  judge   - run scripts/judge/harness.py over judge_s3/items.jsonl (resumable).
  analyze - evaluate render variant (a vs b on state rows) and E-S3 clauses (i)-(iii) via
            scripts/plan09_rules/e_s3.py (seed 20261123, 10000 resamples), plus (iv)
            slice comparisons; write output/v9_runs/EXP-53/reports/E-S3.{json,md}.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.judge import harness  # noqa: E402
from scripts.plan08_s5_compare import _flat_gold  # noqa: E402
from scripts.plan09_rules import e_s3, stats  # noqa: E402
from src.evaluation.layer3 import row_group  # noqa: E402
from src.evaluation.metrics import normalize_answer  # noqa: E402
from src.evaluation.plan07_suites.longmemeval import (  # noqa: E402
    is_abstention_id,
    score_longmemeval,
)

RULE = "E-S3"
RULE_TEXT = (
    "On all R1-R4 dev + LongMemEval_S dev: (i) authority precision (share of authority-marked "
    "Stream 1 values equal to the gold-consistent value, plan08 A.5 T2 protocol) rises; "
    "(ii) pooled accuracy non-inferior (lower bound of the paired 95 % CI >= -0.5 pp); "
    "(iii) qa1 + qa2 + qa3 accuracy drops <= 2 pp (E21a changed-prompt clause). Adopt if all "
    "three hold. Render variant: (b) 'uncertified omitted' is chosen unless (a) beats (b) on "
    "the state rows with a paired 95 % CI above 0 (fewer tokens and the by-construction "
    "fallback win ties). (iv) Reported, not deciding: the same comparison on the LFM3-1.7B "
    "and Qwen3.5-4B slices, Dentate - Hybrid with and without S.3."
)

ARM_DENTATE = "dentate"
ARM_HYBRID = "hybrid_rag"
LME_SUITE = "longmemeval_s"
QA_ROWS: tuple[str, ...] = ("babilong_qa1", "babilong_qa2", "babilong_qa3")
STATE_SYNTHETIC_SUITES: tuple[str, ...] = (
    "babilong_qa1",
    "babilong_qa2",
    "babilong_qa3",
    "babilong_qa15",
    "babilong_qa16",
    "ruler_vt",
)
CONTROLS_SUITES: tuple[str, ...] = (
    "ruler_niah_multikey_3",
    "musique_corpus",
    "2wikimultihopqa_corpus",
    "hotpotqa_corpus",
)
ALL_SUITES: tuple[str, ...] = STATE_SYNTHETIC_SUITES + (LME_SUITE,) + CONTROLS_SUITES
LME_STATE_ROW = "longmemeval_s_state"
LME_CONTROL_ROW = "longmemeval_s_control"
STATE_ROWS_GROUPED: tuple[str, ...] = STATE_SYNTHETIC_SUITES + (LME_STATE_ROW,)

BOOTSTRAP_SEED = stats.SEED
BOOTSTRAP_RESAMPLES = stats.N_BOOT

DEFAULT_BENCHMARK_DIR = ROOT / "output/benchmark_runs"
DEFAULT_DATA_PATH = ROOT / "data/raw/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_DEV_IDS_PATH = ROOT / "output/v9_runs/dev_ids.json"
DEFAULT_EXP_DIR = ROOT / "output/v9_runs/EXP-53"
DEFAULT_BASE_JUDGE_DIR = DEFAULT_EXP_DIR / "judge31"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "judge_s3"
DEFAULT_REPORTS_DIR = DEFAULT_EXP_DIR / "reports"
DEFAULT_JUDGE_MODEL = harness.DEFAULT_MODEL
DEFAULT_PROTOCOL = "longmemeval_yesno"


def iid(sample_id: str, pred: str) -> str:
    """Deterministic item ID for a (sample_id, prediction) pair (identical to s31_judge.iid)."""
    return f"lme_{sample_id}_{hashlib.sha1(pred.encode('utf8')).hexdigest()[:8]}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL safely when lines contain U+2028 (never use splitlines())."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf8").split(chr(10))
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    path.write_text((text + "\n") if text else "", encoding="utf8")


def _load_dev_ids(dev_ids_path: Path) -> dict[str, set[str]]:
    """Load dev + dev_ext IDs per suite from dev_ids.json."""
    data = json.loads(dev_ids_path.read_text(encoding="utf8"))
    by_suite = data.get("all_r1_r4_dev_ids")
    if isinstance(by_suite, Mapping):
        out: dict[str, set[str]] = {}
        for suite, splits in by_suite.items():
            if isinstance(splits, Mapping):
                ids = {str(x) for x in (splits.get("dev") or [])}
                ids.update(str(x) for x in (splits.get("dev_ext") or []))
            elif isinstance(splits, list):
                ids = {str(x) for x in splits}
            else:
                ids = set()
            out[str(suite)] = ids
        return out
    raise ValueError(f"Unsupported dev_ids.json structure in {dev_ids_path}")


def _resolve_trace_paths(run_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Return (sample_traces, sample_traces_full, run_config) paths for a run dir or trace file."""
    if run_dir.is_file():
        parent = run_dir.parent
        st = run_dir if run_dir.name == "sample_traces.jsonl" else (parent / "sample_traces.jsonl")
        sf = run_dir if run_dir.name == "sample_traces_full.jsonl" else (parent / "sample_traces_full.jsonl")
        cfg = parent / "run_config.json"
        return (st if st.is_file() else None, sf if sf.is_file() else None, cfg if cfg.is_file() else None)
    st = run_dir / "sample_traces.jsonl"
    sf = run_dir / "sample_traces_full.jsonl"
    cfg = run_dir / "run_config.json"
    return (st if st.is_file() else None, sf if sf.is_file() else None, cfg if cfg.is_file() else None)


def _current_cell_hashes(rows: Sequence[Mapping[str, Any]], cfg_path: Path | None) -> dict[tuple[str, str], str]:
    cells: dict[tuple[str, str], str] = {}
    if cfg_path is not None and cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
        for c in cfg.get("cells") or []:
            if c.get("suite") and c.get("arm") and c.get("cell_hash"):
                cells[(str(c["suite"]), str(c["arm"]))] = str(c["cell_hash"])
    for r in rows:
        if r.get("cell_hash") and r.get("suite") and r.get("arm_id"):
            cells.setdefault((str(r["suite"]), str(r["arm_id"])), str(r["cell_hash"]))
    return cells


def _extract_prompt_key(rec: Mapping[str, Any], full_rec: Mapping[str, Any] | None) -> str | None:
    """Canonical first-round prompt identity key (system_prompt + prompt) for G44(b)."""
    src = full_rec or rec
    calls = src.get("reader_calls")
    if isinstance(calls, list) and calls and isinstance(calls[0], Mapping) and calls[0].get("prompt") is not None:
        c0 = calls[0]
        if c0.get("system_prompt") is not None:
            return json.dumps(
                {"system_prompt": str(c0["system_prompt"]), "prompt": str(c0["prompt"])},
                sort_keys=True,
                separators=(",", ":"),
            )
        return str(c0["prompt"])
    if src.get("prompt") is not None:
        if src.get("system_prompt") is not None:
            return json.dumps(
                {"system_prompt": str(src["system_prompt"]), "prompt": str(src["prompt"])},
                sort_keys=True,
                separators=(",", ":"),
            )
        return str(src["prompt"])
    return None


def _extract_s3_fields(rec: Mapping[str, Any], full_rec: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract authority_values and S.3 trace fields from sample_traces + sample_traces_full."""
    md_full = (full_rec.get("metadata") if full_rec else None) or {}
    md_rec = rec.get("metadata") or {}
    s3_trace = (
        (full_rec.get("s3_trace") if full_rec else None)
        or md_full.get("s3_trace")
        or ((md_full.get("levers") or {}).get("S3") if isinstance((md_full.get("levers") or {}).get("S3"), Mapping) else None)
        or rec.get("s3_trace")
        or md_rec.get("s3_trace")
    )
    if isinstance(s3_trace, Mapping):
        auth_vals = list(s3_trace.get("authority_values") or [])
        has_s3 = True
        rendered = s3_trace.get("stream1_rendered")
        variant = s3_trace.get("variant")
        n_cert = s3_trace.get("n_certified")
    else:
        explicit_auth = (
            (full_rec.get("authority_values") if full_rec else None)
            if (full_rec and "authority_values" in full_rec)
            else md_full.get("authority_values")
            if "authority_values" in md_full
            else rec.get("authority_values")
            if "authority_values" in rec
            else (full_rec.get("s3_cert_vals") if full_rec else None)
            if (full_rec and "s3_cert_vals" in full_rec)
            else md_full.get("s3_cert_vals")
            if "s3_cert_vals" in md_full
            else rec.get("s3_cert_vals")
        )
        if explicit_auth is not None:
            auth_vals = list(explicit_auth)
            has_s3 = True
        else:
            auth_vals = list(rec.get("stream1_asserted_values") or [])
            has_s3 = False
        rendered = None
        variant = None
        n_cert = len(auth_vals) if has_s3 else None

    calls = (full_rec.get("reader_calls") if full_rec else None) or rec.get("reader_calls") or []
    c0_arm_kind = calls[0].get("arm_kind") if isinstance(calls, list) and calls and isinstance(calls[0], Mapping) else None
    arm_kind = (
        (full_rec.get("arm_kind") if full_rec else None)
        or md_full.get("arm_kind")
        or rec.get("arm_kind")
        or md_rec.get("arm_kind")
        or c0_arm_kind
    )
    return {
        "authority_values": [str(v) for v in auth_vals if str(v).strip()],
        "has_s3_trace": has_s3,
        "s3_stream1_rendered": rendered,
        "s3_variant": variant,
        "s3_n_certified": n_cert,
        "arm_kind": arm_kind,
    }


def _load_run_traces(
    run_dirs: Sequence[Path],
    dev_ids: Mapping[str, set[str]],
    arm: str = ARM_DENTATE,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load dev trace rows keyed by (suite, sample_id) across one or more run directories."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        st_path, sf_path, cfg_path = _resolve_trace_paths(rdir)
        if st_path is None and sf_path is None:
            raise FileNotFoundError(f"Neither sample_traces.jsonl nor sample_traces_full.jsonl found in {rdir}")

        compact_rows = _read_jsonl(st_path) if st_path is not None else []
        full_rows = _read_jsonl(sf_path) if sf_path is not None else []
        base_rows = compact_rows if compact_rows else full_rows

        cells = _current_cell_hashes(base_rows, cfg_path)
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
            allowed = dev_ids.get(suite)
            if allowed is not None and sid not in allowed:
                continue

            full_rec = None
            if rec.get("row_id") and str(rec["row_id"]) in full_by_rowid:
                full_rec = full_by_rowid[str(rec["row_id"])]
            elif (suite, rec_arm, sid) in full_by_key:
                full_rec = full_by_key[(suite, rec_arm, sid)]

            s3_info = _extract_s3_fields(rec, full_rec)
            _rc_path = (rdir if rdir.is_dir() else rdir.parent) / "run_config.json"
            if _rc_path.exists() and not s3_info["has_s3_trace"]:
                _s3_set = json.loads(_rc_path.read_text(encoding="utf-8")).get("s3", "off")
                if _s3_set not in (None, "off"):
                    raise ValueError(f"{_rc_path.parent.name}: run has s3={_s3_set} but row {suite}/{sid} carries no s3_trace")
            prompt_key = _extract_prompt_key(rec, full_rec)
            gt = rec.get("ground_truth")
            if gt is None and full_rec is not None:
                gt = full_rec.get("ground_truth")

            out[(suite, sid)] = {
                "suite": suite,
                "sample_id": sid,
                "arm_id": rec_arm,
                "run": rdir.name if rdir.is_dir() else rdir.parent.name,
                "prediction": str(rec.get("prediction") or ""),
                "score": float(rec["score"]) if rec.get("score") is not None else None,
                "ground_truth": gt,
                "question_type": rec.get("question_type"),
                "prompt_key": prompt_key,
                "prompt_tokens": rec.get("prompt_tokens"),
                "reader_tokens": rec.get("reader_tokens"),
                **s3_info,
            }
    return out


def value_matches_gold(val: str, ground_truth: Any) -> bool:
    """Plan08 A.5 T2 protocol (reusing plan08_s5_compare._flat_gold + metrics.normalize_answer)."""
    nv = normalize_answer(str(val))
    if not nv:
        return False
    golds = [normalize_answer(g) for g in _flat_gold(ground_truth)]
    return any(g and (g == nv or f" {g} " in f" {nv} ") for g in golds)


def _authority_counts(
    rows: Sequence[Mapping[str, Any]],
    vals_key: str,
) -> dict[str, Any]:
    """Compute per-value authority precision counts (k matching gold, n total authority-marked values)."""
    k = 0
    n = 0
    rows_with_auth = 0
    rows_all_match = 0
    for r in rows:
        vals = r.get(vals_key) or []
        if not vals:
            continue
        rows_with_auth += 1
        gt = r.get("ground_truth")
        row_ok = True
        for v in vals:
            n += 1
            if value_matches_gold(str(v), gt):
                k += 1
            else:
                row_ok = False
        if row_ok:
            rows_all_match += 1
    return {
        "k": k,
        "n": n,
        "p": (k / n) if n else None,
        "rows_with_authority": rows_with_auth,
        "rows_all_match": rows_all_match,
    }


def _parse_slice_spec(raw: str) -> tuple[str, Path, Path, Path | None]:
    """Parse NAME=BASE_DIR:S3_DIR[:HYBRID_DIR]."""
    if "=" not in raw:
        raise ValueError(f"Slice spec must be NAME=BASE_DIR:S3_DIR[:HYBRID_DIR], got {raw!r}")
    name, rest = raw.split("=", 1)
    name = name.strip()
    parts = rest.split(":")
    # Handle Windows drive letters like C:\... by rejoining single-letter prefixes
    merged: list[str] = []
    i = 0
    while i < len(parts):
        if len(parts[i]) == 1 and parts[i].isalpha() and i + 1 < len(parts) and parts[i + 1].startswith(("\\", "/")):
            merged.append(f"{parts[i]}:{parts[i + 1]}")
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    if len(merged) not in (2, 3) or not name:
        raise ValueError(f"Slice spec must have 2 or 3 paths (BASE:S3[:HYBRID]), got {raw!r}")
    base_dir = Path(merged[0])
    s3_dir = Path(merged[1])
    hyb_dir = Path(merged[2]) if len(merged) == 3 else None
    return name, base_dir, s3_dir, hyb_dir


def build(
    *,
    baseline_dirs: Sequence[Path],
    s3_a_dirs: Sequence[Path],
    s3_b_dirs: Sequence[Path],
    slice_specs: Sequence[str] = (),
    data_path: Path = DEFAULT_DATA_PATH,
    dev_ids_path: Path = DEFAULT_DEV_IDS_PATH,
    base_rows_path: Path = DEFAULT_BASE_JUDGE_DIR / "rows.jsonl",
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Build paired row table and unique LongMemEval_S judge items for changed predictions."""
    dev_ids = _load_dev_ids(dev_ids_path)
    lme_data: dict[str, dict[str, Any]] = {}
    if data_path.is_file():
        lme_data = {str(e["question_id"]): e for e in json.loads(data_path.read_text(encoding="utf8"))}

    base_map = _load_run_traces(baseline_dirs, dev_ids, ARM_DENTATE)
    a_map = _load_run_traces(s3_a_dirs, dev_ids, ARM_DENTATE)
    b_map = _load_run_traces(s3_b_dirs, dev_ids, ARM_DENTATE)

    base_judge_rows: dict[str, dict[str, Any]] = {}
    if base_rows_path.is_file():
        for r in _read_jsonl(base_rows_path):
            if r.get("condition") == "new" and r.get("arm") == ARM_DENTATE:
                base_judge_rows[str(r["sample_id"])] = r

    paired_keys = sorted(set(base_map) & set(a_map) & set(b_map))
    if not paired_keys:
        raise ValueError("No overlapping dev (suite, sample_id) rows across baseline, s3_a, and s3_b")

    rows: list[dict[str, Any]] = []
    items: dict[str, dict[str, Any]] = {}
    n_lme_paired = 0
    n_lme_identical_a = 0
    n_lme_identical_b = 0
    n_lme_changed_predictions = 0

    def _maybe_add_lme_item(sid: str, pred: str, gt_fallback: Any) -> str:
        item_id = iid(sid, pred)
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
        return item_id

    for suite, sid in paired_keys:
        br = base_map[(suite, sid)]
        ar = a_map[(suite, sid)]
        br_s3b = b_map[(suite, sid)]

        qtype = br.get("question_type") or ar.get("question_type") or br_s3b.get("question_type")
        if suite == LME_SUITE and sid in lme_data:
            qtype = lme_data[sid].get("question_type", qtype)
        gt = br.get("ground_truth")
        if gt is None and suite == LME_SUITE and sid in lme_data:
            gt = lme_data[sid].get("answer")

        base_pred = br["prediction"]
        a_pred = ar["prediction"]
        b_pred = br_s3b["prediction"]

        row: dict[str, Any] = {
            "suite": suite,
            "sample_id": sid,
            "qtype": qtype,
            "row_group": row_group(suite, str(qtype) if qtype is not None else None),
            "abs": is_abstention_id(sid) if suite == LME_SUITE else False,
            "ground_truth": gt,
            "base_pred": base_pred,
            "a_pred": a_pred,
            "b_pred": b_pred,
            "base_score": br["score"],
            "a_score": ar["score"],
            "b_score": br_s3b["score"],
            "base_prompt": br["prompt_key"],
            "a_prompt": ar["prompt_key"],
            "b_prompt": br_s3b["prompt_key"],
            "base_authority_values": br["authority_values"],
            "a_authority_values": ar["authority_values"],
            "b_authority_values": br_s3b["authority_values"],
            "a_stream1_rendered": ar["s3_stream1_rendered"],
            "b_stream1_rendered": br_s3b["s3_stream1_rendered"],
            "a_arm_kind": ar["arm_kind"],
            "b_arm_kind": br_s3b["arm_kind"],
            "base_prompt_tokens": br["prompt_tokens"],
            "a_prompt_tokens": ar["prompt_tokens"],
            "b_prompt_tokens": br_s3b["prompt_tokens"],
        }

        if suite == LME_SUITE:
            n_lme_paired += 1
            pred_id_a = a_pred == base_pred
            pred_id_b = b_pred == base_pred
            if pred_id_a:
                n_lme_identical_a += 1
            if pred_id_b:
                n_lme_identical_b += 1

            base_item_id = base_judge_rows[sid]["item"] if sid in base_judge_rows else iid(sid, base_pred)
            a_item_id = base_item_id if pred_id_a else _maybe_add_lme_item(sid, a_pred, gt)
            b_item_id = base_item_id if pred_id_b else _maybe_add_lme_item(sid, b_pred, gt)

            if not pred_id_a:
                n_lme_changed_predictions += 1
            if not pred_id_b:
                n_lme_changed_predictions += 1

            e_row = lme_data.get(sid, {})
            ans_gt = e_row.get("answer", gt)
            smp = lambda p_gt: {
                "sample_id": sid,
                "metadata": {"question_id": sid},
                "ground_truth": p_gt if p_gt is not None else ans_gt,
                "ground_truth_aliases": [],
            }
            row.update(
                {
                    "base_item": base_item_id,
                    "a_item": a_item_id,
                    "b_item": b_item_id,
                    "pred_identical_a": pred_id_a,
                    "pred_identical_b": pred_id_b,
                    "base_em": score_longmemeval(base_pred, smp(br.get("ground_truth")))["em"],
                    "a_em": score_longmemeval(a_pred, smp(ar.get("ground_truth")))["em"],
                    "b_em": score_longmemeval(b_pred, smp(br_s3b.get("ground_truth")))["em"],
                }
            )
        rows.append(row)

    slice_rows: list[dict[str, Any]] = []
    for raw_spec in slice_specs:
        sname, bdir, s3dir, hdir = _parse_slice_spec(raw_spec)
        s_base_d = _load_run_traces([bdir], dev_ids, ARM_DENTATE)
        s_s3_d = _load_run_traces([s3dir], dev_ids, ARM_DENTATE)
        hyb_dirs = [hdir] if hdir is not None else [bdir, s3dir]
        s_hyb: dict[tuple[str, str], dict[str, Any]] = {}
        for hd in hyb_dirs:
            try:
                s_hyb = _load_run_traces([hd], dev_ids, ARM_HYBRID)
                if s_hyb:
                    break
            except FileNotFoundError:
                continue
        s_keys = sorted(set(s_base_d) & set(s_s3_d) & set(s_hyb))
        for suite, sid in s_keys:
            bd = s_base_d[(suite, sid)]
            sd = s_s3_d[(suite, sid)]
            hd = s_hyb[(suite, sid)]
            qt = bd.get("question_type") or sd.get("question_type") or hd.get("question_type")
            gt = bd.get("ground_truth")
            srec: dict[str, Any] = {
                "slice": sname,
                "suite": suite,
                "sample_id": sid,
                "qtype": qt,
                "row_group": row_group(suite, str(qt) if qt is not None else None),
                "ground_truth": gt,
                "dentate_base_pred": bd["prediction"],
                "dentate_s3_pred": sd["prediction"],
                "hybrid_pred": hd["prediction"],
                "dentate_base_score": bd["score"],
                "dentate_s3_score": sd["score"],
                "hybrid_score": hd["score"],
                "dentate_base_prompt": bd["prompt_key"],
                "dentate_s3_prompt": sd["prompt_key"],
                "hybrid_prompt": hd["prompt_key"],
                "dentate_base_authority_values": bd["authority_values"],
                "dentate_s3_authority_values": sd["authority_values"],
            }
            if suite == LME_SUITE:
                srec["dentate_base_item"] = _maybe_add_lme_item(sid, bd["prediction"], gt)
                srec["dentate_s3_item"] = _maybe_add_lme_item(sid, sd["prediction"], gt)
                srec["hybrid_item"] = _maybe_add_lme_item(sid, hd["prediction"], gt)
            slice_rows.append(srec)

    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(items.values(), key=lambda x: x["id"])
    _write_jsonl(out_dir / "rows.jsonl", rows)
    _write_jsonl(out_dir / "items.jsonl", sorted_items)
    if slice_rows:
        _write_jsonl(out_dir / "slices_rows.jsonl", slice_rows)
    elif (out_dir / "slices_rows.jsonl").is_file():
        (out_dir / "slices_rows.jsonl").unlink()

    summary = {
        "n_paired": len(rows),
        "n_lme_paired": n_lme_paired,
        "n_lme_identical_a": n_lme_identical_a,
        "n_lme_identical_b": n_lme_identical_b,
        "n_lme_changed_predictions": n_lme_changed_predictions,
        "n_items": len(sorted_items),
        "n_slice_rows": len(slice_rows),
        "out_dir": str(out_dir),
    }
    print(
        f"build: paired={len(rows)} lme={n_lme_paired} "
        f"lme_identical_a={n_lme_identical_a} lme_identical_b={n_lme_identical_b} "
        f"unique_items={len(sorted_items)} slice_rows={len(slice_rows)} out={out_dir}"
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
    """Run the judge harness over changed LongMemEval_S items (resumable per call)."""
    items_file = items_path or (out_dir / "items.jsonl")
    run_dir = judge_dir or (out_dir / "run")
    items = _read_jsonl(items_file) if items_file.is_file() else []
    if not items:
        summary = {
            "n_items": 0,
            "n_calls": 0,
            "skipped": 0,
            "ran": 0,
            "failed": 0,
            "model": model,
            "judge_dir": str(run_dir),
        }
        print(f"judge: 0 items in {items_file}; nothing to run")
        return summary

    meta_path = run_dir / "meta.json"
    if overwrite or not meta_path.is_file():
        harness.prepare(
            items,
            protocol=protocol,
            out_dir=run_dir,
            per_call=per_call,
            seed=seed,
            overwrite=overwrite,
            max_prompt_chars=max_prompt_chars,
        )

    meta = harness._read_json(meta_path)
    meta["model"] = model
    harness._write_json(meta_path, meta)

    calls = harness._discover_calls(run_dir)
    results_dir = run_dir / "results" / harness._slugify_model(model)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "retry_log.jsonl"

    pending: list[tuple[int, str, Path, Path]] = []
    skipped = 0
    for c in calls:
        call_file = results_dir / f"{c[1]}.json"
        if not overwrite and call_file.is_file():
            existing = harness._read_json(call_file)
            if existing.get("ok"):
                skipped += 1
                continue
        pending.append(c)

    def _one(c: tuple[int, str, Path, Path]) -> dict[str, Any]:
        rec = harness._run_with_retry(
            c[0], c[1], c[2], c[3], model, max_attempts, max_prompt_chars, log_path
        )
        harness._write_json(results_dir / f"{rec['call']}.json", rec)
        return rec

    max_workers = max(1, min(int(parallel), harness._MAX_WORKERS))
    if not pending:
        records: list[dict[str, Any]] = []
    elif max_workers == 1 or len(pending) <= 1:
        records = [_one(c) for c in pending]
    else:
        with cf.ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            records = list(pool.map(_one, pending))

    harness._sync_parse_stats_to_meta(run_dir)
    failed = sum(1 for r in records if not r.get("ok"))
    summary = {
        "n_items": len(items),
        "n_calls": len(calls),
        "skipped": skipped,
        "ran": len(records),
        "failed": failed,
        "model": model,
        "judge_dir": str(run_dir),
    }
    print(f"judge: items={len(items)} calls={len(calls)} skipped={skipped} ran={len(records)} failed={failed}")
    return summary


def _select_single_model(
    records: Sequence[Mapping[str, Any]],
    judge_dir: Path,
    requested_model: str | None,
) -> tuple[str | None, list[Mapping[str, Any]]]:
    """Ensure all comparisons use exactly ONE judge model."""
    models = sorted({str(r["judge_model"]) for r in records if r.get("judge_model")})
    if requested_model is not None:
        return requested_model, [r for r in records if r.get("judge_model") == requested_model]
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


def _load_judge_labels(
    judge_dir: Path,
    base_judge_dir: Path,
    judge_model: str | None,
) -> tuple[str | None, dict[str, int], dict[str, int]]:
    base_records: list[Mapping[str, Any]] = []
    base_model: str | None = None
    if base_judge_dir.is_dir() and harness._key_file(base_judge_dir).is_file():
        base_raw, _ = harness._load_parsed_records(base_judge_dir, include_anchors=False)
        base_model, base_records = _select_single_model(base_raw, base_judge_dir, judge_model)

    s3_records: list[Mapping[str, Any]] = []
    s3_model: str | None = base_model
    if judge_dir.is_dir() and harness._key_file(judge_dir).is_file():
        s3_raw, _ = harness._load_parsed_records(judge_dir, include_anchors=False)
        s3_model, s3_records = _select_single_model(s3_raw, judge_dir, judge_model)
        if s3_records and base_model and s3_model != base_model:
            raise ValueError(f"Judge model mismatch: baseline={base_model!r} vs s3={s3_model!r}")

    selected_model = base_model or s3_model
    base_label = {str(r["id"]): (1 if r["label"] == "yes" else 0) for r in base_records}
    s3_label = {str(r["id"]): (1 if r["label"] == "yes" else 0) for r in s3_records}
    return selected_model, base_label, s3_label


def _resolve_acc(
    row: Mapping[str, Any],
    arm_prefix: str,
    base_label: Mapping[str, int],
    s3_label: Mapping[str, int],
) -> float | None:
    if row["suite"] != LME_SUITE:
        sc = row.get(f"{arm_prefix}_score")
        return float(sc) if sc is not None else None
    item_id = row.get(f"{arm_prefix}_item")
    if arm_prefix == "base":
        lbl = base_label.get(str(item_id))
        return float(lbl) if lbl is not None else None
    if row.get(f"pred_identical_{arm_prefix}"):
        lbl = base_label.get(str(row.get("base_item")))
        return float(lbl) if lbl is not None else None
    lbl = s3_label.get(str(item_id))
    if lbl is None:
        lbl = base_label.get(str(item_id))
    return float(lbl) if lbl is not None else None


def _build_records_for_variant(
    enriched: Sequence[Mapping[str, Any]],
    variant: str,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for r in enriched:
        ba = r["base_acc"]
        va = r[f"{variant}_acc"]
        if ba is None or va is None:
            continue
        rec: dict[str, Any] = {
            "row": str(r["suite"]),
            "id": str(r["sample_id"]),
            "a": float(ba),
            "b": float(va),
        }
        if r.get("base_prompt") is not None and r.get(f"{variant}_prompt") is not None:
            rec["prompt_a"] = str(r["base_prompt"])
            rec["prompt_b"] = str(r[f"{variant}_prompt"])
        recs.append(rec)
    return recs


def _build_render_spec(enriched: Sequence[Mapping[str, Any]], *, split_lme_state: bool = True) -> dict[str, Any]:
    """Build render spec for variant (a) vs (b) on state rows (a = variant b score, b = variant a score)."""
    records: list[dict[str, Any]] = []
    for r in enriched:
        aa = r["a_acc"]
        ba = r["b_acc"]
        if aa is None or ba is None:
            continue
        suite = str(r["suite"])
        if split_lme_state and suite == LME_SUITE:
            row_name = LME_STATE_ROW if r.get("row_group") == "state_natural" else LME_CONTROL_ROW
        else:
            row_name = suite
        rec: dict[str, Any] = {
            "row": row_name,
            "id": str(r["sample_id"]),
            "a": float(ba),  # variant (b)
            "b": float(aa),  # variant (a)
        }
        if r.get("b_prompt") is not None and r.get("a_prompt") is not None:
            rec["prompt_a"] = str(r["b_prompt"])
            rec["prompt_b"] = str(r["a_prompt"])
        records.append(rec)
    state_rows = list(STATE_ROWS_GROUPED) if split_lme_state else list(STATE_SYNTHETIC_SUITES) + [LME_SUITE]
    return {"records": records, "state_rows": state_rows}


def _evaluate_variant(
    enriched: Sequence[Mapping[str, Any]],
    variant: str,
    pooled_rows: Sequence[str] | None,
    render_spec: Mapping[str, Any],
    slices_reported: Mapping[str, Any],
) -> dict[str, Any]:
    auth_base = _authority_counts(enriched, "base_authority_values")
    auth_var = _authority_counts(enriched, f"{variant}_authority_values")
    records = _build_records_for_variant(enriched, variant)
    spec: dict[str, Any] = {
        "authority": {"a": {"k": auth_base["k"], "n": auth_base["n"]}, "b": {"k": auth_var["k"], "n": auth_var["n"]}},
        "records": records,
        "qa_rows": list(QA_ROWS),
        "render": dict(render_spec),
        "slices": dict(slices_reported),
    }
    if pooled_rows is not None:
        spec["rows"] = list(pooled_rows)
    return e_s3.evaluate(spec)


def _pair_slice_comparison(
    rows: Sequence[Mapping[str, Any]],
    a_score_key: str,
    b_score_key: str,
    a_prompt_key: str | None,
    b_prompt_key: str | None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for r in rows:
        sa = r.get(a_score_key)
        sb = r.get(b_score_key)
        if sa is None or sb is None:
            continue
        rec: dict[str, Any] = {
            "row": str(r["suite"]),
            "id": str(r["sample_id"]),
            "a": float(sa),
            "b": float(sb),
        }
        if a_prompt_key and b_prompt_key and r.get(a_prompt_key) is not None and r.get(b_prompt_key) is not None:
            rec["prompt_a"] = str(r[a_prompt_key])
            rec["prompt_b"] = str(r[b_prompt_key])
        records.append(rec)
    if not records:
        return {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    diffs, counts = stats.row_diffs(records, zero_identical=True)
    ci = stats.pooled_bootstrap_ci(diffs, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    return {
        "n": ci["n"],
        "mean_pp": stats.pp(ci["mean"]),
        "ci_low_pp": stats.pp(ci["ci_low"]),
        "ci_high_pp": stats.pp(ci["ci_high"]),
        "counts": counts,
    }


def _analyze_slices(
    slice_rows: Sequence[Mapping[str, Any]],
    base_label: Mapping[str, int],
    s3_label: Mapping[str, int],
) -> dict[str, Any]:
    by_slice: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in slice_rows:
        rec = dict(r)
        if rec["suite"] == LME_SUITE:
            for prefix in ("dentate_base", "dentate_s3", "hybrid"):
                iid_val = rec.get(f"{prefix}_item")
                lbl = s3_label.get(str(iid_val)) if iid_val else None
                if lbl is None and iid_val:
                    lbl = base_label.get(str(iid_val))
                if lbl is not None:
                    rec[f"{prefix}_acc"] = float(lbl)
                else:
                    rec[f"{prefix}_acc"] = float(rec[f"{prefix}_score"]) if rec.get(f"{prefix}_score") is not None else None
        else:
            for prefix in ("dentate_base", "dentate_s3", "hybrid"):
                sc = rec.get(f"{prefix}_score")
                rec[f"{prefix}_acc"] = float(sc) if sc is not None else None
        by_slice[str(rec["slice"])].append(rec)

    out: dict[str, Any] = {}
    for sname, grp in sorted(by_slice.items()):
        auth_base = _authority_counts(grp, "dentate_base_authority_values")
        auth_s3 = _authority_counts(grp, "dentate_s3_authority_values")
        out[sname] = {
            "n_paired": len(grp),
            "authority_without_s3": auth_base,
            "authority_with_s3": auth_s3,
            "dentate_minus_hybrid_without_s3": _pair_slice_comparison(
                grp, "hybrid_acc", "dentate_base_acc", "hybrid_prompt", "dentate_base_prompt"
            ),
            "dentate_minus_hybrid_with_s3": _pair_slice_comparison(
                grp, "hybrid_acc", "dentate_s3_acc", "hybrid_prompt", "dentate_s3_prompt"
            ),
            "dentate_s3_minus_without_s3": _pair_slice_comparison(
                grp, "dentate_base_acc", "dentate_s3_acc", "dentate_base_prompt", "dentate_s3_prompt"
            ),
        }
    return out


def _per_suite_table(enriched: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_suite: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in enriched:
        by_suite[str(r["suite"])].append(r)
    out: dict[str, dict[str, Any]] = {}
    for suite, grp in sorted(by_suite.items()):
        ba = [float(r["base_acc"]) for r in grp if r["base_acc"] is not None]
        aa = [float(r["a_acc"]) for r in grp if r["a_acc"] is not None]
        b_a = [float(r["b_acc"]) for r in grp if r["b_acc"] is not None]
        m_base = sum(ba) / len(ba) if ba else None
        m_a = sum(aa) / len(aa) if aa else None
        m_b = sum(b_a) / len(b_a) if b_a else None
        out[suite] = {
            "n": len(grp),
            "base_acc": m_base,
            "s3_a_acc": m_a,
            "s3_b_acc": m_b,
            "delta_a_pp": stats.pp(m_a - m_base) if (m_base is not None and m_a is not None) else None,
            "delta_b_pp": stats.pp(m_b - m_base) if (m_base is not None and m_b is not None) else None,
            "s3_a_rendered": sum(1 for r in grp if r.get("a_stream1_rendered") is True),
            "s3_b_rendered": sum(1 for r in grp if r.get("b_stream1_rendered") is True),
        }
    return out


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def _fmt_pp(val: float | None) -> str:
    return "-" if val is None else f"{val:+.2f}pp"


def _render_markdown(report: Mapping[str, Any]) -> str:
    chosen = report["chosen_variant"]
    v = report["verdict"]
    cl = v["clauses"]
    rv = cl.get("render_variant", {})
    rv_ci = rv.get("ci", {})
    auth_c = cl["i_authority_precision_rises"]
    ni_c = cl["ii_pooled_ni_lower_ge_-0.5pp"]
    ni_ci = ni_c.get("ci", {})
    qa_c = cl["iii_qa1to3_drop_le_2pp_e21a"]

    lines = [
        "# E-S3: S.3 CV Paired Dev Decision Report",
        "",
        f"- **Verdict**: `{v['verdict']}` (chosen variant: **`{chosen}`**)",
        f"- **Judge model**: `{report['judge_model']}`",
        f"- **Paired dev rows**: {report['summary']['n_paired']} (LME: {report['summary']['n_lme_paired']}, "
        f"identical_a: {report['summary']['n_lme_identical_a']}, identical_b: {report['summary']['n_lme_identical_b']})",
        "",
        "## Decision Clauses",
        "",
        f"- **Render variant `(a)` vs `(b)` on state rows**: chosen=`{chosen}` "
        f"(mean={_fmt_pp(rv_ci.get('mean_pp'))}, 95% CI=[{_fmt_pp(rv_ci.get('ci_low_pp'))}, {_fmt_pp(rv_ci.get('ci_high_pp'))}])",
        f"- **(i) Authority precision rises**: `{auth_c['pass']}` "
        f"(base={auth_c['without']['k']}/{auth_c['without']['n']}={_fmt_pct(auth_c['without']['p'])}, "
        f"s3_{chosen}={auth_c['with_cv']['k']}/{auth_c['with_cv']['n']}={_fmt_pct(auth_c['with_cv']['p'])})",
        f"- **(ii) Pooled accuracy non-inferior (lower 95% CI >= -0.5 pp)**: `{ni_c['pass']}` "
        f"(mean={_fmt_pp(ni_ci.get('mean_pp'))}, 95% CI=[{_fmt_pp(ni_ci.get('ci_low_pp'))}, {_fmt_pp(ni_ci.get('ci_high_pp'))}])",
        f"- **(iii) qa1+qa2+qa3 E21a drop <= 2 pp**: `{qa_c['pass']}` "
        f"(drop={_fmt_pp(qa_c['value'])}, changed={qa_c['e21a']['n_changed']}/{qa_c['e21a']['n']})",
        "",
        "## Per-Suite Accuracy",
        "",
        "| suite | n | base | s3_a | Δa (pp) | s3_b | Δb (pp) |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for suite, d in report["per_suite"].items():
        lines.append(
            f"| {suite} | {d['n']} | {_fmt_pct(d['base_acc'])} | {_fmt_pct(d['s3_a_acc'])} | "
            f"{_fmt_pp(d['delta_a_pp'])} | {_fmt_pct(d['s3_b_acc'])} | {_fmt_pp(d['delta_b_pp'])} |"
        )
    if report["slices"]:
        lines.extend(["", "## Clause (iv): Report-Only Slices (Dentate - Hybrid)", ""])
        for sname, sd in report["slices"].items():
            wo = sd["dentate_minus_hybrid_without_s3"]
            wi = sd["dentate_minus_hybrid_with_s3"]
            lines.append(
                f"- **{sname}** (n={sd['n_paired']}): without S.3={_fmt_pp(wo['mean_pp'])} "
                f"[{_fmt_pp(wo['ci_low_pp'])}, {_fmt_pp(wo['ci_high_pp'])}]; "
                f"with S.3={_fmt_pp(wi['mean_pp'])} [{_fmt_pp(wi['ci_low_pp'])}, {_fmt_pp(wi['ci_high_pp'])}]"
            )
    return "\n".join(lines) + "\n"


def analyze(
    *,
    rows_path: Path = DEFAULT_OUT_DIR / "rows.jsonl",
    slices_rows_path: Path | None = None,
    judge_dir: Path = DEFAULT_OUT_DIR / "run",
    base_judge_dir: Path = DEFAULT_BASE_JUDGE_DIR / "run",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    judge_model: str | None = None,
    pooled_rows: Sequence[str] | None = ALL_SUITES,
) -> dict[str, Any]:
    """Analyze paired S.3 (a and b) vs baseline and write E-S3.{json,md}."""
    rows = _read_jsonl(rows_path)
    s_path = slices_rows_path or (rows_path.parent / "slices_rows.jsonl")
    slice_rows = _read_jsonl(s_path) if s_path.is_file() else []

    selected_model, base_label, s3_label = _load_judge_labels(judge_dir, base_judge_dir, judge_model)

    enriched: list[dict[str, Any]] = []
    for r in rows:
        enriched.append(
            {
                **r,
                "base_acc": _resolve_acc(r, "base", base_label, s3_label),
                "a_acc": _resolve_acc(r, "a", base_label, s3_label),
                "b_acc": _resolve_acc(r, "b", base_label, s3_label),
            }
        )

    slices_reported = _analyze_slices(slice_rows, base_label, s3_label) if slice_rows else {}
    render_spec_grouped = _build_render_spec(enriched, split_lme_state=True)
    render_spec_suite = _build_render_spec(enriched, split_lme_state=False)

    verdict_a = _evaluate_variant(enriched, "a", pooled_rows, render_spec_grouped, slices_reported)
    verdict_b = _evaluate_variant(enriched, "b", pooled_rows, render_spec_grouped, slices_reported)

    chosen_variant = str(verdict_b["details"].get("render_variant") or "b")
    chosen_verdict = verdict_a if chosen_variant == "a" else verdict_b

    # Also compute suite-level state_rows render comparison for transparency
    diffs_suite, _ = stats.row_diffs(render_spec_suite["records"], True, render_spec_suite["state_rows"])
    ci_suite = stats.pooled_bootstrap_ci(diffs_suite, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    report = {
        "rule": RULE,
        "rule_text": RULE_TEXT,
        "judge_model": selected_model,
        "chosen_variant": chosen_variant,
        "summary": {
            "n_paired": len(enriched),
            "n_lme_paired": sum(1 for r in enriched if r["suite"] == LME_SUITE),
            "n_lme_identical_a": sum(1 for r in enriched if r["suite"] == LME_SUITE and r.get("pred_identical_a")),
            "n_lme_identical_b": sum(1 for r in enriched if r["suite"] == LME_SUITE and r.get("pred_identical_b")),
            "n_a_stream1_rendered": sum(1 for r in enriched if r.get("a_stream1_rendered") is True),
            "n_b_stream1_rendered": sum(1 for r in enriched if r.get("b_stream1_rendered") is True),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "per_suite": _per_suite_table(enriched),
        "variants": {
            "a": verdict_a,
            "b": verdict_b,
        },
        "render_variant_suite_level_state": {
            "ci_pp": {
                "n": ci_suite["n"],
                "mean_pp": stats.pp(ci_suite["mean"]),
                "ci_low_pp": stats.pp(ci_suite["ci_low"]),
                "ci_high_pp": stats.pp(ci_suite["ci_high"]),
            },
            "would_choose": "a" if stats.ci_above_zero(stats.pp(ci_suite["ci_low"])) else "b",
        },
        "slices": slices_reported,
        "verdict": chosen_verdict,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "E-S3.json"
    md_path = reports_dir / "E-S3.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    md_path.write_text(_render_markdown(report), encoding="utf8")

    print(
        f"analyze: verdict={chosen_verdict['verdict']} chosen={chosen_variant} "
        f"model={selected_model} -> {json_path}"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan09 E-S3: S.3 CV paired dev decision pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Pair baseline, s3_a, s3_b (and slices) and emit LME judge items")
    p_build.add_argument("--baseline", type=Path, nargs="+", required=True, help="Baseline (Dentate -S1) run dir(s)")
    p_build.add_argument("--s3-a", type=Path, nargs="+", required=True, help="S.3 variant (a) run dir(s)")
    p_build.add_argument("--s3-b", type=Path, nargs="+", required=True, help="S.3 variant (b) run dir(s)")
    p_build.add_argument(
        "--slice",
        action="append",
        default=[],
        help="Optional slice for (iv): NAME=BASE_DIR:S3_DIR[:HYBRID_DIR] (repeatable)",
    )
    p_build.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_build.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    p_build.add_argument("--base-rows", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "rows.jsonl")
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    p_judge = sub.add_parser("judge", help="Run the judge harness over judge_s3/items.jsonl (resumable)")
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

    p_ana = sub.add_parser("analyze", help="Analyze paired S.3 vs baseline and write E-S3.{json,md}")
    p_ana.add_argument("--rows", type=Path, default=DEFAULT_OUT_DIR / "rows.jsonl")
    p_ana.add_argument("--slices-rows", type=Path, default=None)
    p_ana.add_argument("--judge-dir", type=Path, default=DEFAULT_OUT_DIR / "run")
    p_ana.add_argument("--base-judge-dir", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "run")
    p_ana.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p_ana.add_argument("--judge-model", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(
            baseline_dirs=args.baseline,
            s3_a_dirs=args.s3_a,
            s3_b_dirs=args.s3_b,
            slice_specs=args.slice,
            data_path=args.data,
            dev_ids_path=args.dev_ids,
            base_rows_path=args.base_rows,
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
            slices_rows_path=args.slices_rows,
            judge_dir=args.judge_dir,
            base_judge_dir=args.base_judge_dir,
            reports_dir=args.reports_dir,
            judge_model=args.judge_model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
