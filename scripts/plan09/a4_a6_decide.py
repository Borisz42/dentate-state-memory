"""plan09 E-A4 / E-A6: fired-row module ablations and token-matched control (step 3.9, report-only).

Rules (plans/plan09/rules.md, verbatim):
  E-A4: Report-only. Per module: fire rate per suite, paired accuracy difference on fired rows
    (95 % CI), Stream 1 tokens. A module whose fired-row CI lies within ±2 pp on every suite
    where it fires is described as "no measured contribution".
  E-A6: Report-only; predictions first. If Dentate − token-matched Hybrid has a paired CI
    containing 0 on a row where Dentate beat Hybrid, the paper attributes that row's margin to
    packed tokens and does not claim it.

Subcommands:
  build   - pair Dentate, Hybrid, (optional Dense), A.4 ablation arms, and A.6 token-matched
            arms on dev_ids; record per-row module fired states and token counts; reuse
            EXP-53/judge31 labels for already-judged (sample_id, prediction) pairs (G44);
            write unique unlabelled LongMemEval_S items to judge_a46/items.jsonl.
  judge   - run scripts/judge/harness.py over judge_a46/items.jsonl (resumable, G24).
  analyze - compute E-A4 per-module fired-row paired CIs and E-A6 per-suite/pooled
            token-matched paired CIs; write output/v9_runs/EXP-55/reports/E-A4_E-A6.{json,md}.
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
from scripts.plan09 import s3_decide, s89_decide  # noqa: E402
from scripts.plan09_rules import common, stats  # noqa: E402
from src.evaluation.layer3 import row_group  # noqa: E402
from src.evaluation.plan07_suites.longmemeval import is_abstention_id  # noqa: E402

E_A4_RULE_TEXT = (
    "Report-only. Per module: fire rate per suite, paired accuracy difference on fired rows "
    "(95 % CI), Stream 1 tokens. A module whose fired-row CI lies within ±2 pp on every suite "
    "where it fires is described as \"no measured contribution\"."
)
E_A6_RULE_TEXT = (
    "Report-only; predictions first. If Dentate − token-matched Hybrid has a paired CI "
    "containing 0 on a row where Dentate beat Hybrid, the paper attributes that row's margin to "
    "packed tokens and does not claim it."
)

ARM_DENTATE = s3_decide.ARM_DENTATE
ARM_HYBRID = s3_decide.ARM_HYBRID
ARM_DENSE = "dense_rag"
LME_SUITE = s3_decide.LME_SUITE
ALL_SUITES = s3_decide.ALL_SUITES

A4_MODULES: tuple[str, ...] = ("RB2", "P8K", "P8C", "P8M4")
A4_MODULE_TO_ARM: dict[str, str] = {
    "RB2": "dentate_minus_rb2",
    "P8K": "dentate_minus_p8k",
    "P8C": "dentate_minus_p8c",
    "P8M4": "dentate_minus_p8m4",
}
A4_ARMS: tuple[str, ...] = tuple(A4_MODULE_TO_ARM[m] for m in A4_MODULES)
A6_ARMS: tuple[str, ...] = ("dense_rag_tm", "hybrid_rag_tm")

BOOTSTRAP_SEED = stats.SEED
BOOTSTRAP_RESAMPLES = stats.N_BOOT

DEFAULT_BENCHMARK_DIR = ROOT / "output/benchmark_runs"
DEFAULT_DATA_PATH = ROOT / "data/raw/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_DEV_IDS_PATH = ROOT / "output/v9_runs/dev_ids.json"
DEFAULT_BASE_JUDGE_DIR = ROOT / "output/v9_runs/EXP-53/judge31"
DEFAULT_EXP_DIR = ROOT / "output/v9_runs/EXP-55"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "judge_a46"
DEFAULT_REPORTS_DIR = DEFAULT_EXP_DIR / "reports"
DEFAULT_JUDGE_MODEL = harness.DEFAULT_MODEL
DEFAULT_PROTOCOL = "longmemeval_yesno"

_P8C_HEADER = "[VERIFIED SYMBOLIC DERIVATION: WH-QUESTION DEDUCTION]"
_P8M4_HEADER = "[VERIFIED SYMBOLIC DERIVATION: VARIABLE & POINTER CHAIN LIST]"
_RUN_DIR_RE = re.compile(r"^run_\d+_\d+_(.+)$")


def module_fired(
    module: str,
    rec: Mapping[str, Any],
    full_rec: Mapping[str, Any] | None = None,
) -> bool:
    """Return True iff `module` fired on this baseline Dentate row using structured trace fields only."""
    md_full = full_rec.get("metadata") if isinstance(full_rec, Mapping) else None
    md_rec = rec.get("metadata")
    md: Mapping[str, Any]
    if isinstance(md_full, Mapping) and md_full:
        md = md_full
    elif isinstance(md_rec, Mapping):
        md = md_rec
    else:
        md = {}

    levers_raw = md.get("levers")
    levers: Mapping[str, Any] = levers_raw if isinstance(levers_raw, Mapping) else {}
    deriv = str(md.get("derivation_injected") or "")

    if module == "RB2":
        rb2 = levers.get("RB2")
        return (
            isinstance(rb2, Mapping)
            and rb2.get("t_q") is not None
            and rb2.get("kind") in ("before", "after", "at")
        )
    if module == "P8K":
        p8k = levers.get("P8K") or md.get("p8k_trace")
        return isinstance(p8k, Mapping) and (
            bool(p8k.get("precedence_added")) or int(p8k.get("critic_fired") or 0) > 0
        )
    if module == "P8C":
        p8c = levers.get("P8C")
        return (_P8C_HEADER in deriv) or (
            isinstance(p8c, Mapping) and bool(p8c.get("bound"))
        )
    if module == "P8M4":
        p8m4 = levers.get("P8M4")
        return (_P8M4_HEADER in deriv) or (
            isinstance(p8m4, Mapping) and bool(p8m4.get("fired"))
        )
    raise ValueError(f"Unknown module {module!r}; expected one of {', '.join(A4_MODULES)}")


def _extract_stream1_tokens(
    rec: Mapping[str, Any],
    full_rec: Mapping[str, Any] | None = None,
) -> int | None:
    """Read Stream 1 tokens from retrieval -> metadata -> rec."""
    if isinstance(full_rec, Mapping):
        ret = full_rec.get("retrieval")
        if isinstance(ret, Mapping) and ret.get("stream1_tokens") is not None:
            return int(ret["stream1_tokens"])
        md_full = full_rec.get("metadata")
        if isinstance(md_full, Mapping) and md_full.get("stream1_tokens") is not None:
            return int(md_full["stream1_tokens"])
    md_rec = rec.get("metadata")
    if isinstance(md_rec, Mapping) and md_rec.get("stream1_tokens") is not None:
        return int(md_rec["stream1_tokens"])
    if rec.get("stream1_tokens") is not None:
        return int(rec["stream1_tokens"])
    return None


def _extract_packed_tokens(
    rec: Mapping[str, Any],
    full_rec: Mapping[str, Any] | None = None,
) -> int | None:
    """Read packed_token_count from rec -> retrieval -> metadata."""
    if rec.get("packed_token_count") is not None:
        return int(rec["packed_token_count"])
    if isinstance(full_rec, Mapping):
        if full_rec.get("packed_token_count") is not None:
            return int(full_rec["packed_token_count"])
        ret = full_rec.get("retrieval")
        if isinstance(ret, Mapping) and ret.get("packed_token_count") is not None:
            return int(ret["packed_token_count"])
        md_full = full_rec.get("metadata")
        if isinstance(md_full, Mapping) and md_full.get("packed_token_count") is not None:
            return int(md_full["packed_token_count"])
    md_rec = rec.get("metadata")
    if isinstance(md_rec, Mapping) and md_rec.get("packed_token_count") is not None:
        return int(md_rec["packed_token_count"])
    return None


def _discover_runs_by_suffix(benchmark_dir: Path, suffix: str) -> list[Path]:
    """Find run_*_<suffix> directories in benchmark_dir, strictly excluding smoke* runs."""
    if not benchmark_dir.is_dir():
        return []
    matches: list[Path] = []
    for child in sorted(benchmark_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("smoke"):
            continue
        m = _RUN_DIR_RE.match(child.name)
        if m and m.group(1) == suffix:
            matches.append(child)
    return matches


def _discover_arm_dirs(benchmark_dir: Path, arm: str) -> list[Path]:
    """Discover non-smoke run directories for an A.4/A.6 arm under benchmark_dir."""
    seen: set[Path] = set()
    found: list[Path] = []
    for suffix in (f"a46_{arm}", f"a4_{arm}", f"a6_{arm}", f"cal_{arm}", f"lme_{arm}", arm):
        for p in _discover_runs_by_suffix(benchmark_dir, suffix):
            if p not in seen:
                seen.add(p)
                found.append(p)
    return found


def _load_traces(
    run_dirs: Sequence[Path],
    dev_ids: Mapping[str, set[str]],
    *,
    arm: str | None = None,
    include_suites: set[str] | None = None,
    exclude_suites: set[str] | None = None,
    allow_smoke: bool = False,
    extract_fired: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load dev trace rows keyed by (suite, sample_id), optionally extracting fired-row flags."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        if not allow_smoke and rdir.name.startswith("smoke"):
            raise ValueError(f"Refusing to load smoke run directory: {rdir.name}")
        st_path, sf_path, cfg_path = s3_decide._resolve_trace_paths(rdir)
        if st_path is None and sf_path is None:
            raise FileNotFoundError(
                f"Neither sample_traces.jsonl nor sample_traces_full.jsonl found in {rdir}"
            )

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

            row_data: dict[str, Any] = {
                "suite": suite,
                "sample_id": sid,
                "arm_id": rec_arm,
                "run": rdir.name if rdir.is_dir() else rdir.parent.name,
                "prediction": pred,
                "score": float(rec["score"]) if rec.get("score") is not None else None,
                "ground_truth": gt,
                "question_type": rec.get("question_type"),
                "prompt_key": s3_decide._extract_prompt_key(rec, full_rec),
                "stream1_tokens": _extract_stream1_tokens(rec, full_rec),
                "packed_tokens": _extract_packed_tokens(rec, full_rec),
            }
            if extract_fired:
                row_data["fired"] = {
                    mod: module_fired(mod, rec, full_rec) for mod in A4_MODULES
                }
            out[(suite, sid)] = row_data
    return out


def _parse_arm_override(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--arm-dir must be ARM=PATH, got {raw!r}")
    arm, path_str = raw.split("=", 1)
    arm = arm.strip()
    valid = A4_ARMS + A6_ARMS
    if arm not in valid:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {', '.join(valid)}")
    return arm, Path(path_str.strip())


def build(
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    dentate_cal_dirs: Sequence[Path] | None = None,
    dentate_lme_dirs: Sequence[Path] | None = None,
    hybrid_cal_dirs: Sequence[Path] | None = None,
    hybrid_lme_dirs: Sequence[Path] | None = None,
    dense_cal_dirs: Sequence[Path] | None = None,
    dense_lme_dirs: Sequence[Path] | None = None,
    arm_dirs: Mapping[str, Sequence[Path]] | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
    dev_ids_path: Path = DEFAULT_DEV_IDS_PATH,
    base_rows_path: Path = DEFAULT_BASE_JUDGE_DIR / "rows.jsonl",
    base_judge_dir: Path = DEFAULT_BASE_JUDGE_DIR / "run",
    out_dir: Path = DEFAULT_OUT_DIR,
    allow_smoke: bool = False,
) -> dict[str, Any]:
    """Pair Dentate, Hybrid, optional Dense, and available A.4/A.6 arms on dev_ids."""
    d_cal = (
        list(dentate_cal_dirs)
        if dentate_cal_dirs is not None
        else _discover_runs_by_suffix(benchmark_dir, "cal_dentate")
    )
    d_lme = (
        list(dentate_lme_dirs)
        if dentate_lme_dirs is not None
        else _discover_runs_by_suffix(benchmark_dir, "lme_dentate")
    )
    if not d_cal and not d_lme:
        raise FileNotFoundError(f"No Dentate run directories found in {benchmark_dir}")

    h_cal = (
        list(hybrid_cal_dirs)
        if hybrid_cal_dirs is not None
        else _discover_runs_by_suffix(benchmark_dir, "cal_hybrid_rag")
    )
    h_lme = (
        list(hybrid_lme_dirs)
        if hybrid_lme_dirs is not None
        else _discover_runs_by_suffix(benchmark_dir, "lme_hybrid_rag")
    )
    dn_cal = (
        list(dense_cal_dirs)
        if dense_cal_dirs is not None
        else (
            []
            if (dentate_cal_dirs is not None or dentate_lme_dirs is not None)
            else _discover_runs_by_suffix(benchmark_dir, "cal_dense_rag")
        )
    )
    dn_lme = (
        list(dense_lme_dirs)
        if dense_lme_dirs is not None
        else (
            []
            if (dentate_cal_dirs is not None or dentate_lme_dirs is not None)
            else _discover_runs_by_suffix(benchmark_dir, "lme_dense_rag")
        )
    )

    dev_ids = s3_decide._load_dev_ids(dev_ids_path)
    lme_data: dict[str, dict[str, Any]] = {}
    if data_path.is_file():
        lme_data = {
            str(e["question_id"]): e
            for e in json.loads(data_path.read_text(encoding="utf8"))
        }

    arm_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    d_map = _load_traces(
        d_cal,
        dev_ids,
        arm=ARM_DENTATE,
        exclude_suites={LME_SUITE},
        allow_smoke=allow_smoke,
        extract_fired=True,
    )
    d_map.update(
        _load_traces(
            d_lme,
            dev_ids,
            arm=ARM_DENTATE,
            include_suites={LME_SUITE},
            allow_smoke=allow_smoke,
            extract_fired=True,
        )
    )
    arm_maps["dentate"] = d_map

    if h_cal or h_lme:
        h_map = _load_traces(
            h_cal,
            dev_ids,
            arm=ARM_HYBRID,
            exclude_suites={LME_SUITE},
            allow_smoke=allow_smoke,
        )
        h_map.update(
            _load_traces(
                h_lme,
                dev_ids,
                arm=ARM_HYBRID,
                include_suites={LME_SUITE},
                allow_smoke=allow_smoke,
            )
        )
        if h_map:
            arm_maps["hybrid"] = h_map

    if dn_cal or dn_lme:
        dn_map = _load_traces(
            dn_cal,
            dev_ids,
            arm=ARM_DENSE,
            exclude_suites={LME_SUITE},
            allow_smoke=allow_smoke,
        )
        dn_map.update(
            _load_traces(
                dn_lme,
                dev_ids,
                arm=ARM_DENSE,
                include_suites={LME_SUITE},
                allow_smoke=allow_smoke,
            )
        )
        if dn_map:
            arm_maps["dense"] = dn_map

    for arm in A4_ARMS + A6_ARMS:
        dirs = (
            list(arm_dirs[arm])
            if (arm_dirs is not None and arm in arm_dirs)
            else _discover_arm_dirs(benchmark_dir, arm)
        )
        if not dirs:
            continue
        loaded = _load_traces(dirs, dev_ids, arm=arm, allow_smoke=allow_smoke)
        if loaded:
            arm_maps[arm] = loaded

    available_arms = list(arm_maps.keys())
    key_sets = {arm: set(arm_maps[arm].keys()) for arm in available_arms}
    common_keys = sorted(set.intersection(*key_sets.values()))
    if not common_keys:
        raise ValueError(
            f"No overlapping dev (suite, sample_id) rows across available arms: {available_arms}"
        )

    expected_keys = sorted(
        (suite, sid)
        for suite, ids in dev_ids.items()
        if suite in ALL_SUITES
        for sid in ids
    )
    base_by_arm_sid, known_labelled = s89_decide._load_known_base_items(
        base_rows_path, base_judge_dir
    )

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
                "answer": str(
                    e["answer"] if e.get("answer") is not None else gt_fallback or ""
                ),
                "response": pred,
            }
        return item_id, False

    raw_arm_id = {"dentate": ARM_DENTATE, "hybrid": ARM_HYBRID, "dense": ARM_DENSE}

    for suite, sid in common_keys:
        dr = arm_maps["dentate"][(suite, sid)]
        qtype = dr.get("question_type")
        if suite == LME_SUITE and sid in lme_data:
            qtype = lme_data[sid].get("question_type", qtype)
        gt = dr.get("ground_truth")
        if gt is None and suite == LME_SUITE and sid in lme_data:
            gt = lme_data[sid].get("answer")

        fired_map = dr.get("fired") or {mod: False for mod in A4_MODULES}
        row: dict[str, Any] = {
            "suite": suite,
            "sample_id": sid,
            "qtype": qtype,
            "row_group": row_group(suite, str(qtype) if qtype is not None else None),
            "abs": is_abstention_id(sid) if suite == LME_SUITE else False,
            "ground_truth": gt,
            "dentate_stream1_tokens": dr.get("stream1_tokens"),
            "dentate_packed_tokens": dr.get("packed_tokens"),
        }
        for mod in A4_MODULES:
            row[f"fired_{mod}"] = bool(fired_map.get(mod, False))

        for arm in available_arms:
            rec = arm_maps[arm][(suite, sid)]
            pred = rec["prediction"]
            row[f"{arm}_pred"] = pred
            row[f"{arm}_score"] = rec["score"]
            row[f"{arm}_prompt"] = rec["prompt_key"]
            row[f"{arm}_run"] = rec["run"]
            row[f"{arm}_stream1_tokens"] = rec.get("stream1_tokens")
            row[f"{arm}_packed_tokens"] = rec.get("packed_tokens")

            if suite == LME_SUITE:
                if arm in raw_arm_id and (raw_arm_id[arm], sid) in base_by_arm_sid:
                    item_id = base_by_arm_sid[(raw_arm_id[arm], sid)]
                    if item_id in known_labelled:
                        reused_labels += 1
                    else:
                        item_id, _ = _maybe_add_lme_item(sid, pred, gt)
                else:
                    item_id, reused = _maybe_add_lme_item(sid, pred, gt)
                    if reused:
                        reused_labels += 1
                row[f"{arm}_item"] = item_id

        rows.append(row)

    integrity_meta = {
        "expected_dev_count": len(expected_keys),
        "available_arms": available_arms,
        "arm_counts": {arm: len(arm_maps[arm]) for arm in available_arms},
        "paired_count": len(rows),
        "all_ids_match_expected": all(
            key_sets[arm] == set(expected_keys) for arm in available_arms
        ),
        "all_ids_identical_across_arms": all(
            key_sets[arm] == key_sets["dentate"] for arm in available_arms
        ),
        "runs_used": {
            arm: sorted({r["run"] for r in arm_maps[arm].values()})
            for arm in available_arms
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
        "available_arms": available_arms,
        "integrity": integrity_meta,
    }
    print(
        f"build: paired={len(rows)} lme={summary['n_lme_paired']} "
        f"reused_lme={reused_labels} unique_items={len(sorted_items)} arms={len(available_arms)}"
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
    """Run the judge harness over judge_a46/items.jsonl (re-using s3_decide.judge)."""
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


def _mean_non_null(vals: Sequence[Any]) -> float | None:
    nums = [float(v) for v in vals if v is not None]
    return (sum(nums) / len(nums)) if nums else None


def _empty_ci() -> dict[str, Any]:
    return {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}


def _paired_ci_for_rows(
    rows: Sequence[Mapping[str, Any]],
    a_arm: str,
    b_arm: str,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI of (b_arm - a_arm) in pp with G44(b) identical-prompt zeroing."""
    recs = s89_decide._build_pair_records(rows, a_arm, b_arm)
    if not recs:
        return {**_empty_ci(), "n_changed_prompts": 0}
    diffs, counts = stats.row_diffs(recs, zero_identical=True)
    if len(diffs) == 1:
        sole_suite = next(iter(diffs))
        ci = stats.paired_bootstrap_ci(
            diffs[sole_suite], n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
    else:
        ci = stats.pooled_bootstrap_ci(
            diffs, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
    out = common.ci_pp(ci)
    out["n_changed_prompts"] = sum(c.get("changed", 0) for c in counts.values())
    return out


def _e_a4_slice_metrics(
    all_suite_rows: Sequence[Mapping[str, Any]],
    fired_rows: Sequence[Mapping[str, Any]],
    minus_arm: str,
) -> dict[str, Any]:
    n_total = len(all_suite_rows)
    n_fired = len(fired_rows)
    fire_rate = (n_fired / n_total) if n_total else 0.0
    acc_with = _mean_non_null([r.get("dentate_acc") for r in fired_rows])
    acc_without = _mean_non_null([r.get(f"{minus_arm}_acc") for r in fired_rows])

    # Baseline Dentate - minus_arm => a=minus_arm, b=dentate
    paired_diff = _paired_ci_for_rows(fired_rows, minus_arm, "dentate") if n_fired else _empty_ci()
    lo_pp = paired_diff.get("ci_low_pp")
    hi_pp = paired_diff.get("ci_high_pp")
    ci_within_pm2pp = (
        bool(stats.ci_inside(lo_pp, hi_pp, 2.0))
        if (n_fired > 0 and lo_pp is not None and hi_pp is not None)
        else (False if n_fired > 0 else None)
    )

    return {
        "n_total": n_total,
        "n_fired": n_fired,
        "fire_rate": fire_rate,
        "acc_with": acc_with,
        "acc_without": acc_without,
        "paired_diff": paired_diff,
        "ci_within_pm2pp": ci_within_pm2pp,
        "stream1_tokens_mean_fired": _mean_non_null(
            [r.get("dentate_stream1_tokens") for r in fired_rows]
        ),
        "stream1_tokens_mean_minus_fired": _mean_non_null(
            [r.get(f"{minus_arm}_stream1_tokens") for r in fired_rows]
        ),
        "packed_tokens_mean_fired": _mean_non_null(
            [r.get("dentate_packed_tokens") for r in fired_rows]
        ),
    }


def _e_a4_section(enriched: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in enriched:
        by_suite[str(r["suite"])].append(r)

    modules_out: dict[str, Any] = {}
    for mod in A4_MODULES:
        minus_arm = A4_MODULE_TO_ARM[mod]
        fired_all = [r for r in enriched if r.get(f"fired_{mod}") is True]

        per_suite: dict[str, Any] = {}
        for suite in sorted(by_suite):
            s_rows = by_suite[suite]
            s_fired = [r for r in s_rows if r.get(f"fired_{mod}") is True]
            per_suite[suite] = _e_a4_slice_metrics(s_rows, s_fired, minus_arm)

        pooled = _e_a4_slice_metrics(enriched, fired_all, minus_arm)
        fired_suites = [s for s in sorted(per_suite) if per_suite[s]["n_fired"] > 0]
        if not fired_suites:
            no_contrib = True
            verdict = "never fired on dev"
        elif all(per_suite[s]["ci_within_pm2pp"] is True for s in fired_suites):
            no_contrib = True
            verdict = "no measured contribution"
        else:
            contrib_suites = [s for s in fired_suites if per_suite[s]["ci_within_pm2pp"] is not True]
            no_contrib = False
            verdict = f"measured contribution on: {', '.join(contrib_suites)}"

        modules_out[mod] = {
            "ablation_arm": minus_arm,
            "per_suite": per_suite,
            "pooled": pooled,
            "no_measured_contribution": no_contrib,
            "verdict": verdict,
        }

    return {
        "rule": "E-A4",
        "rule_text": E_A4_RULE_TEXT,
        "modules": modules_out,
    }


def _e_a6_slice_metrics(slice_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    has_dense = any(r.get("dense_acc") is not None or r.get("dense_pred") is not None for r in slice_rows)
    out: dict[str, Any] = {
        "n": len(slice_rows),
        "dentate_acc": _mean_non_null([r.get("dentate_acc") for r in slice_rows]),
        "hybrid_acc": _mean_non_null([r.get("hybrid_acc") for r in slice_rows]),
        "hybrid_rag_tm_acc": _mean_non_null([r.get("hybrid_rag_tm_acc") for r in slice_rows]),
        "dense_rag_tm_acc": _mean_non_null([r.get("dense_rag_tm_acc") for r in slice_rows]),
        "dentate_packed_tokens_mean": _mean_non_null(
            [r.get("dentate_packed_tokens") for r in slice_rows]
        ),
        "hybrid_packed_tokens_mean": _mean_non_null(
            [r.get("hybrid_packed_tokens") for r in slice_rows]
        ),
        "hybrid_rag_tm_packed_tokens_mean": _mean_non_null(
            [r.get("hybrid_rag_tm_packed_tokens") for r in slice_rows]
        ),
        "dense_rag_tm_packed_tokens_mean": _mean_non_null(
            [r.get("dense_rag_tm_packed_tokens") for r in slice_rows]
        ),
    }
    if has_dense:
        out["dense_acc"] = _mean_non_null([r.get("dense_acc") for r in slice_rows])
        out["dense_packed_tokens_mean"] = _mean_non_null(
            [r.get("dense_packed_tokens") for r in slice_rows]
        )

    dmh = _paired_ci_for_rows(slice_rows, "hybrid", "dentate")
    dmhtm = _paired_ci_for_rows(slice_rows, "hybrid_rag_tm", "dentate")
    dmdtm = _paired_ci_for_rows(slice_rows, "dense_rag_tm", "dentate")

    out["dentate_minus_hybrid"] = dmh
    out["dentate_minus_hybrid_tm"] = dmhtm
    out["dentate_minus_dense_tm"] = dmdtm

    dentate_beat_hybrid = stats.ci_above_zero(dmh.get("ci_low_pp"))
    lo = dmhtm.get("ci_low_pp")
    hi = dmhtm.get("ci_high_pp")
    tm_ci_contains_zero = lo is not None and hi is not None and (lo <= 0.0 <= hi)

    if dentate_beat_hybrid and (tm_ci_contains_zero or not stats.ci_above_zero(lo)):
        margin_attr = True
        verdict = "attribute margin to packed tokens; do not claim"
    elif dentate_beat_hybrid:
        margin_attr = False
        verdict = "margin survives token matching"
    else:
        margin_attr = False
        verdict = "n/a (Dentate did not beat Hybrid)"

    out["dentate_beat_hybrid"] = dentate_beat_hybrid
    out["tm_ci_contains_zero"] = tm_ci_contains_zero
    out["margin_attributed_to_packed_tokens"] = margin_attr
    out["verdict"] = verdict
    return out


def _e_a6_section(enriched: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in enriched:
        by_suite[str(r["suite"])].append(r)

    per_suite = {suite: _e_a6_slice_metrics(by_suite[suite]) for suite in sorted(by_suite)}
    pooled = _e_a6_slice_metrics(enriched)
    return {
        "rule": "E-A6",
        "rule_text": E_A6_RULE_TEXT,
        "per_suite": per_suite,
        "pooled": pooled,
    }


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100.0 * val:.1f}%"


def _fmt_pp(val: float | None) -> str:
    return "-" if val is None else f"{val:+.2f}pp"


def _fmt_tok(val: float | None) -> str:
    return "-" if val is None else f"{val:.1f}"


def _fmt_ci(ci: Mapping[str, Any]) -> str:
    return (
        f"{_fmt_pp(ci.get('mean_pp'))} "
        f"[{_fmt_pp(ci.get('ci_low_pp'))}, {_fmt_pp(ci.get('ci_high_pp'))}] "
        f"(n={ci.get('n', 0)})"
    )


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# E-A4 / E-A6: Fired-Row Module Ablations & Token-Matched Control",
        "",
        f"- **Judge model**: `{report['judge_model']}`",
        f"- **Paired dev rows**: {report['n_paired_rows']}",
        f"- **Bootstrap**: {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}",
        "",
        "## 1. E-A4: Fired-Row Module Ablations (Dentate − Minus-Arm)",
        "",
        "| module | ablation arm | pooled fired | acc_with | acc_without | Δ (95% CI) | verdict |",
        "|---|---|---:|--:|--:|---:|---|",
    ]
    a4 = report["e_a4"]["modules"]
    for mod in A4_MODULES:
        md = a4[mod]
        p = md["pooled"]
        lines.append(
            f"| {mod} | `{md['ablation_arm']}` | {p['n_fired']}/{p['n_total']} | "
            f"{_fmt_pct(p['acc_with'])} | {_fmt_pct(p['acc_without'])} | "
            f"{_fmt_ci(p['paired_diff'])} | {md['verdict']} |"
        )

    for mod in A4_MODULES:
        md = a4[mod]
        lines.extend([
            "",
            f"### {mod} (`{md['ablation_arm']}`)",
            "",
            "| suite | n_fired / n_total | fire_rate | acc_with | acc_without | Δ (95% CI) | ±2pp | S1 tok (with / without) |",
            "|---|---:|--:|--:|--:|---:|:---:|---:|",
        ])
        for suite, sd in md["per_suite"].items():
            s1_str = (
                f"{_fmt_tok(sd['stream1_tokens_mean_fired'])} / "
                f"{_fmt_tok(sd['stream1_tokens_mean_minus_fired'])}"
            )
            lines.append(
                f"| {suite} | {sd['n_fired']}/{sd['n_total']} | {_fmt_pct(sd['fire_rate'])} | "
                f"{_fmt_pct(sd['acc_with'])} | {_fmt_pct(sd['acc_without'])} | "
                f"{_fmt_ci(sd['paired_diff'])} | `{sd['ci_within_pm2pp']}` | {s1_str} |"
            )

    a6 = report["e_a6"]
    lines.extend([
        "",
        "## 2. E-A6: Token-Matched Control",
        "",
        "| suite | n | Dentate | Hybrid | Hybrid-TM | Dense-TM | Dentate − Hybrid | Dentate − Hybrid-TM | verdict |",
        "|---|---:|--:|--:|--:|--:|---:|---:|---|",
    ])
    for suite, sd in a6["per_suite"].items():
        lines.append(
            f"| {suite} | {sd['n']} | {_fmt_pct(sd['dentate_acc'])} | {_fmt_pct(sd['hybrid_acc'])} | "
            f"{_fmt_pct(sd['hybrid_rag_tm_acc'])} | {_fmt_pct(sd['dense_rag_tm_acc'])} | "
            f"{_fmt_ci(sd['dentate_minus_hybrid'])} | {_fmt_ci(sd['dentate_minus_hybrid_tm'])} | "
            f"{sd['verdict']} |"
        )
    p6 = a6["pooled"]
    lines.append(
        f"| **pooled** | {p6['n']} | {_fmt_pct(p6['dentate_acc'])} | {_fmt_pct(p6['hybrid_acc'])} | "
        f"{_fmt_pct(p6['hybrid_rag_tm_acc'])} | {_fmt_pct(p6['dense_rag_tm_acc'])} | "
        f"{_fmt_ci(p6['dentate_minus_hybrid'])} | {_fmt_ci(p6['dentate_minus_hybrid_tm'])} | "
        f"{p6['verdict']} |"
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
    """Run E-A4 / E-A6 paired analysis and write E-A4_E-A6.{json,md} (deterministic, no paths/timestamps)."""
    rows = s3_decide._read_jsonl(rows_path)
    meta_path = rows_path.parent / "build_meta.json"
    build_meta = (
        json.loads(meta_path.read_text(encoding="utf8")) if meta_path.is_file() else None
    )

    selected_model, labels = s89_decide._load_all_judge_labels(
        judge_dir, base_judge_dir, judge_model
    )

    arm_keys = ("dentate", "hybrid", "dense") + A4_ARMS + A6_ARMS
    enriched: list[dict[str, Any]] = []
    for r in rows:
        rec = dict(r)
        for arm in arm_keys:
            if f"{arm}_score" in rec or f"{arm}_item" in rec:
                rec[f"{arm}_acc"] = s89_decide._resolve_arm_acc(rec, arm, labels)
        enriched.append(rec)

    report = {
        "experiment": "EXP-55",
        "step": "3.9",
        "report_only": True,
        "judge_model": selected_model,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "n_paired_rows": len(enriched),
        "runs_used": (build_meta.get("runs_used") if build_meta else {}),
        "e_a4": _e_a4_section(enriched),
        "e_a6": _e_a6_section(enriched),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "E-A4_E-A6.json"
    md_path = reports_dir / "E-A4_E-A6.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    md_path.write_text(_render_markdown(report), encoding="utf8")
    print(f"analyze: rows={len(enriched)} model={selected_model} -> {json_path.name}, {md_path.name}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="plan09 E-A4 / E-A6 paired dev analysis pipeline (report-only)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Pair Dentate, baselines, and A.4/A.6 arms on dev_ids")
    p_build.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    p_build.add_argument("--dentate-cal", type=Path, nargs="+", default=None)
    p_build.add_argument("--dentate-lme", type=Path, nargs="+", default=None)
    p_build.add_argument("--hybrid-cal", type=Path, nargs="+", default=None)
    p_build.add_argument("--hybrid-lme", type=Path, nargs="+", default=None)
    p_build.add_argument("--dense-cal", type=Path, nargs="+", default=None)
    p_build.add_argument("--dense-lme", type=Path, nargs="+", default=None)
    p_build.add_argument("--arm-dir", action="append", default=[], help="Override ARM=DIR (repeatable)")
    p_build.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_build.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    p_build.add_argument("--base-rows", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "rows.jsonl")
    p_build.add_argument("--base-judge-dir", type=Path, default=DEFAULT_BASE_JUDGE_DIR / "run")
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_build.add_argument("--allow-smoke", action="store_true")

    p_judge = sub.add_parser("judge", help="Run judge harness over judge_a46/items.jsonl (resumable)")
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

    p_ana = sub.add_parser("analyze", help="Compute E-A4/E-A6 metrics and write E-A4_E-A6.{json,md}")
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
            dense_cal_dirs=args.dense_cal,
            dense_lme_dirs=args.dense_lme,
            arm_dirs=dict(arm_overrides) if arm_overrides else None,
            data_path=args.data,
            dev_ids_path=args.dev_ids,
            base_rows_path=args.base_rows,
            base_judge_dir=args.base_judge_dir,
            out_dir=args.out_dir,
            allow_smoke=args.allow_smoke,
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
