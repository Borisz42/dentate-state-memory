"""Paper 1b: CPU robustness diagnostics & trace forensics.

    python -m scripts.paper.paper1b_diagnostics

Reads the EXP-74 merged traces from ``$DENTATE_MAIN/data/exp74_merged_runs`` (and raw full
traces / official EXP-74 LongMemEval judge labels from the main checkout), writes ``raw.p1b_diag`` into
``output/v9_runs/paper_claims.json``, plus ``paper/length_recall.json`` and ``paper/diagnostics_summary.md``.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.paper.store_reader_split import view_class  # noqa: E402
from scripts.plan09 import s31_judge  # noqa: E402

MAIN = Path(os.environ.get("DENTATE_MAIN") or Path(__file__).resolve().parents[2])
MERGED = MAIN / "data" / "exp74_merged_runs"
RAW_RUNS = MAIN / "output" / "benchmark_runs"
JUDGE_LME = MAIN / "output" / "v9_runs" / "EXP-74" / "judge_lme"
LME_DATA = MAIN / "data" / "raw" / "longmemeval" / "longmemeval_s_cleaned.json"
CLAIMS = ROOT / "output" / "v9_runs" / "paper_claims.json"
OUT_MD = ROOT / "paper" / "diagnostics_summary.md"
OUT_LEN_REC = ROOT / "paper" / "length_recall.json"

SEED = 20261123
BAB = ("babilong_qa1", "babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16")
SYN = BAB + ("ruler_vt",)
LENGTHS = ("8k", "16k", "32k", "64k", "128k")
LME_STATE_TYPES = {"knowledge-update", "temporal-reasoning"}

DEV_CELLS = {
    "D_on": "run_20261124_233753_cal_dentate",
    "R_on": "run_20261127_192418_smoke_s89_esr_render_matched",
    "D_off": "run_20261203_172538_smoke_p1b_core_dentate",
    "R_off": "run_20261203_172704_smoke_p1b_core_esr_render_matched",
    "H": "run_20261125_012215_cal_hybrid_rag",
}
DEV_LENGTH_ARMS = {
    **DEV_CELLS,
    "F_on": "run_20261127_192804_smoke_s89_binary_flag",
}
TEST_SYN = {
    "dentate": "run_20261129_221450_t42_syn_dentate",
    "esr_render_matched": "run_20261129_235506_t42_syn_esr_render_matched",
    "binary_flag": "run_20261130_000903_t42_syn_binary_flag",
    "hybrid_rag": "run_20261129_223327_t42_syn_hybrid_rag",
    "hybrid_rag_tm": "run_20261130_004544_t42_syn_hybrid_rag_tm",
    "dense_rag": "run_20261129_230518_t42_syn_dense_rag",
    "dense_rag_tm": "run_20261130_010156_t42_syn_dense_rag_tm",
    "oracle_evidence": "run_20261129_232117_t42_syn_oracle_evidence",
}
TEST_LME = {
    "dentate": "run_20261130_073954_t42_lme_dentate",
    "esr_render_matched": "run_20261130_085236_t42_lme_esr_render_matched",
    "binary_flag": "run_20261130_085925_t42_lme_binary_flag",
    "hybrid_rag": "run_20261130_082054_t42_lme_hybrid_rag",
    "hybrid_rag_tm": "run_20261130_092209_t42_lme_hybrid_rag_tm",
    "dense_rag": "run_20261130_083010_t42_lme_dense_rag",
    "dense_rag_tm": "run_20261130_092914_t42_lme_dense_rag_tm",
}
READER_RUNS = {
    "q2b": {
        "judge_dir": JUDGE_LME / "t42",
        "arms": {
            "dentate": ("run_20261129_221450_t42_syn_dentate", "run_20261130_011756_t42_ctl_dentate", "run_20261130_073954_t42_lme_dentate"),
            "hybrid_rag": ("run_20261129_223327_t42_syn_hybrid_rag", "run_20261130_020025_t42_ctl_hybrid_rag", "run_20261130_082054_t42_lme_hybrid_rag"),
            "dense_rag": ("run_20261129_230518_t42_syn_dense_rag", "run_20261130_023032_t42_ctl_dense_rag", "run_20261130_083010_t42_lme_dense_rag"),
            "base_llm_window": ("run_20261129_224902_t42_syn_base_llm_window", "run_20261130_021518_t42_ctl_base_llm_window", "run_20261130_082616_t42_lme_base_llm_window"),
            "llm_modulo_tools": ("run_20261129_231927_t42_syn_llm_modulo_tools", "run_20261130_024412_t42_ctl_llm_modulo_tools", "run_20261130_083533_t42_lme_llm_modulo_tools"),
        },
    },
    "q4b": {
        "judge_dir": JUDGE_LME / "t46_qwen3.5-4b",
        "arms": {
            "dentate": ("run_20261130_200510_t46_qwen3.5-4b_syn_dentate", "run_20261130_231336_t46_qwen3.5-4b_ctl_dentate", "run_20261201_005753_t46_qwen3.5-4b_lme_dentate"),
            "hybrid_rag": ("run_20261130_222242_t46_qwen3.5-4b_syn_hybrid_rag", "run_20261201_000634_t46_qwen3.5-4b_ctl_hybrid_rag", "run_20261201_010520_t46_qwen3.5-4b_lme_hybrid_rag"),
            "dense_rag": ("run_20261130_223727_t46_qwen3.5-4b_syn_dense_rag", "run_20261201_002258_t46_qwen3.5-4b_ctl_dense_rag", "run_20261201_011046_t46_qwen3.5-4b_lme_dense_rag"),
            "base_llm_window": ("run_20261130_225226_t46_qwen3.5-4b_syn_base_llm_window", "run_20261201_003911_t46_qwen3.5-4b_ctl_base_llm_window", "run_20261201_011546_t46_qwen3.5-4b_lme_base_llm_window"),
            "llm_modulo_tools": ("run_20261130_231102_t46_qwen3.5-4b_syn_llm_modulo_tools", "run_20261201_005438_t46_qwen3.5-4b_ctl_llm_modulo_tools", "run_20261201_012130_t46_qwen3.5-4b_lme_llm_modulo_tools"),
        },
    },
    "lfm3": {
        "judge_dir": JUDGE_LME / "t46_lfm3-1.7b",
        "arms": {
            "dentate": ("run_20261201_012400_t46_lfm3-1.7b_syn_dentate", "run_20261201_020843_t46_lfm3-1.7b_ctl_dentate", "run_20261201_032910_t46_lfm3-1.7b_lme_dentate"),
            "hybrid_rag": ("run_20261201_013828_t46_lfm3-1.7b_syn_hybrid_rag", "run_20261201_025132_t46_lfm3-1.7b_ctl_hybrid_rag", "run_20261201_033508_t46_lfm3-1.7b_lme_hybrid_rag"),
            "dense_rag": ("run_20261201_014748_t46_lfm3-1.7b_syn_dense_rag", "run_20261201_030310_t46_lfm3-1.7b_ctl_dense_rag", "run_20261201_033941_t46_lfm3-1.7b_lme_dense_rag"),
            "base_llm_window": ("run_20261201_015739_t46_lfm3-1.7b_syn_base_llm_window", "run_20261201_031415_t46_lfm3-1.7b_ctl_base_llm_window", "run_20261201_034401_t46_lfm3-1.7b_lme_base_llm_window"),
            "llm_modulo_tools": ("run_20261201_020614_t46_lfm3-1.7b_syn_llm_modulo_tools", "run_20261201_032615_t46_lfm3-1.7b_ctl_llm_modulo_tools", "run_20261201_034616_t46_lfm3-1.7b_lme_llm_modulo_tools"),
        },
    },
}


_STORY: dict[tuple[str, str], tuple[str, str]] = {}


def _story(k: tuple[str, str]) -> tuple[str, str]:
    """(suite, story id) for a BABILong row: a hash of the bAbI facts inserted into the haystack (review fix A5,
    2026-12-09). The sample index is not a story id for the generated qa15 / qa16 suites, where the same index is a
    different story at each length; for the release suites qa1-qa3 the two keys coincide."""
    if not _STORY:
        import hashlib

        # plan07 rows and the plan08 dev extension (same generator, more indices); a sample id is in one file only
        for d in ("plan07_benchmarks", "plan08_dev_ext"):
            for f in (MAIN / "data" / d).glob("babilong_qa*.jsonl"):
                for line in f.read_text(encoding="utf-8").split("\n"):
                    if line.strip():
                        r = json.loads(line)
                        facts = (r.get("metadata") or {}).get("inserted_facts")
                        h = hashlib.sha1(json.dumps(facts, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
                        k0 = (r["suite"], r["sample_id"])
                        if k0 in _STORY and _STORY[k0] != (r["suite"], h):
                            raise SystemExit(f"{k0}: different stories in plan07 and plan08_dev_ext")
                        _STORY[k0] = (r["suite"], h)
    return _STORY[k]


def _load_traces(run_dir: str) -> list[dict]:
    p = MERGED / run_dir / "sample_traces.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def _scores(run_dir: str, suites: tuple[str, ...]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for r in _load_traces(run_dir):
        if r["suite"] in suites:
            out[(r["suite"], r["sample_id"])] = float(r.get("score") or 0.0)
    return out


def _clustered_boot(
    keys: list[tuple[str, str]],
    diff_fn,
    n_boot: int,
) -> dict:
    clusters: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for k in keys:
        cid = _story(k)
        clusters.setdefault(cid, []).append(k)
    clist = sorted(clusters.keys())
    rng = random.Random(SEED)
    ms: list[float] = []
    for _ in range(n_boot):
        picked = [k for _ in range(len(clist)) for k in clusters[clist[rng.randrange(len(clist))]]]
        ms.append(sum(diff_fn(k) for k in picked) / len(picked))
    ms.sort()
    r1 = lambda x: round(100.0 * x, 1)  # noqa: E731
    return {
        "n_items": len(keys),
        "n_clusters": len(clist),
        "n_boot": n_boot,
        "mean_pp": r1(sum(diff_fn(k) for k in keys) / len(keys)),
        "ci_low_pp": r1(ms[int(0.025 * n_boot)]),
        "ci_high_pp": r1(ms[int(0.975 * n_boot) - 1]),
    }


def _mean_packed(run_dir: str, suites: tuple[str, ...] | None = None) -> dict:
    rows = [r for r in _load_traces(run_dir) if suites is None or r["suite"] in suites]
    toks = [int(r["packed_token_count"]) for r in rows if r.get("packed_token_count") is not None]
    mean_tok = round(sum(toks) / len(toks)) if toks else 0
    return {
        "n": len(toks),
        "mean_tokens": mean_tok,
        "pct_of_budget": round(100.0 * (sum(toks) / len(toks)) / 4096.0, 1) if toks else 0.0,
    }


def _extract_worked_example() -> dict:
    """Pull one real babilong_qa2 sample from the merged t42_syn full traces."""
    arms = {a: MERGED / TEST_SYN[a] for a in ("dentate", "esr_render_matched", "binary_flag")}
    by_arm = {}
    for arm, d in arms.items():
        p = d / "sample_traces_full.jsonl"
        by_arm[arm] = {
            r["sample_id"]: r
            for line in p.read_text(encoding="utf-8").split("\n")
            if line.strip()
            for r in [json.loads(line)]
            if r.get("suite") == "babilong_qa2"
        }
    for sid in sorted(by_arm["dentate"]):
        d_r, r_r, f_r = by_arm["dentate"][sid], by_arm["esr_render_matched"][sid], by_arm["binary_flag"][sid]
        if (d_r.get("score") or 0) >= 0.5 and (r_r.get("score") or 0) < 0.5 and (f_r.get("score") or 0) < 0.5:
            out = {"sample_id": sid, "query": d_r.get("query", ""), "ground_truth": d_r.get("ground_truth", "")}
            for arm, rec in (("dentate", d_r), ("binary_flag", f_r), ("esr_render_matched", r_r)):
                calls = rec.get("reader_calls") or []
                prompt = str((calls[0].get("prompt") if calls else "") or rec.get("prompt") or "")
                s1 = prompt.split("=== STREAM 2")[0] if "=== STREAM 2" in prompt else prompt[:800]
                out[arm] = {
                    "prediction": rec.get("prediction", ""),
                    "score": rec.get("score"),
                    "stream1_excerpt": s1.strip()[:1000],
                }
            return out
    return {}


def _stream1_entity_coverage() -> dict:
    """Review fix A8 (2026-12-09): on BABILong qa1-qa3 test rows, how often each arm's Stream 1 (the state view or
    the controls' fact list) names the queried entity and the gold answer at all. Separates 'packed but not read'
    from 'never retrieved' for the worked example."""
    out = {}
    for arm in ("dentate", "esr_render_matched", "binary_flag"):
        n = ent = gold = 0
        summ = {(t["suite"], t["sample_id"]): t for t in _load_traces(TEST_SYN[arm])}
        p = MERGED / TEST_SYN[arm] / "sample_traces_full.jsonl"
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("suite") not in ("babilong_qa1", "babilong_qa2", "babilong_qa3"):
                continue
            calls = r.get("reader_calls") or []
            prompt = str((calls[0].get("prompt") if calls else "") or "")
            s1 = prompt.split("[STREAM 2")[0].lower()
            t = summ[(r["suite"], r["sample_id"])]
            q = str(t.get("query") or "")
            m = re.search(r"where (?:is|was) (?:the )?([a-z]+)", q.lower())
            gt = t.get("ground_truth")
            gt = (gt[0] if isinstance(gt, list) and gt else gt) or ""
            n += 1
            ent += bool(m) and re.search(r"\b" + re.escape(m.group(1)) + r"\b", s1) is not None
            gold += bool(gt) and re.search(r"\b" + re.escape(str(gt).lower()) + r"\b", s1) is not None
        out[arm] = {"n": n, "entity_k": ent, "entity_pct": round(100.0 * ent / n, 1) if n else None,
                    "gold_k": gold, "gold_pct": round(100.0 * gold / n, 1) if n else None}
    return out


def _length_dev() -> dict:
    """Dev BABILong accuracy by context length (8k..128k, n=100 per length, 500 total)."""
    out: dict[str, dict] = {}
    for arm, rdir in DEV_LENGTH_ARMS.items():
        rows = [r for r in _load_traces(rdir) if r["suite"] in BAB]
        by_len: dict[str, list[float]] = {L: [] for L in LENGTHS}
        for r in rows:
            sid = r["sample_id"]
            for L in LENGTHS:
                if f"_{L}_" in sid:
                    by_len[L].append(float(r.get("score") or 0.0))
                    break
        out[arm] = {
            L: {
                "k": int(round(sum(vals))),
                "n": len(vals),
                "acc_pct": round(100.0 * sum(vals) / len(vals), 1) if vals else None,
            }
            for L, vals in by_len.items()
        }
    return out


def _recall_vs_acc_test() -> dict:
    """Test BABILong (n=100) gold retrieval recall (any_gold, all_gold) vs exact-match accuracy."""
    arms = ("dentate", "oracle_evidence", "binary_flag", "esr_render_matched", "hybrid_rag")
    out: dict[str, dict] = {}
    for arm in arms:
        rows = [r for r in _load_traces(TEST_SYN[arm]) if r["suite"] in BAB]
        n = len(rows)
        any_k = sum(1 for r in rows if r.get("any_gold"))
        all_k = sum(1 for r in rows if r.get("all_gold"))
        acc_k = sum(1 for r in rows if (r.get("score") or 0.0) >= 0.5)
        out[arm] = {
            "n": n,
            "any_gold_k": any_k,
            "any_gold_pct": round(100.0 * any_k / n, 1),
            "all_gold_k": all_k,
            "all_gold_pct": round(100.0 * all_k / n, 1),
            "acc_k": acc_k,
            "acc_pct": round(100.0 * acc_k / n, 1),
        }
    return out


def _babilong_unseen_stories(dev_keys: list[tuple[str, str]], test_sc: dict[str, dict[tuple[str, str], float]]) -> dict:
    """Partition BABILong test (n=100) into strictly dev-unseen vs dev-seen (suite, story_idx) clusters."""
    dev_stories = {_story(k) for k in dev_keys}
    test_keys = sorted(test_sc["dentate"].keys())
    unseen = [k for k in test_keys if _story(k) not in dev_stories]
    seen = [k for k in test_keys if _story(k) in dev_stories]
    arms = ("dentate", "oracle_evidence", "binary_flag", "esr_render_matched", "hybrid_rag")

    def _pack(keys: list[tuple[str, str]]) -> dict:
        clusters = {_story(k) for k in keys}
        acc = {}
        for arm in arms:
            k_hit = sum(1 for k in keys if test_sc[arm][k] >= 0.5)
            acc[arm] = {"k": k_hit, "n": len(keys), "pct": round(100.0 * k_hit / len(keys), 1)}
        cis = {
            "dentate_minus_hybrid": _clustered_boot(keys, lambda k: test_sc["dentate"][k] - test_sc["hybrid_rag"][k], 10000),
            "dentate_minus_render_matched": _clustered_boot(keys, lambda k: test_sc["dentate"][k] - test_sc["esr_render_matched"][k], 10000),
            "dentate_minus_binary_flag": _clustered_boot(keys, lambda k: test_sc["dentate"][k] - test_sc["binary_flag"][k], 10000),
        }
        return {"n": len(keys), "n_clusters": len(clusters), "acc": acc, "clustered_boot": cis}

    return {"unseen": _pack(unseen), "seen": _pack(seen)}


def _binary_flag_prompt_sufficiency() -> dict:
    """On the 89 Dentate store-correct BABILong test rows, check if gold text is in Binary flag's Reader prompt."""
    d_rows = [r for r in _load_traces(TEST_SYN["dentate"]) if r["suite"] in BAB]
    store_correct = {r["sample_id"]: r for r in d_rows if view_class(r) == "correct"}

    bf_rows = {r["sample_id"]: r for r in _load_traces(TEST_SYN["binary_flag"]) if r["suite"] in BAB}
    bf_full_dir = MERGED / TEST_SYN["binary_flag"]
    bf_full = {
        r["sample_id"]: r
        for line in (bf_full_dir / "sample_traces_full.jsonl").read_text(encoding="utf-8").split("\n")
        if line.strip()
        for r in [json.loads(line)]
        if r.get("suite") in BAB
    }

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()

    n_total = len(store_correct)
    in_prompt = 0
    right_given_in = 0
    bf_right = 0
    for sid, d_r in sorted(store_correct.items()):
        gt = d_r["ground_truth"]
        gt_vals = gt if isinstance(gt, list) else [gt]
        gt_norms = [_norm(v) for v in gt_vals if _norm(v)]
        rec_full = bf_full.get(sid) or {}
        calls = rec_full.get("reader_calls") or []
        prompt_norm = _norm((calls[0].get("prompt") if calls else "") or "")
        has_gold = bool(gt_norms) and all(g in prompt_norm for g in gt_norms)
        is_right = (bf_rows[sid].get("score") or 0.0) >= 0.5
        if is_right:
            bf_right += 1
        if has_gold:
            in_prompt += 1
            if is_right:
                right_given_in += 1

    return {
        "n_store_correct": n_total,
        "n_gold_in_prompt": in_prompt,
        "gold_in_prompt_pct": round(100.0 * in_prompt / n_total, 1) if n_total else 0.0,
        "n_right_given_gold_in_prompt": right_given_in,
        "acc_given_gold_in_prompt_pct": round(100.0 * right_given_in / in_prompt, 1) if in_prompt else 0.0,
        "bf_right_on_store_correct": bf_right,
        "bf_acc_on_store_correct_pct": round(100.0 * bf_right / n_total, 1) if n_total else 0.0,
    }


def _load_lme_judge_labels(judge_dir: Path) -> dict[str, int]:
    """Map judge item_id -> 1 (yes) / 0 (no) from EXP-74 judge_lme/*/labels.jsonl."""
    p = judge_dir / "labels.jsonl"
    out: dict[str, int] = {}
    for line in p.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        rec = json.loads(line)
        out[str(rec["id"])] = 1 if str(rec.get("label", "")).strip().lower() == "yes" else 0
    return out


def _load_lme_qtypes() -> dict[str, str]:
    data = json.loads(LME_DATA.read_text(encoding="utf-8"))
    return {str(e["question_id"]): str(e.get("question_type") or "") for e in data}


def _lme_judged_rows(run_dir: str, labels: dict[str, int], qtypes: dict[str, str]) -> list[dict]:
    out = []
    for r in _load_traces(run_dir):
        if r.get("suite") != "longmemeval_s":
            continue
        sid = str(r["sample_id"])
        pred = "" if r.get("prediction") is None else str(r.get("prediction"))
        iid = s31_judge.iid(sid, pred)
        if iid not in labels:
            raise KeyError(f"Missing judge label for {run_dir} {sid} ({iid})")
        qt = str(r.get("question_type") or qtypes.get(sid) or "")
        out.append({
            "sample_id": sid,
            "question_type": qt,
            "judged": labels[iid],
            "asserted": bool(r.get("stream1_asserted_values")),
        })
    return out


def _controls_static_vs_dialogue(qtypes: dict[str, str]) -> dict:
    """Split Controls (n=478) into Static (NIAH+MuSiQue+2Wiki+HotpotQA, n=420) vs Dialogue (LME-other, n=58)."""
    out: dict[str, dict] = {}
    for reader, cfg in READER_RUNS.items():
        labels = _load_lme_judge_labels(cfg["judge_dir"])
        arm_res: dict[str, dict] = {}
        for arm, (syn_dir, ctl_dir, lme_dir) in cfg["arms"].items():
            niah = [float(r.get("score") or 0.0) for r in _load_traces(syn_dir) if r["suite"] == "ruler_niah_multikey_3"]
            ctl = [float(r.get("score") or 0.0) for r in _load_traces(ctl_dir)]
            static_scores = niah + ctl
            lme_rows = _lme_judged_rows(lme_dir, labels, qtypes)
            diag_scores = [float(r["judged"]) for r in lme_rows if r["question_type"] not in LME_STATE_TYPES]
            arm_res[arm] = {
                "static": {
                    "k": round(sum(static_scores), 2),
                    "n": len(static_scores),
                    "pct": round(100.0 * sum(static_scores) / len(static_scores), 1),
                },
                "dialogue": {
                    "k": int(sum(diag_scores)),
                    "n": len(diag_scores),
                    "pct": round(100.0 * sum(diag_scores) / len(diag_scores), 1),
                },
            }
        # Best non-Dentate baseline on static and dialogue
        baselines = [a for a in arm_res if a != "dentate"]
        best_static_arm = max(baselines, key=lambda a: arm_res[a]["static"]["pct"])
        best_diag_arm = max(baselines, key=lambda a: arm_res[a]["dialogue"]["pct"])
        out[reader] = {
            "arms": arm_res,
            "best_baseline_static": {"arm": best_static_arm, "pct": arm_res[best_static_arm]["static"]["pct"]},
            "best_baseline_dialogue": {"arm": best_diag_arm, "pct": arm_res[best_diag_arm]["dialogue"]["pct"]},
        }
    return out


def _lme_judge_split(qtypes: dict[str, str]) -> dict:
    """Official-judge-joined LongMemEval_S split on Qwen3.5-2B (t42): KU, TR, state pooled, other, and Dentate asserted."""
    labels = _load_lme_judge_labels(JUDGE_LME / "t42")
    arms = ("dentate", "hybrid_rag", "esr_render_matched", "binary_flag")
    by_arm = {arm: _lme_judged_rows(TEST_LME[arm], labels, qtypes) for arm in arms}

    def _agg(rows: list[dict]) -> dict:
        k = sum(r["judged"] for r in rows)
        n = len(rows)
        return {"k": k, "n": n, "pct": round(100.0 * k / n, 1) if n else None}

    per_arm = {}
    for arm, rows in by_arm.items():
        per_arm[arm] = {
            "knowledge_update": _agg([r for r in rows if r["question_type"] == "knowledge-update"]),
            "temporal_reasoning": _agg([r for r in rows if r["question_type"] == "temporal-reasoning"]),
            "state_pooled": _agg([r for r in rows if r["question_type"] in LME_STATE_TYPES]),
            "other": _agg([r for r in rows if r["question_type"] not in LME_STATE_TYPES]),
            "all_100": _agg(rows),
        }

    d_map = {r["sample_id"]: r for r in by_arm["dentate"]}
    h_map = {r["sample_id"]: r for r in by_arm["hybrid_rag"]}
    asserted_ids = sorted(sid for sid, r in d_map.items() if r["asserted"])
    absent_ids = sorted(sid for sid, r in d_map.items() if not r["asserted"])
    return {
        "per_arm": per_arm,
        "dentate_asserted_all100": {
            "n": len(asserted_ids),
            "dentate": _agg([d_map[sid] for sid in asserted_ids]),
            "hybrid_rag": _agg([h_map[sid] for sid in asserted_ids]),
        },
        "dentate_absent_all100": {
            "n": len(absent_ids),
            "dentate": _agg([d_map[sid] for sid in absent_ids]),
            "hybrid_rag": _agg([h_map[sid] for sid in absent_ids]),
        },
    }


def _critic_rounds() -> dict:
    """Critic-repair round distribution on t42 synthetic state (n=220) and all syn (n=340), plus VT ledger misfires."""
    arms = ("dentate", "esr_render_matched", "binary_flag")
    out: dict[str, dict] = {}
    vt_quant_misfire_rows = 0
    vt_quant_misfire_verdicts = 0
    for arm in arms:
        rows = _load_traces(TEST_SYN[arm])
        state_rows = [r for r in rows if r["suite"] in SYN]
        c_state = Counter(int(r.get("num_rounds") or 0) for r in state_rows)
        c_all = Counter(int(r.get("num_rounds") or 0) for r in rows)
        multi_state = sum(v for k, v in c_state.items() if k > 0)
        multi_all = sum(v for k, v in c_all.items() if k > 0)
        out[arm] = {
            "state_synthetic": {
                "n": len(state_rows),
                "by_rounds": {str(k): v for k, v in sorted(c_state.items())},
                "multi_round_k": multi_state,
                "multi_round_pct": round(100.0 * multi_state / len(state_rows), 1),
            },
            "all_syn": {
                "n": len(rows),
                "by_rounds": {str(k): v for k, v in sorted(c_all.items())},
                "multi_round_k": multi_all,
                "multi_round_pct": round(100.0 * multi_all / len(rows), 1),
            },
        }
        if arm == "dentate":
            for r in rows:
                if r["suite"] == "ruler_vt":
                    hits = sum(
                        1
                        for cv in (r.get("critic_verdicts") or [])
                        if cv.get("critic") == "QuantitativeLedgerCritic" and cv.get("passed") is False
                    )
                    if hits:
                        vt_quant_misfire_rows += 1
                        vt_quant_misfire_verdicts += hits
    out["dentate_vt_quant_ledger_misfires"] = vt_quant_misfire_rows
    out["dentate_vt_quant_ledger_misfire_verdicts"] = vt_quant_misfire_verdicts
    return out


def main() -> None:
    # 1. Story-clustered bootstrap CIs: dev 2x2 BABILong
    dev_sc = {k: _scores(v, BAB) for k, v in DEV_CELLS.items()}
    dev_keys = sorted(set.intersection(*(set(v) for v in dev_sc.values())))
    dev_clustered = {
        "render_term": _clustered_boot(dev_keys, lambda k: dev_sc["R_off"][k] - dev_sc["H"][k], 2000),
        "mechanism_modules_off": _clustered_boot(dev_keys, lambda k: dev_sc["D_off"][k] - dev_sc["R_off"][k], 2000),
        "mechanism_modules_on": _clustered_boot(dev_keys, lambda k: dev_sc["D_on"][k] - dev_sc["R_on"][k], 2000),
    }

    # 2. Story-clustered bootstrap CIs: test t42 BABILong
    test_sc = {k: _scores(v, BAB) for k, v in TEST_SYN.items()}
    test_keys = sorted(set.intersection(*(set(v) for v in test_sc.values())))
    test_clustered = {
        "dentate_minus_render_matched": _clustered_boot(test_keys, lambda k: test_sc["dentate"][k] - test_sc["esr_render_matched"][k], 10000),
        "dentate_minus_binary_flag": _clustered_boot(test_keys, lambda k: test_sc["dentate"][k] - test_sc["binary_flag"][k], 10000),
        "dentate_minus_hybrid": _clustered_boot(test_keys, lambda k: test_sc["dentate"][k] - test_sc["hybrid_rag"][k], 10000),
        "dentate_minus_oracle": _clustered_boot(test_keys, lambda k: test_sc["dentate"][k] - test_sc["oracle_evidence"][k], 10000),
    }

    # 3. Packed token utilization on test (B = 4,096)
    tok_syn = {arm: _mean_packed(d, SYN) for arm, d in TEST_SYN.items() if arm != "oracle_evidence"}
    tok_lme = {arm: _mean_packed(d) for arm, d in TEST_LME.items()}

    # 4. 8k+16k BABILong slice check for Graphiti k5b_paired parity
    k8_16 = [k for k in test_keys if "_8k_" in k[1] or "_16k_" in k[1]]
    k5b_fx_acc = round(100.0 * sum(test_sc["dentate"][k] for k in k8_16) / len(k8_16), 1)

    # 5. Tier-1 CPU trace forensics
    length_dev = _length_dev()
    recall_vs_acc_test = _recall_vs_acc_test()
    unseen_stories = _babilong_unseen_stories(dev_keys, test_sc)
    bf_prompt = _binary_flag_prompt_sufficiency()
    qtypes = _load_lme_qtypes()
    controls_split = _controls_static_vs_dialogue(qtypes)
    lme_judge = _lme_judge_split(qtypes)
    critic_rounds = _critic_rounds()

    diag = {
        "seed": SEED,
        "story_clustered_dev_babilong": dev_clustered,
        "story_clustered_test_babilong": test_clustered,
        "packed_tokens_test_syn": tok_syn,
        "packed_tokens_test_lme": tok_lme,
        "k5b_slice_fx": {"n": len(k8_16), "dentate_acc_pct": k5b_fx_acc},
        "length_dev": length_dev,
        "recall_vs_acc_test": recall_vs_acc_test,
        "babilong_unseen_stories": unseen_stories,
        "binary_flag_prompt_sufficiency": bf_prompt,
        "controls_static_vs_dialogue": controls_split,
        "lme_judge_split": lme_judge,
        "critic_rounds": critic_rounds,
        "stream1_entity_coverage": _stream1_entity_coverage(),
    }

    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    data["raw"]["p1b_diag"] = diag
    CLAIMS.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

    OUT_LEN_REC.write_text(
        json.dumps({"lengths": list(LENGTHS), "length_dev": length_dev, "recall_vs_acc_test": recall_vs_acc_test}, indent=1) + "\n",
        encoding="utf-8",
    )

    ex = _extract_worked_example()
    md = [
        "# Paper 1b CPU Robustness Diagnostics",
        "",
        "## Story-Clustered Paired Bootstrap CIs (BABILong)",
        f"- Dev 2x2 ({dev_clustered['render_term']['n_items']} items, {dev_clustered['render_term']['n_clusters']} story clusters):",
    ]
    for name, c in dev_clustered.items():
        md.append(f"  - `{name}`: {c['mean_pp']:+.1f} [{c['ci_low_pp']:+.1f}, {c['ci_high_pp']:+.1f}] pp")
    md.append(f"- Test t42 ({test_clustered['dentate_minus_render_matched']['n_items']} items, {test_clustered['dentate_minus_render_matched']['n_clusters']} story clusters):")
    for name, c in test_clustered.items():
        md.append(f"  - `{name}`: {c['mean_pp']:+.1f} [{c['ci_low_pp']:+.1f}, {c['ci_high_pp']:+.1f}] pp")

    md += ["", "## BABILong Dev Length Curve (8K..128K, n=100/length)"]
    for arm, by_l in length_dev.items():
        vals = " | ".join(f"{L}:{by_l[L]['acc_pct']}%" for L in LENGTHS)
        md.append(f"- `{arm}`: {vals}")

    md += ["", "## BABILong Test Recall vs Accuracy (n=100)"]
    for arm, v in recall_vs_acc_test.items():
        md.append(f"- `{arm}`: any_gold={v['any_gold_pct']}% ({v['any_gold_k']}/{v['n']}), all_gold={v['all_gold_pct']}% ({v['all_gold_k']}/{v['n']}), acc={v['acc_pct']}% ({v['acc_k']}/{v['n']})")

    md += ["", "## BABILong Test Strictly Dev-Unseen vs Dev-Seen Stories"]
    for part in ("unseen", "seen"):
        p = unseen_stories[part]
        accs = ", ".join(f"{a}={p['acc'][a]['pct']}%" for a in ("dentate", "oracle_evidence", "binary_flag", "esr_render_matched", "hybrid_rag"))
        md.append(f"- `{part}` (n={p['n']}, {p['n_clusters']} clusters): {accs}")
        for cname, c in p["clustered_boot"].items():
            md.append(f"  - `{cname}`: {c['mean_pp']:+.1f} [{c['ci_low_pp']:+.1f}, {c['ci_high_pp']:+.1f}] pp")

    md += [
        "",
        "## Binary-Flag Prompt Sufficiency on 89 Store-Correct BABILong Test Rows",
        f"- Gold text in Reader prompt: {bf_prompt['n_gold_in_prompt']}/{bf_prompt['n_store_correct']} ({bf_prompt['gold_in_prompt_pct']}%)",
        f"- Binary-flag accuracy given gold in prompt: {bf_prompt['n_right_given_gold_in_prompt']}/{bf_prompt['n_gold_in_prompt']} ({bf_prompt['acc_given_gold_in_prompt_pct']}%)",
        f"- Binary-flag overall accuracy on 89 rows: {bf_prompt['bf_right_on_store_correct']}/{bf_prompt['n_store_correct']} ({bf_prompt['bf_acc_on_store_correct_pct']}%)",
    ]

    md += ["", "## Controls Split: Static (n=420) vs Conversational (n=58)"]
    for reader, rv in controls_split.items():
        d_s = rv["arms"]["dentate"]["static"]["pct"]
        h_s = rv["arms"]["hybrid_rag"]["static"]["pct"]
        b_s = rv["best_baseline_static"]
        d_d = rv["arms"]["dentate"]["dialogue"]["pct"]
        h_d = rv["arms"]["hybrid_rag"]["dialogue"]["pct"]
        b_d = rv["best_baseline_dialogue"]
        md.append(f"- `{reader}`: Static Dentate {d_s}% vs Hybrid {h_s}% (best {b_s['arm']} {b_s['pct']}%) | Dialogue Dentate {d_d}% vs Hybrid {h_d}% (best {b_d['arm']} {b_d['pct']}%)")

    md += ["", "## LongMemEval_S Official-Judge Split (t42, Qwen3.5-2B)"]
    for arm, av in lme_judge["per_arm"].items():
        md.append(f"- `{arm}`: KU={av['knowledge_update']['pct']}% ({av['knowledge_update']['k']}/{av['knowledge_update']['n']}), TR={av['temporal_reasoning']['pct']}% ({av['temporal_reasoning']['k']}/{av['temporal_reasoning']['n']}), state={av['state_pooled']['pct']}%, other={av['other']['pct']}%, all={av['all_100']['pct']}%")
    da = lme_judge["dentate_asserted_all100"]
    md.append(f"- Dentate asserted on all 100 (n={da['n']}): Dentate {da['dentate']['k']}/{da['n']} ({da['dentate']['pct']}%) vs Hybrid {da['hybrid_rag']['k']}/{da['n']} ({da['hybrid_rag']['pct']}%)")

    md += ["", "## Critic-Repair Rounds (t42_syn)"]
    for arm in ("dentate", "esr_render_matched", "binary_flag"):
        st = critic_rounds[arm]["state_synthetic"]
        al = critic_rounds[arm]["all_syn"]
        md.append(f"- `{arm}`: state_syn multi-round {st['multi_round_k']}/{st['n']} ({st['multi_round_pct']}%, dist={st['by_rounds']}); all_syn {al['multi_round_k']}/{al['n']} ({al['multi_round_pct']}%)")
    md.append(f"- `QuantitativeLedgerCritic` VT misfires on Dentate: {critic_rounds['dentate_vt_quant_ledger_misfires']}")

    md += ["", "## Mean Packed Token Utilization (Test, B = 4,096)"]
    for grp, tbl in (("State, synthetic", tok_syn), ("LongMemEval_S (all 100 test)", tok_lme)):
        md.append(f"- {grp}:")
        for arm, v in tbl.items():
            md.append(f"  - `{arm}`: {v['mean_tokens']} tok ({v['pct_of_budget']}% of B, n={v['n']})")
    md += ["", f"## Graphiti 8k+16k Slice Parity: {k5b_fx_acc}% ({len(k8_16)} rows)", ""]
    if ex:
        md += [
            f"## Worked Example (`{ex['sample_id']}`)",
            f"- Query: `{ex['query']}` | Gold: `{ex['ground_truth']}`",
        ]
        for arm in ("dentate", "binary_flag", "esr_render_matched"):
            md += [
                f"### {arm} (pred: `{ex[arm]['prediction']}`, score: {ex[arm]['score']})",
                "```text",
                ex[arm]["stream1_excerpt"],
                "```",
            ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:55]))


if __name__ == "__main__":
    main()
