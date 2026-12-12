"""plan09 step 3.3: ARV decisions E-V1, E-V1b, E-V3, E-N2 (CPU, offline replay, no Reader, no LLM, no GPU).

Replays ``src/verification/arv.py`` over the decision-baseline DEV traces and computes exactly the quantities of the
pre-registered rules. It never decides: it writes numbers; the orchestrator applies ``plans/plan09/rules.md``.
Dev ids only (G16): rows are kept only if ``(suite, sample_id)`` is in ``output/v9_runs/dev_ids.json``
(``all_r1_r4_dev_ids``: dev + dev_ext).

Rule text copied from ``plans/plan09/rules.md`` (do not edit here, never reinterpret):

* E-V1 (ARV verdict quality). "On dev (all R1-R4 ids + LongMemEval_S dev), decision baseline after 3.2. Certified
  precision = share of CERTIFIED answers correct under the official scorer. Pass if >= 95 % pooled, >= 90 % on every
  state-natural row with >= 20 certified answers, coverage >= 40 % pooled, and CONTRADICTED precision (share of
  contradicted answers that are wrong) >= 80 %. Hybrid + ARV reported alongside. Fail -> ARV is reported as a diagnostic
  with its numbers (H4 fallback). Re-read once on the frozen configuration in 4.2 (report-only)."
* E-V1b (V.2b NLI check). "GLiNER-only ARV vs GLiNER + mDeBERTa-v3-base-mnli-xnli. Adopt V.2b if it catches >= 10 %
  more wrong answers (or raises CONTRADICTED recall >= 5 pp) while keeping certified precision at the E-V1 bar and
  false contradictions on correct answers <= 2 %."
* E-V3 (claim-level faithfulness). "ARV per-claim verdicts vs the G24 judge on 300 sampled reasoning claims.
  Reader-independent faithfulness metric if Cohen's kappa >= 0.6, else diagnostic only."
* E-N2 (V.6 certificate faithfulness). "Report-only. Soundness violations (a value not derivable from its witness) = 0,
  else bug reports; necessity and sufficiency rates per suite for Dentate and the RA1b slice. Strengthens E-V1 if
  necessity separates certified correct from certified wrong answers (>= 80 % vs <= 50 %)."
* V.5 (A_foundations 4.4 risks): recall of the GLiNER claim extraction on the 100 reasonings ``v5_reasonings_100`` of
  dev_ids.json; below 50 %, claim checking is diagnostic only and the certificate carries ARV.
* V.3d (B_store 4.1): 4-bucket error decomposition (ingestion / policy / retrieval_budget / reader), proxy form here.

Definitions used (the rules leave them open; all are written next to the numbers, none is a threshold):
correct = official suite scorer ``score >= 1.0`` of the trace row; LongMemEval rows = the E-S1 judge label
(``output/v9_runs/EXP-53/judge31/rows.jsonl``, condition ``new`` = 3.1 dated re-run). Coverage = CERTIFIED / all rows.
State-natural unit = Layer-3 row group ``state_natural`` (LongMemEval_S knowledge-update + temporal-reasoning), reported
as one group and per (suite, question_type) cell. V.5 recall = share of the 100 reasonings from which the ingester
extracts >= 1 TRUE triple ("any"), plus the share with >= 1 claim whose subject links to a store node ("linked").
E-V1b "catches": wrong answers with verdict CONTRADICTED (count and CONTRADICTED recall = share of wrong answers).

Usage (CPU only; set CUDA_VISIBLE_DEVICES= empty, DENTATE_DATA_ROOT, DENTATE_EMBED_MODE=cache_only):
  python scripts/plan09/arv_decide.py --phase replay [--shard i/n] [--limit-per-suite N]
  python scripts/plan09/arv_decide.py --phase decide
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SEED = 20261123  # dev_ids.json seed (G22: fixed, never tuned)
EXP = ROOT / "output" / "v9_runs" / "EXP-49"
TEST_EXP = ROOT / "output" / "v9_runs" / "EXP-68"
DEV_IDS = ROOT / "output" / "v9_runs" / "dev_ids.json"
DEFAULT_TEST_IDS = ROOT / "data" / "splits" / "plan08_main_ids_lfm3.json"
JUDGE31 = ROOT / "output" / "v9_runs" / "EXP-53" / "judge31" / "rows.jsonl"
LME = "longmemeval_s"
RUN_TAGS = {
    "dentate": {"main": "cal_dentate", "lme": "lme_dentate"},
    "hybrid_rag": {"main": "cal_hybrid_rag", "lme": "lme_hybrid_rag"},
}
DEFAULT_TEST_ARMS = ("dentate", "esr_render_matched", "binary_flag")
TEST_GROUPS = ("syn", "ctl", "lme")
VERDICTS = ("CERTIFIED", "CONTRADICTED", "UNSUPPORTED", "UNVERIFIABLE")
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
N_CLAIMS = 300
BUCKETS = ("correct", "ingestion", "policy", "retrieval_budget", "reader", "unattributed")


# ----------------------------------------------------------------------------------------------- pure decision maths


def rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa of two equally long label sequences; None when undefined (empty or chance agreement = 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def row_group(suite: str, qtype: str | None) -> str:
    from src.evaluation.layer3 import row_group as rg

    return rg(suite, qtype)


def verdict_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Certified precision / coverage / CONTRADICTED precision / accuracy of ``rows`` (each has ``verdict``, ``correct``)."""
    n = len(rows)
    by: dict[str, list[dict[str, Any]]] = {v: [] for v in VERDICTS}
    for r in rows:
        by.setdefault(r["verdict"], []).append(r)
    cert, contra = by["CERTIFIED"], by["CONTRADICTED"]
    wrong = [r for r in rows if not r["correct"]]
    return {
        "n": n,
        "accuracy": rate(sum(1 for r in rows if r["correct"]), n),
        "counts": {v: len(by.get(v, [])) for v in VERDICTS},
        "n_certified": len(cert),
        "certified_precision": rate(sum(1 for r in cert if r["correct"]), len(cert)),
        "coverage": rate(len(cert), n),
        "n_contradicted": len(contra),
        "contradicted_precision": rate(sum(1 for r in contra if not r["correct"]), len(contra)),
        "contradicted_recall": rate(sum(1 for r in contra if not r["correct"]), len(wrong)),
        "certified_wrong": sum(1 for r in cert if not r["correct"]),
        "false_contradictions": sum(1 for r in contra if r["correct"]),
        "false_contradiction_rate": rate(sum(1 for r in contra if r["correct"]), sum(1 for r in rows if r["correct"])),
    }


def risk_coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Selective answering (V.3c): accuracy at full coverage and at certified-only coverage, reported together."""
    st = verdict_stats(rows)
    return {"accuracy_full_coverage": st["accuracy"], "accuracy_certified_only": st["certified_precision"],
            "coverage": st["coverage"]}


def e_v1(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """E-V1 numbers of one arm's rows plus the rule's pass flags (computed, never applied)."""
    pooled = verdict_stats(rows)
    per_suite: dict[str, Any] = {}
    cells: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    suites: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        suites[r["suite"]].append(r)
        if r["group"] == "state_natural":
            cells[f"{r['suite']}|{r.get('qtype')}"].append(r)
    for s, rs in sorted(suites.items()):
        per_suite[s] = verdict_stats(rs)
    sn_rows = [r for r in rows if r["group"] == "state_natural"]
    units: dict[str, Any] = {"state_natural": verdict_stats(sn_rows)}
    units.update({k: verdict_stats(v) for k, v in sorted(cells.items())})
    unit_checks = {
        k: (None if u["n_certified"] < 20 else (u["certified_precision"] or 0.0) >= 0.90) for k, u in units.items()
    }
    checks = {
        "pooled_certified_precision_ge_0.95": None if pooled["certified_precision"] is None
        else pooled["certified_precision"] >= 0.95,
        "state_natural_units_ge_0.90_where_ge20_certified": unit_checks,
        "pooled_coverage_ge_0.40": None if pooled["coverage"] is None else pooled["coverage"] >= 0.40,
        "contradicted_precision_ge_0.80": None if pooled["contradicted_precision"] is None
        else pooled["contradicted_precision"] >= 0.80,
    }
    scalar = [v for k, v in checks.items() if k != "state_natural_units_ge_0.90_where_ge20_certified"]
    all_ok = all(v is True for v in scalar) and all(v is not False for v in unit_checks.values())
    return {"pooled": pooled, "risk_coverage": risk_coverage(rows), "per_suite": per_suite, "state_natural_units": units,
            "checks": checks, "all_checks_pass": bool(all_ok and all(v is not None for v in scalar))}


def e_v1b(rows: Sequence[dict[str, Any]], nli_available: bool) -> dict[str, Any]:
    """GLiNER-only vs GLiNER + NLI (rows carry ``verdict`` and ``verdict_nli``)."""
    if not nli_available:
        return {"available": False, "note": "V.2b not available: mDeBERTa-v3-base-mnli-xnli weights are not in the local "
                "Hugging Face cache and nothing is downloaded (brief); E-V1b needs a rerun with the weights present."}
    g = verdict_stats(rows)
    n_rows = [dict(r, verdict=r.get("verdict_nli") or r["verdict"]) for r in rows]
    n_ev1 = e_v1(n_rows)
    n = n_ev1["pooled"]
    wrong = sum(1 for r in rows if not r["correct"])
    cg = sum(1 for r in rows if not r["correct"] and r["verdict"] == "CONTRADICTED")
    cn = sum(1 for r in n_rows if not r["correct"] and r["verdict"] == "CONTRADICTED")
    rel = None if cg == 0 else (cn - cg) / cg
    rec_g, rec_n = rate(cg, wrong), rate(cn, wrong)
    pp = None if rec_g is None or rec_n is None else (rec_n - rec_g) * 100.0
    return {
        "available": True, "gliner_only": g, "gliner_plus_nli": n, "wrong_total": wrong,
        "wrong_contradicted": {"gliner_only": cg, "gliner_plus_nli": cn, "relative_increase": rel},
        "contradicted_recall_gain_pp": pp,
        "checks": {
            "catches_ge_10pct_more_wrong": None if rel is None else rel >= 0.10,
            "contradicted_recall_gain_ge_5pp": None if pp is None else pp >= 5.0,
            "e_v1_bar_nli": n_ev1["all_checks_pass"],
            "e_v1_bar_nli_checks": n_ev1["checks"],
            "false_contradiction_rate_nli_le_0.02": None if n["false_contradiction_rate"] is None
            else n["false_contradiction_rate"] <= 0.02,
        },
    }


def v5_recall(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    any_t = sum(1 for r in rows if r["n_reasoning_claims"] > 0)
    linked = sum(1 for r in rows if r["n_reasoning_linked"] > 0)
    return {"n": n, "recall_any_triple": rate(any_t, n), "recall_linked_claim": rate(linked, n),
            "mean_claims": (sum(r["n_reasoning_claims"] for r in rows) / n) if n else None,
            "below_50pct_diagnostic_only": None if n == 0 else (any_t / n) < 0.5}


def sample_claims(rows: Sequence[dict[str, Any]], n_total: int = N_CLAIMS, seed: int = SEED,
                  per_row_cap: int = 2) -> list[dict[str, Any]]:
    """Seeded stratified sample of reasoning claims: equal share per ARV claim verdict, spread round-robin over suites.

    No scorer outcome and no ``correct`` flag is written (G24 judge input). Each item carries ``arv_verdict``."""
    rng = random.Random(seed)
    pool: dict[str, dict[str, list[dict[str, Any]]]] = {v: collections.defaultdict(list) for v in
                                                         ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED")}
    for r in sorted(rows, key=lambda r: (r["suite"], r["sample_id"])):
        used: collections.Counter = collections.Counter()
        cl = [c for c in r["claims"] if c["source"] == "reasoning"]
        rng.shuffle(cl)
        for c in cl:
            if used[c["verdict"]] >= per_row_cap:
                continue
            used[c["verdict"]] += 1
            pool[c["verdict"]][r["suite"]].append(
                {"suite": r["suite"], "sample_id": r["sample_id"], "row_id": r.get("row_id"),
                 "qtype": r.get("qtype"), "question": r["question"], "reasoning": r["reasoning"][:3000],
                 "evidence": r.get("evidence"), "claim": {"s": c["s"], "p": c["p"], "o": c["o"]},
                 "claim_text": f"{c['s']} {c['p'].replace('_', ' ')} {c['o']}",
                 "witness_text": c.get("witness_text"), "arv_verdict": c["verdict"], "arv_reason": c["reason"]})
    verdicts = [v for v in pool if any(pool[v].values())]
    quota = {v: 0 for v in verdicts}
    avail = {v: sum(len(x) for x in pool[v].values()) for v in verdicts}
    left = n_total
    while left > 0 and any(quota[v] < avail[v] for v in verdicts):  # equal share, remainder to the other strata
        open_v = [v for v in verdicts if quota[v] < avail[v]]
        share = max(1, left // len(open_v))
        for v in open_v:
            take = min(share, avail[v] - quota[v], left)
            quota[v] += take
            left -= take
            if left == 0:
                break
    out: list[dict[str, Any]] = []
    for v in verdicts:
        by_suite = {s: list(x) for s, x in sorted(pool[v].items())}
        for x in by_suite.values():
            rng.shuffle(x)
        picked = 0
        while picked < quota[v]:
            progressed = False
            for s in sorted(by_suite):
                if by_suite[s] and picked < quota[v]:
                    out.append(by_suite[s].pop())
                    picked += 1
                    progressed = True
            if not progressed:
                break
    out.sort(key=lambda c: (c["suite"], c["sample_id"], c["claim_text"]))
    for i, c in enumerate(out):
        c["claim_id"] = f"c{i:03d}"
    return out


def e_v3(claims: Sequence[dict[str, Any]], labels: dict[str, str] | None) -> dict[str, Any]:
    """Cohen's kappa of ARV claim verdicts vs the judge labels (3-class and supported-vs-not); needs the labels file."""
    if labels is None:
        return {"available": False, "n_sampled": len(claims),
                "note": "judge labels (output/v9_runs/EXP-49/judge_claims_300_labels.jsonl, {claim_id,label}) not present: "
                        "the G24 judge has not run on judge_claims_300.jsonl yet"}
    pairs = [(c["arv_verdict"], labels[c["claim_id"]]) for c in claims if c["claim_id"] in labels]
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    k3 = cohen_kappa(a, b)
    k2 = cohen_kappa(["S" if x == "SUPPORTED" else "N" for x in a], ["S" if y == "SUPPORTED" else "N" for y in b])
    return {"available": True, "n": len(pairs), "kappa_3class": k3, "kappa_supported_vs_not": k2,
            "agreement": rate(sum(1 for x, y in pairs if x == y), len(pairs)),
            "check_kappa_ge_0.6": None if k3 is None else k3 >= 0.6}


def e_n2(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """V.6: soundness violations, necessity / sufficiency per suite and the certified-correct vs certified-wrong split."""
    cert = [r for r in rows if r["verdict"] == "CERTIFIED" and r.get("cert") is not None]
    viol = [r for r in cert if r.get("sound") is False]
    out: dict[str, Any] = {"n_certified": len(cert), "soundness_violations": len(viol),
                           "soundness_violation_rows": [[r["suite"], r["sample_id"]] for r in viol][:50],
                           "soundness_checked": sum(1 for r in cert if r.get("sound") is not None)}
    suites: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in cert:
        suites[r["suite"]].append(r)

    def rates(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        nec = [r["necessity"] for r in rs if r.get("necessity") is not None]
        suf = [r["sufficiency"] for r in rs if r.get("sufficiency") is not None]
        return {"n": len(rs), "necessity": rate(sum(nec), len(nec)), "n_necessity": len(nec),
                "sufficiency": rate(sum(suf), len(suf)), "n_sufficiency": len(suf)}

    out["per_suite"] = {s: rates(rs) for s, rs in sorted(suites.items())}
    out["pooled"] = rates(cert)
    cc, cw = [r for r in cert if r["correct"]], [r for r in cert if not r["correct"]]
    out["certified_correct"], out["certified_wrong"] = rates(cc), rates(cw)
    nc, nw = out["certified_correct"]["necessity"], out["certified_wrong"]["necessity"]
    out["necessity_separates_ge80_vs_le50"] = None if nc is None or nw is None else (nc >= 0.80 and nw <= 0.50)
    out["ra1b_slice"] = "not available in this offline replay (RA1b slice stores are not part of the dev traces)"
    return out


def four_bucket(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """V.3d proxy decomposition with ``layer3.bucket`` (in_log / value_in_context proxies, policy_ok not measured)."""
    from src.evaluation.layer3 import bucket, bucket_table

    items: dict[str, list[str]] = collections.defaultdict(list)
    wrong_verdict: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        b = bucket(bool(r.get("in_log")), True, r.get("value_in_context"), bool(r["correct"]))
        items[r["group"]].append(b)
        items["ALL"].append(b)
        if not r["correct"]:
            wrong_verdict[b][r["verdict"]] += 1
    return {"label": "proxy: in_log = gold string occurs in a provenance sentence of the store; value_in_context = the "
                     "trace's packed text contains the gold (any_gold); policy_ok not measured (policy bucket is empty by "
                     "construction; needs per-row Layer-3 r_cur gold, available only for the state-natural slice)",
            "per_group": {g: bucket_table(v) for g, v in sorted(items.items())},
            "wrong_rows_arv_verdict_by_bucket": {b: dict(c) for b, c in wrong_verdict.items()}}


# ----------------------------------------------------------------------------------------------- traces and labels


def runs_dir() -> Path:
    root = os.environ.get("DENTATE_DATA_ROOT")
    for c in ([Path(root).parent / "output" / "benchmark_runs"] if root else []) + [ROOT / "output" / "benchmark_runs"]:
        if c.exists():
            return c
    raise FileNotFoundError("output/benchmark_runs not found (set DENTATE_DATA_ROOT or --runs-dir)")


def dev_id_set() -> dict[str, set[str]]:
    d = json.loads(DEV_IDS.read_text(encoding="utf8"))["all_r1_r4_dev_ids"]
    return {s: set(v.get("dev", [])) | set(v.get("dev_ext", [])) for s, v in d.items()}


def _jl(p: Path) -> Iterable[dict[str, Any]]:
    with open(p, encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def find_run(base: Path, tag: str) -> Path:
    c = sorted(p for p in base.glob(f"run_*_{tag}") if p.name.endswith("_" + tag))
    if not c:
        raise FileNotFoundError(f"no run directory *_{tag} under {base}")
    return c[-1]


def load_arm_rows(base: Path, arm: str, dev: dict[str, set[str]]) -> list[dict[str, Any]]:
    """Dev rows of one arm: the 3.0 cal run for every suite but LongMemEval_S, the 3.1 dated re-run for LongMemEval_S."""
    judge = {}
    for r in _jl(JUDGE31):
        if r["condition"] == "new" and r["arm"] == arm:
            judge[r["sample_id"]] = float(r["score"])
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for kind in ("main", "lme"):
        d = find_run(base, RUN_TAGS[arm][kind])
        last_hash: dict[str, str] = {}
        rows = list(_jl(d / "sample_traces.jsonl"))
        for r in rows:
            last_hash[r["suite"]] = r.get("cell_hash")
        for r in rows:
            s = r["suite"]
            if (kind == "lme") != (s == LME) or r.get("cell_hash") != last_hash[s]:
                continue
            if r["sample_id"] not in dev.get(s, set()):
                continue  # G16: dev ids only
            if s == LME:
                if r["sample_id"] not in judge:
                    continue
                correct, score = judge[r["sample_id"]] >= 1.0, judge[r["sample_id"]]
            else:
                score = float(r.get("score") or 0.0)
                correct = score >= 1.0
            out[(s, r["sample_id"])] = {
                "arm": arm, "suite": s, "sample_id": r["sample_id"], "row_id": r.get("row_id"),
                "qtype": r.get("question_type"), "group": row_group(s, r.get("question_type")), "correct": correct,
                "score": score, "question": r.get("query") or "", "prediction": str(r.get("prediction") or ""),
                "gold": str(r.get("ground_truth") or ""), "raw": r.get("raw_completion") or "",
                "any_gold": r.get("any_gold"), "run": d.name,
            }
    return sorted(out.values(), key=lambda x: (x["suite"], x["sample_id"]))


def load_test_ids(path: Path) -> dict[str, set[str]]:
    """Load test split ids from ``plan08_main_ids_lfm3.json`` (``sample_ids``) or ``plan07_dev_test.json`` (``suites``)."""
    raw = json.loads(path.read_text(encoding="utf8"))
    if "sample_ids" in raw:
        return {s: set(ids) for s, ids in raw["sample_ids"].items()}
    if "suites" in raw:
        return {s: set(v.get("test", [])) for s, v in raw["suites"].items()}
    raise ValueError(f"unrecognised split ids format in {path}")


def find_test_runs(
    base: Path,
    arm: str,
    run_tag_prefix: str = "t42_",
    groups: Sequence[str] = TEST_GROUPS,
) -> dict[str, Path]:
    """Resolve ``run_*_<run_tag_prefix><group>_<arm>`` directories per group; missing groups are omitted."""
    found: dict[str, Path] = {}
    for group in groups:
        tag = f"{run_tag_prefix}{group}_{arm}"
        try:
            found[group] = find_run(base, tag)
        except FileNotFoundError:
            continue
    return found


def load_lme_judge_labels(path: Path | None, arm: str | None = None) -> dict[str, float] | None:
    """Read LongMemEval judge labels (``s31_judge.py`` rows.jsonl format); returns None when absent."""
    if path is None or not path.exists():
        return None
    judge: dict[str, float] = {}
    for r in _jl(path):
        if r.get("condition") == "old":
            continue
        if arm is not None and "arm" in r and r["arm"] != arm:
            continue
        sid = r.get("sample_id")
        if sid is not None and r.get("score") is not None:
            judge[str(sid)] = float(r["score"])
    return judge


def _row_from_trace(
    r: dict[str, Any],
    arm: str,
    run_name: str,
    lme_judge: dict[str, float] | None,
) -> dict[str, Any] | None:
    s = r["suite"]
    sid = r["sample_id"]
    if s == LME and lme_judge is not None:
        if sid not in lme_judge:
            return None
        score = lme_judge[sid]
        correct = score >= 1.0
    else:
        score = float(r.get("score") or 0.0)
        correct = score >= 1.0
    return {
        "arm": arm, "suite": s, "sample_id": sid, "row_id": r.get("row_id"),
        "qtype": r.get("question_type"), "group": row_group(s, r.get("question_type")), "correct": correct,
        "score": score, "question": r.get("query") or "", "prediction": str(r.get("prediction") or ""),
        "gold": str(r.get("ground_truth") or ""), "raw": r.get("raw_completion") or "",
        "any_gold": r.get("any_gold"), "run": run_name,
    }


def load_test_arm_rows(
    base: Path,
    arm: str,
    test_ids: dict[str, set[str]],
    *,
    run_tag_prefix: str = "t42_",
    lme_judge_labels: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Test rows of one arm across ``syn``/``ctl``/``lme`` run dirs, filtered strictly to ``test_ids``."""
    runs = find_test_runs(base, arm, run_tag_prefix=run_tag_prefix)
    lme_judge = load_lme_judge_labels(lme_judge_labels, arm)
    meta: dict[str, Any] = {
        "run_dirs": {g: d.name for g, d in runs.items()},
        "missing_groups": [g for g in TEST_GROUPS if g not in runs],
        "lme_scoring": "judge" if lme_judge is not None else "EM (judge labels absent)",
    }
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for group, d in runs.items():
        trace_path = d / "sample_traces.jsonl"
        if not trace_path.is_file():
            continue
        last_hash: dict[str, str | None] = {}
        rows = list(_jl(trace_path))
        for r in rows:
            last_hash[r["suite"]] = r.get("cell_hash")
        for r in rows:
            s = r["suite"]
            if (group == "lme") != (s == LME) or r.get("cell_hash") != last_hash[s]:
                continue
            if r["sample_id"] not in test_ids.get(s, set()):
                continue
            rec = _row_from_trace(r, arm, d.name, lme_judge)
            if rec is not None:
                out[(s, r["sample_id"])] = rec
    return sorted(out.values(), key=lambda x: (x["suite"], x["sample_id"])), meta


def discover_plan08_s7_run_dirs(base: Path, explicit: Sequence[str] | None = None) -> list[Path]:
    """Resolve plan08 S7 test run dirs from ``--plan08-s7-run-dirs`` or ``run_*s7*`` under ``base``."""
    if explicit:
        raw_items = [part.strip() for item in explicit for part in str(item).split(",") if part.strip()]
        out: list[Path] = []
        for item in raw_items:
            p = Path(item)
            if not p.is_dir() and not p.is_absolute():
                p = base / item
            if p.is_dir():
                out.append(p)
        return out
    return sorted(p for p in base.glob("run_*s7*") if p.is_dir())


def load_trace_dir_rows(
    run_dirs: Sequence[Path],
    test_ids: dict[str, set[str]],
    *,
    lme_judge_labels: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load trace rows from arbitrary run dirs (e.g. plan08 S7 test runs), filtered to ``test_ids``."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    used: list[str] = []
    for d in run_dirs:
        trace_path = d / "sample_traces.jsonl"
        if not trace_path.is_file():
            continue
        used.append(d.name)
        rows = list(_jl(trace_path))
        last_hash: dict[str, str | None] = {}
        for r in rows:
            last_hash[r["suite"]] = r.get("cell_hash")
        for r in rows:
            s = r["suite"]
            if r.get("cell_hash") != last_hash[s]:
                continue
            if test_ids and r["sample_id"] not in test_ids.get(s, set()):
                continue
            arm = str(r.get("arm_id") or "dentate")
            lme_judge = load_lme_judge_labels(lme_judge_labels, arm)
            rec = _row_from_trace(r, arm, d.name, lme_judge)
            if rec is not None:
                out[(d.name, s, r["sample_id"])] = rec
    return sorted(out.values(), key=lambda x: (x["run"], x["suite"], x["sample_id"])), used


def nli_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(NLI_MODEL, "config.json"), str)
    except Exception:  # noqa: BLE001
        return False


# ----------------------------------------------------------------------------------------------- replay (CPU)


class CachedEmbedder:
    """Process-wide memo around the CPU embedder (node names of a store are embedded once, not once per row)."""

    def __init__(self, fn: Any) -> None:
        self.fn, self.memo = fn, {}

    def clear(self) -> None:
        self.memo.clear()

    def __call__(self, texts: Sequence[str]) -> Any:
        import numpy as np

        miss = [t for t in dict.fromkeys(texts) if t not in self.memo]
        for i in range(0, len(miss), 256):
            chunk = miss[i:i + 256]
            arr = np.asarray(self.fn(chunk), dtype=float)
            for t, v in zip(chunk, arr.reshape(len(chunk), -1)):
                self.memo[t] = v
        return np.stack([self.memo[t] for t in texts]) if texts else np.zeros((0, 1))


class Replayer:
    def __init__(self, stores_dir: Path, extractor_id: str, do_n2: bool, do_nli: bool, split_name: str = "dev") -> None:
        from types import SimpleNamespace

        from src.ingestion.label_induction import default_embedder
        from src.ingestion.neural_ingester import NeuralSpanRelationIngester
        from src.ingestion.span_relation_models import GLiNERRelexJointAdapter
        from src.pipeline.dentate_engine import DentateV7Engine
        from src.verification.arv_extractor import IngesterExtractor

        self.stores_dir, self.extractor_id, self.do_n2 = stores_dir, extractor_id, do_n2
        self.split_name = split_name
        self.extractor = IngesterExtractor(NeuralSpanRelationIngester(adapter=GLiNERRelexJointAdapter(device="cpu")))
        self.embedder = CachedEmbedder(default_embedder())
        self.engine = DentateV7Engine(client=SimpleNamespace(is_healthy=True), enable_modulo=True)
        self.engine.levers = {"RB2": True}  # as the decision-baseline runs (RB2 on, L4 off)
        self.nli = None
        if do_nli and nli_available():
            from src.ingestion.nli_encoder import NLIEncoder

            self.nli = NLIEncoder(device="cpu")
        self._graph_key: Any = None
        self._graph: Any = None
        self._edge_idx: dict[int, Any] = {}
        self._samples: dict[str, dict[str, Any]] = {}

    def samples(self, suite: str) -> dict[str, Any]:
        if suite not in self._samples:
            from src.evaluation import run_config as rc

            split = rc.c4.load_split()
            lst = rc.load_cell_samples(suite, split, self.split_name, None, include_dev_ext=(self.split_name == "dev"))
            self._samples = {suite: {s.sample_id: s for s in lst}}  # one suite resident at a time
        return self._samples[suite]

    def graph(self, sample: Any) -> tuple[Any, Any, Any]:
        from src.evaluation.corpus_store import CorpusStore, corpus_ref_of
        from src.evaluation.literature_baselines import load_cached_store

        ref = corpus_ref_of(sample)
        key = ("corpus", getattr(ref, "sha256", None) or str(ref)) if ref is not None else ("sample", sample.suite, sample.sample_id)
        if key == self._graph_key and self._graph is not None:
            return self._graph
        if ref is not None:
            cs = CorpusStore.open(ref, self.stores_dir, self.extractor_id, require_cache=True, need_graph=True)
            cs.require_complete()
            gs = cs.graph_view()
        else:
            gs = load_cached_store(self.stores_dir, self.extractor_id, sample, True)
        g = (gs.get_all_nodes(), gs.get_all_edges(), gs.get_all_provenance())
        self._graph_key, self._graph = key, g
        self._edge_idx = {e.edge_id: e for e in g[1]}
        self.embedder.clear()
        return g

    def run(self, base: dict[str, Any]) -> dict[str, Any]:
        from src.evaluation.layer3 import norm
        from src.verification import arv

        t0 = time.perf_counter()
        out = {k: base[k] for k in ("arm", "suite", "sample_id", "row_id", "qtype", "group", "correct", "score",
                                    "question", "prediction", "gold", "run")}
        reasoning, evidence = arv.reasoning_from_raw(base["raw"])
        out.update(reasoning=reasoning, evidence=evidence, error=None)
        try:
            sample = self.samples(base["suite"])[base["sample_id"]]
            nodes, edges, prov = self.graph(sample)
            ts = self.engine._resolve_time_scope(base["question"], edges, nodes)
            t_q = ts.t_q if ts is not None and ts.active else None
            case = arv.ArvCase(question=base["question"], answer=base["prediction"], reasoning=reasoning, t_q=t_q,
                               evidence_text=evidence)
            store = arv.ArvStore(nodes, edges, prov)
            res = arv.verify(case, store, extractor=self.extractor, embedder=self.embedder)
            out.update(t_q=t_q, verdict=res.verdict.value, reason=res.reason, citation=res.citation)
            claims = []
            for c in res.claims:
                e = self._edge_idx.get(c.edge_id) if c.edge_id is not None else None
                rec = prov.get(e.provenance_id) if e is not None else None
                claims.append({"s": c.s, "p": c.p, "o": c.o, "source": c.source, "verdict": c.verdict.value,
                               "edge_id": c.edge_id, "reason": c.reason, "s_linked": c.s_cid is not None,
                               "o_linked": c.o_cid is not None,
                               "witness_text": getattr(rec, "verbatim_text", None) if rec is not None else None})
            out["claims"] = claims
            out["n_reasoning_claims"] = sum(1 for c in claims if c["source"] == "reasoning")
            out["n_reasoning_linked"] = sum(1 for c in claims if c["source"] == "reasoning" and c["s_linked"])
            cert = res.certificate
            out["cert"] = None if cert is None else {"kind": cert.kind, "edge_ids": list(cert.edge_ids)}
            g = norm(base["gold"])
            texts = [norm(getattr(p, "verbatim_text", "") or "") for p in prov.values()]
            out["in_log"] = bool(g) and any(g in t for t in texts)
            out["value_in_context"] = base["any_gold"] if isinstance(base["any_gold"], bool) else None
            if self.do_n2 and res.verdict == arv.Verdict.CERTIFIED and cert is not None:
                wit = set(cert.edge_ids)
                again = arv.verify(case, arv.ArvStore(nodes, [e for e in edges if e.edge_id in wit], prov),
                                   extractor=self.extractor, embedder=self.embedder)
                out["sound"] = again.verdict == arv.Verdict.CERTIFIED
                out["necessity"] = arv.necessity(case, store, res, extractor=self.extractor, embedder=self.embedder)
                out["sufficiency"] = arv.sufficiency(case, store, res, extractor=self.extractor, embedder=self.embedder)
            if self.nli is not None:
                out["verdict_nli"] = arv.verify(case, store, extractor=self.extractor, embedder=self.embedder,
                                                nli_scorer=self.nli).verdict.value
        except Exception as exc:  # noqa: BLE001 - a failed row is reported, never hidden
            out.update(verdict="UNVERIFIABLE", reason=f"error:{type(exc).__name__}", citation="NONE", claims=[],
                       n_reasoning_claims=0, n_reasoning_linked=0, cert=None, error=f"{type(exc).__name__}: {exc}"[:300])
        out["seconds"] = round(time.perf_counter() - t0, 2)
        return out


def replay_path(arm: str, shard: tuple[int, int] | None, out_dir: Path | None = None) -> Path:
    suffix = "" if shard is None else f".shard{shard[0]}of{shard[1]}"
    base_dir = out_dir if out_dir is not None else (EXP / "arv_decide")
    return base_dir / f"replay_{arm}{suffix}.jsonl"


def _parse_shard(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    i, n = (int(x) for x in raw.split("/"))
    return (i, n)


def _select_rows(
    rows: list[dict[str, Any]], limit_per_suite: int, shard: tuple[int, int] | None
) -> list[dict[str, Any]]:
    if limit_per_suite:
        seen: collections.Counter = collections.Counter()
        keep = []
        for r in rows:
            seen[r["suite"]] += 1
            if seen[r["suite"]] <= limit_per_suite:
                keep.append(r)
        rows = keep
    if shard:
        rows = [r for k, r in enumerate(rows) if k % shard[1] == shard[0]]
    return rows


def _test_out_dir(args: argparse.Namespace) -> Path:
    out_dir = getattr(args, "out_dir", None)
    return Path(out_dir) if out_dir else (TEST_EXP / "arv_test")


def _resolve_arms(args: argparse.Namespace) -> list[str]:
    raw = getattr(args, "arms", None)
    if raw:
        return [a.strip() for a in str(raw).split(",") if a.strip()]
    if getattr(args, "split", "dev") == "test":
        return list(DEFAULT_TEST_ARMS)
    return ["dentate", "hybrid_rag"]


def _replay_rows(path: Path, rows: list[dict[str, Any]], rp: Replayer, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["suite"], r["sample_id"]) for r in _jl(path)} if path.exists() else set()
    todo = [r for r in rows if (r["suite"], r["sample_id"]) not in done]
    print(f"[{label}] {len(rows)} rows, {len(done)} done, {len(todo)} to replay", flush=True)
    with open(path, "a", encoding="utf8") as f:
        for r in todo:
            rec = rp.run(r)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {r['suite']}/{r['sample_id']} {rec['verdict']} {rec['seconds']}s {rec.get('error') or ''}", flush=True)


def do_replay_test(args: argparse.Namespace) -> None:
    base = Path(args.runs_dir) if args.runs_dir else runs_dir()
    ids_path = Path(args.ids) if getattr(args, "ids", None) else DEFAULT_TEST_IDS
    test_ids = load_test_ids(ids_path)
    shard = _parse_shard(args.shard)
    out_dir = _test_out_dir(args)
    lme_labels = Path(args.lme_judge_labels) if getattr(args, "lme_judge_labels", None) else None
    run_tag_prefix = getattr(args, "run_tag_prefix", "t42_")
    rp = Replayer(
        Path(args.stores_dir) if args.stores_dir else _default_stores(),
        args.extractor_id,
        do_n2=True,
        do_nli=False,  # V.2b not adopted: GLiNER-only on test
        split_name="test",
    )
    for arm in _resolve_arms(args):
        raw_rows, _meta = load_test_arm_rows(
            base, arm, test_ids, run_tag_prefix=run_tag_prefix, lme_judge_labels=lme_labels
        )
        rows = _select_rows(raw_rows, args.limit_per_suite, shard)
        if not rows:
            print(f"[{arm}] 0 test rows found for prefix={run_tag_prefix!r}; skipping", flush=True)
            continue
        _replay_rows(replay_path(arm, shard, out_dir=out_dir), rows, rp, arm)
    if getattr(args, "no_plan08_s7", False):
        return
    s7_dirs = discover_plan08_s7_run_dirs(base, getattr(args, "plan08_s7_run_dirs", None))
    if s7_dirs:
        s7_raw, _used = load_trace_dir_rows(s7_dirs, test_ids, lme_judge_labels=lme_labels)
        s7_rows = _select_rows(s7_raw, args.limit_per_suite, shard)
        if s7_rows:
            _replay_rows(replay_path("plan08_s7", shard, out_dir=out_dir), s7_rows, rp, "plan08_s7")


def do_replay(args: argparse.Namespace) -> None:
    if getattr(args, "split", "dev") == "test":
        do_replay_test(args)
        return
    base = Path(args.runs_dir) if args.runs_dir else runs_dir()
    dev = dev_id_set()
    shard = _parse_shard(args.shard)
    rp = Replayer(Path(args.stores_dir) if args.stores_dir else _default_stores(), args.extractor_id,
                  do_n2=True, do_nli=not args.no_nli)
    for arm in _resolve_arms(args):
        rows = _select_rows(load_arm_rows(base, arm, dev), args.limit_per_suite, shard)
        path = replay_path(arm, shard)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["suite"], r["sample_id"]) for r in _jl(path)} if path.exists() else set()
        todo = [r for r in rows if (r["suite"], r["sample_id"]) not in done]
        print(f"[{arm}] {len(rows)} dev rows, {len(done)} done, {len(todo)} to replay", flush=True)
        with open(path, "a", encoding="utf8") as f:
            for r in todo:
                rec = rp.run(r)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {r['suite']}/{r['sample_id']} {rec['verdict']} {rec['seconds']}s {rec.get('error') or ''}", flush=True)
    # V.5: the 100 reasonings (dentate rows only; reasoning text is replayed through the same extractor)
    do_v5(args, rp)


def _default_stores() -> Path:
    from src.evaluation.corpus_store import DEFAULT_STORES_DIR

    return Path(DEFAULT_STORES_DIR)


def do_v5(args: argparse.Namespace, rp: Replayer) -> None:
    """Recall rows of the 100 reasonings: read from the dentate replay file (same extractor, same rows)."""
    ids = json.loads(DEV_IDS.read_text(encoding="utf8"))["v5_reasonings_100"]
    want = {(i["suite"], i["sample_id"]) for i in ids}
    shard = _parse_shard(args.shard)
    path = replay_path("dentate", shard)
    if not path.exists():
        return
    have = {(r["suite"], r["sample_id"]) for r in _jl(path)}
    base = Path(args.runs_dir) if args.runs_dir else runs_dir()
    rows = [r for r in load_arm_rows(base, "dentate", dev_id_set()) if (r["suite"], r["sample_id"]) in want]
    rows = _select_rows(rows, args.limit_per_suite, shard)
    todo = [r for r in rows if (r["suite"], r["sample_id"]) not in have]
    if not todo:
        return
    with open(path, "a", encoding="utf8") as f:
        for r in todo:
            f.write(json.dumps(rp.run(r), ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------------- decide


def read_replay(arm: str, out_dir: Path | None = None) -> list[dict[str, Any]]:
    base_dir = out_dir if out_dir is not None else (EXP / "arv_decide")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for p in sorted(glob.glob(str(base_dir / f"replay_{arm}*.jsonl"))):
        for r in _jl(Path(p)):
            out[(r["suite"], r["sample_id"])] = r
    return sorted(out.values(), key=lambda r: (r["suite"], r["sample_id"]))


def read_labels(path: Path) -> dict[str, str] | None:
    return {r["claim_id"]: r["label"] for r in _jl(path)} if path.exists() else None


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_md(rep: dict[str, Any]) -> str:
    L = ["# ARV decisions (plan09 step 3.3), numbers only; the rules are applied by the orchestrator", ""]
    for arm in ("dentate", "hybrid_rag"):
        v = rep.get("e_v1", {}).get(arm)
        if not v:
            continue
        p = v["pooled"]
        L += [f"## E-V1 `{arm}` (+ARV)", "",
              f"n={p['n']} accuracy={pct(p['accuracy'])} certified={p['n_certified']} certified precision={pct(p['certified_precision'])} "
              f"coverage={pct(p['coverage'])} contradicted={p['n_contradicted']} contradicted precision={pct(p['contradicted_precision'])} "
              f"contradicted recall={pct(p['contradicted_recall'])}", "", f"verdict counts: {p['counts']}", "",
              f"checks: {json.dumps(v['checks'], ensure_ascii=False)}  all_checks_pass={v['all_checks_pass']}", "",
              "| suite | n | acc | cert | cert prec | coverage | contra | contra prec |", "|:--|--:|--:|--:|--:|--:|--:|--:|"]
        for s, m in v["per_suite"].items():
            L.append(f"| {s} | {m['n']} | {pct(m['accuracy'])} | {m['n_certified']} | {pct(m['certified_precision'])} | "
                     f"{pct(m['coverage'])} | {m['n_contradicted']} | {pct(m['contradicted_precision'])} |")
        L += ["", "state-natural units: " + json.dumps({k: [u["n_certified"], u["certified_precision"]]
                                                       for k, u in v["state_natural_units"].items()}), ""]
    L += ["## E-V1b", "", json.dumps(rep["e_v1b"], ensure_ascii=False, indent=1), "",
          "## V.5 recall (100 dev reasonings)", "", json.dumps(rep["v5"], ensure_ascii=False), "",
          "## E-V3", "", json.dumps(rep["e_v3"], ensure_ascii=False), "",
          "## E-N2", "", json.dumps(rep["e_n2"], ensure_ascii=False, indent=1), "",
          "## 4-bucket decomposition (proxy)", "", json.dumps(rep["four_bucket"], ensure_ascii=False, indent=1), ""]
    return "\n".join(L)


def render_test_md(rep: dict[str, Any]) -> str:
    L = [
        "# ARV test-split report (plan09 step 4.2, report-only (G16))",
        "",
        f"Verdict: **{rep['verdict_label']}** | V.2b NLI adopted: {rep['v2b_nli_adopted']} (GLiNER-only) | LME scoring: {rep['lme_scoring']}",
        "",
    ]
    if rep.get("skipped_arms"):
        L += ["## Skipped arms", "", json.dumps(rep["skipped_arms"], ensure_ascii=False), ""]
    for arm in rep.get("arms", []):
        v = rep.get("e_v1", {}).get(arm)
        if not v:
            continue
        p = v["pooled"]
        L += [
            f"## E-V1 `{arm}` (+ARV, report-only (G16))",
            "",
            f"n={p['n']} accuracy={pct(p['accuracy'])} certified={p['n_certified']} certified precision={pct(p['certified_precision'])} "
            f"coverage={pct(p['coverage'])} contradicted={p['n_contradicted']} contradicted precision={pct(p['contradicted_precision'])} "
            f"contradicted recall={pct(p['contradicted_recall'])}",
            "",
            f"verdict counts: {p['counts']}",
            "",
            "| suite | n | acc | cert | cert prec | coverage | contra | contra prec |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for s, m in v["per_suite"].items():
            L.append(
                f"| {s} | {m['n']} | {pct(m['accuracy'])} | {m['n_certified']} | {pct(m['certified_precision'])} | "
                f"{pct(m['coverage'])} | {m['n_contradicted']} | {pct(m['contradicted_precision'])} |"
            )
        L += ["", "state-natural units: " + json.dumps({k: [u["n_certified"], u["certified_precision"]]
                                                       for k, u in v["state_natural_units"].items()}), ""]
        L += [f"### E-N2 `{arm}` (report-only (G16))", "", json.dumps(rep["e_n2"][arm], ensure_ascii=False, indent=1), ""]
        L += [f"### 4-bucket decomposition `{arm}` (proxy)", "", json.dumps(rep["four_bucket"][arm], ensure_ascii=False, indent=1), ""]
    s7 = rep.get("plan08_s7_test") or {}
    L += ["## plan08 S7 test, reported measurement", ""]
    L.append(f"run_dirs: {json.dumps(s7.get('run_dirs', []), ensure_ascii=False)}")
    if s7.get("available"):
        p = s7["e_v1"]["pooled"]
        L += [
            "",
            f"n={p['n']} accuracy={pct(p['accuracy'])} certified={p['n_certified']} certified precision={pct(p['certified_precision'])} "
            f"coverage={pct(p['coverage'])} contradicted={p['n_contradicted']} contradicted precision={pct(p['contradicted_precision'])}",
            "",
            json.dumps(s7["e_n2"], ensure_ascii=False, indent=1),
            "",
            json.dumps(s7["four_bucket"], ensure_ascii=False, indent=1),
        ]
    else:
        L += ["", s7.get("note", "not available")]
    L.append("")
    return "\n".join(L)


def do_decide_test(args: argparse.Namespace) -> None:
    out_dir = _test_out_dir(args)
    ids_path = Path(args.ids) if getattr(args, "ids", None) else DEFAULT_TEST_IDS
    lme_labels = Path(args.lme_judge_labels) if getattr(args, "lme_judge_labels", None) else None
    arms = _resolve_arms(args)
    run_tag_prefix = getattr(args, "run_tag_prefix", "t42_")
    base = Path(args.runs_dir) if getattr(args, "runs_dir", None) else None
    if base is None:
        try:
            base = runs_dir()
        except FileNotFoundError:
            base = None

    replayed: dict[str, list[dict[str, Any]]] = {}
    skipped_arms: dict[str, str] = {}
    arm_runs: dict[str, dict[str, str]] = {}
    for arm in arms:
        rows = read_replay(arm, out_dir=out_dir)
        if not rows:
            skipped_arms[arm] = "no_replay_rows"
            continue
        replayed[arm] = rows
        if base is not None:
            arm_runs[arm] = {g: d.name for g, d in find_test_runs(base, arm, run_tag_prefix=run_tag_prefix).items()}

    s7_dirs = discover_plan08_s7_run_dirs(base, getattr(args, "plan08_s7_run_dirs", None)) if base is not None else discover_plan08_s7_run_dirs(ROOT / "output" / "benchmark_runs", getattr(args, "plan08_s7_run_dirs", None))
    s7_rows = read_replay("plan08_s7", out_dir=out_dir)
    s7_used = [d.name for d in s7_dirs] if s7_dirs else sorted({str(r.get("run")) for r in s7_rows if r.get("run")})
    if s7_rows:
        s7_section: dict[str, Any] = {
            "label": "plan08 S7 test, reported measurement (report-only (G16))",
            "available": True,
            "run_dirs": s7_used,
            "n": len(s7_rows),
            "e_v1": e_v1(s7_rows),
            "e_n2": e_n2(s7_rows),
            "four_bucket": four_bucket(s7_rows),
        }
    else:
        s7_section = {
            "label": "plan08 S7 test, reported measurement (report-only (G16))",
            "available": False,
            "run_dirs": s7_used,
            "note": "no plan08 S7 test replay rows found",
        }

    rep: dict[str, Any] = {
        "split": "test",
        "mode": "report-only (G16)",
        "verdict_label": "report-only (G16)",
        "v2b_nli_adopted": False,
        "ids_path": str(ids_path),
        "run_tag_prefix": run_tag_prefix,
        "lme_scoring": "judge" if (lme_labels is not None and lme_labels.exists()) else "EM (judge labels absent)",
        "arms": list(replayed),
        "arm_runs": arm_runs,
        "skipped_arms": skipped_arms,
        "e_v1": {arm: e_v1(rs) for arm, rs in replayed.items()},
        "e_n2": {arm: e_n2(rs) for arm, rs in replayed.items()},
        "four_bucket": {arm: four_bucket(rs) for arm, rs in replayed.items()},
        "errors": {arm: sum(1 for r in rs if r.get("error")) for arm, rs in replayed.items()},
        "plan08_s7_test": s7_section,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "arv_decide_test.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf8")
    (out_dir / "arv_decide_test.md").write_text(render_test_md(rep), encoding="utf8")
    print(render_test_md(rep)[:4000])


def do_decide(args: argparse.Namespace) -> None:
    if getattr(args, "split", "dev") == "test":
        do_decide_test(args)
        return
    d = EXP / "arv_decide"
    rep: dict[str, Any] = {"seed": SEED, "e_v1": {}}
    den = read_replay("dentate")
    hyb = read_replay("hybrid_rag")
    if not den:
        raise SystemExit("no dentate replay rows: run --phase replay first")
    rep["e_v1"]["dentate"] = e_v1(den)
    if hyb:
        rep["e_v1"]["hybrid_rag"] = e_v1(hyb)
    nli_on = any(r.get("verdict_nli") for r in den)
    rep["e_v1b"] = e_v1b(den, nli_on)
    ids = json.loads(DEV_IDS.read_text(encoding="utf8"))["v5_reasonings_100"]
    want = {(i["suite"], i["sample_id"]) for i in ids}
    rep["v5"] = v5_recall([r for r in den if (r["suite"], r["sample_id"]) in want and not r.get("error")])
    if getattr(args, "frozen_claims", False):
        # E-V3 re-run (auditor C5): the SAME 300 claims and ARV verdicts as the first run; nothing is re-sampled or overwritten.
        claims = _jl(EXP / "judge_claims_300.jsonl")
        labels_path = Path(args.labels) if getattr(args, "labels", None) else EXP / "judge_claims_300_labels.jsonl"
        d = Path(args.out_dir) if getattr(args, "out_dir", None) else d
    else:
        claims = sample_claims([r for r in den if not r.get("error")])
        (EXP / "judge_claims_300.jsonl").write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in claims), encoding="utf8")
        blind = [{k: v for k, v in c.items() if k not in ("arv_verdict", "arv_reason")} for c in claims]
        (EXP / "judge_claims_300_blind.jsonl").write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in blind), encoding="utf8")
        labels_path = Path(args.labels) if getattr(args, "labels", None) else EXP / "judge_claims_300_labels.jsonl"
    rep["e_v3"] = e_v3(claims, read_labels(labels_path))
    rep["e_v3"]["strata"] = dict(collections.Counter(c["arv_verdict"] for c in claims))
    rep["e_n2"] = e_n2(den)
    rep["four_bucket"] = four_bucket(den)
    rep["errors"] = {a: sum(1 for r in rs if r.get("error")) for a, rs in (("dentate", den), ("hybrid_rag", hyb))}
    d.mkdir(parents=True, exist_ok=True)
    (d / "arv_decide.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf8")
    (d / "arv_decide.md").write_text(render_md(rep), encoding="utf8")
    print(render_md(rep)[:4000])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("replay", "decide", "all"), default="all")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--stores-dir", default=None)
    ap.add_argument("--extractor-id", default="gliner_relex_v9_0")
    ap.add_argument("--run-tag-prefix", default="t42_")
    ap.add_argument("--ids", default=None, help="test split ids json (default data/splits/plan08_main_ids_lfm3.json in --split test)")
    ap.add_argument("--lme-judge-labels", default=None, help="LongMemEval judge labels jsonl (s31_judge rows.jsonl format); absent -> EM")
    ap.add_argument("--plan08-s7-run-dirs", nargs="*", default=None, help="plan08 S7 test run dirs (default glob run_*s7*)")
    ap.add_argument("--no-plan08-s7", action="store_true", help="test replay: skip the plan08 S7 outputs (use for extra Reader blocks, step 4.6)")
    ap.add_argument("--shard", default=None, help="i/n: replay every n-th row starting at i (one process per shard)")
    ap.add_argument("--limit-per-suite", type=int, default=0)
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--labels", default=None, help="E-V3 judge labels file (default judge_claims_300_labels.jsonl)")
    ap.add_argument("--frozen-claims", action="store_true", help="E-V3 re-run: reuse judge_claims_300.jsonl, write to --out-dir")
    ap.add_argument("--out-dir", default=None, help="output directory for arv_decide.{json,md} or arv_decide_test.{json,md}")
    args = ap.parse_args(argv)
    if args.phase in ("replay", "all"):
        do_replay(args)
    if args.phase in ("decide", "all"):
        do_decide(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
