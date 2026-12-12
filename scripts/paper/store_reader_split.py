"""Paper 1b: store x Reader error split from existing traces (CPU, post hoc).

    python -m scripts.paper.store_reader_split

For every row of the state-view arms (dentate, esr_render_matched) on the plan09 test runs, classify the state view as
  correct  - it asserts the gold value and no other value,
  mixed    - it asserts the gold value among other values (render-matched lists every told value as current),
  wrong    - it asserts values, none of them gold,
  absent   - it asserts nothing,
and cross that with the answer (right = score >= 0.5). Reports, per Reader, arm and suite:
  coverage   = P(view asserts something),
  precision  = P(view correct | asserted),
  compliance = P(answer right | view correct),
  override   = P(answer right | view wrong),
with Wilson 95 % intervals. stream1_asserted_values is the store's derived value; only the dentate arm shows it
to the Reader (render-matched and binary-flag list raw facts), so for those arms the class means "the store held the
correct value", and their rows on store-correct cases are the counterfactual "same store, value not stated". Exact string matching is used on BABILong and RULER; LongMemEval values need a judge, so
there only coverage x answer is reported. Writes paper/store_reader_split.{json,md}.
"""

from __future__ import annotations

import json
import os
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path(os.environ.get("DENTATE_MAIN") or Path(__file__).resolve().parents[2])  # data lives in the main checkout
# EXP-74: the paper reports the fixed-id stores: the merged runs (published traces, BABILong rows of the store-reading
# arms replaced by the fx_ reruns; scripts/paper/fx_merge.py). --published reads the original traces.
RUNS = (MAIN / "output" / "benchmark_runs") if "--published" in sys.argv else (MAIN / "data" / "exp74_merged_runs")
OUT = ROOT / "paper"

# (reader, arm, row group) -> run directory: plan09 test runs behind the paper's tables (T4.2 / T4.6)
RUN_DIRS = {
    ("qwen3.5-2b", "dentate", "syn"): "run_20261129_221450_t42_syn_dentate",
    ("qwen3.5-2b", "esr_render_matched", "syn"): "run_20261129_235506_t42_syn_esr_render_matched",
    ("qwen3.5-2b", "binary_flag", "syn"): "run_20261130_000903_t42_syn_binary_flag",
    ("qwen3.5-4b", "dentate", "syn"): "run_20261130_200510_t46_qwen3.5-4b_syn_dentate",
    ("lfm3-1.7b", "dentate", "syn"): "run_20261201_012400_t46_lfm3-1.7b_syn_dentate",
    ("qwen3.5-2b", "dentate", "lme"): "run_20261130_073954_t42_lme_dentate",
    ("qwen3.5-2b", "esr_render_matched", "lme"): "run_20261130_085236_t42_lme_esr_render_matched",
    ("qwen3.5-4b", "dentate", "lme"): "run_20261201_005753_t46_qwen3.5-4b_lme_dentate",
    ("lfm3-1.7b", "dentate", "lme"): "run_20261201_032910_t46_lfm3-1.7b_lme_dentate",
}
STATE_SUITES = {"babilong_qa1", "babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16"}
# RULER VT is left out: its trace keeps only the first gold variable, so view precision cannot be scored.


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _tokens(values: list) -> set[str]:
    out = set()
    for v in values:
        for part in re.split(r"[,;]| and ", str(v)):
            if _norm(part):
                out.add(_norm(part))
    return out


def view_class(row: dict) -> str:
    asserted = row.get("stream1_asserted_values") or []
    if not asserted:
        return "absent"
    gt = row["ground_truth"]
    gold = _tokens(gt if isinstance(gt, list) else [gt])
    got = _tokens(asserted)
    if not gold <= got:
        return "wrong"
    return "correct" if got == gold else "mixed"


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "p": (k / n) if n else None, "ci95": wilson(k, n)}


def summarise(rows: list[dict], exact: bool) -> dict:
    cells = defaultdict(lambda: [0, 0])  # view class -> [right, total]
    for r in rows:
        c = view_class(r) if exact else ("asserted" if r.get("stream1_asserted_values") else "absent")
        cells[c][1] += 1
        cells[c][0] += int((r.get("score") or 0) >= 0.5)
    n = len(rows)
    out = {"n": n, "accuracy": _rate(sum(v[0] for v in cells.values()), n),
           "cells": {c: {"right": v[0], "total": v[1]} for c, v in sorted(cells.items())}}
    asserted = n - cells["absent"][1]
    out["coverage"] = _rate(asserted, n)
    if exact:
        out["precision"] = _rate(cells["correct"][1], asserted)
        out["compliance"] = _rate(*cells["correct"])
        out["override"] = _rate(*cells["wrong"])
        out["mixed_right"] = _rate(*cells["mixed"])
    else:
        out["right_given_asserted"] = _rate(cells["asserted"][0], cells["asserted"][1])
    out["right_given_absent"] = _rate(*cells["absent"])
    return out


SHORT = {"qwen3.5-2b": "q2b", "qwen3.5-4b": "q4b", "lfm3-1.7b": "lfm3"}
CLAIMS = ROOT / "output" / "v9_runs" / "paper_claims.json"


def export_claims(res: dict) -> None:
    """Percent cells for the claim checker: raw.p1b_split.<reader>_<arm>_<group>.<measure>.{pct,k,n}."""
    cells = {}
    for key, v in res.items():
        reader, arm, group = key.split("|")
        s = v["pooled_babilong"] if group == "syn" else v["pooled"]
        out = {}
        for m, x in s.items():
            if isinstance(x, dict) and "k" in x:
                out[m] = {"k": x["k"], "n": x["n"],
                          "pct": None if x["p"] is None else round(100 * x["p"], 1)}
        cells[f"{SHORT[reader]}_{arm}_{group}"] = out
    cells["paired"] = paired()
    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    data["raw"]["p1b_split"] = cells
    CLAIMS.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


PAIRED_CONTROLS = {
    "esr_render_matched": "run_20261129_235506_t42_syn_esr_render_matched",
    "binary_flag": "run_20261130_000903_t42_syn_binary_flag",
    "hybrid_rag": "run_20261129_223327_t42_syn_hybrid_rag",
}


def paired() -> dict:
    """Qwen3.5-2B test, BABILong: on the rows where the DENTATE arm's store value is correct, accuracy of each arm on
    the same rows (paired by sample_id), and how many of those values came from a module (P8C fired or RB2 scoped)."""
    def load(run, full=False):
        name = "sample_traces_full.jsonl" if full else "sample_traces.jsonl"
        out = {}
        for x in (RUNS / run / name).read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                if r.get("suite") in STATE_SUITES:
                    out[r["sample_id"]] = r
        return out

    drun = RUN_DIRS[("qwen3.5-2b", "dentate", "syn")]
    D, F = load(drun), load(drun, full=True)
    keys = sorted(k for k, r in D.items() if view_class(r) == "correct")
    mod = 0
    for k in keys:
        lv = (F.get(k, {}).get("metadata") or {}).get("levers") or {}
        if (lv.get("P8C") or {}).get("fired") or (lv.get("RB2") or {}).get("kind") not in (None, "", "current"):
            mod += 1
    out = {"n_store_correct": len(keys), "module_supplied": _rate(mod, len(keys)),
           "dentate": _rate(sum((D[k].get("score") or 0) >= 0.5 for k in keys), len(keys))}
    for arm, run in PAIRED_CONTROLS.items():
        R = load(run)
        ks = [k for k in keys if k in R]
        out[arm] = _rate(sum((R[k].get("score") or 0) >= 0.5 for k in ks), len(ks))
    for m, x in out.items():
        if isinstance(x, dict) and "k" in x:
            x["pct"] = None if x["p"] is None else round(100 * x["p"], 1)
    return out


def main() -> None:
    res = {}
    for (reader, arm, group), d in RUN_DIRS.items():
        p = RUNS / d / "sample_traces.jsonl"
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            continue
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        key = f"{reader}|{arm}|{group}"
        if group == "syn":
            rows = [r for r in rows if r["suite"] in STATE_SUITES]
            res[key] = {"run": d, "pooled_babilong": summarise(rows, True),
                        "by_suite": {s: summarise([r for r in rows if r["suite"] == s], True)
                                     for s in sorted({r["suite"] for r in rows})}}
        else:
            res[key] = {"run": d, "pooled": summarise(rows, False)}

    def f(x: dict | None) -> str:
        if not x or x.get("p") is None:
            return "–"
        lo, hi = x["ci95"]
        return f"{100 * x['p']:.1f} ({x['k']}/{x['n']}) [{100 * lo:.0f}, {100 * hi:.0f}]"

    lines = ["# Store x Reader split (paper 1b, post hoc, plan09 test traces)", "",
             "Generated by `python -m scripts.paper.store_reader_split`. Percent (k/n) [Wilson 95 %].", "",
             "## BABILong state rows (qa1-3, qa15-16), exact match", "",
             "Store = derived value in the trace. Only the dentate arm states it to the Reader; for the control arms the "
             "compliance column is accuracy on rows where the store was right but the value was not stated.", "",
             "| Reader | arm | suite | n | acc | store coverage | store precision | right given store correct "
             "| right given store wrong | right given mixed | right given absent |",
             "| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for key, v in res.items():
        reader, arm, group = key.split("|")
        if group != "syn":
            continue
        for suite, s in [("BABILong pooled", v["pooled_babilong"])] + list(v["by_suite"].items()):
            lines.append(f"| {reader} | {arm} | {suite} | {s['n']} | {f(s['accuracy'])} | {f(s['coverage'])} | "
                         f"{f(s['precision'])} | {f(s['compliance'])} | {f(s['override'])} | "
                         f"{f(s['mixed_right'])} | {f(s['right_given_absent'])} |")
    lines += ["", "## LongMemEval_S (view correctness needs a judge: coverage x answer only)", "",
              "| Reader | arm | n | acc | coverage | right given asserted | right given absent |",
              "| :-- | :-- | --: | --: | --: | --: | --: |"]
    for key, v in res.items():
        reader, arm, group = key.split("|")
        if group == "lme":
            s = v["pooled"]
            lines.append(f"| {reader} | {arm} | {s['n']} | {f(s['accuracy'])} | {f(s['coverage'])} | "
                         f"{f(s['right_given_asserted'])} | {f(s['right_given_absent'])} |")
    export_claims(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "store_reader_split.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "store_reader_split.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
