"""Paper 1b: the dev 2x2 {render-matched, interval mechanism} x {modules on, modules off}, post hoc.

    python -m scripts.paper.decomp_2x2

Cells (Qwen3.5-2B, dev split, B = 4,096, same Reader / server / rows):
  D_on  dentate, all modules on        plan09 step 3.8   run_20261124_233753_cal_dentate
  R_on  render-matched, modules on     plan09 S.8        run_20261127_192418_smoke_s89_esr_render_matched
  D_off dentate, all modules off       EXP-72 (post hoc) *p1b_core_dentate
  R_off render-matched, modules off    EXP-72 (post hoc) *p1b_core_esr_render_matched
  H     hybrid retrieval               plan09 step 3.8   run_20261125_012215_cal_hybrid_rag
  F_on  binary flag, modules on        plan09 S.8        run_20261127_192804_smoke_s89_binary_flag
Paired by sample_id on the rows all cells share. Contrasts with a paired bootstrap (2,000 resamples over rows, seed
20261123), per suite and pooled; a two-factor Shapley split of D_on - H into render (R_off - H), mechanism and modules.
Writes paper/decomp_2x2.{json,md} and raw.p1b_2x2 in output/v9_runs/paper_claims.json.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# EXP-74: fixed-id stores via the merged runs (scripts/paper/fx_merge.py); --published reads the original traces
_MAIN = Path(os.environ.get("DENTATE_MAIN") or Path(__file__).resolve().parents[2])
RUNS = (_MAIN / "output" / "benchmark_runs") if "--published" in sys.argv else (_MAIN / "data" / "exp74_merged_runs")
OUT = ROOT / "paper"
CLAIMS = ROOT / "output" / "v9_runs" / "paper_claims.json"
SEED, N_BOOT = 20261123, 2000

CELLS = {
    "D_on": "run_20261124_233753_cal_dentate",
    "R_on": "run_20261127_192418_smoke_s89_esr_render_matched",
    "D_off": "run_20261203_172538_smoke_p1b_core_dentate",
    "R_off": "run_20261203_172704_smoke_p1b_core_esr_render_matched",
    "H": "run_20261125_012215_cal_hybrid_rag",
    "F_on": "run_20261127_192804_smoke_s89_binary_flag",
}
BABILONG = ["babilong_qa1", "babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16"]
GROUPS = {"babilong": BABILONG, "state_synthetic": BABILONG + ["ruler_vt"]}
SUITES = BABILONG + ["ruler_vt"]


def load(run: str) -> dict[tuple[str, str], float]:
    p = RUNS / run / "sample_traces.jsonl"
    out = {}
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[(r["suite"], r["sample_id"])] = float(r.get("score") or 0.0)
    return out


def boot(diffs: list[float]) -> dict:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    rng = random.Random(SEED)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    r1 = lambda x: round(100 * x, 1)  # noqa: E731
    return {"n": n, "mean_pp": r1(sum(diffs) / n), "ci_low_pp": r1(ms[int(0.025 * N_BOOT)]),
            "ci_high_pp": r1(ms[int(0.975 * N_BOOT) - 1])}


def main() -> None:
    sc = {c: load(r) for c, r in CELLS.items()}
    keys = sorted(set.intersection(*(set(v) for v in sc.values())))
    keys = [k for k in keys if k[0] in SUITES]

    def acc(c, ks):
        return round(100 * sum(sc[c][k] for k in ks) / len(ks), 1) if ks else None

    contrasts = {
        "render_term": lambda k: sc["R_off"][k] - sc["H"][k],
        "mechanism_modules_off": lambda k: sc["D_off"][k] - sc["R_off"][k],
        "mechanism_modules_on": lambda k: sc["D_on"][k] - sc["R_on"][k],
        "modules_on_dentate": lambda k: sc["D_on"][k] - sc["D_off"][k],
        "modules_on_render": lambda k: sc["R_on"][k] - sc["R_off"][k],
        "interaction": lambda k: (sc["D_on"][k] - sc["R_on"][k]) - (sc["D_off"][k] - sc["R_off"][k]),
        "shapley_mechanism": lambda k: 0.5 * ((sc["D_off"][k] - sc["R_off"][k]) + (sc["D_on"][k] - sc["R_on"][k])),
        "shapley_modules": lambda k: 0.5 * ((sc["R_on"][k] - sc["R_off"][k]) + (sc["D_on"][k] - sc["D_off"][k])),
        "total_dentate_minus_hybrid": lambda k: sc["D_on"][k] - sc["H"][k],
        "interval_minus_flag_modules_on": lambda k: sc["D_on"][k] - sc["F_on"][k],
    }
    res = {"cells": CELLS, "seed": SEED, "n_boot": N_BOOT, "groups": {}, "suites": {}}
    for name, suites in list(GROUPS.items()) + [(s, [s]) for s in SUITES]:
        ks = [k for k in keys if k[0] in suites]
        block = {"n": len(ks), "acc": {c: acc(c, ks) for c in sc},
                 "contrasts": {cn: boot([f(k) for k in ks]) for cn, f in contrasts.items()}}
        (res["groups"] if name in GROUPS else res["suites"])[name] = block

    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    data["raw"]["p1b_2x2"] = {"groups": res["groups"], "suites": res["suites"]}
    CLAIMS.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def ci(x):
        return "–" if x["mean_pp"] is None else f"{x['mean_pp']:+.1f} [{x['ci_low_pp']:+.1f}, {x['ci_high_pp']:+.1f}]"

    lines = ["# Dev 2x2: render-matched / interval mechanism x modules on / off (paper 1b, post hoc)", "",
             "Generated by `python -m scripts.paper.decomp_2x2`. Qwen3.5-2B, dev, paired rows; pp, 95 % bootstrap CI.",
             "", "## Accuracy (%)", "", "| rows | n | H | R_off | D_off | R_on | D_on | F_on |",
             "| :-- | --: | --: | --: | --: | --: | --: | --: |"]
    allb = list(res["groups"].items()) + list(res["suites"].items())
    for name, b in allb:
        a = b["acc"]
        lines.append(f"| {name} | {b['n']} | {a['H']} | {a['R_off']} | {a['D_off']} | {a['R_on']} | {a['D_on']} | {a['F_on']} |")
    lines += ["", "## Contrasts (pp)", "",
              "| rows | " + " | ".join(contrasts) + " |", "| :-- |" + " --: |" * len(contrasts)]
    for name, b in allb:
        lines.append(f"| {name} | " + " | ".join(ci(b["contrasts"][c]) for c in contrasts) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decomp_2x2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "decomp_2x2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
