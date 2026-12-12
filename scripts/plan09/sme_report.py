"""plan09 step 3.7 (E-S7 dev report): StructMemEval dev, every equal-budget arm, per category. Measurement only (G22), CPU only.

Reads the newest ``output/benchmark_runs/run_*_<prefix><arm>/sample_traces.jsonl`` per arm (default prefix ``sme_``),
scores come from the rows' ``scores_all`` (em, contains, settlement_set_match for ledgers; produced by score_structmemeval).
Per suite and arm: n, mean em, mean contains (95 % percentile CI from a CASE-clustered bootstrap: a case is every sample id
up to ``#``; 2000 resamples, seed 20261123), and the paired difference Dentate - arm with the same bootstrap.
Writes ``E-S7_dev.json`` and ``E-S7_dev.md`` (no timestamps, no absolute paths: G34/G37).

    python scripts/plan09/sme_report.py [--prefix sme_] [--out output/v9_runs/EXP-53/reports]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("dentate", "hybrid_rag", "base_llm_window", "dense_rag", "llm_modulo_tools")
SUITES = ("structmemeval_state", "structmemeval_ledger", "structmemeval_tree")
METRICS = ("em", "contains", "judge")
SEED = 20261123
JUDGE: dict[str, float] = {}
N_BOOT = 2000


def load_judge() -> dict[str, float]:
    f = ROOT / "output" / "v9_runs" / "EXP-53" / "judge_sme" / "labels.jsonl"
    if not f.exists():
        return {}
    return {j["item_id"]: 1.0 if j["label"] == "CORRECT" else 0.0 for j in map(json.loads, filter(str.strip, f.read_text(encoding="utf-8").splitlines()))}


def load_arm(prefix: str, arm: str) -> dict[str, dict]:
    dirs = sorted(glob.glob(str(ROOT / "output" / "benchmark_runs" / f"run_*_{prefix}{arm}")))
    if not dirs:
        return {}
    out: dict[str, dict] = {}
    for line in open(Path(dirs[-1]) / "sample_traces.jsonl", encoding="utf-8"):
        r = json.loads(line)
        iid = "sme_%s_%s" % (r["sample_id"], hashlib.sha1(str(r["prediction"]).encode("utf8")).hexdigest()[:8])
        out[r["sample_id"]] = {"suite": r["suite"], **{k: float(v) for k, v in r["scores_all"].items()}}
        if iid in JUDGE:
            out[r["sample_id"]]["judge"] = JUDGE[iid]
    return out


def case_of(sample_id: str) -> str:
    return sample_id.split("#", 1)[0]


def boot_ci(values_by_case: dict[str, list[float]], rng: random.Random) -> tuple[float, float, float]:
    cases = sorted(values_by_case)
    flat = [x for c in cases for x in values_by_case[c]]
    mean = sum(flat) / len(flat) if flat else float("nan")
    if not flat:
        return mean, float("nan"), float("nan")
    means = []
    for _ in range(N_BOOT):
        pick = [values_by_case[cases[rng.randrange(len(cases))]] for _ in cases]
        tot = sum(sum(v) for v in pick)
        cnt = sum(len(v) for v in pick)
        means.append(tot / cnt)
    means.sort()
    return mean, means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="sme_")
    ap.add_argument("--out", default=str(ROOT / "output" / "v9_runs" / "EXP-53" / "reports"))
    a = ap.parse_args()
    JUDGE.update(load_judge())
    data = {arm: load_arm(a.prefix, arm) for arm in ARMS}
    report: dict = {"seed": SEED, "n_boot": N_BOOT, "arms": [x for x in ARMS if data[x]], "suites": {}}
    for suite in SUITES:
        ids = sorted(i for i, r in data["dentate"].items() if r["suite"] == suite)
        entry: dict = {"n": len(ids), "n_cases": len({case_of(i) for i in ids}), "arms": {}}
        for arm in ARMS:
            if not data[arm]:
                continue
            ids_a = [i for i in ids if i in data[arm]]
            row: dict = {"n": len(ids_a)}
            for m in tuple(x for x in METRICS if x != "judge" or JUDGE) + (("settlement_set_match",) if suite.endswith("ledger") else ()):
                rng = random.Random(SEED)
                by_case: dict[str, list[float]] = {}
                for i in ids_a:
                    by_case.setdefault(case_of(i), []).append(data[arm][i][m])
                mean, lo, hi = boot_ci(by_case, rng)
                row[m] = {"mean": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)]}
                if arm != "dentate":
                    rng = random.Random(SEED)
                    diff: dict[str, list[float]] = {}
                    for i in ids_a:
                        diff.setdefault(case_of(i), []).append(data["dentate"][i][m] - data[arm][i][m])
                    dm, dlo, dhi = boot_ci(diff, rng)
                    row[m]["dentate_minus_arm"] = {"mean": round(dm, 4), "ci": [round(dlo, 4), round(dhi, 4)]}
            entry["arms"][arm] = row
        report["suites"][suite] = entry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "E-S7_dev.json").write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    lines = ["# E-S7 StructMemEval dev report (measurement only, G22)", "",
             "Dev cases only (case-level split, G16); equal budget B = 4096; R_dev / S_dev; same config as step 3.0. "
             "judge = G24 judge (gemini-4-hydrogen-low) correctness against the reference answers (primary metric: em/contains cannot match the long reference sentences). CIs: case-clustered bootstrap (2000 resamples, seed 20261123). em = normalised exact match, contains = reference span in the prediction.",
             "oracle_evidence: not applicable (StructMemEval rows carry no supporting facts); hipporag2: not run (no OpenIE cache for these contexts under require_cache).", ""]
    for suite, e in report["suites"].items():
        lines += [f"## {suite} (n = {e['n']}, cases = {e['n_cases']})", "",
                  "| arm | judge | em | contains | Dentate - arm (judge) |", "|---|---|---|---|---|"]
        for arm, r in e["arms"].items():
            def f(m):
                x = r[m]
                return f"{100 * x['mean']:.1f} [{100 * x['ci'][0]:.1f}, {100 * x['ci'][1]:.1f}]"
            def d(m):
                x = r[m].get("dentate_minus_arm")
                return "-" if not x else f"{100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"
            lines.append(f"| {arm} | {f('judge')} | {f('em')} | {f('contains')} | {d('judge')} |")
        if suite.endswith("ledger"):
            lines += ["", "settlement_set_match: " + "; ".join(f"{arm} {100 * r['settlement_set_match']['mean']:.1f}" for arm, r in e["arms"].items())]
        lines.append("")
    (out / "E-S7_dev.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
