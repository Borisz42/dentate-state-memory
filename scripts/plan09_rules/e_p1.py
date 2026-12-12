"""E-P1 -- row groups (plans/plan09/rules.md, table "Row groups and Reader", row E-P1).

Verbatim rule text:
    Written 2026-11-22, after the plan08 S7 results were seen (stated in the paper). Headline groups as in
    "Definitions". On state groups: Dentate - best baseline with paired 95 % CI. On controls: non-inferiority,
    lower 95 % CI bound of Dentate - best baseline >= -3 pp per row (-2 pp pooled). The plan08 seven-row macros are
    reported in the supplement for every block.

Spec::

    {"records": [{"row", "id", "dentate", "baselines": {"<arm>": score, ...}   # or "best_baseline": score
                  [, "prompt_b", "prompt_baselines": {"<arm>": prompt}]}],
     "groups": {"state_synthetic": [rows], "state_natural": [rows], "controls": [rows]},   # optional, README defaults
     "config_hashes": {...}}

The best baseline is chosen per row as the arm with the highest mean score on that row (ties: arm name). State
groups are reported (CI, no threshold); the verdict is decided by the control clauses.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plan09_rules import common, stats  # noqa: E402

RULE = "E-P1"
DEFAULT_GROUPS = {
    "state_synthetic": ["babilong_qa1-3_15-16", "ruler_vt"],
    "state_natural": ["longmemeval_ku_tr", "structmemeval"],
    "controls": ["ruler_niah_mk3", "musique", "2wiki", "hotpotqa", "longmemeval_other"],
}
PER_ROW_MARGIN_PP = -3.0
POOLED_MARGIN_PP = -2.0


def best_baseline_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Return records ``{row, id, a, b, prompt_a, prompt_b}`` with ``a`` = best baseline of the row."""
    sums: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        for arm, v in (r.get("baselines") or {}).items():
            sums[str(r["row"])][arm].append(float(v))
    best: dict[str, str] = {
        row: sorted(arms, key=lambda a: (-sum(arms[a]) / len(arms[a]), a))[0] for row, arms in sums.items()
    }
    out = []
    for r in records:
        row = str(r["row"])
        if r.get("baselines"):
            arm = best[row]
            a, pa = float(r["baselines"][arm]), (r.get("prompt_baselines") or {}).get(arm)
        else:
            a, pa = float(r["best_baseline"]), r.get("prompt_a")
        out.append(
            {
                "row": row,
                "id": r.get("id"),
                "a": a,
                "b": float(r["dentate"]),
                "prompt_a": pa,
                "prompt_b": r.get("prompt_b"),
            }
        )
    return out, best


def evaluate(spec: dict[str, Any]) -> dict[str, Any]:
    common.need(spec, "records")
    groups = spec.get("groups") or DEFAULT_GROUPS
    recs, best = best_baseline_records(spec["records"])
    clauses: dict[str, dict[str, Any]] = {}
    details: dict[str, Any] = {"best_baseline_per_row": best}
    for gname in ("state_synthetic", "state_natural"):
        diffs, counts = stats.row_diffs(recs, True, groups.get(gname, []))
        r = stats.pooled_vs_per_row(diffs)
        details[gname] = {
            "pooled": common.ci_pp(r["pooled"]),
            "rows": {k: common.ci_pp(v) for k, v in r["rows"].items()},
            "counts": counts,
        }
        clauses[f"{gname}_reported"] = common.clause(
            stats.pp(r["pooled"]["mean"]), None, None, deciding=False, ci=common.ci_pp(r["pooled"])
        )
    crow = groups.get("controls", [])
    diffs, counts = stats.row_diffs(recs, True, crow)
    r = stats.pooled_vs_per_row(diffs)
    details["controls"] = {
        "pooled": common.ci_pp(r["pooled"]),
        "rows": {k: common.ci_pp(v) for k, v in r["rows"].items()},
        "counts": counts,
    }
    for row, ci in sorted(r["rows"].items()):
        lo = stats.pp(ci["ci_low"])
        clauses[f"controls_row_ni[{row}]"] = common.clause(
            lo, PER_ROW_MARGIN_PP, stats.non_inferior(lo, PER_ROW_MARGIN_PP)
        )
    missing = sorted(set(crow) - set(r["rows"]))
    clauses["controls_rows_present"] = common.clause(missing, [], not missing)
    lo = stats.pp(r["pooled"]["ci_low"])
    clauses["controls_pooled_ni"] = common.clause(lo, POOLED_MARGIN_PP, stats.non_inferior(lo, POOLED_MARGIN_PP))
    details["g44b_zeroed_with_negative_raw_diff"] = sum(
        c["zeroed_negative"]
        for g in ("state_synthetic", "state_natural", "controls")
        for c in details[g]["counts"].values()
    )
    return common.build_verdict(RULE, spec, clauses, details)


def main(argv=None) -> int:
    return common.main_for(RULE, evaluate, argv)


if __name__ == "__main__":
    raise SystemExit(main())
