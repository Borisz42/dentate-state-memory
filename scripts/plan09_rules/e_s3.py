"""E-S3 -- S.3 CV (plans/plan09/rules.md, "Publication strength", row E-S3).

Verbatim rule text:
    On all R1-R4 dev + LongMemEval_S dev: (i) authority precision (share of authority-marked Stream 1 values equal
    to the gold-consistent value, plan08 A.5 T2 protocol) rises; (ii) pooled accuracy non-inferior (lower bound of
    the paired 95 % CI >= -0.5 pp); (iii) qa1 + qa2 + qa3 accuracy drops <= 2 pp (E21a changed-prompt clause).
    Adopt if all three hold. Render variant: (b) "uncertified omitted" is chosen unless (a) beats (b) on the state
    rows with a paired 95 % CI above 0 (fewer tokens and the by-construction fallback win ties). (iv) Reported, not
    deciding: the same comparison on the LFM3-1.7B and Qwen3.5-4B slices, Dentate - Hybrid with and without S.3.

Spec: ``authority`` = ``{"a": {"k", "n"}, "b": {"k", "n"}}`` (a = without CV, b = with CV; k = authority-marked
values equal to the gold-consistent value); ``records`` (``a`` without, ``b`` with CV) over R1-R4 + LongMemEval_S
dev; ``qa_rows`` = the rows qa1, qa2, qa3 (clause iii, E21a changed-prompt drop, pooled over those rows);
``render`` = ``{"records": [{row, id, a: variant (b) score, b: variant (a) score}], "state_rows": [...]}``;
``slices`` passthrough (iv).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plan09_rules import common, stats  # noqa: E402

RULE = "E-S3"


def evaluate(spec: dict[str, Any]) -> dict[str, Any]:
    common.need(spec, "authority", "records", "qa_rows")
    a, b = spec["authority"]["a"], spec["authority"]["b"]
    pa, pb = stats.proportion(a["k"], a["n"]), stats.proportion(b["k"], b["n"])
    rises = pa["p"] is not None and pb["p"] is not None and pb["p"] > pa["p"]
    e21a = stats.e21a_changed_prompt_drop(spec["records"], 2.0, spec["qa_rows"])
    qa_present = common.rows_present_clause(spec["records"], spec["qa_rows"])
    e21a["pass"] = bool(e21a["pass"] and qa_present["pass"])
    clauses = {
        "i_authority_precision_rises": common.clause(pb["p"], pa["p"], rises, without=pa, with_cv=pb),
        "ii_pooled_ni_lower_ge_-0.5pp": common.pooled_ni_clause(spec["records"], -0.5, spec.get("rows")),
        "iii_qa_rows_present": qa_present,
        "iii_qa1to3_drop_le_2pp_e21a": common.clause(e21a["drop_pp"], 2.0, e21a["pass"], e21a=e21a),
    }
    details: dict[str, Any] = {"slices_reported": spec.get("slices", {})}
    rv = spec.get("render")
    if rv:
        diffs, _ = stats.row_diffs(rv["records"], True, rv.get("state_rows"))
        ci = stats.pooled_bootstrap_ci(diffs)
        a_wins = stats.ci_above_zero(stats.pp(ci["ci_low"]))
        variant = "a" if a_wins else "b"
        clauses["render_variant"] = common.clause(
            variant, "a only if paired CI of (a) - (b) on state rows > 0", None, deciding=False, ci=common.ci_pp(ci)
        )
        details["render_variant"] = variant
    return common.build_verdict(RULE, spec, clauses, details)


def main(argv=None) -> int:
    return common.main_for(RULE, evaluate, argv)


if __name__ == "__main__":
    raise SystemExit(main())
