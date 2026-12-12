#!/usr/bin/env python
"""plan09 step 5.1: export the report cells the paper's claim anchors point into (A.11, E-A11).

    python scripts/plan09/export_paper_claims.py [--repo DIR] [--out FILE] [--check]

Output: ``output/v9_runs/paper_claims.json`` (the ``--claims-json`` default of ``scripts/verify_claims_plan09.py``).

Design (no unit heuristics, so a wrong unit is caught by the checker instead of being hidden):
  * ``raw.<alias>.<path>``  every source report JSON copied unchanged (fractions stay fractions, pp stay pp, counts
    stay counts);
  * ``pct.<alias>.<path>``  the same tree with EVERY numeric leaf multiplied by 100 (exact decimal arithmetic on the
    shortest repr, so 0.0285 becomes 2.85, never 2.8499999).  An accuracy of 0.175 is printed as ``17.5`` and
    anchored to ``pct.k5b.overall_accuracy``; a pp difference or a count is anchored under ``raw``;
  * ``facts.<name>``  values that live only in markdown reports (plan08 report, E-S4 report, ...): each entry of the
    hand-written facts file carries ``value``, ``source`` and a verbatim ``quote``; the export fails unless the quote
    occurs in the source file and the value's printed form occurs in the quote;
  * ``derived.<name>``  the few ratios no report stores (``DERIVED``: numerator / denominator of two raw cells);
  * ``_meta``  sha256 of every source (strings, so no anchor can bind to them).

Keys that the checker's path syntax cannot address (containing ``.``, ``[`` or ``]``) are rewritten with ``_``; a
collision after the rewrite is an error.  Booleans and strings are copied as they are (not numeric cells).
``--check`` rebuilds and exits 1 if the file on disk differs (stale export).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path("output") / "v9_runs" / "paper_claims.json"
FACTS = Path("output") / "v9_runs" / "EXP-54" / "paper_facts.json"
V9 = "output/v9_runs/"

#: alias -> source report (repo-relative).  Aliases must be addressable keys (no ``.``, ``[``, ``]``).
SOURCES: dict[str, str] = {
    # test tables, report-only (G16): R_dev block (4.2) and the two extra Reader blocks (4.6)
    "t42": V9 + "EXP-68/reports/test_tables.json",
    "t46_4b": V9 + "EXP-70/reader_qwen3.5-4b/tables/test_tables.json",
    "t46_lfm3": V9 + "EXP-70/reader_lfm3-1.7b/tables/test_tables.json",
    "sme_test": V9 + "EXP-69/reports/E-S7_test.json",
    "pilot44": V9 + "EXP-70/reports/pilot_4_4.json",
    # ARV and Layer-3 on test (report-only)
    "arv_t42": V9 + "EXP-68/arv_test/arv_decide_test.json",
    "arv_4b": V9 + "EXP-70/reader_qwen3.5-4b/arv/arv_decide_test.json",
    "arv_lfm3": V9 + "EXP-70/reader_lfm3-1.7b/arv/arv_decide_test.json",
    "l3_t42": V9 + "EXP-68/layer3_test/layer3_test.json",
    "l3_4b": V9 + "EXP-70/reader_qwen3.5-4b/layer3/layer3_test.json",
    "l3_lfm3": V9 + "EXP-70/reader_lfm3-1.7b/layer3/layer3_test.json",
    # Graphiti (K.5b slice, E-K3)
    "k5b": V9 + "EXP-65/k5b/local_answers/k5b_summary.json",
    "ek3": V9 + "EXP-65/e_k3_gcp6/e_k3_verdict.json",
    "k5b_paired": V9 + "EXP-65/k5b/slice_paired.json",
    # dev decisions and dev reports (rules.md outcomes)
    "base_dev": V9 + "EXP-66/reports/baseline_report.json",
    "ed1": V9 + "EXP-58/E-D1/e_d1_verdict.json",
    "er0": V9 + "EXP-58/E-R0/e_r0_verdict.json",
    "es1": V9 + "EXP-53/reports/E-S1_3_1.json",
    "es1_verdict": V9 + "EXP-53/reports/E-S1_3_1_verdict.json",
    "es2": V9 + "EXP-53/reports/E-S2.json",
    "es3": V9 + "EXP-53/reports/E-S3.json",
    "sme_dev": V9 + "EXP-53/reports/E-S7_dev.json",
    "s89": V9 + "EXP-54/reports/E-S8_E-S9.json",
    "a4a6": V9 + "EXP-55/reports/E-A4_E-A6.json",
    "a7": V9 + "EXP-67/reports/E-A7.json",
    "n4": V9 + "EXP-50/reports/E-N4.json",
    "arv_dev": V9 + "EXP-49/arv_decide/arv_decide.json",
    "arv_dev_nli": V9 + "EXP-49/arv_decide_nli/arv_decide.json",
    "arv_dev_rerun": V9 + "EXP-49/arv_decide_rerun/arv_decide.json",
    "l3_dev": V9 + "EXP-57/layer3/v9_baseline.json",
    "eo1": V9 + "EXP-57/reports/e_o1_v2_summary.json",
    "eo1c": V9 + "EXP-57/reports/e_o1c_summary.json",
    "eo1bd": V9 + "EXP-57/reports/u1b_u1d_verdicts.json",
    "eo2": V9 + "EXP-58/u2/sample/sample_report.json",
    "a13": V9 + "EXP-61/a13_verdict.json",
    "s5": V9 + "EXP-61/s5_verdict.json",
    "a17": V9 + "EXP-61/a17_verdict.json",
    "a8": V9 + "EXP-63/a8/a8_profile.json",
    # plan08 Graphiti RA1b ingestion slice (cost only; plan08 S6)
    "ra1b": "output/v8_runs/EXP-46/ra1b_slice/slice_report.json",
    "pred": V9 + "EXP-54/predictions_ledger_counts.json",
}

#: Paper 1b EXP-74: the reports whose arms read the per-sample graph store, rebuilt by the same builders on the
#: fixed-id BABILong stores (derived-edge id fix, plan10 d5d5e9d0; scripts/paper/fx_merge.py). The published plan09
#: reports above stay unchanged.
_FX = V9 + "EXP-74/reports_fx/"
SOURCES.update({
    "t42": _FX + "t42/test_tables.json",
    "t46_4b": _FX + "t46_qwen3.5-4b/test_tables.json",
    "t46_lfm3": _FX + "t46_lfm3-1.7b/test_tables.json",
    "s89": _FX + "s89/E-S8_E-S9.json",
    "a4a6": _FX + "a46/E-A4_E-A6.json",
    "arv_t42": _FX + "arv_t42/arv_decide_test.json",
    "arv_4b": _FX + "arv_t46_qwen3.5-4b/arv_decide_test.json",
    "arv_lfm3": _FX + "arv_t46_lfm3-1.7b/arv_decide_test.json",
})

#: derived cells: name -> (numerator path, denominator path, factor); paths are into the ``raw`` tree.
#: Only ratios the source reports do not store; each is one division, nothing else.
DERIVED: dict[str, tuple[str, str, int]] = {
    "ra1b_calls_per_triple": ("ra1b.totals.calls", "ra1b.totals.triples_ingested", 1),
}

_BAD = (".", "[", "]")


class ExportError(RuntimeError):
    pass


def _key(k: str, where: str) -> str:
    out = str(k)
    for b in _BAD:
        out = out.replace(b, "_")
    return out


def _copy(obj: object, where: str, scale: bool) -> object:
    """Copy ``obj`` with addressable keys; with ``scale`` multiply every FLOAT leaf by 100 exactly.

    Integers (counts, n, selector keys such as ``k`` in ``rows[k=100]``) are never scaled, so list selectors resolve
    to the same element in ``raw`` and ``pct``.  A fraction stored as an integer (0 or 1) stays unscaled: a percent
    printed for it then mismatches and the checker fails closed.  Non-finite numbers are an error.
    """
    if isinstance(obj, dict):
        out: dict[str, object] = {}
        for k, v in obj.items():
            nk = _key(k, where)
            if nk in out:
                raise ExportError(f"{where}: key {k!r} collides with another key after rewriting to {nk!r}")
            out[nk] = _copy(v, f"{where}.{nk}", scale)
        return out
    if isinstance(obj, list):
        return [_copy(v, f"{where}[{i}]", scale) for i, v in enumerate(obj)]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ExportError(f"{where}: non-finite number {obj!r}")
    if isinstance(obj, float) and scale:
        return float(Decimal(repr(obj)) * 100)
    return obj


def _resolve(tree: object, path: str) -> object:
    cur = tree
    for tok in path.split("."):
        if not isinstance(cur, dict) or tok not in cur:
            raise KeyError(f"{path}: key {tok!r} not found")
        cur = cur[tok]
    return cur


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


_NUM_TOKEN = re.compile(r"(?<![\w.,])([+\-−]?)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w]|[.,]\d)")


def _quote_numbers(quote: str) -> list[Decimal]:
    """Signed numbers in ``quote`` as whole tokens (``14`` in "14 failed", never ``4`` in it, never ``1,4`` -> 14)."""
    out: list[Decimal] = []
    for m in _NUM_TOKEN.finditer(quote):
        sign = -1 if m.group(1) in ("-", "−") else 1
        out.append(sign * Decimal(m.group(2).replace(",", "")))
    return out


def load_facts(repo: Path, facts_path: Path) -> tuple[dict, dict]:
    if not facts_path.exists():
        raise ExportError(f"facts file {facts_path} missing")
    raw = json.loads(facts_path.read_text(encoding="utf-8"))
    facts: dict[str, object] = {}
    meta: dict[str, str] = {}
    texts: dict[str, str] = {}
    for name, ent in raw.items():
        if name.startswith("_"):
            continue
        if any(b in name for b in _BAD):
            raise ExportError(f"fact name {name!r} is not addressable")
        for f in ("value", "source", "quote"):
            if f not in ent:
                raise ExportError(f"fact {name!r} lacks {f!r}")
        val = ent["value"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ExportError(f"fact {name!r}: value must be a finite number")
        src = repo / ent["source"]
        if not src.exists():
            raise ExportError(f"fact {name!r}: source {ent['source']} missing")
        if ent["source"] not in texts:
            texts[ent["source"]] = src.read_text(encoding="utf-8")
            meta[ent["source"]] = _sha(src)
        quote = ent["quote"]
        if quote not in texts[ent["source"]]:
            raise ExportError(f"fact {name!r}: quote not found verbatim in {ent['source']}")
        if Decimal(repr(val)) not in _quote_numbers(quote):
            raise ExportError(f"fact {name!r}: value {val!r} does not occur in its quote")
        facts[name] = val
    return facts, meta


def build(repo: Path = REPO, facts_path: Path | None = None) -> dict:
    facts_path = facts_path or (repo / FACTS)
    out: dict[str, object] = {"_meta": {"exporter": "plan09 export_paper_claims v2", "sources": {}}, "raw": {}, "pct": {}}
    missing = [rel for rel in SOURCES.values() if not (repo / rel).exists()]
    if missing:
        raise ExportError(f"missing source report(s): {missing}")
    for alias, rel in SOURCES.items():
        if any(b in alias for b in _BAD):
            raise ExportError(f"alias {alias!r} is not addressable")
        p = repo / rel
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ExportError(f"{rel}: not valid JSON ({exc})") from exc
        out["_meta"]["sources"][alias] = {"path": rel, "sha256": _sha(p)}
        out["raw"][alias] = _copy(data, f"raw.{alias}", scale=False)
        out["pct"][alias] = _copy(data, f"pct.{alias}", scale=True)
    out["derived"] = {}
    for name, (num, den, factor) in DERIVED.items():
        try:
            a, b = _resolve(out["raw"], num), _resolve(out["raw"], den)
        except KeyError as exc:
            raise ExportError(f"derived {name!r}: {exc.args[0]}") from exc
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (a, b)) or b == 0:
            raise ExportError(f"derived {name!r}: operands must be numbers and the denominator non-zero")
        out["derived"][name] = float(Decimal(repr(a)) / Decimal(repr(b)) * factor)
    facts, fmeta = load_facts(repo, facts_path)
    out["facts"] = facts
    out["_meta"]["fact_sources"] = fmeta
    out["_meta"]["facts_file"] = str(facts_path.relative_to(repo)).replace("\\", "/") if facts_path.exists() else None
    return out


def dump(obj: dict) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", default=None)
    ap.add_argument("--facts", default=None)
    ap.add_argument("--check", action="store_true", help="exit 1 if the file on disk is stale")
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    out_path = Path(args.out) if args.out else repo / OUT
    try:
        text = dump(build(repo, Path(args.facts) if args.facts else None))
    except ExportError as exc:
        print(f"export_paper_claims: ERROR {exc}")
        return 2
    if args.check:
        ok = out_path.exists() and out_path.read_text(encoding="utf-8") == text
        print("export_paper_claims: " + ("up to date" if ok else f"STALE ({out_path})"))
        return 0 if ok else 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"export_paper_claims: wrote {out_path} ({len(text) // 1024} KB, {len(SOURCES)} sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
