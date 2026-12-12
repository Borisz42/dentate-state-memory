"""Shared plumbing for the plan09 rule scripts: spec loading, hashing, clause and verdict construction, CLI.

A spec is a JSON file. Any value ``{"$file": "<path>"}`` is replaced by the content of that JSON / CSV file
(paths relative to the spec). CSV rows become dicts; numeric and true / false cells are coerced except for
identifier / text columns. ``inputs_hash`` = sha256 of the canonical JSON of the fully resolved spec.

Verdict JSON::

    {"rule", "inputs_hash", "config_hash_fields", "verdict": "PASS"|"FAIL",
     "clauses": {name: {"value", "threshold", "pass", ["deciding"]}}, "details": {...}}

``verdict`` is PASS iff every *deciding* clause has ``pass == true``. A clause with ``deciding: false`` (or
``pass: null``) is reported only. ``config_hash_fields`` is copied from the spec key ``config_hashes``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.plan09_rules import stats

_TEXT_KEYS = {
    "id",
    "row",
    "pair_id",
    "item_id",
    "prompt_a",
    "prompt_b",
    "arm",
    "reader",
    "cell",
    "file",
    "status",
    "label",
    "human",
    "judge",
    "source",
    "type",
    "group",
    "raw",
    "answer",
    "suite",
    "name",
    "half",
}
_NUM = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")


# --------------------------------------------------------------------------- loading


def _coerce(key: str, v: str) -> Any:
    if key in _TEXT_KEYS:
        return v
    s = v.strip()
    if s == "":
        return None
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if _NUM.match(s):
        f = float(s)
        return int(f) if re.match(r"^-?\d+$", s) else f
    return v


def load_table(path: Path) -> Any:
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8", newline="") as fh:
            return [{k: _coerce(k, v) for k, v in row.items()} for row in csv.DictReader(fh)]
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def resolve(obj: Any, base: Path) -> Any:
    if isinstance(obj, dict):
        if set(obj) == {"$file"}:
            return resolve(load_table(base / obj["$file"]), base)
        return {k: resolve(v, base) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve(v, base) for v in obj]
    return obj


def load_spec(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with open(p, encoding="utf-8") as fh:
        return resolve(json.load(fh), p.parent)


def inputs_hash(spec: Any) -> str:
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- verdict


def clause(value: Any, threshold: Any, passed: bool | None, deciding: bool = True, **extra: Any) -> dict[str, Any]:
    c: dict[str, Any] = {
        "value": _plain(value),
        "threshold": _plain(threshold),
        "pass": None if passed is None else bool(passed),
    }
    if not deciding:
        c["deciding"] = False
    c.update({k: _plain(v) for k, v in extra.items()})
    return c


def _plain(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def build_verdict(
    rule: str, spec: Mapping[str, Any], clauses: Mapping[str, dict[str, Any]], details: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    deciding = [c for c in clauses.values() if c.get("deciding", True) and c["pass"] is not None]
    ok = bool(deciding) and all(c["pass"] for c in deciding)
    return {
        "rule": rule,
        "inputs_hash": inputs_hash(spec),
        "config_hash_fields": dict(spec.get("config_hashes") or {}),
        "verdict": "PASS" if ok else "FAIL",
        "clauses": dict(clauses),
        "details": _plain(dict(details or {})),
    }


def main_for(rule: str, evaluate: Callable[[dict[str, Any]], dict[str, Any]], argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"plan09 rule {rule}: reads a JSON spec, writes a verdict JSON")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", default=None, help="verdict path (default: stdout)")
    a = ap.parse_args(argv)
    v = evaluate(load_spec(a.spec))
    text = json.dumps(v, indent=2, sort_keys=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


# --------------------------------------------------------------------------- reusable clause builders


def ci_pp(ci: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n": ci["n"],
        "mean_pp": stats.pp(ci["mean"]),
        "ci_low_pp": stats.pp(ci["ci_low"]),
        "ci_high_pp": stats.pp(ci["ci_high"]),
    }


def pooled_ni_clause(
    records: Sequence[Mapping[str, Any]],
    margin_pp: float,
    rows: Sequence[str] | None = None,
    zero_identical: bool = True,
    seed: int = stats.SEED,
) -> dict[str, Any]:
    """Pooled non-inferiority: lower 95 % CI bound of the pooled mean difference >= margin_pp (negative)."""
    diffs, counts = stats.row_diffs(records, zero_identical, rows)
    missing = missing_rows(diffs, rows)
    ci = stats.pooled_bootstrap_ci(diffs, seed=seed)
    return clause(
        stats.pp(ci["mean"]),
        margin_pp,
        stats.non_inferior(stats.pp(ci["ci_low"]), margin_pp) and not missing,
        ci=ci_pp(ci),
        counts=counts,
        missing_rows=missing,
    )


def row_drop_clause(
    records: Sequence[Mapping[str, Any]],
    limit_pp: float,
    rows: Sequence[str] | None = None,
    zero_identical: bool = True,
) -> dict[str, Any]:
    """No row drops by more than limit_pp (drop = -mean diff of the row, G44(b) zeroing applied)."""
    diffs, counts = stats.row_diffs(records, zero_identical, rows)
    drops = {r: stats.row_drop_pp(d) for r, d in diffs.items()}
    worst = max(drops.values()) if drops else None
    bad = sorted(r for r, d in drops.items() if d is None or d != d or d > limit_pp + 1e-12)  # NaN = violation
    missing = missing_rows(diffs, rows)
    return clause(
        worst,
        limit_pp,
        bool(drops) and not bad and not missing,
        drops_pp=drops,
        violating_rows=bad,
        counts=counts,
        missing_rows=missing,
    )


def missing_rows(diffs: Mapping[str, Any], rows: Sequence[str] | None) -> list[str]:
    """Rows named by the rule but absent from the records."""
    return [] if rows is None else sorted(set(rows) - set(diffs))


def rows_present_clause(records: Sequence[Mapping[str, Any]], rows: Sequence[str] | None) -> dict[str, Any]:
    """Failing clause when a named row has no records (as E-P1 controls_rows_present)."""
    have = {str(r["row"]) for r in records}
    miss = [] if rows is None else sorted(set(rows) - have)
    return clause(miss, [], not miss)


def bad_lengths(lists: Mapping[str, Sequence[Any]], n: int) -> list[str]:
    """Names of lists whose length is not exactly n (no zip truncation, no empty-list vacuity)."""
    return sorted(k for k, v in lists.items() if len(v) != n)


def invalid_inputs_verdict(rule: str, spec: Mapping[str, Any], n: int, bad: list[str]) -> dict[str, Any]:
    return build_verdict(
        rule, spec, {"inputs_valid_exact_length": clause(bad, f"every list has exactly {n} items", False)}
    )


def check_bools(records: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    """Raise ValueError unless every listed field of every record is a real bool."""
    for i, r in enumerate(records):
        for f in fields:
            stats.strict_bool(r.get(f), f"{f}[{i}]")


def need(spec: Mapping[str, Any], *keys: str) -> None:
    miss = [k for k in keys if k not in spec]
    if miss:
        raise KeyError(f"spec is missing required key(s): {', '.join(miss)}")
