#!/usr/bin/env python
"""plan09 5.1: count the classes of output/v9_runs/EXP-54/predictions_ledger.json (pre-registration paragraph).

    python scripts/plan09/predictions_ledger_counts.py

Writes output/v9_runs/EXP-54/predictions_ledger_counts.json; the paper anchors its hit / miss counts there (A.11).
Fails if an entry has an unknown class, a rule appears twice, or a counted rule is also listed as a process rule.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "output/v9_runs/EXP-54/predictions_ledger.json"
OUT = REPO / "output/v9_runs/EXP-54/predictions_ledger_counts.json"
CLASSES = ("held", "partly", "missed", "undirected", "not_tested")


def counts(ledger: dict) -> dict:
    rules = [e["rule"] for e in ledger["entries"]]
    if len(set(rules)) != len(rules):
        raise SystemExit("duplicate rule in ledger")
    if set(rules) & set(ledger["process_rules_not_counted"]):
        raise SystemExit("a counted rule is also a process rule")
    out = {c: 0 for c in CLASSES}
    for e in ledger["entries"]:
        if e["class"] not in CLASSES:
            raise SystemExit(f"{e['rule']}: unknown class {e['class']}")
        out[e["class"]] += 1
    out["total"] = len(rules)
    out["with_outcome"] = out["total"] - out["not_tested"]
    out["directional_with_outcome"] = out["held"] + out["partly"] + out["missed"]
    out["process_rules_not_counted"] = len(ledger["process_rules_not_counted"])
    return out


def main() -> None:
    res = counts(json.loads(LEDGER.read_text(encoding="utf-8")))
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
