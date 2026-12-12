"""Machine-Checked Verification Gates (Task 1.4, Guardrail G6).

Guarantees:
Every section writes quantitative verification assertions to
output/v7_runs/<exp_id>/gates.json. A gate is marked PASSED only if
gates.json reports "all_passed": true.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import json
import logging
from pathlib import Path
import sys
from typing import Any, Sequence

logger = logging.getLogger("dentate.core.gates")


@dataclass(slots=True)
class GateAssertion:
    """A single quantitative predicate assertion."""

    name: str
    actual: Any
    operator: str
    threshold: Any
    passed: bool
    details: str = ""


class GateVerifier:
    """Evaluates named quantitative assertions and generates machine-checked gates.json."""

    def __init__(
        self,
        exp_id: str,
        output_dir: Path | str | None = None,
    ) -> None:
        self.exp_id = exp_id
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        else:
            self.output_dir = Path("output/v7_runs") / exp_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gates_path = self.output_dir / "gates.json"
        self.assertions: list[GateAssertion] = []

    def check(
        self,
        name: str,
        actual: Any,
        operator: str,
        threshold: Any,
        details: str = "",
    ) -> bool:
        """Evaluate a named predicate: `actual <operator> threshold`."""
        passed = False
        op = operator.strip().lower()
        if op in ("==", "eq"):
            passed = (actual == threshold)
        elif op in ("!=", "neq", "ne"):
            passed = (actual != threshold)
        elif op in (">=", "gte"):
            passed = (actual >= threshold)
        elif op in ("<=", "lte"):
            passed = (actual <= threshold)
        elif op in (">", "gt"):
            passed = (actual > threshold)
        elif op in ("<", "lt"):
            passed = (actual < threshold)
        elif op in ("in",):
            passed = (actual in threshold)
        elif op in ("is",):
            passed = (actual is threshold)
        else:
            raise ValueError(f"Unsupported operator '{operator}' in GateVerifier")

        assertion = GateAssertion(
            name=name,
            actual=actual,
            operator=operator,
            threshold=threshold,
            passed=bool(passed),
            details=details,
        )
        self.assertions.append(assertion)
        sym = "✅" if passed else "❌"
        logger.info(
            "[GATE %s] %s: actual=%s %s threshold=%s %s",
            sym,
            name,
            actual,
            operator,
            threshold,
            details,
        )
        return bool(passed)

    def check_bool(self, name: str, passed: bool, details: str = "") -> bool:
        """Convenience helper to check a boolean condition."""
        return self.check(name=name, actual=bool(passed), operator="==", threshold=True, details=details)

    def evaluate_predicates(
        self,
        predicates: Sequence[tuple[str, Any, str, Any] | dict[str, Any]],
    ) -> bool:
        """Evaluate a sequence of predicate tuples `(name, actual, operator, threshold)` or dicts."""
        all_ok = True
        for p in predicates:
            if isinstance(p, dict):
                ok = self.check(
                    name=p["name"],
                    actual=p["actual"],
                    operator=p.get("operator", "=="),
                    threshold=p["threshold"],
                    details=p.get("details", ""),
                )
            else:
                name, actual, op, thresh = p[:4]
                det = p[4] if len(p) > 4 else ""
                ok = self.check(name=name, actual=actual, operator=op, threshold=thresh, details=det)
            if not ok:
                all_ok = False
        return all_ok

    @property
    def all_passed(self) -> bool:
        """Returns True if at least one assertion was checked and all passed."""
        return len(self.assertions) > 0 and all(a.passed for a in self.assertions)

    def write_json(self, path: Path | str | None = None) -> dict[str, Any]:
        """Serialize machine-checked results to JSON."""
        target_path = Path(path) if path else self.gates_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "exp_id": self.exp_id,
            "timestamp": dt.datetime.now().isoformat(),
            "all_passed": self.all_passed,
            "total_gates": len(self.assertions),
            "passed_gates": sum(1 for a in self.assertions if a.passed),
            "failed_gates": sum(1 for a in self.assertions if not a.passed),
            "gates": [asdict(a) for a in self.assertions],
        }
        target_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info("[GateVerifier] Machine-checked gates written to %s (all_passed=%s)", target_path, self.all_passed)
        return data

    def write(self, path: Path | str | None = None) -> bool:
        """Serialize machine-checked results to JSON and return all_passed."""
        self.write_json(path)
        return self.all_passed

    def print_summary(self) -> None:
        """Print formatted verification gate table to stdout with safe encoding fallback."""
        header = f"\n{'=' * 28} Machine-Checked Verification Gates: {self.exp_id} {'=' * 28}"
        lines = [header]
        for a in self.assertions:
            sym = "[PASS]" if a.passed else "[FAIL]"
            op_disp = f"{a.operator} {a.threshold}"
            det_disp = f" ({a.details})" if a.details else ""
            lines.append(f" {sym} {a.name:<50} : actual={a.actual} {op_disp}{det_disp}")
        overall = "[PASS] ALL GATES PASSED" if self.all_passed else "[FAIL] GATES FAILED"
        lines.append(f"Result: {overall} -> {self.gates_path}")
        lines.append("=" * 80 + "\n")
        output_str = "\n".join(lines)
        try:
            print(output_str)
        except UnicodeEncodeError:
            print(output_str.encode("ascii", "replace").decode("ascii"))

    def verify(self, exit_on_fail: bool = False) -> bool:
        """Serialize results, print summary, and optionally exit with code 1 if failed."""
        self.write_json()
        self.print_summary()
        if exit_on_fail and not self.all_passed:
            logger.error("[GateVerifier] Gate verification failed for %s. Exiting with code 1.", self.exp_id)
            sys.exit(1)
        return self.all_passed
