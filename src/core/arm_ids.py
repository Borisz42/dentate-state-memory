"""Arm-id naming: canonical id ``dentate``; ``dentate_v7`` is the legacy id in traces written before plan07 S2.

One alias map, applied wherever traces/results are READ (never when writing), so committed EXP-29..32 outputs
analyse identically after the rename.
"""

from __future__ import annotations

from typing import Any

ARM_ID_ALIASES: dict[str, str] = {"dentate_v7": "dentate"}


# Suite ids: the home-made suites were called ``ruler`` / ``long_variable_tracking`` in plan06 traces. They are
# synthetic and are not the official RULER tasks. Read-side alias map, like ARM_ID_ALIASES (never applied on write).
SUITE_ID_ALIASES: dict[str, str] = {
    "ruler": "synthetic_pointer_chain",
    "long_variable_tracking": "synthetic_variable_chain",
}


def canonical_suite_id(suite_id: str) -> str:
    """Map a legacy plan06 suite id to its synthetic name (identity for everything else)."""
    return SUITE_ID_ALIASES.get(suite_id, suite_id)


def canonical_arm_id(arm_id: str) -> str:
    """Map a legacy arm id to its canonical id (identity for everything else)."""
    return ARM_ID_ALIASES.get(arm_id, arm_id)


def canonicalize_arm_ids(obj: Any) -> Any:
    """Recursively rename legacy arm ids used as dict keys or whole string values (``"dentate_v7.2"`` is untouched)."""
    if isinstance(obj, dict):
        return {(canonical_arm_id(k) if isinstance(k, str) else k): canonicalize_arm_ids(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [canonicalize_arm_ids(v) for v in obj]
    if isinstance(obj, str):
        return canonical_arm_id(obj)
    return obj
