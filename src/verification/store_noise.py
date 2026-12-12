"""Paper 1b store-noise dose-response (post hoc, dev only): deterministic corruption of interval closures.

Off unless ``DENTATE_STORE_NOISE`` is set to a rate p in (0, 1]. For every functional slot of the queried entity whose
newest value closed an earlier one, the closure is *misassigned* with probability p: the two intervals keep their times but
swap values, so the newer value is recorded as the closed one and the state view states the stale value as current. The draw is a hash of
(``DENTATE_STORE_NOISE_SEED``, entity, attribute, t_start of the newest value), so it is reproducible and nested
across rates (every slot corrupted at p is corrupted at every p' > p). LLM-free; no other part of the store changes.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

from src.verification.functional_state import attribute_family

STATS: dict[str, int] = {"slots_seen": 0, "closures_flipped": 0}


def rate() -> float:
    try:
        return float(os.environ.get("DENTATE_STORE_NOISE", "0") or 0)
    except ValueError:
        return 0.0


def _u(seed: str, entity: str, attr: str, t: int) -> float:
    h = hashlib.sha256(f"{seed}|{entity}|{attr}|{t}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def corrupt_timeline(entity: str, timeline: list[dict[str, Any]], p: float | None = None) -> list[dict[str, Any]]:
    """Return a copy of ``timeline`` with closures misassigned at rate p (the input is not modified)."""
    p = rate() if p is None else p
    if p <= 0:
        return timeline
    seed = os.environ.get("DENTATE_STORE_NOISE_SEED", "20261203")
    out = [dict(ev) for ev in timeline]
    groups: dict[str, list[int]] = {}
    for i, ev in enumerate(out):
        attr = attribute_family(str(ev.get("predicate", "")))
        if attr is not None and ev.get("target"):
            groups.setdefault(attr, []).append(i)
    for attr, idx in groups.items():
        active = [i for i in idx if out[i].get("is_active")]
        closed = [i for i in idx if not out[i].get("is_active") and out[i].get("t_end") is not None]
        if len(active) != 1 or not closed:
            continue
        a = active[0]
        t_new = int(out[a]["t_start"])
        prev = [i for i in closed if int(out[i]["t_end"]) <= t_new and str(out[i]["target"]) != str(out[a]["target"])]
        if not prev:
            continue
        STATS["slots_seen"] += 1
        if _u(seed, entity, attr, t_new) >= p:
            continue
        b = max(prev, key=lambda i: (int(out[i]["t_end"]), int(out[i]["t_start"])))
        # misassigned closure: the intervals keep their times, the values swap, so the stale value is stated as current
        out[a]["target"], out[b]["target"] = out[b]["target"], out[a]["target"]
        STATS["closures_flipped"] += 1
    return out
