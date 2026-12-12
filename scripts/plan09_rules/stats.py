"""Shared statistics for the plan09 rule scripts (step 0.5a).

Conventions (plans/plan09/rules.md, README.md section 6 G44):
* paired difference = candidate (``b``) minus baseline (``a``); scores in 0..1; ``pp`` helpers multiply by 100.
* paired bootstrap of the mean difference: 10,000 resamples, seed fixed 20261123, percentile 95 % two-sided CI
  (2.5 % / 97.5 %); "lower 95 % CI bound" in a rule is read as the 2.5 % percentile (see AMBIGUITIES.md A1).
* "pooled" = mean over all rows' items (item-pooled, resampled stratified by row so each row keeps its n);
  "per-row" = one CI per row.
* G44(b): a row whose prompt is byte-identical in both arms contributes exactly 0 difference.
* E21a (plan08.md): the changed-prompt clause counts only rows whose first-round Reader prompt changed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

SEED = 20261123
N_BOOT = 10_000
CONF = 0.95
Z95 = 1.959963984540054
_EPS = 1e-12
_CHUNK = 1000


def pp(x: float | None) -> float | None:
    return None if x is None else 100.0 * float(x)


# --------------------------------------------------------------------------- bootstrap


def _boot_means(groups: Sequence[np.ndarray], n_boot: int, seed: int) -> np.ndarray:
    """Stratified bootstrap of the pooled mean (sum over strata / total n). One stratum = plain bootstrap."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    total = sum(len(g) for g in groups)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    done = 0
    while done < n_boot:
        m = min(_CHUNK, n_boot - done)
        acc = np.zeros(m)
        for g in groups:
            idx = rng.integers(0, len(g), size=(m, len(g)))
            acc += g[idx].sum(axis=1)
        out[done : done + m] = acc / total
        done += m
    return out


def _ci(means: np.ndarray, conf: float) -> tuple[float, float]:
    a = (1.0 - conf) / 2.0
    lo, hi = np.percentile(means, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def paired_bootstrap_ci(
    diffs: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED, conf: float = CONF
) -> dict[str, Any]:
    d = np.asarray(list(diffs), float)
    if d.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    lo, hi = _ci(_boot_means([d], n_boot, seed), conf)
    return {"n": int(d.size), "mean": float(d.mean()), "ci_low": lo, "ci_high": hi}


def pooled_bootstrap_ci(
    rows: Mapping[str, Sequence[float]], n_boot: int = N_BOOT, seed: int = SEED, conf: float = CONF
) -> dict[str, Any]:
    """Pooled (item-pooled) mean difference over all rows, bootstrap stratified by row."""
    groups = [np.asarray(list(v), float) for v in rows.values() if len(v)]
    n = sum(len(g) for g in groups)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean = float(sum(g.sum() for g in groups) / n)
    lo, hi = _ci(_boot_means(groups, n_boot, seed), conf)
    return {"n": int(n), "mean": mean, "ci_low": lo, "ci_high": hi}


def pooled_vs_per_row(
    rows: Mapping[str, Sequence[float]], n_boot: int = N_BOOT, seed: int = SEED, conf: float = CONF
) -> dict[str, Any]:
    """Both readings: ``pooled`` (all rows' items together) and ``rows`` (one CI per row)."""
    return {
        "pooled": pooled_bootstrap_ci(rows, n_boot, seed, conf),
        "rows": {r: paired_bootstrap_ci(v, n_boot, seed, conf) for r, v in rows.items()},
    }


def bootstrap_stat(
    columns: Mapping[str, Sequence[float]],
    stat: Callable[[dict[str, np.ndarray]], float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    conf: float = CONF,
) -> dict[str, Any]:
    """Bootstrap of an arbitrary statistic over units (all columns resampled with the same indices)."""
    cols = {k: np.asarray(list(v), float) for k, v in columns.items()}
    n = len(next(iter(cols.values())))
    if n == 0:
        return {"n": 0, "value": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = stat({k: v[idx] for k, v in cols.items()})
    vals = vals[~np.isnan(vals)]
    lo, hi = _ci(vals, conf) if vals.size else (float("nan"), float("nan"))
    return {"n": n, "value": float(stat(cols)), "ci_low": lo, "ci_high": hi}


# --------------------------------------------------------------------------- proportions


def wilson_bounds(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_bounds(k, n)
    return {"k": int(k), "n": int(n), "p": (k / n if n else None), "wilson_low": lo, "wilson_high": hi}


# --------------------------------------------------------------------------- thresholds


def non_inferior(ci_low: float | None, margin: float) -> bool:
    """Non-inferiority: lower CI bound >= margin (margin negative, same units). Missing bound fails."""
    return ci_low is not None and ci_low >= margin - _EPS


def ci_above_zero(ci_low: float | None) -> bool:
    return ci_low is not None and ci_low > 0.0


def ci_inside(ci_low: float | None, ci_high: float | None, bound: float) -> bool:
    """Interval inside [-bound, +bound] (inclusive)."""
    return ci_low is not None and ci_high is not None and ci_low >= -bound - _EPS and ci_high <= bound + _EPS


def ge(x: float | None, t: float) -> bool:
    return x is not None and x >= t - _EPS


def le(x: float | None, t: float) -> bool:
    return x is not None and x <= t + _EPS


# --------------------------------------------------------------------------- paired rows, G44(b), E21a


def row_diffs(
    records: Sequence[Mapping[str, Any]], zero_identical: bool = True, rows: Sequence[str] | None = None
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """Group records ``{row, id, a, b[, prompt_a, prompt_b]}`` into per-row diff arrays (b - a).

    G44(b): if both prompts are present and byte-identical the diff is forced to 0 (Reader noise).
    A missing prompt counts as changed (conservative, as plan08 ``nonreg``). Returns (diffs, counts) where counts per
    row hold ``n``, ``changed`` (prompt differs or unknown) and ``zeroed`` (identical prompts with a non-zero raw diff).
    """
    diffs: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "changed": 0, "zeroed": 0, "zeroed_negative": 0})
    seen: set[tuple[str, str]] = set()
    for r in records:
        row = str(r["row"])
        if r.get("id") is not None:
            key = (row, str(r["id"]))
            if key in seen:
                raise ValueError(f"duplicate (row, id) in records: {key}")
            seen.add(key)
        if rows is not None and row not in rows:
            continue
        d = float(r["b"]) - float(r["a"])
        pa, pb = r.get("prompt_a"), r.get("prompt_b")
        identical = pa is not None and pb is not None and pa == pb
        c = counts[row]
        c["n"] += 1
        if identical:
            if zero_identical and d != 0.0:
                c["zeroed"] += 1
                if d < 0:
                    c["zeroed_negative"] += 1
                d = 0.0
        else:
            c["changed"] += 1
        diffs[row].append(d)
    return {k: np.asarray(v) for k, v in diffs.items()}, dict(counts)


def e21a_changed_prompt_drop(
    records: Sequence[Mapping[str, Any]], limit_pp: float, rows: Sequence[str] | None = None
) -> dict[str, Any]:
    """E21a clause: pooled drop (pp) counting only rows whose prompt changed; ``drop = -(net change on changed
    rows) / full paired n * 100``; passes when ``drop <= limit_pp``. The all-rows drop is returned alongside."""
    n = 0
    changed_sum = 0.0
    all_sum = 0.0
    n_changed = 0
    for r in records:
        if rows is not None and str(r["row"]) not in rows:
            continue
        d = float(r["b"]) - float(r["a"])
        pa, pb = r.get("prompt_a"), r.get("prompt_b")
        n += 1
        all_sum += d
        if pa is not None and pb is not None and pa == pb:
            continue
        changed_sum += d
        n_changed += 1
    drop = None if n == 0 else -100.0 * changed_sum / n
    drop_all = None if n == 0 else -100.0 * all_sum / n
    return {
        "n": n,
        "n_changed": n_changed,
        "drop_pp": drop,
        "drop_all_rows_pp": drop_all,
        "pass": le(drop, limit_pp) if drop is not None else False,
    }


def row_drop_pp(diffs: Sequence[float]) -> float | None:
    """Drop in pp of one row (positive = candidate lost accuracy)."""
    d = np.asarray(list(diffs), float)
    return None if d.size == 0 else -100.0 * float(d.mean())


# --------------------------------------------------------------------------- noise, agreement


def noise_flip_rate(score_runs: Sequence[Sequence[float]]) -> float | None:
    """Noise-only flip rate: share of prompts whose score is not identical across repeats of the same arm.
    ``score_runs[p]`` = the scores of prompt p over its repeats."""
    runs = [list(r) for r in score_runs if len(r) > 1]
    if not runs:
        return None
    return sum(1 for r in runs if len(set(r)) > 1) / len(runs)


def disagreement(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """Share of prompts where two runs give different answers."""
    n = min(len(a), len(b))
    return None if n == 0 else sum(1 for x, y in zip(a, b) if x != y) / n


def cohens_kappa(a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """Cohen's kappa for two raters over the same items (categorical). When both raters use one identical
    category (chance agreement 1) kappa is undefined: returned as NaN with ``degenerate: True`` (never decides a
    clause as passing). Lists of unequal length raise ValueError."""
    if len(a) != len(b):
        raise ValueError(f"kappa needs equal-length label lists, got {len(a)} and {len(b)}")
    pairs = list(zip(a, b))
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    po = sum(1 for x, y in pairs if x == y) / n
    cats = sorted({x for x, _ in pairs} | {y for _, y in pairs}, key=str)
    pe = sum((sum(1 for x, _ in pairs if x == c) / n) * (sum(1 for _, y in pairs if y == c) / n) for c in cats)
    if pe >= 1.0 - _EPS:
        return {"n": n, "agreement": po, "kappa": float("nan"), "degenerate": True}
    k = (po - pe) / (1 - pe)
    return {"n": n, "agreement": po, "kappa": k, "degenerate": False}


def strict_bool(v: Any, field: str = "value") -> bool:
    """Accept only a real bool (the string 'false', blank, None, 0/1 are errors)."""
    if not isinstance(v, bool):
        raise ValueError(f"field {field!r} must be a real boolean, got {v!r}")
    return v


def ols_slope(x: Sequence[float], y: Sequence[float]) -> float | None:
    xs, ys = np.asarray(list(x), float), np.asarray(list(y), float)
    if xs.size < 2 or np.ptp(xs) == 0:
        return None
    xc = xs - xs.mean()
    return float((xc * (ys - ys.mean())).sum() / (xc * xc).sum())
