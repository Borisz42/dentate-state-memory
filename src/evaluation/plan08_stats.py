"""plan08 conventions for every E-rule (plans/plan08.md section 1.1), in one place.

- Gain ("CI above 0") = one-sided 95 % paired bootstrap, i.e. the lower bound of the 90 % two-sided CI (5th percentile of
  the bootstrap distribution) above 0, on the pooled group the rule names: macro mean over its suites, sample ids resampled
  within each suite (stratified). Arms pooled together (e.g. Dentate + Hybrid) are resampled by sample id, so both arms of an
  id move together.
- Non-regression bound "drops <= x pp": the point estimate drops by at most max(x pp, one net sample) on each named suite,
  and by at most x pp on the pooled (macro) group.

Fixed seed, 10,000 resamples. Differences are in the unit of the metric (fractions for 0/1 scores); drops in pp.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

N_BOOT = 10_000
SEED = 0
CI_LOW_Q, CI_HIGH_Q = 5.0, 95.0  # 90 % two-sided interval; its lower bound is the one-sided 95 % bound
EPS = 1e-9


def _stratum(values: Mapping[str, Any] | Sequence[Any]) -> list[tuple[float, int]]:
    """One (sum, count) per sample id. A value is a float (one arm) or a sequence of floats (one per pooled arm)."""
    items = values.values() if isinstance(values, Mapping) else values
    out = []
    for v in items:
        if isinstance(v, (list, tuple, np.ndarray)):
            vv = [float(x) for x in v]
            if vv:
                out.append((float(sum(vv)), len(vv)))
        elif v is not None:
            out.append((float(v), 1))
    return out


def stratified_paired_bootstrap(
    groups: Mapping[str, Mapping[str, Any] | Sequence[Any]], n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, Any]:
    """Paired bootstrap of the macro mean (over suites) of per-suite mean differences.

    ``groups``: suite -> {sample_id: difference} (or a plain list of differences, ids implicit). ids are resampled within
    each suite. Returns ``mean`` (macro point estimate), ``ci_low`` / ``ci_high`` (5th / 95th percentile: the 90 %
    two-sided interval), ``n`` (total ids), ``n_per_suite`` and ``per_suite_mean``. Empty input gives ``None`` fields."""
    strata = {s: _stratum(v) for s, v in groups.items()}
    strata = {s: v for s, v in strata.items() if v}
    if not strata:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "n_per_suite": {}, "per_suite_mean": {}}
    rng = np.random.default_rng(seed)
    total = np.zeros(n_boot)
    point = 0.0
    per_mean: dict[str, float] = {}
    for s in sorted(strata):
        arr = np.asarray(strata[s], dtype=np.float64)
        sums, cnts = arr[:, 0], arr[:, 1]
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        total += sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        per_mean[s] = float(sums.sum() / cnts.sum())
        point += per_mean[s]
    k = len(strata)
    lo, hi = np.percentile(total / k, [CI_LOW_Q, CI_HIGH_Q])
    return {
        "n": int(sum(len(v) for v in strata.values())), "mean": float(point / k), "ci_low": float(lo), "ci_high": float(hi),
        "n_per_suite": {s: len(v) for s, v in strata.items()}, "per_suite_mean": per_mean,
    }


def gain_ci_above_zero(stat: Mapping[str, Any]) -> bool:
    """One-sided 95 % bound above 0: the 5th percentile of the bootstrap is strictly greater than 0."""
    lo = stat.get("ci_low")
    return lo is not None and lo > 0.0


def one_net_sample_pp(n: int | None) -> float:
    return 100.0 / n if n else 0.0


def non_regression_ok(
    per_suite_drops: Mapping[str, float | None], n_per_suite: Mapping[str, int | None], x_pp: float
) -> dict[str, Any]:
    """``drops <= x pp``. ``per_suite_drops``: suite -> drop in pp (positive = worse; negative = gain).

    Each suite may drop by at most max(x pp, one net sample = 100 / n pp); the pooled group (macro mean of the drops)
    by at most x pp. A suite without data (None) is missing and blocks."""
    missing = sorted(s for s, d in per_suite_drops.items() if d is None)
    have = {s: float(d) for s, d in per_suite_drops.items() if d is not None}
    violating = {}
    for s, d in have.items():
        allowed = max(x_pp, one_net_sample_pp(n_per_suite.get(s)))
        if d > allowed + EPS:
            violating[s] = {"drop_pp": d, "allowed_pp": allowed}
    pooled = float(np.mean(list(have.values()))) if have else None
    pooled_ok = pooled is not None and pooled <= x_pp + EPS
    return {
        "ok": bool(not missing and not violating and pooled_ok), "violating_suites": violating, "missing": missing,
        "pooled_drop_pp": pooled, "pooled_ok": bool(pooled_ok),
    }


def drops_from_stats(per_suite: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, float | None], dict[str, int | None]]:
    """(drops in pp, n) per suite from stat dicts that carry ``mean`` (fraction units, B - A) and ``n``."""
    drops = {s: (None if e.get("mean") is None else -100.0 * e["mean"]) for s, e in per_suite.items()}
    return drops, {s: e.get("n") for s, e in per_suite.items()}


def macro_group(per_suite_ids: Mapping[str, Mapping[str, Any]], suites: Iterable[str]) -> dict[str, Mapping[str, Any]]:
    return {s: per_suite_ids[s] for s in suites if s in per_suite_ids}
