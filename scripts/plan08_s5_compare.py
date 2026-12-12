"""plan08 S5: paired comparison of two dev runs of ``run_v7_experiments.py`` (run tags) and the E-rules that read them.

``--a`` is the reference run (the adopted levers so far), ``--b`` the candidate (one more lever / contract change on
top). Both are read from ``output/benchmark_runs/run_*_<tag>/`` (``sample_traces.jsonl`` + ``run_config.json``); no
model, GPU or LM Studio is used. Per suite and pooled, per arm: accuracy (the runner's official metric: the row's
``score``), paired bootstrap CI of B - A (95 %, percentile, fixed seed), truncation counts, Reader token totals and
growth, LongMemEval_S accuracy by question type. ``--rules`` evaluates E24, E16, E25, E21, E22 exactly as written in
plans/plan08.md section 1.1 (verdict ADOPT / REJECT / INCOMPLETE). Missing or unpaired samples (an id in one run only,
a cell shorter than its configured n, a required suite/arm absent) make the verdict INCOMPLETE, never a guess.

Usage:
  python scripts/plan08_s5_compare.py --a s5_base --b s5_m7 --rules E24
  python scripts/plan08_s5_compare.py --a s5_m7 --b s5_rb2 --rules E16
  python scripts/plan08_s5_compare.py --a s5_rb2 --b s5_k --rules E21 --e21-item P8-K
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import plan08_stats as stats  # noqa: E402

RUNS_DIR = ROOT / "output" / "benchmark_runs"
DEFAULT_OUT = "output/v8_runs/EXP-45/s5_compare"
TRACE_NAME = "sample_traces.jsonl"
FULL_TRACE_NAME = "sample_traces_full.jsonl"
RUN_CONFIG_NAME = "run_config.json"
N_BOOT = stats.N_BOOT
SEED = stats.SEED
EPS = 1e-9

R1_R4_SUITES: tuple[str, ...] = (
    "ruler_niah_multikey_2", "ruler_niah_multikey_3", "babilong_qa1",
    "babilong_qa2", "babilong_qa3", "ruler_vt",
    "musique_corpus", "2wikimultihopqa_corpus", "hotpotqa_corpus",
    "babilong_qa15", "babilong_qa16",
)  # fmt: skip
NATURAL_MAIN_SUITES: tuple[str, ...] = ("musique_corpus", "2wikimultihopqa_corpus", "hotpotqa_corpus", "longmemeval_s")
LME = "longmemeval_s"
LME_STATE_TYPES: tuple[str, ...] = ("temporal-reasoning", "knowledge-update")
E24_ARMS: tuple[str, ...] = ("dentate", "hybrid_rag")
E24_MAX_TOKEN_GROWTH = 0.15
E16_MAX_QA12_DROP_PP = 2.0
E16_QA3_STREAM1_MIN = 0.70
E16_LME_OTHER_DROP_PP = 5.0
E21_MAX_OTHER_DROP_PP = 2.0
E25_MAX_DROP_PP = 2.0
E22_MIN_GAIN_PP = 10.0
E9_MAX_FLIP_RATE = 0.01  # plans/plan08.md E9: correct -> wrong flips of the retry <= 1 % of answers
E22_TARGETS: tuple[str, ...] = ("babilong_qa15", "babilong_qa16")  # plans/plan08.md E22
E21_TARGETS: dict[str, tuple[str, ...]] = {  # accuracy targets per item (plans/plan08.md E21)
    "P8-K": ("babilong_qa1", "babilong_qa2"),
    "S1-H": ("babilong_qa1", "babilong_qa2", "babilong_qa3"),
    "P8-M4": ("ruler_vt",),
    "P8-J(a)": ("babilong_qa1", "babilong_qa2", "babilong_qa3", LME),
}
ADOPT, REJECT, INCOMPLETE = "ADOPT", "REJECT", "INCOMPLETE"


# --------------------------------------------------------------------------- loading


def find_run_dir(tag: str, runs_dir: Path = RUNS_DIR) -> Path | None:
    """Newest run directory whose tag matches EXACTLY (``run_<YYYYMMDD>_<HHMMSS>_<tag>``; a tag that merely ends with
    ``tag`` does not match), or ``tag`` itself when it is a directory path."""
    if Path(tag).is_dir():
        return Path(tag)
    if not Path(runs_dir).exists():
        return None
    pat = re.compile(r"^run_\d{8}_\d{6}_" + re.escape(tag) + r"$")
    cands = sorted(p for p in Path(runs_dir).iterdir() if p.is_dir() and pat.match(p.name))
    return cands[-1] if cands else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _is_call_error(row: Mapping[str, Any]) -> bool:
    return row.get("finish_reason") == "error"


class Run:
    """Scored rows of one run: last row wins per (suite, arm, sample); rows of a stale cell hash and call errors drop."""

    def __init__(self, tag: str, rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any] | None = None,
                 run_dir: Path | None = None):
        self.tag = tag
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self._prompt_hashes: dict[tuple[str, str, str], str] | None = None
        self._prompt_hashes_loaded = False
        self.config = dict(config or {})
        split = self.config.get("split")
        if split is not None and split != "dev":
            raise ValueError(f"run {tag!r} has split {split!r}: only dev runs may be compared here (G16)")
        cells = self.config.get("cells") or []
        self.cell_n: dict[tuple[str, str], int] = {(c["suite"], c["arm"]): int(c["n"]) for c in cells}
        hashes = {(c["suite"], c["arm"]): c.get("cell_hash") for c in cells}
        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in rows:
            if _is_call_error(r) or "suite" not in r or "arm_id" not in r or "sample_id" not in r:
                continue
            want = hashes.get((r["suite"], r["arm_id"]))
            if want is not None and r.get("cell_hash") != want:
                continue
            by_key[(r["suite"], r["arm_id"], r["sample_id"])] = dict(r)
        self.rows = by_key
        rs = self.config.get("reader_settings") or {}
        self.cap = int(rs.get("reasoning_cap") or self.config.get("reasoning_cap") or 500)

    @classmethod
    def load(cls, tag: str, runs_dir: Path = RUNS_DIR) -> "Run":
        d = find_run_dir(tag, runs_dir)
        if d is None:
            raise FileNotFoundError(f"no run directory for tag {tag!r} under {runs_dir}")
        cfg_path = d / RUN_CONFIG_NAME
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return cls(tag, _read_jsonl(d / TRACE_NAME), cfg, run_dir=d)

    def first_prompt_hashes(self) -> dict[tuple[str, str, str], str] | None:
        """(suite, arm, sample_id) -> sha1 of the first-round Reader prompt, read lazily (and streamed: only the hash is
        kept) from ``sample_traces_full.jsonl``; None when the run has no full traces."""
        if self._prompt_hashes_loaded:
            return self._prompt_hashes
        self._prompt_hashes_loaded = True
        path = self.run_dir / FULL_TRACE_NAME if self.run_dir is not None else None
        if path is None or not path.exists():
            return None
        out: dict[tuple[str, str, str], str] = {}
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                calls = r.get("reader_calls") or []
                if "suite" not in r or "arm_id" not in r or "sample_id" not in r or not calls:
                    continue
                prompt = calls[0].get("prompt")
                if prompt is None:
                    continue
                out[(r["suite"], r["arm_id"], r["sample_id"])] = hashlib.sha1(str(prompt).encode("utf-8")).hexdigest()
        self._prompt_hashes = out
        return out

    def arms(self) -> list[str]:
        return sorted({a for _, a, _ in self.rows})

    def suites(self) -> list[str]:
        return sorted({s for s, _, _ in self.rows})

    def ids(self, suite: str, arm: str) -> list[str]:
        return [i for (s, a, i) in self.rows if s == suite and a == arm]

    def row(self, suite: str, arm: str, sample_id: str) -> dict[str, Any]:
        return self.rows[(suite, arm, sample_id)]


# --------------------------------------------------------------------------- statistics


def paired_bootstrap(diffs: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """One stratum: mean paired difference B - A (pp for 0/1 scores) and its 90 % two-sided bootstrap interval; ``ci_low_pp``
    is the one-sided 95 % bound the rules gate on (plan08 convention, ``plan08_stats``)."""
    return _pp(stats.stratified_paired_bootstrap({"_": list(diffs)}, n_boot, seed))


def _pp(r: Mapping[str, Any]) -> dict[str, Any]:
    if r["mean"] is None:
        return {"n_pairs": 0, "diff_pp": None, "ci90_pp": [None, None], "ci_low_pp": None, "n_per_suite": {}}
    return {
        "n_pairs": r["n"], "diff_pp": 100.0 * r["mean"], "ci90_pp": [100.0 * r["ci_low"], 100.0 * r["ci_high"]],
        "ci_low_pp": 100.0 * r["ci_low"], "n_per_suite": r["n_per_suite"],
    }


def mean_pct(values: Sequence[float]) -> float | None:
    return float(100.0 * np.mean(list(values))) if len(values) else None


# --------------------------------------------------------------------------- pairing


class Unpaired(Exception):
    """A required comparison cannot be made on identical samples."""


def pairing_problems(a: Run, b: Run, suites: Sequence[str], arms: Sequence[str]) -> list[str]:
    """Reasons the (suite, arm) cells cannot be compared pairwise: absent, id sets differ, shorter than the cell's n."""
    out: list[str] = []
    for s in suites:
        for arm in arms:
            ia, ib = set(a.ids(s, arm)), set(b.ids(s, arm))
            if not ia and not ib:
                out.append(f"{arm}/{s}: no rows in either run")
                continue
            if ia != ib:
                out.append(f"{arm}/{s}: unpaired ({len(ia - ib)} only in {a.tag}, {len(ib - ia)} only in {b.tag})")
            for run, ids in ((a, ia), (b, ib)):
                n = run.cell_n.get((s, arm))
                if n is not None and len(ids) != n:
                    out.append(f"{arm}/{s}: {run.tag} has {len(ids)} of {n} configured samples")
    return out


def paired_groups(
    a: Run, b: Run, suites: Sequence[str], arms: Sequence[str], value: Any = None, ids: Mapping[str, set] | None = None
) -> dict[str, dict[str, list[float]]]:
    """suite -> {sample_id: [B - A per arm]}: arms pooled together are resampled by sample id (they move together).
    ``value(row)`` defaults to the row score; ``ids`` optionally restricts the ids per suite."""
    val = value or (lambda r: float(r["score"]))
    out: dict[str, dict[str, list[float]]] = {}
    for s in suites:
        for sid in sorted({i for arm in arms for i in set(a.ids(s, arm)) & set(b.ids(s, arm))}):
            if ids is not None and sid not in ids.get(s, set()):
                continue
            d = [float(val(b.row(s, arm, sid))) - float(val(a.row(s, arm, sid))) for arm in arms
                 if (s, arm, sid) in a.rows and (s, arm, sid) in b.rows]
            if d:
                out.setdefault(s, {})[sid] = d
    return out


def paired_scores(a: Run, b: Run, suites: Sequence[str], arms: Sequence[str]) -> tuple[list[float], list[float]]:
    xa: list[float] = []
    xb: list[float] = []
    for arm in arms:
        for s in suites:
            for sid in sorted(set(a.ids(s, arm)) & set(b.ids(s, arm))):
                xa.append(float(a.row(s, arm, sid)["score"]))
                xb.append(float(b.row(s, arm, sid)["score"]))
    return xa, xb


def group_stat(a: Run, b: Run, suites: Sequence[str], arms: Sequence[str], value: Any = None) -> dict[str, Any]:
    """Macro (over suites) paired difference of the rule's group with the stratified bootstrap bounds; accuracies of
    A and B are the plain means over the paired rows."""
    g = paired_groups(a, b, suites, arms, value)
    res = _pp(stats.stratified_paired_bootstrap(g))
    val = value or (lambda r: float(r["score"]))
    ra = [val(a.row(s, arm, i)) for s in g for i in g[s] for arm in arms if (s, arm, i) in a.rows]
    rb = [val(b.row(s, arm, i)) for s in g for i in g[s] for arm in arms if (s, arm, i) in b.rows]
    res["acc_a_pct"], res["acc_b_pct"] = mean_pct(ra), mean_pct(rb)
    return res


def _diff_stat(xa: Sequence[float], xb: Sequence[float]) -> dict[str, Any]:
    res = paired_bootstrap([y - x for x, y in zip(xa, xb)])
    res["acc_a_pct"], res["acc_b_pct"] = mean_pct(xa), mean_pct(xb)
    return res


def ci_above_zero(stat: Mapping[str, Any]) -> bool:
    """One-sided 95 % bound (5th percentile) strictly above 0."""
    lo = stat.get("ci_low_pp")
    return lo is not None and lo > 0.0


def nonreg(
    a: Run, b: Run, suites: Sequence[str], arm: str, x_pp: float, value: Any = None, ids: Mapping[str, set] | None = None,
    changed_prompts: bool = False,
) -> dict[str, Any]:
    """``drops <= x pp``: per suite at most max(x pp, one net sample of the suite's paired n), pooled (macro) at most x pp.

    ``changed_prompts`` (pre-registered amendment E21a, 2026-11-18): only rows whose first-round Reader prompt differs
    between A and B count toward a suite's drop (the rest is Reader noise on byte-identical prompts); the drop is still
    net lost samples among changed rows / the suite's full paired n * 100, with the same tolerances. The all-rows clause
    is returned alongside under ``all_rows``. Without full traces in both runs the amendment cannot be applied: the
    all-rows clause is the result and ``amendment_problems`` says so."""
    g = paired_groups(a, b, suites, [arm], value, ids)
    drops: dict[str, float | None] = {}
    ns: dict[str, int | None] = {}
    for s in suites:
        if s in g and g[s]:
            drops[s] = -100.0 * float(np.mean([v[0] for v in g[s].values()]))
            ns[s] = len(g[s])
        else:
            drops[s], ns[s] = None, None
    all_rows = stats.non_regression_ok(drops, ns, x_pp) | {"drops_pp": drops, "n": ns}
    if not changed_prompts:
        return all_rows
    ha, hb = a.first_prompt_hashes(), b.first_prompt_hashes()
    if ha is None or hb is None:
        miss = [r.tag for r, h in ((a, ha), (b, hb)) if h is None]
        return all_rows | {"mode": "all_rows_fallback", "changed_prompts_applied": False,
                           "amendment_problems": [f"E21a changed-prompt clause not applied: no {FULL_TRACE_NAME} in {', '.join(miss)}; "
                                                  "all-rows clause used"]}
    cdrops: dict[str, float | None] = {}
    n_changed: dict[str, int | None] = {}
    unknown: dict[str, int] = {}
    for s in suites:
        if not (s in g and g[s]):
            cdrops[s], n_changed[s] = None, None
            continue
        tot, k = 0.0, 0
        for sid, v in g[s].items():
            pa, pb = ha.get((s, arm, sid)), hb.get((s, arm, sid))
            if pa is None or pb is None:
                unknown[s] = unknown.get(s, 0) + 1  # identity unprovable: counted as changed (conservative)
            elif pa == pb:
                continue
            tot += float(v[0])
            k += 1
        cdrops[s] = -100.0 * tot / len(g[s])
        n_changed[s] = k
    res = stats.non_regression_ok(cdrops, ns, x_pp) | {"drops_pp": cdrops, "n": ns}
    res.update({"mode": "changed_prompts", "changed_prompts_applied": True, "n_changed": n_changed,
                "drops_changed_pp": cdrops, "drops_all_rows_pp": drops, "all_rows": all_rows,
                "identity_unknown_counted_as_changed": unknown})
    return res


# --------------------------------------------------------------------------- row-level measures


def is_truncation(row: Mapping[str, Any], cap: int) -> bool:
    """Reader output cut: finish_reason length, the output-token ceiling reached, thinking truncated, an input
    truncation error, or a reasoning string exactly at the per-chunk reasoning cap."""
    if row.get("finish_reason") == "length" or row.get("output_hit_ceiling") or row.get("thinking_truncated"):
        return True
    if row.get("truncation_error"):
        return True
    return cap_hits(row, cap) > 0


def cap_hits(row: Mapping[str, Any], cap: int) -> int:
    if row.get("reasoning_cap_hits") is not None and int(row.get("reasoning_cap_chars") or cap) == cap:
        return int(row["reasoning_cap_hits"])
    from src.core.reasoning_schemas import reasoning_cap_hits

    return reasoning_cap_hits(row.get("raw_completion"), cap)


def reader_tokens(row: Mapping[str, Any]) -> int:
    if row.get("reader_tokens") is not None:
        return int(row["reader_tokens"])
    return int(row.get("prompt_tokens") or 0) + int(row.get("completion_tokens") or 0)


def _flat_gold(gt: Any) -> list[str]:
    if gt is None:
        return []
    if isinstance(gt, (list, tuple)):
        return [str(x) for g in gt for x in _flat_gold(g)]
    return [str(gt)]


def asserted_value_correct(row: Mapping[str, Any]) -> bool:
    """Stream 1 asserted-value accuracy of one row: a ``Verified Current Active State`` value of the injected
    derivation equals (after answer normalisation) or contains the gold answer. No derivation counts as wrong."""
    from src.evaluation.metrics import normalize_answer

    golds = [normalize_answer(g) for g in _flat_gold(row.get("ground_truth"))]
    golds = [g for g in golds if g]
    if not golds:
        return False
    for v in row.get("stream1_asserted_values") or []:
        nv = normalize_answer(str(v))
        if nv and any(g == nv or f" {g} " in f" {nv} " for g in golds):
            return True
    return False


def derivation_present(row: Mapping[str, Any]) -> bool:
    return bool(row.get("stream1_derivation_present"))


def question_types(run: Run, suite: str, arm: str) -> dict[str, str | None]:
    return {sid: run.row(suite, arm, sid).get("question_type") for sid in run.ids(suite, arm)}


# --------------------------------------------------------------------------- report sections


def per_suite_report(a: Run, b: Run, arms: Sequence[str]) -> dict[str, Any]:
    """Accuracy per arm and suite (+ pooled) with the paired CI of B - A; unpaired cells are listed, not scored."""
    out: dict[str, Any] = {}
    for arm in arms:
        suites = sorted({s for s in a.suites() + b.suites() if set(a.ids(s, arm)) | set(b.ids(s, arm))})
        arm_rep: dict[str, Any] = {}
        ok_suites: list[str] = []
        for s in suites:
            probs = pairing_problems(a, b, [s], [arm])
            xa, xb = paired_scores(a, b, [s], [arm])
            rep = _diff_stat(xa, xb)
            rep["problems"] = probs
            arm_rep[s] = rep
            if not probs:
                ok_suites.append(s)
        arm_rep["__pooled__"] = group_stat(a, b, ok_suites, [arm])  # macro over the paired suites
        out[arm] = arm_rep
    return out


def truncation_report(run: Run, arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        rows = [r for (s, a, i), r in run.rows.items() if a == arm]
        out[arm] = {
            "rows": len(rows),
            "truncations": sum(1 for r in rows if is_truncation(r, run.cap)),
            "finish_length": sum(1 for r in rows if r.get("finish_reason") == "length"),
            "output_hit_ceiling": sum(1 for r in rows if r.get("output_hit_ceiling")),
            "reasoning_cap_rows": sum(1 for r in rows if cap_hits(r, run.cap) > 0),
            "reasoning_cap": run.cap,
        }
    return out


def token_report(a: Run, b: Run, arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        ta = sum(reader_tokens(r) for (s, x, i), r in a.rows.items() if x == arm)
        tb = sum(reader_tokens(r) for (s, x, i), r in b.rows.items() if x == arm)
        out[arm] = {"tokens_a": ta, "tokens_b": tb, "growth": (tb / ta - 1.0) if ta else None}
    return out


def lme_by_type_report(a: Run, b: Run, arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        ids = sorted(set(a.ids(LME, arm)) & set(b.ids(LME, arm)))
        if not ids:
            continue
        types = {sid: (b.row(LME, arm, sid).get("question_type") or a.row(LME, arm, sid).get("question_type")) for sid in ids}
        rep: dict[str, Any] = {}
        for t in sorted({t for t in types.values() if t}):
            sel = [sid for sid in ids if types[sid] == t]
            rep[t] = _diff_stat([float(a.row(LME, arm, i)["score"]) for i in sel], [float(b.row(LME, arm, i)["score"]) for i in sel])
        missing = [sid for sid in ids if not types[sid]]
        if missing:
            rep["__no_question_type__"] = len(missing)
        out[arm] = rep
    return out


# --------------------------------------------------------------------------- E-rules


def _verdict(rule: str, checks: list[dict[str, Any]], problems: list[str], detail: dict[str, Any] | None = None) -> dict[str, Any]:
    if problems:
        v = INCOMPLETE
    else:
        v = ADOPT if all(c["pass"] for c in checks) else REJECT
    return {"rule": rule, "verdict": v, "problems": problems, "checks": checks, **(detail or {})}


def _check(name: str, ok: bool, value: Any, required: str) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "value": value, "required": required}


def eval_e24(a: Run, b: Run, arms: Sequence[str] = E24_ARMS) -> dict[str, Any]:
    """E24: pooled dev accuracy of Dentate and Hybrid rises (one-sided 95 % bound above 0; macro over suites, ids
    resampled within suites, both arms of an id together), 0 truncations (every arm of the candidate run), at most 15 %
    more Reader tokens (Dentate + Hybrid)."""
    suites = sorted(set(a.suites()) | set(b.suites()))
    problems = pairing_problems(a, b, suites, arms)
    pooled = group_stat(a, b, suites, arms)
    per_arm = {arm: group_stat(a, b, suites, [arm]) for arm in arms}
    trunc = truncation_report(b, b.arms())
    n_trunc = sum(t["truncations"] for t in trunc.values())
    tok = token_report(a, b, arms)
    ta, tb = sum(t["tokens_a"] for t in tok.values()), sum(t["tokens_b"] for t in tok.values())
    growth = (tb / ta - 1.0) if ta else None
    if ta == 0:
        problems.append("no Reader tokens recorded in the reference run")
    checks = [
        _check("pooled Dentate+Hybrid accuracy rises (one-sided 95 % bound above 0)", ci_above_zero(pooled), pooled, "5th percentile > 0"),
        _check("0 truncations in the candidate run", n_trunc == 0, n_trunc, "== 0"),
        _check("Reader tokens grow <= 15 %", growth is not None and growth <= E24_MAX_TOKEN_GROWTH + EPS, growth, "<= 0.15"),
    ]
    return _verdict("E24", checks, problems, {"per_arm": per_arm, "truncations_by_arm": trunc, "tokens": tok})


def _suite_diff(a: Run, b: Run, suites: Sequence[str], arm: str) -> dict[str, Any]:
    return group_stat(a, b, suites, [arm])


def _lme_state_ids(a: Run, b: Run, arm: str) -> tuple[dict[str, set], dict[str, str | None], list[str]]:
    ids = sorted(set(a.ids(LME, arm)) & set(b.ids(LME, arm)))
    typed = {i: b.row(LME, arm, i).get("question_type") or a.row(LME, arm, i).get("question_type") for i in ids}
    missing = [i for i in ids if not typed[i]]
    return {LME: {i for i in ids if typed[i] in LME_STATE_TYPES}}, typed, missing


def _lme_state_stat(a: Run, b: Run, arm: str, sel: Mapping[str, set]) -> dict[str, Any]:
    return _pp(stats.stratified_paired_bootstrap(paired_groups(a, b, [LME], [arm], ids=sel)))


def _lme_other_types(a: Run, b: Run, arm: str, typed: Mapping[str, str | None], x_pp: float) -> dict[str, Any]:
    """Non-regression of every LongMemEval type outside the state types (types play the role of suites)."""
    drops: dict[str, float | None] = {}
    ns: dict[str, int | None] = {}
    for t in sorted({t for t in typed.values() if t and t not in LME_STATE_TYPES}):
        ti = [i for i in typed if typed[i] == t]
        drops[t] = -100.0 * float(np.mean([float(b.row(LME, arm, i)["score"]) - float(a.row(LME, arm, i)["score"]) for i in ti]))
        ns[t] = len(ti)
    return stats.non_regression_ok(drops, ns, x_pp) | {"drops_pp": drops, "n": ns}


_NONREG_NAME = "no other R1-R4 dev suite drops > 2 pp (max(2 pp, one net sample) per suite, 2 pp pooled)"
_NONREG_NAME_CHANGED = ("E21a amendment: " + _NONREG_NAME + ", counting only rows whose first-round Reader prompt differs "
                        "between A and B (drop = net lost samples among changed rows / suite n)")


def _nonreg_detail(nr: Mapping[str, Any]) -> dict[str, Any]:
    """Report fields of the changed-prompt amendment: the all-rows clause next to it, per-suite n/n_changed/drops."""
    if "mode" not in nr:
        return {}
    out: dict[str, Any] = {"nonreg_mode": nr["mode"]}
    if nr.get("amendment_problems"):
        out["amendment_problems"] = list(nr["amendment_problems"])
    if nr.get("changed_prompts_applied"):
        out["nonreg_all_rows"] = nr["all_rows"]
        out["nonreg_per_suite"] = {s: {"n": nr["n"][s], "n_changed": nr["n_changed"][s],
                                       "drop_changed_pp": nr["drops_changed_pp"][s], "drop_all_rows_pp": nr["drops_all_rows_pp"][s]}
                                   for s in nr["n"]}
    return out


def eval_e21(a: Run, b: Run, item: str = "P8-K", arm: str = "dentate", targets: Sequence[str] | None = None,
             changed_prompts: bool = False) -> dict[str, Any]:
    """E21: target-suite dev accuracy rises (one-sided 95 % bound above 0, macro over the targets) and no other R1-R4
    dev suite drops by more than 2 pp (max(2 pp, one net sample) per suite, 2 pp pooled)."""
    tg = tuple(targets) if targets else E21_TARGETS[item]
    others = [s for s in R1_R4_SUITES if s not in tg]
    problems = pairing_problems(a, b, list(tg) + others, [arm])
    stat = _suite_diff(a, b, tg, arm)
    nr = nonreg(a, b, others, arm, E21_MAX_OTHER_DROP_PP, changed_prompts=changed_prompts)
    checks = [
        _check(f"{'+'.join(tg)} accuracy rises (one-sided 95 % bound above 0)", ci_above_zero(stat), stat, "5th percentile > 0"),
        _check(_NONREG_NAME_CHANGED if nr.get("changed_prompts_applied") else _NONREG_NAME, nr["ok"], nr, "ok"),
    ]
    return _verdict("E21", checks, problems, {"item": item, "arm": arm, "targets": list(tg), **_nonreg_detail(nr)})


def eval_e25(a: Run, b: Run, arm: str = "dentate") -> dict[str, Any]:
    """E25: (i) the share of first prompts carrying a derivation rises on the natural main rows; (ii) LongMemEval_S
    temporal-reasoning + knowledge-update EM, or qa3 dev accuracy, rises (one-sided 95 % bound above 0); (iii) no R1-R4
    dev suite drops by more than 2 pp (max(2 pp, one net sample) per suite, 2 pp pooled)."""
    problems = pairing_problems(a, b, list(dict.fromkeys(NATURAL_MAIN_SUITES + R1_R4_SUITES)), [arm])
    ids = [(s, i) for s in NATURAL_MAIN_SUITES for i in sorted(set(a.ids(s, arm)) & set(b.ids(s, arm)))]
    share_a = float(np.mean([derivation_present(a.row(s, arm, i)) for s, i in ids])) if ids else None
    share_b = float(np.mean([derivation_present(b.row(s, arm, i)) for s, i in ids])) if ids else None
    sel, typed, missing = _lme_state_ids(a, b, arm)
    if missing:
        problems.append(f"{LME}: question_type missing on {len(missing)} row(s)")
    lme_stat = _lme_state_stat(a, b, arm, sel)
    qa3 = _suite_diff(a, b, ["babilong_qa3"], arm)
    nr = nonreg(a, b, R1_R4_SUITES, arm, E25_MAX_DROP_PP)
    checks = [
        _check("derivation share of first prompts rises on the natural main rows", share_a is not None and share_b > share_a,
               {"share_a": share_a, "share_b": share_b, "n": len(ids)}, "share_b > share_a"),
        _check("LongMemEval_S temporal-reasoning + knowledge-update EM rises OR qa3 accuracy rises (one-sided 95 % bound above 0)",
               ci_above_zero(lme_stat) or ci_above_zero(qa3), {"lme_state_types": lme_stat, "qa3": qa3}, "either 5th percentile > 0"),
        _check("no R1-R4 dev suite drops > 2 pp (max(2 pp, one net sample) per suite, 2 pp pooled)", nr["ok"], nr, "ok"),
    ]
    return _verdict("E25", checks, problems, {"arm": arm})


def eval_e22(a: Run, b: Run, arm: str = "dentate", changed_prompts: bool = False) -> dict[str, Any]:
    """E22: qa15+qa16 dev accuracy rises by >= 10 pp (one-sided 95 % bound above 0, macro over the two targets). G14 (code
    audit) is checked separately by the merge gate. The plan's pre-registered E22 text ("Adopt if qa15+qa16 dev accuracy
    rises >= 10 pp (CI above 0) and G14 passes") has NO non-regression clause, so the other-suite check is computed but
    informational only and not part of the verdict."""
    others = [s for s in R1_R4_SUITES if s not in E22_TARGETS]
    problems = pairing_problems(a, b, list(E22_TARGETS) + others, [arm])
    stat = _suite_diff(a, b, E22_TARGETS, arm)
    nr = nonreg(a, b, others, arm, E21_MAX_OTHER_DROP_PP, changed_prompts=changed_prompts)
    checks = [
        _check("qa15+qa16 accuracy rises >= 10 pp", stat["diff_pp"] is not None and stat["diff_pp"] >= E22_MIN_GAIN_PP, stat, ">= 10.0 pp"),
        _check("one-sided 95 % bound above 0", ci_above_zero(stat), stat, "5th percentile > 0"),
    ]
    info = {"name": _NONREG_NAME_CHANGED if nr.get("changed_prompts_applied") else _NONREG_NAME, "pass": bool(nr["ok"]),
            "value": nr, "required": "informational (not in the E22 verdict)", "informational": True}
    return _verdict("E22", checks, problems, {"arm": arm, "targets": list(E22_TARGETS),
                                              "note": "G14 checked by tests/test_g14_audit.py at merge",
                                              "informational_checks": [info], **_nonreg_detail(nr)})


def eval_e16(a: Run, b: Run, arm: str = "dentate") -> dict[str, Any]:
    """E16: qa1-qa2 asserted-value accuracy drops by <= 2 pp (paired ids; max(2 pp, one net sample) per suite, 2 pp pooled)
    AND (a) qa3 Stream 1 asserted-value accuracy >= 70 % and qa3 Reader accuracy improves (one-sided 95 % bound above 0),
    or (b) LongMemEval_S temporal-reasoning + knowledge-update Reader EM rises (one-sided 95 % bound above 0) with no other
    LongMemEval type dropping > 5 pp (max(5 pp, one net sample) per type, 5 pp pooled)."""
    problems = pairing_problems(a, b, ["babilong_qa1", "babilong_qa2", "babilong_qa3", LME], [arm])

    def av(r: Mapping[str, Any]) -> float:
        return 1.0 if asserted_value_correct(r) else 0.0

    nr12 = nonreg(a, b, ["babilong_qa1", "babilong_qa2"], arm, E16_MAX_QA12_DROP_PP, value=av)  # paired ids only
    g3 = paired_groups(a, b, ["babilong_qa3"], [arm], av)
    ids3 = list(g3.get("babilong_qa3", {}))
    q3a = sum(av(a.row("babilong_qa3", arm, i)) for i in ids3)
    q3b = sum(av(b.row("babilong_qa3", arm, i)) for i in ids3)
    qa3_acc = _suite_diff(a, b, ["babilong_qa3"], arm)
    qa3_ok = bool(ids3) and q3b / len(ids3) >= E16_QA3_STREAM1_MIN - EPS and ci_above_zero(qa3_acc)
    sel, typed, missing = _lme_state_ids(a, b, arm)
    if missing:
        problems.append(f"{LME}: question_type missing on {len(missing)} row(s)")
    lme_stat = _lme_state_stat(a, b, arm, sel)
    other = _lme_other_types(a, b, arm, typed, E16_LME_OTHER_DROP_PP)
    b_ok = ci_above_zero(lme_stat) and other["ok"]
    checks = [
        _check("qa1-qa2 asserted-value accuracy drops <= 2 pp (paired ids)", nr12["ok"], nr12, "ok"),
        _check("(a) qa3 Stream 1 asserted-value accuracy >= 70 % and qa3 Reader accuracy improves (one-sided 95 % bound above 0)",
               qa3_ok, {"stream1_a": f"{q3a:.0f}/{len(ids3)}", "stream1_b": f"{q3b:.0f}/{len(ids3)}", "qa3_reader": qa3_acc},
               ">= 0.70 and 5th percentile > 0"),
        _check("(b) LongMemEval_S temporal-reasoning + knowledge-update EM rises (one-sided 95 % bound above 0), no other type drops > 5 pp",
               b_ok, {"state_types": lme_stat, "other_types": other}, "5th percentile > 0 and non-regression ok"),
    ]
    flat = [checks[0], {"name": "(a) or (b)", "pass": checks[1]["pass"] or checks[2]["pass"], "value": None, "required": "either"}]
    return _verdict("E16", flat, problems, {"arm": arm, "alternatives": checks[1:], "checks_detail": checks})


def _g2d_gain(row: Mapping[str, Any]) -> float | None:
    """Final minus first-answer score of one row of a G2D / G2D_RANDOM run (``g2d_first_score`` is scored by the runner's
    own per-suite scorer); ``None`` when the row has no first score."""
    f = row.get("g2d_first_score")
    return None if f is None or row.get("score") is None else float(row["score"]) - float(f)


def _g2d_groups(run: Run, suites: Sequence[str], arms: Sequence[str]) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for s in suites:
        for sid in sorted({i for arm in arms for i in run.ids(s, arm)}):
            d = [g for arm in arms if (s, arm, sid) in run.rows for g in [_g2d_gain(run.row(s, arm, sid))] if g is not None]
            if d:
                out.setdefault(s, {})[sid] = d
    return out


def eval_e9(a: Run, b: Run, arms: Sequence[str] | None = None) -> dict[str, Any]:
    """E9 (plans/plan08.md section 2d): ``a`` is a G2D run, ``b`` the G2D_RANDOM run of the same samples. ADOPT iff
    (i) the accuracy gain of the final over the first answers on ``a`` has one-sided 95 % bound above 0 (paired by sample,
    macro over suites, the arms of an id together), (ii) that gain beats the gain of the random retry on ``b`` (paired
    bootstrap of the difference of per-sample gains, one-sided bound above 0), (iii) correct -> wrong flips are at most
    1 % of the answers of ``a``. Arms default to every arm that carries a G2D trace in both runs (the same gate and
    budget for every arm). First answers are scored by the runner's scorer (row field ``g2d_first_score``)."""
    arms = list(arms) if arms else sorted({k[1] for k, r in a.rows.items() if "g2d" in r} & {k[1] for k, r in b.rows.items() if "g2d" in r})
    suites = sorted(set(a.suites()) | set(b.suites()))
    problems: list[str] = []
    if not arms:
        problems.append("no arm carries a g2d trace in both runs")
    problems += pairing_problems(a, b, suites, arms) if arms else []
    for run, want in ((a, "gate"), (b, "random")):
        modes = {r["g2d"].get("mode") for k, r in run.rows.items() if k[1] in arms and isinstance(r.get("g2d"), dict)}
        if modes != {want}:
            problems.append(f"{run.tag}: g2d trace modes {sorted(map(str, modes))}, expected ['{want}']")
        miss = sum(1 for k, r in run.rows.items() if k[1] in arms and r.get("g2d_first_score") is None)
        if miss:
            problems.append(f"{run.tag}: {miss} row(s) without g2d_first_score")
    ga, gb = _g2d_groups(a, suites, arms), _g2d_groups(b, suites, arms)
    gain = _pp(stats.stratified_paired_bootstrap(ga))
    diff: dict[str, dict[str, list[float]]] = {}
    for s, by in ga.items():
        for sid, va in by.items():
            vb = gb.get(s, {}).get(sid)
            if vb is not None and len(vb) == len(va):
                diff.setdefault(s, {})[sid] = [x - y for x, y in zip(va, vb)]
    vs_random = _pp(stats.stratified_paired_bootstrap(diff))
    rows_a = [r for k, r in a.rows.items() if k[1] in arms]
    n = len(rows_a)
    flips = sum(1 for r in rows_a if r.get("g2d_first_score") is not None and float(r["g2d_first_score"]) >= 1.0 and float(r["score"]) < 1.0)
    fixed = sum(1 for r in rows_a if r.get("g2d_first_score") is not None and float(r["g2d_first_score"]) < 1.0 and float(r["score"]) >= 1.0)
    flip_rate = (flips / n) if n else None
    rate_a = (sum(1 for r in rows_a if (r.get("g2d") or {}).get("fired")) / n) if n else None
    rows_b = [r for k, r in b.rows.items() if k[1] in arms]
    rate_b = (sum(1 for r in rows_b if (r.get("g2d") or {}).get("fired")) / len(rows_b)) if rows_b else None
    checks = [
        _check("accuracy gain over no retry (final vs first answers, G2D run) has one-sided 95 % bound above 0", ci_above_zero(gain), gain, "5th percentile > 0"),
        _check("G2D gain beats the random retry's gain (paired, one-sided 95 % bound above 0)", ci_above_zero(vs_random), vs_random, "5th percentile > 0"),
        _check("correct -> wrong flips <= 1 % of answers", flip_rate is not None and flip_rate <= E9_MAX_FLIP_RATE + EPS, {"flips": flips, "fixed": fixed, "n": n, "rate": flip_rate}, "<= 0.01"),
    ]
    return _verdict("E9", checks, problems, {"arms": arms, "gate_fire_rate": rate_a, "random_fire_rate": rate_b})


RULES = {"E24": eval_e24, "E16": eval_e16, "E25": eval_e25, "E21": eval_e21, "E22": eval_e22, "E9": eval_e9}


def evaluate_rules(a: Run, b: Run, rules: Sequence[str], *, item: str = "P8-K", arm: str = "dentate",
                   targets: Sequence[str] | None = None, e9_arms: Sequence[str] | None = None,
                   changed_prompts: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in rules:
        key = r.upper()
        if key not in RULES:
            raise ValueError(f"unknown rule {r!r}; known: {sorted(RULES)}")
        if key == "E24":
            out[key] = eval_e24(a, b)
        elif key == "E21":
            out[key] = eval_e21(a, b, item=item, arm=arm, targets=targets, changed_prompts=changed_prompts)
        elif key == "E9":
            out[key] = eval_e9(a, b, arms=e9_arms)
        elif key == "E22":
            out[key] = eval_e22(a, b, arm=arm, changed_prompts=changed_prompts)
        else:
            out[key] = RULES[key](a, b, arm=arm)
    return out


# --------------------------------------------------------------------------- report


def build_report(a: Run, b: Run, rules: Sequence[str] = (), **kw: Any) -> dict[str, Any]:
    arms = sorted(set(a.arms()) | set(b.arms()))
    return {
        "a": a.tag, "b": b.tag,
        "reasoning_cap": {"a": a.cap, "b": b.cap},
        "metric": "row score (the runner's official per-suite metric, 0..1); differences in pp, paired bootstrap 95 % CI",
        "accuracy": per_suite_report(a, b, arms),
        "truncations": {a.tag: truncation_report(a, a.arms()), b.tag: truncation_report(b, b.arms())},
        "reader_tokens": token_report(a, b, arms),
        "longmemeval_s_by_type": lme_by_type_report(a, b, arms),
        "rules": evaluate_rules(a, b, rules, **kw) if rules else {},
    }


def _f(x: Any, nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def to_markdown(rep: Mapping[str, Any]) -> str:
    out = [f"# plan08 S5 comparison: {rep['b']} vs {rep['a']} (B - A)", "", f"Metric: {rep['metric']}.", ""]
    for arm, suites in rep["accuracy"].items():
        out += [f"## Accuracy, arm {arm}", "", "| suite | n | A % | B % | diff pp | CI90 pp | note |", "| --- | --: | --: | --: | --: | --- | --- |"]
        for s, r in suites.items():
            lo, hi = r["ci90_pp"]
            note = "; ".join(r.get("problems", [])) or ""
            out.append(f"| {s} | {r['n_pairs']} | {_f(r['acc_a_pct'])} | {_f(r['acc_b_pct'])} | {_f(r['diff_pp'])} | [{_f(lo)}, {_f(hi)}] | {note} |")
        out.append("")
    out += ["## Truncations and Reader tokens", "", "| arm | trunc A | trunc B | tokens A | tokens B | growth |", "| --- | --: | --: | --: | --: | --: |"]
    ta, tb = rep["truncations"][rep["a"]], rep["truncations"][rep["b"]]
    for arm, t in rep["reader_tokens"].items():
        g = t["growth"]
        out.append(f"| {arm} | {ta.get(arm, {}).get('truncations', '-')} | {tb.get(arm, {}).get('truncations', '-')} | {t['tokens_a']} | {t['tokens_b']} | {'-' if g is None else f'{100 * g:+.1f} %'} |")
    out.append("")
    for arm, types in rep["longmemeval_s_by_type"].items():
        out += [f"## LongMemEval_S by question type, arm {arm}", "", "| type | n | A % | B % | diff pp | CI90 pp |", "| --- | --: | --: | --: | --: | --- |"]
        for t, r in types.items():
            if isinstance(r, dict):
                lo, hi = r["ci90_pp"]
                out.append(f"| {t} | {r['n_pairs']} | {_f(r['acc_a_pct'])} | {_f(r['acc_b_pct'])} | {_f(r['diff_pp'])} | [{_f(lo)}, {_f(hi)}] |")
        out.append("")
    for key, v in rep["rules"].items():
        out += [f"## {key}: {v['verdict']}", ""]
        for p in v["problems"]:
            out.append(f"- PROBLEM: {p}")
        for c in v["checks"]:
            out.append(f"- [{'x' if c['pass'] else ' '}] {c['name']} (required {c['required']})")
        for c in v.get("informational_checks", []):
            out.append(f"- (informational, not in verdict) [{'x' if c['pass'] else ' '}] {c['name']}")
        for p in v.get("amendment_problems", []):
            out.append(f"- PROBLEM: {p}")
        if "nonreg_all_rows" in v:
            nra = v["nonreg_all_rows"]
            out.append(f"- Original all-rows clause (reported only{'' if v['rule'] == 'E22' else ', replaced by the E21a clause above'}): "
                       f"{'pass' if nra['ok'] else 'FAIL'}, violating {sorted(nra['violating_suites'])}, pooled drop {_f(nra['pooled_drop_pp'])} pp")
            out += ["", "| suite | n | n_changed | drop changed-prompt rows pp | drop all rows pp |", "| --- | --: | --: | --: | --: |"]
            for s, r in v["nonreg_per_suite"].items():
                out.append(f"| {s} | {r['n']} | {r['n_changed']} | {_f(r['drop_changed_pp'])} | {_f(r['drop_all_rows_pp'])} |")
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="reference run tag (or run directory)")
    p.add_argument("--b", required=True, help="candidate run tag (or run directory)")
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--rules", default="", help="comma list of E24,E16,E25,E21,E22,E9 to evaluate (E9: --a the G2D run, --b the G2D_RANDOM run)")
    p.add_argument("--e9-arms", default=None, help="comma list of arms E9 reads (default: every arm with a g2d trace in both runs)")
    p.add_argument("--e21-item", default="P8-K", choices=sorted(E21_TARGETS), help="E21 target set of the item decided")
    p.add_argument("--e21-targets", default=None, help="comma list overriding the E21 target suites")
    p.add_argument("--arm", default="dentate", help="arm the lever rules (E16, E21, E25) read")
    p.add_argument("--nonreg-changed-prompts", action="store_true",
                   help="E21a amendment: E21/E22 non-regression counts only rows whose first-round Reader prompt differs between A and B "
                        "(needs sample_traces_full.jsonl in both runs; otherwise falls back to all rows and reports a problem)")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    ns = p.parse_args(argv)
    runs_dir = Path(ns.runs_dir)
    a, b = Run.load(ns.a, runs_dir), Run.load(ns.b, runs_dir)
    rules = [r.strip().upper() for r in ns.rules.split(",") if r.strip()]
    targets = [t.strip() for t in ns.e21_targets.split(",")] if ns.e21_targets else None
    e9_arms = [t.strip() for t in ns.e9_arms.split(",") if t.strip()] if ns.e9_arms else None
    rep = build_report(a, b, rules, item=ns.e21_item, arm=ns.arm, targets=targets, e9_arms=e9_arms,
                       changed_prompts=ns.nonreg_changed_prompts)
    out = Path(ns.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{ns.a}_vs_{ns.b}"
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / f"{stem}.md").write_text(to_markdown(rep), encoding="utf-8")
    for key, v in rep["rules"].items():
        print(f"{key}: {v['verdict']}" + (f" ({'; '.join(v['problems'][:3])})" if v["problems"] else ""))
        for p_ in v.get("amendment_problems", []):
            print(f"  PROBLEM: {p_}")
        for s_, r_ in (v.get("nonreg_per_suite") or {}).items():
            print(f"  nonreg {s_}: n={r_['n']} n_changed={r_['n_changed']} drop_changed={_f(r_['drop_changed_pp'])} pp drop_all={_f(r_['drop_all_rows_pp'])} pp")
    print(f"wrote {out / (stem + '.json')} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
