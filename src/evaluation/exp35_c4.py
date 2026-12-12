"""EXP-35 (plan07 S3): C4 "no floor or ceiling" measurement of the Base LLM on the dev split.

C4: the Base LLM (full document, LFM3) scores between 10% and 90% on dev, and above chance on multiple-choice
suites. D2: a suite that fails C4 on dev is replaced by the next candidate in the same row.

This module holds everything that is testable without LM Studio: the candidate list, dev-sample selection in
split order, the resumable per-sample runner (given an already-built ``base_llm`` arm), trace I/O, the C4
analysis (``analyze``) and the integrity gates (``c4_gates.json`` via ``GateVerifier``; the S3 ``gates.json`` is
written later by the orchestrator). ``scripts/run_c4_dev.py`` is the CLI that loads the Reader and drives it.

Truncation policy (not invented here, it is ``BaseLLMArm.evaluate_sample``). The runner now always passes
``context_window_tokens`` = loaded reader context (orchestrator decision, LongBench/InfBench/HELMET convention), so
over-length documents are head_tail-packed on LFM3 too and fitting documents keep a byte-identical prompt.
Without the setting the arm
never truncates the document; above ``max_context_words`` (200,000) it records an INPUT_CONTEXT_TRUNCATED error and
still sends the full prompt. Only with ``context_window_tokens`` (secondary Qwen) is the document head_tail-packed to
``window - max_tokens - 2048`` tokens. ``truncated_input`` mirrors the arm's ``truncated``/``truncated_by_design``
flag; ``input_exceeds_context`` is the separate cl100k-based flag "prompt does not fit the loaded context".
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

from src.core.paths import data_path
from src.core.gates import GateVerifier
from src.evaluation.plan07_suites.registry import PLAN07_SUITES, score_plan07, score_plan07_all

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_ID = "EXP-35"
EXP_DIR = REPO_ROOT / "output" / "v7_runs" / EXP_ID
SPLIT_PATH = data_path("splits", "plan07_dev_test.json")
RUNS_DIR = REPO_ROOT / "output" / "benchmark_runs"
TRACE_NAME = "sample_traces.jsonl"
META_NAME = "run_meta.json"
PROGRESS_NAME = "progress.json"
ERRORS_NAME = "errors.jsonl"
ARM_ID = "base_llm"
LONGMEMEVAL_DEV = "longmemeval_s"
MC_CHANCE: dict[str, float] = {"infbench_en_mc": 0.25, "longbench_v2": 0.25}
C4_LOW, C4_HIGH = 0.10, 0.90
BOOTSTRAP_RESAMPLES = 2000


# --------------------------------------------------------------------------- suites and split


def is_corpus_suite(name: str, sample: Any | None = None) -> bool:
    """Corpus suites (context in a shared corpus, empty ``context_text``) are not measurable per question."""
    if name.endswith("_corpus"):
        return True
    if sample is not None:
        return not (sample.context_text or "").strip() and bool((sample.metadata or {}).get("context_ref"))
    return False


def c4_proxy_of(name: str) -> str | None:
    """Per-question (distractor) suite that stands in for a corpus suite when measuring C4 (R3)."""
    return name[: -len("_corpus")] if name.endswith("_corpus") else None


# Built-in C4 cost caps (first N of the dev order), recorded as ``n_cap`` in c4_dev.json.
SUITE_CAPS: dict[str, int] = {"longbench_v2": 40, "longmemeval_s": 40}


def effective_cap(suite: str, max_per_suite: int | None = None) -> int | None:
    """Global --max-per-suite combined with the built-in per-suite cap (the smaller wins)."""
    caps = [c for c in (max_per_suite, SUITE_CAPS.get(suite)) if c is not None]
    return min(caps) if caps else None


def candidate_suites() -> list[str]:
    """Registry suites with role primary or replacement (not sanity / scaling), the R3 distractor suites (the C4
    proxy of the corpus suites) and longmemeval_s."""
    out = [
        n
        for n, e in PLAN07_SUITES.items()
        if (e["role"] in ("primary", "replacement") and e["row"] != "scaling")
        or (e["role"] == "distractor" and e["row"] == "R3")
    ]
    if LONGMEMEVAL_DEV not in out:
        out.append(LONGMEMEVAL_DEV)
    return out


def resolve_suites(arg: str) -> list[str]:
    names = (
        candidate_suites()
        if arg.strip().lower() == "all-candidates"
        else [s.strip() for s in arg.split(",") if s.strip()]
    )
    unknown = [n for n in names if n not in PLAN07_SUITES]
    if unknown:
        raise ValueError(f"unknown plan07 suite(s): {unknown}")
    return list(dict.fromkeys(names))


def load_split(path: Path | str = SPLIT_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_split_hash(split: dict[str, Any]) -> str:
    """Same canonical hash as ``scripts/make_plan07_split.split_hash`` (dev/test lists only)."""
    suites = split["suites"]
    canon = {s: {"dev": e["dev"], "test": e["test"]} for s, e in sorted(suites.items())}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def split_hash_status(split: dict[str, Any]) -> dict[str, Any]:
    stored, computed = split.get("split_hash"), compute_split_hash(split)
    return {"stored": stored, "computed": computed, "match": stored == computed}


def dev_ids(split: dict[str, Any], suite: str, max_per_suite: int | None = None) -> list[str]:
    ids = list(split["suites"][suite]["dev"])
    cap = effective_cap(suite, max_per_suite)
    return ids[:cap] if cap is not None else ids


def select_dev_samples(samples: list[Any], ids: list[str]) -> list[Any]:
    """The dev samples in *split order* (the order of ``ids``), not file order."""
    by_id = {s.sample_id: s for s in samples}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} dev id(s) missing from the suite file, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def load_dev_samples(suite: str, split: dict[str, Any], max_per_suite: int | None = None) -> list[Any]:
    from src.evaluation.benchmarks import CanonicalIJCAISuiteLoader

    samples = CanonicalIJCAISuiteLoader(offline_mode=True).load_plan07_suite(suite, include_addenda=False)
    return select_dev_samples(samples, dev_ids(split, suite, max_per_suite))


def count_tokens(text: str) -> int:
    from src.evaluation.budget import TokenBudgeter

    return TokenBudgeter.count_tokens(text)


# --------------------------------------------------------------------------- trace I/O


def _ends_mid_line(path: Path) -> bool:
    """True when ``path`` is non-empty and its last byte is not a newline (crash mid-write left a partial line)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            if fh.tell() == 0:
                return False
            fh.seek(-1, 2)
            return fh.read(1) != b"\n"
    except OSError:
        return False


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A partial last line (crash mid-write) must not swallow this row: terminate it first (readers skip it).
    lead = "\n" if _ends_mid_line(path) else ""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(lead + json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


CALL_ERROR_FINISH = "error"
MAX_CONSECUTIVE_CALL_ERRORS = 3


class ReaderCallErrorAbort(RuntimeError):
    """Raised after ``MAX_CONSECUTIVE_CALL_ERRORS`` failed Reader calls in a row (e.g. the model crashed)."""


def is_call_error(row: dict[str, Any]) -> bool:
    """A trace row whose Reader call failed (HTTP error, model unloaded): not a scored answer.

    EXP-35 incident 4: the Reader crashed mid-run, the arm caught the HTTP 400 and returned a result with
    ``finish_reason == "error"`` and score 0; 334 such rows were traced and would have been skipped by
    ``--resume`` and counted as wrong answers. Such rows are kept on disk (never deleted) but never count.
    """
    if row.get("finish_reason") == CALL_ERROR_FINISH:
        return True
    # A request refused client-side before it was sent (EXP-35 incident 7: admission over-reserved packed
    # over-length prompts): no prompt reached the Reader, so there is no answer to score. The refusal itself
    # stays reported in truncation_errors.jsonl (G1).
    return row.get("finish_reason") == "prompt_truncated" and not row.get("prompt_tokens")


def done_ids(trace_path: Path, suite: str, backbone: str) -> set[str]:
    """Sample ids already traced for the same suite and backbone (what ``--resume`` skips); call errors excluded."""
    return {
        r["sample_id"]
        for r in read_jsonl(trace_path)
        if r.get("suite") == suite and r.get("backbone") == backbone and "sample_id" in r and not is_call_error(r)
    }


def find_run_dir(tag: str, runs_dir: Path = RUNS_DIR) -> Path | None:
    cands = sorted(Path(runs_dir).glob(f"run_*_{tag}")) if Path(runs_dir).exists() else []
    return cands[-1] if cands else None


RUN_LOCK_NAME = ".run.lock"


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except Exception:  # noqa: BLE001
        # No psutil: never probe with os.kill(pid, 0) -- on Windows that calls TerminateProcess and kills the holder.
        # Treat the holder as alive; a stale lock is then removed by hand (the error names the lock file).
        return True


def acquire_run_lock(run_dir: Path) -> Path:
    """One writer per run dir. EXP-45 s5_s1h: two ``--resume`` processes ran on the same run dir at once; each built
    its skip set at start-up and appended the same samples (158 duplicate rows). Creates ``<run_dir>/.run.lock``
    (holder pid) atomically; raises ``RuntimeError`` if a live process holds it; a lock of a dead pid is replaced.
    Released by ``release_run_lock`` (also registered with ``atexit``)."""
    import atexit

    lock = Path(run_dir) / RUN_LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock.read_text(encoding="utf-8").strip() or 0)
            except (OSError, ValueError):
                holder = 0
            if holder and holder != os.getpid() and _pid_alive(holder):
                raise RuntimeError(f"run dir {run_dir} is in use by pid {holder} ({lock}); refusing a second writer")
            try:
                lock.unlink()
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        atexit.register(release_run_lock, lock)
        return lock
    raise RuntimeError(f"could not acquire {lock}")


def release_run_lock(lock: Path) -> None:
    try:
        if Path(lock).read_text(encoding="utf-8").strip() == str(os.getpid()):
            Path(lock).unlink()
    except OSError:
        pass


def new_run_dir(tag: str, runs_dir: Path = RUNS_DIR) -> Path:
    d = Path(runs_dir) / f"run_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_trace_row(
    sample: Any,
    res: Any,
    *,
    backbone: str,
    tag: str,
    wall_ms: float,
    context_tokens: int | None,
    doc_tokens_cl100k: int,
    split_hash: str,
) -> dict[str, Any]:
    """One sample_traces.jsonl line: plan06-style fields at the top level (watchdog reads ``schema_valid``)."""
    md = res.metadata or {}
    suite = sample.suite
    score = score_plan07(suite, res.predicted_answer, sample)
    prompt_tokens = int(md.get("prompt_tokens") or 0)
    truncated = bool(md.get("truncated_by_design") or md.get("truncated"))
    kept = 1.0
    if truncated and doc_tokens_cl100k:
        window = int(md.get("context_window_tokens") or 0)
        doc_budget = window - int(md.get("max_tokens") or 0) - 2048  # the arm's head_tail budget
        if md.get("doc_budget_tokens"):  # the budget actually packed (smaller if admission needed an extra cut)
            doc_budget = int(md["doc_budget_tokens"])
        kept = max(0.0, min(1.0, doc_budget / doc_tokens_cl100k))
    arm_trace = {
        "arm_id": ARM_ID,
        "passed": score >= 1.0,
        "prediction": res.predicted_answer,
        "raw_completion": res.raw_response,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": int(md.get("completion_tokens") or 0),
        "thinking_truncated": bool(md.get("thinking_truncated", False)),
        "schema_valid": md.get("schema_valid"),
        "finish_reason": md.get("finish_reason", ""),
        "output_hit_ceiling": bool(md.get("output_hit_ceiling", False)),
        "config_id": md.get("config_id", ""),
        "max_tokens": md.get("max_tokens", 0),
        "reader_ms": md.get("reader_ms", 0.0),
        "total_latency_ms": res.latency_ms,
    }
    return {
        "config_id": md.get("config_id", ""),
        "schema_valid": md.get("schema_valid"),
        "sample_id": sample.sample_id,
        "suite": suite,
        "backbone": backbone,
        "tag": tag,
        "arm_id": ARM_ID,
        "query": sample.query,
        "ground_truth": sample.ground_truth,
        "prediction": res.predicted_answer,
        "raw_completion": res.raw_response,
        "score": score,
        "scores_all": score_plan07_all(suite, res.predicted_answer, sample),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": arm_trace["completion_tokens"],
        "thinking_tokens": int(md.get("thinking_tokens") or 0),
        "thinking_truncated": arm_trace["thinking_truncated"],
        "finish_reason": arm_trace["finish_reason"],
        "output_hit_ceiling": arm_trace["output_hit_ceiling"],
        "max_tokens": arm_trace["max_tokens"],
        "reader_ms": md.get("reader_ms", 0.0),
        "wall_ms": wall_ms,
        "truncated_input": truncated,
        "kept_fraction": kept,
        "doc_tokens_cl100k": doc_tokens_cl100k,
        "context_tokens": context_tokens,
        "input_exceeds_context": bool(context_tokens and doc_tokens_cl100k > context_tokens),
        "truncation_error": md.get("truncation_error"),
        "split_hash": split_hash,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "arm_traces": {ARM_ID: arm_trace},
    }


# --------------------------------------------------------------------------- runner


def write_progress(run_dir: Path, state: dict[str, Any]) -> None:
    (Path(run_dir) / PROGRESS_NAME).write_text(json.dumps(state, indent=2), encoding="utf-8")


async def run_suite(
    arm: Any,
    suite: str,
    samples: list[Any],
    *,
    run_dir: Path,
    backbone: str,
    tag: str,
    split_hash: str,
    context_tokens: int | None,
    resume: bool,
    progress: dict[str, Any] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Run ``arm.evaluate_sample`` on ``samples`` in order (sequentially), appending one trace line per sample.

    Corpus suites are skipped (``c4_proxy_of``). A sample that raises is logged to ``errors.jsonl`` and not
    traced, so ``--resume`` retries it and the "all dev samples completed" gate fails until it succeeds.
    """
    trace_path = Path(run_dir) / TRACE_NAME
    if is_corpus_suite(suite, samples[0] if samples else None):
        return {"done": 0, "skipped_resume": 0, "errors": 0, "corpus_skipped": 1}
    already = done_ids(trace_path, suite, backbone) if resume else set()
    stats = {"done": 0, "skipped_resume": 0, "errors": 0, "corpus_skipped": 0}
    prog = progress if progress is not None else {}
    consecutive_errors = 0
    for s in samples:
        if s.sample_id in already:
            stats["skipped_resume"] += 1
            continue
        t0 = time.perf_counter()
        try:
            res = await arm.evaluate_sample(s)
        except Exception as exc:  # noqa: BLE001 - record, keep going, the gate reports it
            stats["errors"] += 1
            append_jsonl(
                Path(run_dir) / ERRORS_NAME,
                {
                    "suite": suite,
                    "sample_id": s.sample_id,
                    "backbone": backbone,
                    "error": f"{type(exc).__name__}: {exc}",
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                },
            )
            continue
        wall_ms = (time.perf_counter() - t0) * 1000.0
        doc_tokens = count_tokens(s.context_text)
        row = build_trace_row(
            s,
            res,
            backbone=backbone,
            tag=tag,
            wall_ms=wall_ms,
            context_tokens=context_tokens,
            doc_tokens_cl100k=doc_tokens,
            split_hash=split_hash,
        )
        if is_call_error(row):
            # Failed Reader call: an error line, not a trace line, so --resume retries the sample.
            stats["errors"] += 1
            consecutive_errors += 1
            append_jsonl(
                Path(run_dir) / ERRORS_NAME,
                {
                    "suite": suite,
                    "sample_id": s.sample_id,
                    "backbone": backbone,
                    "error": f"reader call error (finish_reason={CALL_ERROR_FINISH})",
                    "timestamp": row["timestamp"],
                },
            )
            if consecutive_errors >= MAX_CONSECUTIVE_CALL_ERRORS:
                raise ReaderCallErrorAbort(
                    f"{consecutive_errors} consecutive Reader call errors (last {s.sample_id}); is the model loaded?"
                )
            continue
        consecutive_errors = 0
        append_jsonl(trace_path, row)
        stats["done"] += 1
        prog.update({"suite": suite, "last_sample_id": s.sample_id, "updated": row["timestamp"]})
        prog["completed_total"] = int(prog.get("completed_total", 0)) + 1
        write_progress(run_dir, prog)
        if on_row is not None:
            on_row(row)
    return stats


# --------------------------------------------------------------------------- analysis


def bootstrap_ci(
    values: list[float], n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 20261111
) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return means[int(0.025 * n_resamples)], means[min(n_resamples - 1, int(0.975 * n_resamples))]


def c4_verdict(acc: float, chance: float) -> bool:
    """C4: 10% <= accuracy <= 90% and above chance."""
    return C4_LOW <= acc <= C4_HIGH and acc > chance


def analyze(
    run_dir: Path | str | None = None,
    *,
    tag: str | None = None,
    out_dir: Path | str = EXP_DIR,
    split_path: Path | str = SPLIT_PATH,
    runs_dir: Path | str = RUNS_DIR,
    write: bool = True,
) -> dict[str, Any]:
    """Aggregate the traces of one run into c4_dev.json / c4_dev.md and write c4_gates.json."""
    if run_dir is None:
        run_dir = find_run_dir(tag or "", Path(runs_dir)) if tag else None
    if run_dir is None:
        raise FileNotFoundError("no run directory found (pass run_dir or a tag with an existing run)")
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / META_NAME).read_text(encoding="utf-8")) if (run_dir / META_NAME).exists() else {}
    split = load_split(split_path)
    sh = split_hash_status(split)
    backbone = meta.get("backbone")
    max_per = meta.get("max_per_suite")
    suites = meta.get("suites") or sorted({r["suite"] for r in read_jsonl(run_dir / TRACE_NAME)})
    rows_all = read_jsonl(run_dir / TRACE_NAME)
    errors = read_jsonl(run_dir / ERRORS_NAME)

    results: dict[str, Any] = {}
    for suite in suites:
        proxy = c4_proxy_of(suite)
        if is_corpus_suite(suite):
            results[suite] = {
                "status": "skipped",
                "reason": "corpus suite (no per-question context)",
                "c4_proxy_of": proxy,
            }
            continue
        by_id: dict[str, dict[str, Any]] = {}
        for r in rows_all:
            if r.get("suite") == suite and (backbone is None or r.get("backbone") == backbone):
                if is_call_error(r):
                    continue  # failed Reader call (kept on disk), never a result
                by_id[r["sample_id"]] = r  # last trace wins
        rows = list(by_id.values())
        expected = len(dev_ids(split, suite, max_per)) if suite in split["suites"] else len(rows)
        scores = [float(r["score"]) for r in rows]
        acc = sum(scores) / len(scores) if scores else float("nan")
        lo, hi = bootstrap_ci(scores)
        chance = MC_CHANCE.get(suite, 0.0)
        complete = len(rows) >= expected and expected > 0
        if not rows:
            verdict = "incomplete"
        else:
            verdict = ("pass" if c4_verdict(acc, chance) else "fail") if complete else "incomplete"
        n = len(rows)
        results[suite] = {
            "status": "measured",
            "row": PLAN07_SUITES[suite]["row"],
            "role": PLAN07_SUITES[suite]["role"],
            "metric": PLAN07_SUITES[suite]["metric"],
            "n": n,
            "n_expected": expected,
            "n_cap": effective_cap(suite, max_per),
            "complete": complete,
            "accuracy": acc,
            "ci95": [lo, hi],
            "chance": chance,
            "multiple_choice": suite in MC_CHANCE,
            "verdict": verdict,
            "c4_pass": verdict == "pass",
            "above_chance": (acc > chance) if rows else None,
            "truncated_input_fraction": (sum(bool(r.get("truncated_input")) for r in rows) / n) if n else None,
            "input_exceeds_context_fraction": (sum(bool(r.get("input_exceeds_context")) for r in rows) / n)
            if n
            else None,
            "mean_kept_fraction": (sum(float(r.get("kept_fraction", 1.0)) for r in rows) / n) if n else None,
            "schema_violations": sum(1 for r in rows if r.get("schema_valid") is False),
            "thinking_truncations": sum(1 for r in rows if r.get("thinking_truncated")),
            "mean_wall_s": (sum(float(r.get("wall_ms", 0.0)) for r in rows) / n / 1000.0) if n else None,
            "prompt_tokens_total": sum(int(r.get("prompt_tokens") or 0) for r in rows),
        }
    for suite, res in results.items():  # corpus suites inherit the verdict of their per-question proxy
        proxy = res.get("c4_proxy_of")
        if proxy:
            res["c4_proxy_verdict"] = results.get(proxy, {}).get("verdict")

    measured = {k: v for k, v in results.items() if v["status"] == "measured"}
    expected_total = sum(v["n_expected"] for v in measured.values())
    completed_total = sum(min(v["n"], v["n_expected"]) for v in measured.values())
    meta_hash = meta.get("split_hash")

    gv = GateVerifier(EXP_ID, output_dir=out_dir)
    gv.check(
        "all_dev_samples_completed",
        completed_total,
        "==",
        expected_total,
        f"{completed_total}/{expected_total} dev samples traced; {len(errors)} error line(s) in {ERRORS_NAME}",
    )
    gv.check(
        "schema_violations",
        sum(v["schema_violations"] for v in measured.values()),
        "==",
        0,
        "schema_valid == false (G9)",
    )
    gv.check(
        "thinking_truncations",
        sum(v["thinking_truncations"] for v in measured.values()),
        "==",
        0,
        "thinking_truncated (G1)",
    )
    gv.check(
        "single_reader_instance",
        meta.get("max_reader_instances"),
        "==",
        1,
        "non-embedder LLM instances seen in `lms ps` at start and end of the run (S1 hygiene)",
    )
    gv.check(
        "split_hash_matches",
        bool(sh["match"]) and (meta_hash in (None, sh["computed"]) if meta else False),
        "==",
        True,
        f"file stored={sh['stored']} computed={sh['computed']} run={meta_hash}",
    )

    out = {
        "exp": EXP_ID,
        "run_dir": str(run_dir),
        "backbone": backbone,
        "tag": meta.get("tag", tag),
        "max_per_suite": max_per,
        "split_hash": sh["computed"],
        "criteria": {"low": C4_LOW, "high": C4_HIGH, "above_chance_for_mc": True},
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "n_pass": sum(1 for v in measured.values() if v["verdict"] == "pass"),
        "n_fail": sum(1 for v in measured.values() if v["verdict"] == "fail"),
        "n_incomplete": sum(1 for v in measured.values() if v["verdict"] == "incomplete"),
        "suites": results,
        "gates_all_passed": gv.all_passed,
    }
    if write:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "c4_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        (od / "c4_dev.md").write_text(render_md(out), encoding="utf-8")
        gv.write_json(od / "c4_gates.json")
    return out


def render_md(out: dict[str, Any]) -> str:
    lines = [
        f"# EXP-35 C4 on dev (Base LLM, {out.get('backbone')})",
        "",
        f"Run: `{out['run_dir']}`  |  split_hash `{out['split_hash'][:12]}`  |  "
        f"pass {out['n_pass']}, fail {out['n_fail']}, "
        f"incomplete {out['n_incomplete']}  |  integrity gates all passed: {out['gates_all_passed']}",
        "",
        "C4: 10% <= accuracy <= 90% and above chance (multiple-choice suites).",
        "",
        "| suite | row | n | accuracy | 95% CI | chance | truncated | exceeds ctx | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    def _num(v: Any, fmt: str = ".3f") -> str:
        """None / NaN (no samples yet) render as "-" instead of crashing the table."""
        if v is None or (isinstance(v, float) and v != v):
            return "-"
        return format(v, fmt)

    for name, r in out["suites"].items():
        if r["status"] != "measured":
            lines.append(
                f"| {name} | - | 0 | - | - | - | - | - | skipped (corpus suite; C4 proxy: {r.get('c4_proxy_of')}; "
                f"proxy verdict {r.get('c4_proxy_verdict')}) |"
            )
            continue
        ci = r.get("ci95") or [None, None]
        ci_txt = "-" if ci[0] is None or ci[0] != ci[0] else f"[{_num(ci[0])}, {_num(ci[1])}]"
        lines.append(
            f"| {name} | {r['row']} | {r['n']}/{r['n_expected']} | {_num(r.get('accuracy'))} | "
            f"{ci_txt} | {_num(r.get('chance'), '.2f')} | {_num(r.get('truncated_input_fraction'), '.2f')} | "
            f"{_num(r.get('input_exceeds_context_fraction'), '.2f')} | {r['verdict']} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- dry run


def dry_run_table(
    suites: list[str],
    split: dict[str, Any],
    max_per_suite: int | None,
    loader: Callable[[str], list[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Per suite: dev n and total cl100k tokens to prefill (full prompt). Corpus suites are listed as skipped."""
    rows: list[dict[str, Any]] = []
    for suite in suites:
        if is_corpus_suite(suite):
            rows.append(
                {
                    "suite": suite,
                    "n": 0,
                    "tokens": 0,
                    "max_tokens": 0,
                    "skipped": True,
                    "c4_proxy_of": c4_proxy_of(suite),
                }
            )
            continue
        samples = loader(suite) if loader else load_dev_samples(suite, split, max_per_suite)
        toks = [count_tokens(s.full_prompt_text()) for s in samples]
        rows.append(
            {
                "suite": suite,
                "n": len(samples),
                "tokens": sum(toks),
                "max_tokens": max(toks, default=0),
                "skipped": False,
                "c4_proxy_of": None,
            }
        )
    return rows


def format_dry_run(rows: list[dict[str, Any]]) -> str:
    out = [f"{'suite':<34}{'dev n':>7}{'cl100k tokens':>16}{'max/sample':>13}  note"]
    for r in rows:
        note = f"skipped (c4_proxy_of {r['c4_proxy_of']})" if r["skipped"] else ""
        out.append(f"{r['suite']:<34}{r['n']:>7}{r['tokens']:>16,}{r['max_tokens']:>13,}  {note}")
    out.append(f"{'TOTAL':<34}{sum(r['n'] for r in rows):>7}{sum(r['tokens'] for r in rows):>16,}")
    return "\n".join(out)
