"""plan07 S5 (EXP-37): retrieval-only dev harness, the basis of the miss diagnosis and of every D4 lever evaluation.

What it measures (never a Reader answer)
----------------------------------------
For an arm A, a token budget B and a dev sample, the harness runs ONLY retrieval and packing and measures what the
packed context contains:

* ``dentate``: ``DentateV7Arm.ranked_candidates`` and the engine's budgeted packing, exactly the path of
  ``DentateV7Arm.evaluate_sample(token_budget=B)`` up to the Reader call: ``_scoped_retrieval`` (corpus suites: the
  critics' Stream 1 is re-derived on the packed passages' subgraph, which changes how much room Stream 1 leaves) and
  ``engine._budgeted_evidence``. The Reader answer (``answer_from_retrieval``) is never called. Dentate's entropy
  router makes ONE 1-token choice-logprob scoring request per sample inside ``prepare_retrieval`` (retrieval stage; it
  changes which branches seed the coverage units); that request is kept, the answer call is not.
* ``dense_rag`` / ``hybrid_rag``: ``pack_for_budget`` (ranking, tuned top-k, ``pack_first_fit_exact``) with the S4.3
  tuned config. B = 512 is outside the S4.3 grid (1024 / 4096 / 16384): it uses the setting of the nearest tuned budget
  (chunk size as tuned, k clipped to what fits B), recorded in the row (``tuned_source``).
* ``hipporag2``: its ranking plus the shared packer. Its recognition-memory filter DOES call the Reader (as in every
  real run); the client is injectable.
* ``oracle_evidence``: the gold passages (ceiling).

Metrics per (arm, B, sample)
----------------------------
* ``gold_recall_packed``: **the D4 selection metric**, ``exp36_tuning.gold_recall_in_context`` (the S4.3 tuning metric
  ``gold_fact_recall_in_packed_context``): a gold fact is covered when its text occurs verbatim (case / whitespace
  normalised, ``[Title]`` prefix removed) in the packed passages. Why this one: it is verbatim (no partial credit) and
  distractor-proof (a BABILong sentence shares most of its words with every other sentence about the same person), and
  it is the metric the Dense / Hybrid baselines were tuned on, so a lever is judged by the same ruler.
* ``golden_recall_at_b``: the plan's ``metrics.compute_golden_recall_at_b`` (word share >= 50% over the whole packed
  text). Reported for continuity with the earlier plans; it is NOT used for selection (it rewards distractors).
* ``packed_tokens`` (whole evidence block incl. Dentate's Stream 1), ``passage_tokens`` (passage text only),
  ``evidence_density`` = cl100k tokens of the *covered* gold facts / ``packed_tokens`` (``evidence_density_passages``:
  / ``passage_tokens``), ``retrieval_ms`` (ingestion + ranking, shared by the budgets of a sample), ``pack_ms``.

Everything is dev-only (G16): ``split_name != "dev"`` raises ``DevOnlyError``; every loaded id is checked against the
split's dev list. Rows go to ``output/v7_runs/EXP-37/sweep_<tag>.jsonl`` (resumable, keyed by arm / suite / sample /
B / cell hash), next to ``sweep_<tag>_config.json`` (split hash, per-arm code hashes, levers) and a summary.

Levers (``--levers L2,L3=0.5``) are a dict of flags set as ``levers`` on the arm (and on a Dentate arm's engine and
PPR engine) before any retrieval; later lever code reads ``getattr(obj, "levers", {})``. They are part of the cell
hash and recorded in every row. The harness itself never interprets them.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.core.types import ArmFallbackError
from src.evaluation import exp35_c4 as c4
from src.evaluation import exp36_tuning as xt
from src.evaluation import run_config as rc
from src.evaluation.budget import PASSAGE_OVERHEAD_TOKENS, TokenBudgeter
from src.evaluation.corpus_store import DEFAULT_STORES_DIR, PLAN07_EXTRACTOR_ID, CorpusStore, corpus_ref_of
from src.evaluation.metrics import compute_golden_recall_at_b
from src.evaluation.tuned_retrieval import (
    DEFAULT_TUNED_PATH,
    TUNED_KEY_OF_ARM,
    TunedConfig,
    TunedSetting,
    k_max,
    load_tuned_config,
)

DevOnlyError = xt.DevOnlyError

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP = "EXP-37"
EXP_DIR = REPO_ROOT / "output" / "v7_runs" / EXP
SCHEMA = 1
ARMS: tuple[str, ...] = ("dentate", "dense_rag", "hybrid_rag", "hipporag2", "oracle_evidence")
DEFAULT_BUDGETS: tuple[int, ...] = (512, 1024, 4096)
SUITES: tuple[str, ...] = xt.TUNING_SUITES  # R1-R4 + the three corpus suites
KNOWN_LEVERS: tuple[str, ...] = (
    "L1", "L2", "L2r", "L2_context", "L2_redundancy", "L3", "L4", "L5", "L8", "C1", "C2", "critic_scope_packed",
    "u2_sparsity_tau", "rb5_cooc", "RB2", "QP", "P8K", "P8C", "P8M4", "S1H", "P8JA", "G2D", "G2D_RANDOM", "ARV", "S3",
)  # fmt: skip
METRICS: tuple[str, ...] = (
    "gold_recall_packed", "golden_recall_at_b", "packed_tokens", "passage_tokens", "evidence_density",
    "evidence_density_passages", "retrieval_ms", "pack_ms",
)  # fmt: skip
SELF_FILE = "src/evaluation/exp37_retrieval.py"


# --------------------------------------------------------------------------- levers


def parse_levers(arg: str | None) -> dict[str, Any]:
    """``"L2,L3=0.5,C1=off"`` -> ``{"C1": False, "L2": True, "L3": 0.5}``. Empty / ``none`` -> ``{}``.

    A bare name switches the lever on; ``name=value`` takes a bool (on/off/true/false), an int or a float, else the
    string. Unknown names are an error (a typo must not silently run the baseline)."""
    out: dict[str, Any] = {}
    if arg is None or arg.strip().lower() in ("", "none"):
        return out
    known = {k.lower(): k for k in KNOWN_LEVERS}
    for part in (p.strip() for p in arg.split(",") if p.strip()):
        name, sep, raw = part.partition("=")
        key = known.get(name.strip().lower())
        if key is None:
            raise ValueError(f"unknown lever {name!r}; known: {list(KNOWN_LEVERS)}")
        out[key] = _lever_value(raw.strip()) if sep else True
        if key == "u2_sparsity_tau":  # a missing / non-positive tau would silently run as off
            v = out[key]
            if v is not False and (isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0):
                raise ValueError(f"lever u2_sparsity_tau needs a positive tau (u2_sparsity_tau=<float>), got {raw or 'nothing'!r}")
        if key == "S3":
            from src.verification.p8k import s3_variant

            s3_variant({key: out[key]})
    return dict(sorted(out.items()))


def _lever_value(raw: str) -> Any:
    low = raw.lower()
    if low in ("on", "true", "yes"):
        return True
    if low in ("off", "false", "no"):
        return False
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def apply_levers(arm: Any, levers: Mapping[str, Any]) -> Any:
    """Pass the lever dict through to the arm and, for Dentate, to its engine and wavefront PPR engine, so lever code
    in ingestion / retrieval / packer can read ``getattr(self, "levers", {})`` without a harness change."""
    flags = dict(levers)
    engine = getattr(arm, "engine", None)
    for obj in (arm, engine, getattr(engine, "ppr_engine", None), getattr(arm, "retriever", None)):
        if obj is not None:
            try:
                obj.levers = dict(flags)
            except AttributeError:  # slots / frozen object: the arm itself carries the flags
                pass
    if engine is not None:  # plan09 step 3.3: verifier components; no-op unless lever ARV is on (G21)
        from src.verification.arv_wiring import attach_arv_components

        attach_arv_components(engine, flags)
    return arm


# --------------------------------------------------------------------------- arms


def tuned_with_budgets(cfg: TunedConfig | None, budgets: Sequence[int]) -> TunedConfig | None:
    """The tuned config extended with the budgets it lacks (B = 512): nearest tuned budget (by |log2 ratio|), chunk
    size as tuned, k clipped to ``k_max(B, chunk)``. The file and its sha256 are untouched (S4.3 is not re-tuned)."""
    if cfg is None:
        return None
    arms: dict[str, dict[int, TunedSetting]] = {a: dict(by_b) for a, by_b in cfg.arms.items()}
    for by_b in arms.values():
        file_budgets = list(by_b)
        for b in budgets:
            if int(b) in by_b or not file_budgets:
                continue
            near = min(file_budgets, key=lambda t: abs(math.log2(max(1, int(b))) - math.log2(max(1, t))))
            st = by_b[near]
            by_b[int(b)] = TunedSetting(st.chunk_tokens, max(1, min(st.k, k_max(int(b), st.chunk_tokens))))
    return dataclasses.replace(cfg, arms=arms)


def tuned_fields(arm: Any, budget: int) -> dict[str, Any]:
    """Row fields for the tuned setting an arm used at ``budget`` (empty for arms that do not read the file)."""
    if not hasattr(arm, "tuned_setting"):
        return {}
    st = arm.tuned_setting(int(budget))
    if st is None:
        return {"tuned_source": "default"}
    file_b = getattr(arm, "exp37_file_budgets", {}).get(getattr(arm, "tuned_key", ""), set())
    return {
        "tuned_source": "file" if int(budget) in file_b else "nearest_tuned_budget",
        "tuned_chunk_tokens": st.chunk_tokens, "tuned_k": st.k,
    }  # fmt: skip


def build_arm(
    arm_id: str,
    client: Any,
    *,
    ingester: Any,
    stores_dir: Path | str | None = None,
    require_cache: bool = True,
    tuned_path: Path | str | None = None,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    planner_solver: str = rc.DEFAULT_PLANNER_SOLVER,
    levers: Mapping[str, Any] | None = None,
    extractor_id: str | None = None,
    routing_mode: str | None = None,
) -> Any:
    """The arm exactly as the plan07 runner builds it (``scripts/run_v7_experiments._build_plan07_arm``: plan07 store
    ids, tuned config, Reader settings of the runner defaults), plus the lever dict and the run-level router mode
    (``routing_mode``: Dentate family only, ``None`` = engine default; unknown modes are refused)."""
    from src.evaluation import literature_baselines as lb

    if arm_id not in ARMS:
        raise ValueError(f"unknown arm {arm_id!r}; known: {list(ARMS)}")
    kw: dict[str, Any] = {
        **rc.plan07_arm_kwargs(stores_dir, extractor_id),
        "thinking_budget": 0,
        "prompt_style": "one_shot_exemplar",
        "render_mode": "hybrid_grounded",
        "require_cache": require_cache,
        "reasoning_directive": None,
        "max_tokens": None,
        "reasoning_config": "__default__",
        **rc.planner_solver_kwargs(arm_id, planner_solver),
    }
    file_budgets: dict[str, set[int]] = {}
    if arm_id in TUNED_KEY_OF_ARM:
        cfg = load_tuned_config(Path(tuned_path or DEFAULT_TUNED_PATH))
        if cfg is not None:
            file_budgets = {a: set(by_b) for a, by_b in cfg.arms.items()}
        kw["tuned_config"] = tuned_with_budgets(cfg, budgets)
    if arm_id == "oracle_evidence":
        arm = lb.OracleEvidenceArm(client=client, ingester=ingester, **kw)
    else:
        arm = lb.create_evaluation_arm(arm_id, client=client, ingester=ingester, **kw)
    arm.exp37_file_budgets = file_budgets
    if rc.arm_routing_mode(arm_id, routing_mode) is not None:
        arm.set_routing_mode(routing_mode)
    return apply_levers(arm, levers or {})


# --------------------------------------------------------------------------- metric (per fact)


def gold_fact_texts(supporting_facts: Iterable[Any] | None) -> list[str]:
    """The gold facts (``[Title]`` prefix removed) aligned with ``xt.gold_fact_keys`` (empty facts dropped)."""
    out = []
    for f in supporting_facts or []:
        raw = re.sub(r"^\s*\[[^\]]+\]\s*", "", str(f)).strip()
        if xt._norm(raw):
            out.append(raw)
    return out


def gold_fact_coverage(
    passage_ids: Sequence[Any], passage_texts: Sequence[str], supporting_facts: Iterable[Any] | None
) -> list[bool] | None:
    """Per-fact version of ``xt.gold_recall_in_context`` (same rule, same normalisation, same run-joining of
    consecutive packed passages); ``None`` when the sample has no gold fact. ``mean(result)`` equals the S4.3 metric
    (tested)."""
    keys = xt.gold_fact_keys(supporting_facts)
    if not keys:
        return None
    entries = sorted(zip(passage_ids, passage_texts), key=lambda e: e[0] if isinstance(e[0], int) else -1)
    runs: list[list[str]] = []
    prev: Any = None
    for pid, text in entries:
        if runs and isinstance(pid, int) and isinstance(prev, int) and pid == prev + 1:
            runs[-1].append(text)
        else:
            runs.append([text])
        prev = pid
    hay = [xt._norm(" ".join(r)) for r in runs]
    return [any(k in h for h in hay) for k in keys]


# --------------------------------------------------------------------------- packing (retrieval only, no Reader)


async def dentate_pack(arm: Any, sample: Any, budget: int) -> tuple[Any, Any, dict[str, Any]]:
    """``(ranked_candidates, retrieval used for packing, packing info)`` of ``DentateV7Arm.evaluate_sample`` at B,
    stopping before ``answer_from_retrieval`` (the Reader call)."""
    rcand = await arm.ranked_candidates(sample)
    retr = arm._scoped_retrieval(sample, rcand, int(budget))
    info = arm.engine._budgeted_evidence(retr, int(budget))
    return rcand, retr, info


async def pack_arm(arm: Any, sample: Any, budget: int) -> Any:
    """A ``BudgetedContext`` for ``(arm, sample, B)``: retrieval and packing only."""
    if hasattr(arm, "_scoped_retrieval") and hasattr(arm, "engine"):
        from src.evaluation.literature_baselines import BudgetedContext

        rcand, _retr, info = await dentate_pack(arm, sample, budget)
        position = {pid: i for i, pid in enumerate(sorted(rcand.internal.passage_info))}
        return BudgetedContext(
            budget=int(budget), text=info["evidence"], token_count=info["packed_token_count"],
            stream1_tokens=info["stream1_tokens"], passage_ids=[position[p] for p in info["pids"]],
            passage_texts=list(info["texts"]), exhausted=bool(info["exhausted"]), content_hash=info["content_hash"],
        )  # fmt: skip
    return await arm.pack_for_budget(sample, int(budget))


async def ranking_ms_of(arm: Any, sample: Any, budget: int) -> float:
    """Ingestion + ranking time of the arm's (cached) ranking for this sample (shared by the budgets)."""
    try:
        if hasattr(arm, "_ranked_for_budget"):
            rcand = await arm._ranked_for_budget(sample, int(budget))
        else:
            rcand = await arm.ranked_candidates(sample)
    except Exception:  # noqa: BLE001 - timing only
        return 0.0
    return float(getattr(rcand, "ingestion_ms", 0.0) + getattr(rcand, "ranking_ms", 0.0))


def free_sample(arm: Any, sample: Any) -> None:
    """Drop the per-document caches of a finished sample (chunk texts, Dentate retrieval); corpus caches stay."""
    if corpus_ref_of(sample) is not None:
        return
    cache = arm.__dict__.get("_rank_cache")
    if cache is not None:
        cache.clear(sample.sample_id)


# --------------------------------------------------------------------------- source ceiling


class SourceCeiling:
    """Share of a sample's gold facts that occur at all in its source text (document, or the whole corpus). The
    normalised corpus text is built once per corpus."""

    def __init__(self, stores_dir: Path | str | None = None, extractor_id: str = PLAN07_EXTRACTOR_ID) -> None:
        self.stores_dir = Path(stores_dir or DEFAULT_STORES_DIR)
        self.extractor_id = extractor_id
        self._corpus: dict[str, str] = {}

    def haystack(self, sample: Any) -> str:
        ref = corpus_ref_of(sample)
        if ref is None:
            return xt._norm(sample.context_text or "")
        if ref.corpus_id not in self._corpus:
            texts = CorpusStore.open(ref, self.stores_dir, self.extractor_id).passage_texts()
            self._corpus[ref.corpus_id] = xt._norm("\n".join(texts))
        return self._corpus[ref.corpus_id]

    def __call__(self, sample: Any) -> float | None:
        keys = xt.gold_fact_keys(sample.supporting_facts)
        if not keys:
            return None
        hay = self.haystack(sample)
        return sum(1 for k in keys if k in hay) / len(keys)


# --------------------------------------------------------------------------- cell hash / config


def cell_parts(
    arm_id: str, split_hash: str, levers: Mapping[str, Any], tuned_sha: str | None, extra: Mapping[str, Any] | None = None  # noqa: E501
) -> dict[str, Any]:
    parts: dict[str, Any] = {
        "exp": EXP,
        "schema": SCHEMA,
        "arm_id": arm_id,
        "extractor_id": PLAN07_EXTRACTOR_ID,
        "arm_code": rc.arm_code_digests(arm_id),
        "harness_code": {SELF_FILE: rc.file_digest(SELF_FILE)},
        "split": "dev",
        "split_hash": split_hash,
        "levers": dict(sorted(levers.items())),
    }
    if tuned_sha is not None and arm_id in TUNED_KEY_OF_ARM:
        parts["tuned_config_sha256"] = tuned_sha
    if extra:
        parts["extra"] = dict(extra)
    return parts


def cell_hash_of(parts: Mapping[str, Any]) -> str:
    canon = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- rows


def build_row(
    *, tag: str, arm_id: str, suite: str, sample: Any, ctx: Any, budget: int, cell_hash: str,
    levers: Mapping[str, Any], split_hash: str, retrieval_ms: float, pack_ms: float, ceiling: float | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    facts = sample.supporting_facts
    cov = gold_fact_coverage(ctx.passage_ids, ctx.passage_texts, facts)
    texts = gold_fact_texts(facts)
    passage_tokens = sum(TokenBudgeter.count_tokens(t) for t in ctx.passage_texts)
    packed_tokens = int(ctx.token_count)
    row: dict[str, Any] = {
        "schema": SCHEMA, "exp": EXP, "tag": tag, "arm_id": arm_id, "suite": suite, "sample_id": sample.sample_id,
        "budget": int(budget), "split": "dev", "split_hash": split_hash, "cell_hash": cell_hash,
        "levers": dict(sorted(levers.items())), "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "n_gold": 0, "n_gold_covered": 0, "gold_recall_packed": None, "golden_recall_at_b": None,
        "gold_tokens_covered": 0, "evidence_density": None, "evidence_density_passages": None,
        "packed_tokens": packed_tokens, "passage_tokens": passage_tokens, "stream1_tokens": int(ctx.stream1_tokens),
        "n_packed_passages": len(ctx.passage_texts), "packed_exhausted": bool(ctx.exhausted),
        "retrieval_ms": round(float(retrieval_ms), 3), "pack_ms": round(float(pack_ms), 3),
        "source_ceiling": ceiling, "packed_content_hash": ctx.content_hash,
    }  # fmt: skip
    if cov is not None:
        gold_tok = sum(TokenBudgeter.count_tokens(t) for t, c in zip(texts, cov) if c)
        row.update(
            n_gold=len(cov), n_gold_covered=sum(cov),
            # the S4.3 tuning function itself (not the per-fact copy): the D4 selection metric
            gold_recall_packed=xt.gold_recall_in_context(ctx.passage_ids, ctx.passage_texts, facts),
            golden_recall_at_b=compute_golden_recall_at_b(
                ctx.passage_texts if ctx.passage_texts else ctx.text, facts, sample.gold_triples
            ),
            gold_tokens_covered=gold_tok,
            evidence_density=gold_tok / packed_tokens if packed_tokens else 0.0,
            evidence_density_passages=gold_tok / passage_tokens if passage_tokens else 0.0,
        )  # fmt: skip
    row.update(dict(extra or {}))
    return row


def read_rows(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a torn last line of a killed run: that sample is simply redone
    return out


def row_key(r: Mapping[str, Any]) -> tuple[str, str, str, int, str]:
    return (r["arm_id"], r["suite"], r["sample_id"], int(r["budget"]), r["cell_hash"])


# --------------------------------------------------------------------------- the sweep


@dataclasses.dataclass
class SweepResult:
    rows: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    config: dict[str, Any]
    paths: dict[str, Path]
    n_new_rows: int = 0
    n_skipped_rows: int = 0


def sweep_paths(out_dir: Path | str, tag: str) -> dict[str, Path]:
    d = Path(out_dir)
    return {
        "rows": d / f"sweep_{tag}.jsonl", "config": d / f"sweep_{tag}_config.json",
        "errors": d / f"sweep_{tag}_errors.jsonl", "summary_json": d / f"sweep_{tag}_summary.json",
        "summary_md": d / f"sweep_{tag}_summary.md",
    }  # fmt: skip


def check_dev_only(split_name: str, split: Mapping[str, Any], samples_by_suite: Mapping[str, Sequence[Any]]) -> None:
    """G16: only the dev split may be swept. ``split_name`` must be ``dev`` and every sample id must be in its suite's
    dev list and not in the test list."""
    if split_name != "dev":
        raise DevOnlyError(f"EXP-37 retrieval sweeps are dev-only (G16); got split {split_name!r}")
    for suite, smp in samples_by_suite.items():
        xt.assert_dev_only(dict(split), suite, [s.sample_id for s in smp])


def load_dev_samples(
    split: dict[str, Any], suites: Sequence[str], n_per_suite: int | None = None,
    loader: Callable[[str], list[Any]] | None = None, split_name: str = "dev",
) -> dict[str, list[Any]]:  # fmt: skip
    """The first ``n_per_suite`` dev samples of every suite, in split order (``rc.load_cell_samples`` with ``"dev"``).
    Refuses any other split before loading anything."""
    if split_name != "dev":
        raise DevOnlyError(f"EXP-37 retrieval sweeps are dev-only (G16); got split {split_name!r}")
    return {s: rc.load_cell_samples(s, split, "dev", n_per_suite, loader=loader) for s in suites}


def dry_run_plan(
    samples_by_suite: Mapping[str, Sequence[Any]], arms: Sequence[str], budgets: Sequence[int],
    done_rows: Iterable[Mapping[str, Any]] = (), cell_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Counts only: samples per suite, (arm, suite) cells, rankings and rows to compute, rows already on disk."""
    n = {s: len(v) for s, v in samples_by_suite.items()}
    total = sum(n.values())
    done = {row_key(r) for r in done_rows if cell_hashes is None or r.get("cell_hash") == cell_hashes.get(r["arm_id"])}
    expected = {
        (a, s, x.sample_id, int(b)) for a in arms for s, smp in samples_by_suite.items() for x in smp for b in budgets
    }
    done_n = sum(1 for k in done if k[:4] in expected)
    return {
        "n_samples": n, "n_samples_total": total, "arms": list(arms), "budgets": [int(b) for b in budgets],
        "cells_arm_suite": len(arms) * len(n), "rankings": len(arms) * total,
        "rows_expected": len(expected), "rows_done": done_n, "rows_to_compute": len(expected) - done_n,
        "corpus_suites": [s for s, v in samples_by_suite.items() if v and corpus_ref_of(v[0]) is not None],
    }  # fmt: skip


async def run_sweep(
    *,
    tag: str,
    arms: Mapping[str, Any],
    samples_by_suite: Mapping[str, Sequence[Any]],
    split: Mapping[str, Any],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    split_name: str = "dev",
    levers: Mapping[str, Any] | None = None,
    out_dir: Path | str = EXP_DIR,
    resume: bool = False,
    tuned_sha: str | None = None,
    ceiling: Callable[[Any], float | None] | None = None,
    cell_extra: Mapping[str, Mapping[str, Any]] | None = None,
    argv: Sequence[str] = (),
    progress: Callable[[str], None] | None = None,
    write_summary: bool = True,
) -> SweepResult:
    """Run retrieval + packing for every ``(arm, suite, sample, B)`` and append one row each. ``arms`` maps arm id to
    a built arm (``build_arm``; a fake in tests). The Reader answer is never called."""
    check_dev_only(split_name, split, samples_by_suite)  # before any retrieval, any file
    lv = dict(levers or {})
    sh = c4.split_hash_status(dict(split)) if "split_hash" in split else {"computed": c4.compute_split_hash(dict(split)), "match": True}  # noqa: E501
    paths = sweep_paths(out_dir, tag)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if paths["rows"].exists() and not resume:
        raise FileExistsError(f"{paths['rows']} exists; pass resume=True (--resume) to continue it or choose a new tag")
    parts = {a: cell_parts(a, sh["computed"], lv, tuned_sha, (cell_extra or {}).get(a)) for a in arms}
    hashes = {a: cell_hash_of(p) for a, p in parts.items()}
    dev_ids = {s: [x.sample_id for x in smp] for s, smp in samples_by_suite.items()}
    config: dict[str, Any] = {
        "schema": SCHEMA, "exp": EXP, "tag": tag, "argv": list(argv), "split": "dev", "split_hash": sh["computed"],
        "split_hash_matches_file": sh["match"], "dev_ids_sha256": xt.dev_ids_sha256(dev_ids),
        "n_samples": {s: len(v) for s, v in dev_ids.items()}, "budgets": [int(b) for b in budgets],
        "levers": dict(sorted(lv.items())), "tuned_config_sha256": tuned_sha,
        "arms": {a: {"cell_hash": hashes[a], "parts": parts[a]} for a in arms},
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    if paths["config"].exists():
        try:
            old = json.loads(paths["config"].read_text(encoding="utf-8"))
            history = list(old.get("hash_history", []))
            for a in arms:
                prev = (old.get("arms", {}).get(a) or {}).get("cell_hash")
                if prev and prev != hashes[a]:
                    history.append({"arm": a, "old": prev, "new": hashes[a], "at": config["updated_at"]})
            config["hash_history"] = history
        except ValueError:
            pass
    paths["config"].write_text(json.dumps(config, indent=1, default=str), encoding="utf-8")

    existing = read_rows(paths["rows"])
    done = {row_key(r) for r in existing if r.get("cell_hash") == hashes.get(r.get("arm_id"))}
    ceil_memo: dict[tuple[str, str], float | None] = {}
    errors: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    skipped = 0
    with paths["rows"].open("a", encoding="utf-8") as fh:
        for arm_id, arm in arms.items():
            for suite, samples in samples_by_suite.items():
                for i, sample in enumerate(samples):
                    todo = [
                        int(b) for b in budgets if (arm_id, suite, sample.sample_id, int(b), hashes[arm_id]) not in done
                    ]
                    skipped += len(budgets) - len(todo)
                    if not todo:
                        continue
                    try:
                        ceil_key = (suite, sample.sample_id)
                        if ceil_key not in ceil_memo:
                            ceil_memo[ceil_key] = ceiling(sample) if ceiling is not None else None
                        rms: float | None = None
                        for b in todo:
                            t0 = time.perf_counter()
                            ctx = await pack_arm(arm, sample, b)
                            pack_ms = (time.perf_counter() - t0) * 1000.0
                            if rms is None:
                                rms = await ranking_ms_of(arm, sample, b)
                            row = build_row(
                                tag=tag, arm_id=arm_id, suite=suite, sample=sample, ctx=ctx, budget=b,
                                cell_hash=hashes[arm_id], levers=lv, split_hash=sh["computed"], retrieval_ms=rms,
                                pack_ms=pack_ms, ceiling=ceil_memo[ceil_key], extra=tuned_fields(arm, b),
                            )  # fmt: skip
                            fh.write(json.dumps(row, default=str) + "\n")
                            fh.flush()
                            new_rows.append(row)
                    except Exception as exc:  # noqa: BLE001 - one failing sample must not stop the sweep
                        err = {
                            "arm_id": arm_id, "suite": suite, "sample_id": sample.sample_id,
                            "error": f"{type(exc).__name__}: {exc}"[:500], "fallback": isinstance(exc, ArmFallbackError),  # noqa: E501
                        }  # fmt: skip
                        errors.append(err)
                        with paths["errors"].open("a", encoding="utf-8") as ef:
                            ef.write(json.dumps(err) + "\n")
                    finally:
                        free_sample(arm, sample)
                    if progress and (i + 1) % 5 == 0:
                        progress(f"{arm_id} {suite} {i + 1}/{len(samples)}")
    current = [r for r in existing + new_rows if r.get("cell_hash") == hashes.get(r.get("arm_id"))]
    result = SweepResult(
        rows=current, errors=errors, config=config, paths=paths, n_new_rows=len(new_rows), n_skipped_rows=skipped
    )
    if write_summary:
        summ = summarize(current, config)
        paths["summary_json"].write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
        paths["summary_md"].write_text(render_summary_md(summ), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- summary


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Per (arm, B, suite) means and the macro over suites (each suite equal weight; suites without gold facts are
    left out of the recall / density macros)."""
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    grouped: dict[tuple[str, int, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        grouped[(r["arm_id"], int(r["budget"]), r["suite"])].append(r)
    for (arm, b, suite), rs in sorted(grouped.items()):
        entry: dict[str, Any] = {"n": len(rs), "n_with_gold": sum(1 for r in rs if r.get("n_gold"))}
        for m in METRICS:
            entry[m] = _mean([r[m] for r in rs if r.get(m) is not None])
        entry["source_ceiling"] = _mean([r["source_ceiling"] for r in rs if r.get("source_ceiling") is not None])
        cells.setdefault(arm, {}).setdefault(str(b), {})[suite] = entry
    macro: dict[str, dict[str, dict[str, Any]]] = {}
    for arm, by_b in cells.items():
        for b, by_s in by_b.items():
            m_entry: dict[str, Any] = {"suites": sorted(by_s)}
            for m in METRICS:
                m_entry[m] = _mean([e[m] for e in by_s.values() if e[m] is not None])
            macro.setdefault(arm, {})[b] = m_entry
    return {
        "schema": SCHEMA, "exp": EXP, "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "selection_metric": "gold_recall_packed (= exp36_tuning.gold_recall_in_context)",
        "levers": dict((config or {}).get("levers", {})), "split_hash": (config or {}).get("split_hash"),
        "n_rows": len(rows), "cells": cells, "macro": macro,
    }  # fmt: skip


def _pct(x: Any) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def _f(x: Any, nd: int = 0) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render_summary_md(summ: Mapping[str, Any]) -> str:
    lines = [
        f"# {EXP} retrieval sweep (dev only)", "",
        f"Selection metric: {summ['selection_metric']}. Levers: `{summ.get('levers') or {}}`. "
        f"Split hash `{str(summ.get('split_hash'))[:12]}`. Rows: {summ['n_rows']}.", "",
        "## Macro over suites (each suite equal weight)", "",
        "| arm | B | gold recall (%) | plan golden recall (%) | packed tok | density (%) | density, passages (%) | retrieval ms | pack ms |",  # noqa: E501
        "| :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]  # fmt: skip
    for arm, by_b in summ["macro"].items():
        for b, e in sorted(by_b.items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| {arm} | {b} | {_pct(e['gold_recall_packed'])} | {_pct(e['golden_recall_at_b'])} | "
                f"{_f(e['packed_tokens'])} | {_pct(e['evidence_density'])} | {_pct(e['evidence_density_passages'])} | "
                f"{_f(e['retrieval_ms'])} | {_f(e['pack_ms'], 1)} |"
            )
    lines += ["", "## Per suite: gold recall (%) / evidence density (%)", ""]
    for arm, by_b in summ["cells"].items():
        for b, by_s in sorted(by_b.items(), key=lambda kv: int(kv[0])):
            lines += [
                f"### {arm}, B = {b}", "",
                "| suite | n | gold n | recall | plan recall | density | ceiling |",
                "| :-- | --: | --: | --: | --: | --: | --: |",
            ]  # fmt: skip
            for s, e in by_s.items():
                lines.append(
                    f"| {s} | {e['n']} | {e['n_with_gold']} | {_pct(e['gold_recall_packed'])} | "
                    f"{_pct(e['golden_recall_at_b'])} | {_pct(e['evidence_density'])} | {_pct(e['source_ceiling'])} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- paired comparison (D4)


def paired_gain(
    base_rows: Sequence[Mapping[str, Any]], lever_rows: Sequence[Mapping[str, Any]], *, arm: str = "dentate",
    budget: int = 1024, metric: str = "gold_recall_packed", n_boot: int = 2000, seed: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Paired gain of ``lever_rows`` over ``base_rows`` for one arm and budget: per-suite mean of the per-sample
    differences over the samples both runs have, macro over suites (each equal weight), and a paired bootstrap 95% CI
    (samples resampled within suites). D4 keeps a lever when ``macro_gain_pp >= 2.0`` at B = 1024."""

    def index(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], float]:
        return {
            (r["suite"], r["sample_id"]): r[metric] for r in rows
            if r["arm_id"] == arm and int(r["budget"]) == int(budget) and r.get(metric) is not None
        }  # fmt: skip

    a, b = index(base_rows), index(lever_rows)
    by_suite: dict[str, list[float]] = collections.defaultdict(list)
    for k in sorted(set(a) & set(b)):
        by_suite[k[0]].append(b[k] - a[k])
    if not by_suite:
        return {"arm": arm, "budget": int(budget), "metric": metric, "n": 0, "macro_gain_pp": None}

    def macro(d: Mapping[str, Sequence[float]]) -> float:
        return sum(sum(v) / len(v) for v in d.values()) / len(d)

    rng = random.Random(seed)
    boots = sorted(macro({s: [rng.choice(v) for _ in v] for s, v in by_suite.items()}) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]
    gain = 100 * macro(by_suite)
    return {
        "arm": arm, "budget": int(budget), "metric": metric, "n": sum(len(v) for v in by_suite.values()),
        "macro_gain_pp": gain, "ci95_pp": [100 * lo, 100 * hi],
        "per_suite_gain_pp": {s: 100 * sum(v) / len(v) for s, v in by_suite.items()},
        "n_per_suite": {s: len(v) for s, v in by_suite.items()},
        "qualifies_d4": gain >= 2.0 and int(budget) == 1024,
    }  # fmt: skip


# =========================================================================== miss taxonomy
# For every gold fact Dentate MISSED at B the fact is assigned to exactly one class by a fixed precedence.
#
# Vocabulary. Gold fact ``f`` (``[Title]`` removed, normalised) is *missed at B* when the S4.3 metric does not cover it in  # noqa: E501
# the passages packed at B. The Dentate store of the sample (corpus suites: the shared corpus store) holds provenance
# spans (``all_prov``: verbatim text per extracted edge), nodes (entities) and hyperedges.
#   H(f)   home spans: provenance spans whose normalised text CONTAINS f; if none, the "fragment" spans: spans of at
#          least 12 characters that lie inside f, when together they make up >= 60% of f's characters (a fact split
#          over several spans).
#   E(f)   the entities of f: store nodes whose normalised name or alias (>= 3 chars, not a query stopword) occurs in f
#          as a whole-word n-gram (n <= 6).
#   covering edges of f: edges that contain >= 2 entities of E(f) (needs |E(f)| >= 2).
#   H*(f)  H(f), else the provenance spans of the covering edges (the fact was extracted, but no span holds its text).
#   S(f)   entities of the edges whose provenance is in H*(f), united with E(f).
#   seeds  ``ppr_res.seed_cids``; direct(f) iff S(f) meets the seeds or H*(f) meets ``ppr_res.seed_passage_ids``.
#   dist   hyperedge-hop distance from the seeds over the entity co-occurrence graph, capped at the wavefront's
#          ``max_path_hops`` (4): ``linked(f)`` iff some entity of S(f) has dist <= cap.
#   R(B)   entities of the edges whose provenance spans are packed at B (the "bridge set" present in the context).
#   cut(f) f would be covered with the SAME ranking at 4x the budget (``HORIZON``): the passage is ranked within reach.
# Precedence (first match wins):
#   (a) never_extracted      H*(f) is empty, i.e. no span contains f, no fragment cover, and no edge covers E(f).
#   (e) chunk_too_long       every span of H*(f) alone costs more than the room the packer gives passages at B
#                            (B - min(600, B // 4) for Stream 1), so no ranking could place it whole.
#   (b) entity_not_linked    not linked(f) and not direct(f): no entity of f is within the wavefront's reach of the query  # noqa: E501
#                            seeds (or there are no seeds): the entity was not linked to the query anchor.
#   (c) second_hop_no_bridge not direct(f), linked(f), and S(f) meets no entity of R(B): f is reached only through a
#                            bridge entity, and no bridge entity is in the packed evidence.
#   (d) ranked_cut_by_packer cut(f): ranked within 4x budget reach but not packed at B.
#   other                    everything else, with a ``reason``: ``linked_low_rank`` (direct, but not within 4x reach),
#                            ``bridge_in_context_not_followed`` (non-direct, a bridge entity is packed, fact not pulled).  # noqa: E501
# Why this order: (a) and (e) are properties of the store and the budget alone; (b) and (c) are structural (graph
# reachability), independent of the budget except through R(B); (d) is the only class that blames the packer, so it
# is checked after everything that would make the fact unreachable regardless of packing.

CLASS_ORDER: tuple[str, ...] = (
    "a_never_extracted", "e_chunk_too_long", "b_entity_not_linked", "c_second_hop_no_bridge", "d_ranked_cut_by_packer",
    "other",
)  # fmt: skip
HORIZON = 4  # (d): the fact must be covered at HORIZON x B with the same ranking
MIN_FRAGMENT_CHARS = 12
FRAGMENT_SHARE = 0.60
MAX_NGRAM = 6
DEFAULT_HOP_CAP = 4
TAXONOMY_BUDGETS: tuple[int, ...] = (512, 1024)
EXAMPLES_PER_CLASS = 3


def _name_variants(node: Any) -> set[str]:
    names = {xt._norm(getattr(node, "name", ""))} | {xt._norm(a) for a in (getattr(node, "aliases", None) or ())}
    return {n for n in names if len(n) >= 3}


class RetrievalIndex:
    """Lazy lookup structures over one :class:`DentateRetrieval` (one sample / one corpus question), shared by every
    fact and budget of the sample."""

    def __init__(self, retr: Any, hop_cap: int = DEFAULT_HOP_CAP) -> None:
        from src.retrieval.wavefront_ppr import QUERY_STOPWORDS

        self.retr = retr
        self.hop_cap = hop_cap
        self.stop = QUERY_STOPWORDS
        self._prov_norm: dict[int, str] | None = None
        self._names: dict[str, list[bytes]] | None = None
        self._edge_ents: list[tuple[Any, frozenset[bytes]]] | None = None
        self._ent_edges: dict[bytes, list[int]] | None = None
        self._dist: dict[bytes, int] | None = None

    @property
    def prov_norm(self) -> dict[int, str]:
        if self._prov_norm is None:
            self._prov_norm = {pid: xt._norm(p.verbatim_text) for pid, p in self.retr.all_prov.items()}
        return self._prov_norm

    def home_spans(self, key: str) -> tuple[set[int], str]:
        """``(H(f), kind)`` with kind ``contains`` | ``fragments`` | ``none``."""
        contains = {pid for pid, t in self.prov_norm.items() if t and key in t}
        if contains:
            return contains, "contains"
        frag = {pid for pid, t in self.prov_norm.items() if len(t) >= MIN_FRAGMENT_CHARS and t in key}
        if frag and sum(len(self.prov_norm[p]) for p in frag) >= FRAGMENT_SHARE * len(key):
            return frag, "fragments"
        return set(), "none"

    @property
    def names(self) -> dict[str, list[bytes]]:
        if self._names is None:
            idx: dict[str, list[bytes]] = collections.defaultdict(list)
            for cid, node in self.retr.all_nodes.items():
                for n in _name_variants(node):
                    idx[n].append(cid)
            self._names = dict(idx)
        return self._names

    def fact_entities(self, key: str) -> set[bytes]:
        toks = re.findall(r"[\w'-]+", key)
        out: set[bytes] = set()
        for n in range(1, MAX_NGRAM + 1):
            for i in range(0, len(toks) - n + 1):
                gram = " ".join(toks[i : i + n])
                if n == 1 and (len(gram) < 3 or gram in self.stop):
                    continue
                out.update(self.names.get(gram, ()))
        return out

    def _build_edges(self) -> None:
        edges: list[tuple[Any, frozenset[bytes]]] = []
        ent_edges: dict[bytes, list[int]] = collections.defaultdict(list)
        for e in self.retr.all_edges:
            ents = frozenset(e.all_entity_cids())
            for c in ents:
                ent_edges[c].append(len(edges))
            edges.append((e, ents))
        for a in getattr(self.retr, "all_attrs", None) or ():
            ents = frozenset({a.entity_cid})
            ent_edges[a.entity_cid].append(len(edges))
            edges.append((a, ents))
        self._edge_ents, self._ent_edges = edges, dict(ent_edges)

    @property
    def edge_ents(self) -> list[tuple[Any, frozenset[bytes]]]:
        if self._edge_ents is None:
            self._build_edges()
        return self._edge_ents  # type: ignore[return-value]

    @property
    def ent_edges(self) -> dict[bytes, list[int]]:
        if self._ent_edges is None:
            self._build_edges()
        return self._ent_edges  # type: ignore[return-value]

    def covering_edges(self, ents: set[bytes]) -> list[int]:
        """Indexes of edges holding >= 2 entities of ``ents`` (none when fewer than 2 entities)."""
        if len(ents) < 2:
            return []
        rare = min(ents, key=lambda c: len(self.ent_edges.get(c, ())))
        return [i for i in self.ent_edges.get(rare, ()) if len(self.edge_ents[i][1] & ents) >= 2]

    def edges_of_spans(self, pids: set[int]) -> list[int]:
        return [i for i, (e, _) in enumerate(self.edge_ents) if getattr(e, "provenance_id", None) in pids]

    @property
    def dist(self) -> dict[bytes, int]:
        """Hop distance (through shared edges) from the seeds to every entity within ``hop_cap`` hops."""
        if self._dist is None:
            seeds = list(self.retr.ppr_res.seed_cids)
            dist = {c: 0 for c in seeds}
            frontier = list(seeds)
            seen_edges: set[int] = set()
            for d in range(1, self.hop_cap + 1):
                nxt: list[bytes] = []
                for c in frontier:
                    for ei in self.ent_edges.get(c, ()):
                        if ei in seen_edges:
                            continue
                        seen_edges.add(ei)
                        for c2 in self.edge_ents[ei][1]:
                            if c2 not in dist:
                                dist[c2] = d
                                nxt.append(c2)
                frontier = nxt
                if not frontier:
                    break
            self._dist = dist
        return self._dist

    def entities_of_pids(self, pids: Iterable[int]) -> set[bytes]:
        want = set(pids)
        out: set[bytes] = set()
        for e, ents in self.edge_ents:
            if getattr(e, "provenance_id", None) in want:
                out |= ents
        return out


def classify_fact(
    index: RetrievalIndex, key: str, *, budget: int, packed_pids: Sequence[int], cut_at_horizon: bool, arm_id: str = "",
) -> dict[str, Any]:  # fmt: skip
    """The class of one missed gold fact (see the block comment above for the exact rules and the precedence)."""
    retr = index.retr
    spans, kind = index.home_spans(key)
    ents = index.fact_entities(key)
    cover_idx = index.covering_edges(ents)
    if not spans and cover_idx:
        spans = {getattr(index.edge_ents[i][0], "provenance_id", -1) for i in cover_idx} - {-1}
        kind = "covering_edges"
    detail: dict[str, Any] = {"home_kind": kind, "n_home_spans": len(spans), "n_fact_entities": len(ents)}
    if not spans:
        return {"class": "a_never_extracted", **detail}
    costs = [
        TokenBudgeter.count_tokens(retr.all_prov[p].verbatim_text.strip()) + PASSAGE_OVERHEAD_TOKENS
        for p in spans if p in retr.all_prov
    ]  # fmt: skip
    # Stream 1 reserve; dentate_minus_s1 has Stream 1 off (no reserve), so its passage room is the whole budget
    room = int(budget) - (0 if arm_id == "dentate_minus_s1" else min(600, int(budget) // 4))
    detail["min_home_cost"], detail["passage_room"] = (min(costs) if costs else None), room
    if costs and min(costs) > room:
        return {"class": "e_chunk_too_long", **detail}
    s_f = set(ents)
    for i in index.edges_of_spans(spans):
        s_f |= index.edge_ents[i][1]
    seeds = set(retr.ppr_res.seed_cids)
    direct = bool(s_f & seeds) or bool(spans & set(getattr(retr.ppr_res, "seed_passage_ids", []) or []))
    reach = [index.dist[c] for c in s_f if c in index.dist]
    linked = bool(reach)
    detail.update(direct=direct, linked=linked, min_dist=(min(reach) if reach else None), n_seeds=len(seeds))
    if not linked and not direct:
        return {"class": "b_entity_not_linked", **detail}
    if not direct:
        packed_ents = index.entities_of_pids(packed_pids)
        detail["bridge_in_context"] = bool(s_f & packed_ents)
        if not (s_f & packed_ents):
            return {"class": "c_second_hop_no_bridge", **detail}
    if cut_at_horizon:
        return {"class": "d_ranked_cut_by_packer", **detail}
    reason = "linked_low_rank" if direct else "bridge_in_context_not_followed"
    return {"class": "other", "reason": reason, **detail}


async def classify_sample(
    arm: Any, sample: Any, suite: str, budgets: Sequence[int] = TAXONOMY_BUDGETS, hop_cap: int = DEFAULT_HOP_CAP,
) -> dict[str, Any]:  # fmt: skip
    """Run Dentate retrieval once and classify every missed gold fact at each budget. Returns
    ``{"sample": {...}, "misses": [...]}`` (misses: one record per missed fact and budget)."""
    facts = sample.supporting_facts
    keys = xt.gold_fact_keys(facts)
    out: dict[str, Any] = {
        "sample": {"suite": suite, "sample_id": sample.sample_id, "n_gold": len(keys), "covered": {}},
        "misses": [],
    }  # fmt: skip
    if not keys:
        return out
    rcand = await arm.ranked_candidates(sample)
    base = rcand.internal
    position = {pid: i for i, pid in enumerate(sorted(base.passage_info))}
    index = RetrievalIndex(base, hop_cap)
    texts = gold_fact_texts(facts)
    for b in budgets:
        _r, _retr_b, info = await dentate_pack(arm, sample, b)
        cov = gold_fact_coverage([position[p] for p in info["pids"]], info["texts"], facts) or []
        out["sample"]["covered"][str(b)] = sum(cov)
        missed = [i for i, c in enumerate(cov) if not c]
        if not missed:
            continue
        hb = HORIZON * int(b)
        info_h = arm.engine._budgeted_evidence(arm._scoped_retrieval(sample, rcand, hb), hb)
        cov_h = gold_fact_coverage([position[p] for p in info_h["pids"]], info_h["texts"], facts) or []
        for i in missed:
            res = classify_fact(index, keys[i], budget=b, packed_pids=info["pids"], cut_at_horizon=bool(cov_h[i]),
                               arm_id=str(getattr(arm, "arm_id", "") or ""))
            out["misses"].append(
                {"suite": suite, "sample_id": sample.sample_id, "budget": int(b), "fact": texts[i][:240], **res}
            )
    return out


def taxonomy_distribution(
    misses: Sequence[Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], budgets: Sequence[int] = TAXONOMY_BUDGETS
) -> dict[str, Any]:
    """Counts per budget, per suite and overall (``ALL``), per class; gold and missed totals."""
    dist: dict[str, dict[str, dict[str, int]]] = {}
    totals: dict[str, dict[str, dict[str, int]]] = {}
    for b in budgets:
        sb = str(b)
        dist[sb] = {"ALL": {c: 0 for c in CLASS_ORDER}}
        totals[sb] = {"ALL": {"gold": 0, "missed": 0}}
        for s in samples:
            su = s["suite"]
            dist[sb].setdefault(su, {c: 0 for c in CLASS_ORDER})
            totals[sb].setdefault(su, {"gold": 0, "missed": 0})
            totals[sb][su]["gold"] += s["n_gold"]
            totals[sb]["ALL"]["gold"] += s["n_gold"]
        for m in misses:
            if int(m["budget"]) != int(b):
                continue
            dist[sb].setdefault(m["suite"], {c: 0 for c in CLASS_ORDER})[m["class"]] += 1
            dist[sb]["ALL"][m["class"]] += 1
            totals[sb].setdefault(m["suite"], {"gold": 0, "missed": 0})["missed"] += 1
            totals[sb]["ALL"]["missed"] += 1
    return {"counts": dist, "totals": totals}


def pick_examples(
    misses: Sequence[Mapping[str, Any]], per_class: int = EXAMPLES_PER_CLASS
) -> dict[str, list[dict[str, Any]]]:
    """Up to ``per_class`` examples per class, spread over suites (round robin), deterministic order."""
    out: dict[str, list[dict[str, Any]]] = {}
    for cls in CLASS_ORDER:
        by_suite: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
        for m in misses:
            if m["class"] == cls:
                by_suite[m["suite"]].append(m)
        picked: list[dict[str, Any]] = []
        pools = [by_suite[s] for s in sorted(by_suite)]
        j = 0
        while len(picked) < per_class and any(j < len(p) for p in pools):
            for p in pools:
                if j < len(p) and len(picked) < per_class:
                    picked.append(dict(p[j]))
            j += 1
        out[cls] = picked
    return out


RULES_TEXT = (
    "Precedence (first match wins): a_never_extracted, e_chunk_too_long, b_entity_not_linked, c_second_hop_no_bridge, "
    "d_ranked_cut_by_packer, other. Rules are documented in src/evaluation/exp37_retrieval.py (block comment above "
    "CLASS_ORDER). A fact is 'missed at B' when the S4.3 metric (verbatim, normalised) does not find it in the "
    f"packed at B; 'cut by the packer' means it IS covered at {HORIZON}x B with the same ranking."
)


def render_taxonomy_md(doc: Mapping[str, Any]) -> str:
    by_suite = ", ".join(f"{k} {v}" for k, v in doc["n_samples_by_suite"].items())
    lines = [
        "# EXP-37 miss taxonomy (Dentate, dev split)", "", RULES_TEXT, "",
        f"Dev samples: {doc['n_samples']} ({by_suite}). Hop cap {doc['params']['hop_cap']}, horizon "
        f"{doc['params']['horizon']}x. Split hash `{str(doc.get('split_hash'))[:12]}`.", "",
    ]  # fmt: skip
    for b, by_s in doc["distribution"]["counts"].items():
        tot = doc["distribution"]["totals"][b]
        lines += [
            f"## B = {b}", "", "| suite | gold facts | missed | " + " | ".join(CLASS_ORDER) + " |",
            "| :-- | --: | --: | " + " | ".join("--:" for _ in CLASS_ORDER) + " |",
        ]  # fmt: skip
        for s, cnt in by_s.items():
            lines.append(
                f"| {s} | {tot[s]['gold']} | {tot[s]['missed']} | " + " | ".join(str(cnt[c]) for c in CLASS_ORDER) + " |"  # noqa: E501
            )
        allc, miss = by_s["ALL"], max(1, tot["ALL"]["missed"])
        lines += ["", "Share of misses (ALL): " + ", ".join(f"{c} {100 * allc[c] / miss:.1f}%" for c in CLASS_ORDER), ""]  # noqa: E501
    lines += ["## Examples (3 per class)", ""]
    for cls, exs in doc["examples"].items():
        lines += [f"### {cls}", ""]
        if not exs:
            lines += ["(none)", ""]
        for e in exs:
            keys = ("reason", "home_kind", "direct", "linked", "min_dist", "bridge_in_context")
            extra = {k: e[k] for k in keys if k in e}
            lines.append(f"- {e['suite']} / {e['sample_id']} / B={e['budget']}: \"{e['fact'][:160]}\" {extra}")
        lines.append("")
    return "\n".join(lines) + "\n"


def build_taxonomy_doc(
    misses: Sequence[Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], *, split_hash: str | None,
    budgets: Sequence[int] = TAXONOMY_BUDGETS, hop_cap: int = DEFAULT_HOP_CAP,
) -> dict[str, Any]:  # fmt: skip
    by_suite = collections.Counter(s["suite"] for s in samples)
    return {
        "schema": SCHEMA, "exp": EXP, "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "split": "dev", "split_hash": split_hash, "budgets": [int(b) for b in budgets],
        "params": {
            "hop_cap": hop_cap, "horizon": HORIZON, "min_fragment_chars": MIN_FRAGMENT_CHARS,
            "fragment_share": FRAGMENT_SHARE, "max_ngram": MAX_NGRAM,
        },
        "classes": list(CLASS_ORDER), "rules": RULES_TEXT, "n_samples": len(samples),
        "n_samples_by_suite": dict(by_suite),
        "distribution": taxonomy_distribution(misses, samples, budgets), "examples": pick_examples(misses),
    }  # fmt: skip


async def run_taxonomy(
    arm: Any, samples_by_suite: Mapping[str, Sequence[Any]], split: Mapping[str, Any], *, split_name: str = "dev",
    budgets: Sequence[int] = TAXONOMY_BUDGETS, out_dir: Path | str = EXP_DIR, resume: bool = False,
    hop_cap: int = DEFAULT_HOP_CAP, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Classify every missed gold fact of the dev samples at ``budgets`` and write ``miss_taxonomy.{json,md}`` plus the
    per-sample records ``miss_taxonomy_records.jsonl`` (resumable)."""
    check_dev_only(split_name, split, samples_by_suite)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    rec_path = d / "miss_taxonomy_records.jsonl"
    if rec_path.exists() and not resume:
        raise FileExistsError(f"{rec_path} exists; pass resume=True to continue it")
    bkey = [int(b) for b in budgets]
    recs = [r for r in read_rows(rec_path) if r.get("budgets") == bkey]
    done = {(r["suite"], r["sample_id"]) for r in recs if r.get("type") == "sample"}
    errors: list[dict[str, Any]] = []
    with rec_path.open("a", encoding="utf-8") as fh:
        for suite, samples in samples_by_suite.items():
            for i, sample in enumerate(samples):
                if (suite, sample.sample_id) in done:
                    continue
                try:
                    res = await classify_sample(arm, sample, suite, budgets, hop_cap)
                except Exception as exc:  # noqa: BLE001 - one failing sample must not stop the diagnosis
                    errors.append({"suite": suite, "sample_id": sample.sample_id, "error": f"{type(exc).__name__}: {exc}"[:500]})  # noqa: E501
                    free_sample(arm, sample)
                    continue
                finally:
                    free_sample(arm, sample)
                lines = [{"type": "miss", "budgets": bkey, **m} for m in res["misses"]]
                lines.append({"type": "sample", "budgets": bkey, **res["sample"]})  # written last: marks it done
                for ln in lines:
                    fh.write(json.dumps(ln, default=str) + "\n")
                fh.flush()
                recs.extend(lines)
                if progress and (i + 1) % 5 == 0:
                    progress(f"taxonomy {suite} {i + 1}/{len(samples)}")
    wanted = {(s, x.sample_id) for s, v in samples_by_suite.items() for x in v}
    samples_rec = [r for r in recs if r.get("type") == "sample" and (r["suite"], r["sample_id"]) in wanted]
    misses = [r for r in recs if r.get("type") == "miss" and (r["suite"], r["sample_id"]) in wanted]
    sh = c4.compute_split_hash(dict(split)) if "suites" in split else None
    doc = build_taxonomy_doc(misses, samples_rec, split_hash=sh, budgets=budgets, hop_cap=hop_cap)
    doc["errors"] = errors
    (d / "miss_taxonomy.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    (d / "miss_taxonomy.md").write_text(render_taxonomy_md(doc), encoding="utf-8")
    return doc


# --------------------------------------------------------------------------- live client (loads nothing)


async def open_live_client(backbone: str = "lfm3-1.7b") -> tuple[Any, Any]:
    """``(client, ingester)`` for a live run: LM Studio must already have the Reader and the embedder LOADED. Nothing is
    loaded or unloaded here. Mirrors ``scripts/run_v7_experiments._run_plan07_live`` (reader id, admission capacity,
    embedder warm-up, cached-store-only ingester)."""
    from src.core.backbones import resolve_backbone
    from src.core.lmstudio_client import AsyncLMStudioClient
    from src.core.model_manager import EMBEDDER_WARMED_MARKER
    from src.evaluation.exp30_campaign import RESIDENCY
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester
    from src.ingestion.span_relation_models import MockSpanRelationAdapter

    spec = resolve_backbone(backbone)
    client = AsyncLMStudioClient()
    if not await client.check_health():
        await client.aclose()
        raise RuntimeError("LM Studio is not reachable (load the Reader and the embedder first; this script loads nothing)")  # noqa: E501
    client.config.reader_model = spec.lmstudio_id
    client.set_context_tokens(int(RESIDENCY["primary"]["context"]))
    await client.embed_texts(["embedder warm-up"], matryoshka_dim=256, quantize_int8=False, bypass_cache=True)
    print(f"[ModelManager] {EMBEDDER_WARMED_MARKER} at {dt.datetime.now().isoformat(timespec='seconds')}", flush=True)
    adapter = MockSpanRelationAdapter()  # cached stores only (G4)
    adapter.load()
    return client, NeuralSpanRelationIngester(adapter=adapter)
