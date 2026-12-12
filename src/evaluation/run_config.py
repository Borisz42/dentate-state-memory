"""plan07 S7.R: runner support for ``scripts/run_v7_experiments.py`` (cells, config hash, split sampling, traces).

Everything here is testable without LM Studio. The script owns only the CLI and the live wiring.

Cell = (suite, arm, backbone, budget). ``cell_hash`` = sha256 over the code of the arm's files, the prompt-building
modules, the model identity (id + quantisation), the budget, the split hash and the Reader settings. It is stored in
every trace row, and ``--resume`` skips a (cell, sample) only when a stored, non-error row has the same hash.

Reuses ``exp35_c4`` (split load / hash status / ordered selection / call-error rule / jsonl I/O / run dirs).
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import datetime as dt
import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from src.evaluation import exp35_c4 as c4
from src.evaluation.corpus_store import (
    DEFAULT_STORES_DIR,
    PLAN07_EXTRACTOR_ID,
    CorpusRef,
    CorpusStore,
    corpus_ref_of,
    estimate_ingestion,
)
from src.evaluation.literature_baselines import ALL_ARMS, BUDGET_ONLY_CRITIC_ARMS
from src.evaluation.plan07_suites.registry import TEST_ADDENDA
from src.evaluation.token_match import TOKEN_MATCHED_ARMS
from src.evaluation.tuned_retrieval import (
    DEFAULT_TUNED_PATH,
    TUNED_KEY_OF_ARM,
    TunedConfigError,
    file_sha256 as tuned_file_sha256,
    load_tuned_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_LEVELS = ("normal", "full")
TRACE_NAME = c4.TRACE_NAME
FULL_TRACE_NAME = "sample_traces_full.jsonl"  # sidecar of --trace-level full, linked by ``row_id``
RUN_CONFIG_NAME = "run_config.json"
SPLITS = ("dev", "test")

# --------------------------------------------------------------------------- cell hash: the file map (one place)

_SRC = "src/evaluation/literature_baselines.py"
_BUDGET = "src/evaluation/budget.py"  # TokenBudgeter: the shared counter / packers (G3)
_CORPUS = "src/evaluation/corpus_store.py"  # shared corpus stores / embedding cache (R3 corpus suites)
_EMBQ = "src/core/embedding_query.py"  # query instruction format (every query-embedding arm)
_EMB_CACHE = "src/evaluation/embedding_matrix_cache.py"  # S2a per-sample embedding matrix cache
_TUNED = "src/evaluation/tuned_retrieval.py"  # dev-tuned (chunk size, k) reader of Dense / Hybrid RAG
_WHOLE_UNIT = "src/evaluation/whole_unit_packer.py"  # plan09 S.5 whole-unit boundary resolver
_PIPELINE, _RETRIEVAL, _VERIF, _INGEST = (
    "src/pipeline/**",
    "src/retrieval/**",
    "src/verification/**",
    "src/ingestion/**",
)

# Code that decides an arm's output. Patterns are relative to the repo root; ``**`` = every .py below.
ARM_FILE_MAP: dict[str, tuple[str, ...]] = {
    "base_llm": (_SRC, _CORPUS, _BUDGET),
    "base_llm_window": (_SRC, _CORPUS, _BUDGET),
    "dense_rag": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _TUNED),
    "hybrid_rag": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _TUNED),
    "oracle_evidence": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ),
    "hipporag2": (
        _SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE,
        "src/retrieval/hipporag2_faithful.py", "src/retrieval/hipporag2_filter_prompt.py",
    ),  # fmt: skip
    "decision_rag": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, "src/retrieval/decision_rag.py"),
    "llm_modulo_raw": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _VERIF),
    "llm_modulo_tools": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _VERIF, _TUNED),
    "oracle_critics": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _VERIF),
    "base_llm_critics": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _VERIF),
    "base_llm_critics_window": (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _VERIF),
    "dentate": (_SRC, _CORPUS, _BUDGET, _PIPELINE, _RETRIEVAL, _VERIF, _INGEST, _EMBQ),
}
# S7 design item 6 ablation variants of Dentate: same code files as ``dentate``, own arm id (so own cell hash).
# value = what is switched off: M interval closure, R backward wavefront + Yen (the EXP-30 definition), V in-loop
# critics, Lx = the selected lever x (the --levers set minus x).
ABLATION_ARMS: dict[str, str] = {
    "dentate_minus_m": "M", "dentate_minus_r": "R", "dentate_minus_v": "V",
    "dentate_minus_l2": "L2", "dentate_minus_l8": "L8",
    "dentate_minus_s1": "S1",  # plan08 RA1-C: Stream 1 off (no derivation block, no token reserve, no banner)
    # plan08 S7 B5 lever ablations (the adopted levers RB2 and P8-K, each removed from the --levers set)
    "dentate_minus_rb2": "RB2", "dentate_minus_p8k": "P8K",
    "dentate_minus_p8c": "P8C", "dentate_minus_p8m4": "P8M4",
}  # fmt: skip
for _a in ABLATION_ARMS:
    ARM_FILE_MAP[_a] = ARM_FILE_MAP["dentate"]
# plan08 S6 R-SWAP control: Dentate's memory / Stream 1 / critics / packing budget behind the tuned Hybrid first stage.
# Same code files as dentate plus the Hybrid arm's (embedding cache, tuned-config reader); the tuned file's sha256 is in
# its cell hash (``TUNED_KEY_OF_ARM``).
SWAP_ARM = "dentate_hybrid_r"
# Levers that decide first-stage ranking or the packing order (passage rank fusion L1/L3, the L2 coverage packer): the swap
# arm takes its candidates and ranks from Hybrid instead, so ``arm_levers`` forces these off for it. Wavefront / graph-search
# levers (L4, L5, L8, C1, C2, rb5_cooc, u2_sparsity_tau) stay: they shape Dentate's memory view that feeds Stream 1.
SWAP_FORCED_OFF_LEVERS: frozenset[str] = frozenset({"L1", "L3", "L2", "L2r", "L2_context", "L2_redundancy"})
ARM_FILE_MAP[SWAP_ARM] = (*ARM_FILE_MAP["dentate"], _EMB_CACHE, _TUNED)
# the arms that take --levers (baselines never do); the swap arm is downstream-identical to Dentate, so it takes them too
S8_CONTROL_ARMS: tuple[str, ...] = ("esr_render_matched", "binary_flag")
for _a in S8_CONTROL_ARMS:
    ARM_FILE_MAP[_a] = ARM_FILE_MAP["dentate"]
S9_BASELINE_ARMS: tuple[str, ...] = ("supersession_filter", "edgemem_style", "date_recency_hybrid")
ARM_FILE_MAP["supersession_filter"] = (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _TUNED)
ARM_FILE_MAP["edgemem_style"] = (_SRC, _CORPUS, _BUDGET, _INGEST, "src/retrieval/edgemem_style.py")
ARM_FILE_MAP["date_recency_hybrid"] = (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, _EMB_CACHE, _TUNED, "src/retrieval/date_recency.py")
ARM_FILE_MAP["dense_rag_tm"] = (*ARM_FILE_MAP["dense_rag"], "src/evaluation/token_match.py")
ARM_FILE_MAP["hybrid_rag_tm"] = (*ARM_FILE_MAP["hybrid_rag"], "src/evaluation/token_match.py")
DENTATE_FAMILY: tuple[str, ...] = ("dentate", *ABLATION_ARMS, SWAP_ARM, *S8_CONTROL_ARMS)
# plan08 S6 RA1 / RA1b Graphiti baselines: an isolated-venv worker (``scripts/graphiti_worker.py``), FalkorDB and the local
# Reader as extractor. RA1b also reads Dentate's cached store (GLiNER-Relex triples), so it hashes the ingestion code, the
# renderer of the fact text and the event-time helpers too.
GRAPHITI_ARMS: tuple[str, ...] = ("graphiti_llm", "graphiti_gliner")
_GRAPHITI = ("src/evaluation/graphiti_arm.py", "scripts/graphiti_worker.py")
ARM_FILE_MAP["graphiti_llm"] = (_SRC, _CORPUS, _BUDGET, _EMBQ, *_GRAPHITI)
ARM_FILE_MAP["graphiti_gliner"] = (_SRC, _CORPUS, _BUDGET, _INGEST, _EMBQ, "src/pipeline/memory_renderer.py", *_GRAPHITI)
# plan07 stores are keyed by this extractor id (plan06 entry points keep ``gliner_relex_v8_0``); it is part of the cell hash.  # noqa: E501
EXTRACTOR_ID = PLAN07_EXTRACTOR_ID
# Arms that cannot read a shared corpus: llm_modulo_raw / decision_rag chunk ``sample.context_text`` (empty on corpus suites).  # noqa: E501
NO_CORPUS_ARMS: frozenset[str] = frozenset({"llm_modulo_raw", "decision_rag", *GRAPHITI_ARMS})  # Graphiti ingests per-sample text, scope: LongMemEval_S + BABILong
# Prompt templates + Reader contract (system prompts, JSON schemas): shared by every arm.
PROMPT_FILES: tuple[str, ...] = ("src/core/prompts.py", "src/core/reasoning_schemas.py")

# Arms only defined under a numeric budget B (they raise without one).
BUDGET_REQUIRED_ARMS: frozenset[str] = frozenset(BUDGET_ONLY_CRITIC_ARMS) | {"base_llm_window", "oracle_evidence", SWAP_ARM, *GRAPHITI_ARMS, *TOKEN_MATCHED_ARMS}
# Arms whose ``evaluate_sample`` has no ``token_budget``: under a numeric B they cannot honour G3, so it is an error.
NO_BUDGET_ARMS: frozenset[str] = frozenset({"base_llm", "base_llm_critics", "llm_modulo_raw", "decision_rag"})  # base_llm_critics reads the full document (G3: refuse a numeric B)
KNOWN_ARMS: tuple[str, ...] = tuple(ARM_FILE_MAP)


def file_digest(rel_path: str) -> str:
    """sha256 of a repo file's content, line endings normalised (an autocrlf checkout must not change the hash)."""
    data = (REPO_ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def expand_files(pattern: str) -> list[str]:
    """Repo-relative posix paths for a file or ``dir/**`` pattern (``.py`` files, no caches), sorted."""
    if pattern.endswith("/**"):
        base = REPO_ROOT / pattern[:-3]
        return sorted(p.relative_to(REPO_ROOT).as_posix() for p in base.rglob("*.py") if "__pycache__" not in p.parts)
    return [pattern]


def arm_code_digests(arm_id: str) -> dict[str, str]:
    if arm_id not in ARM_FILE_MAP:
        raise ValueError(f"unknown arm {arm_id!r}; known: {list(KNOWN_ARMS)}")
    files = sorted({f for pat in ARM_FILE_MAP[arm_id] for f in expand_files(pat)})
    return {f: file_digest(f) for f in files}


def prompt_digests() -> dict[str, str]:
    return {f: file_digest(f) for f in PROMPT_FILES}


def model_identity(spec: Any) -> dict[str, Any]:
    """Model id + quantisation from the backbone spec (the quantisation lives in the label / GGUF file name)."""
    return {
        "key": spec.key,
        "lmstudio_id": spec.lmstudio_id,
        "label": spec.display_label,
        "gguf": getattr(spec, "lmstudio_config_stem", ""),
    }


# Arms that obtain a planner spec (Dentate and every critic arm, G15). The run-level ``--planner-solver`` option
# (rule D3) reaches exactly these arms; the cell hash and the trace rows of all other arms ignore it.
PLANNER_SOLVER_ARMS: tuple[str, ...] = (
    *DENTATE_FAMILY, "llm_modulo_raw", "llm_modulo_tools", "base_llm_critics", "base_llm_critics_window", "oracle_critics",
)
DEFAULT_PLANNER_SOLVER = "general"


def planner_solver_kwargs(arm_id: str, planner_solver: str = DEFAULT_PLANNER_SOLVER) -> dict[str, Any]:
    """``planner_solver`` constructor argument of the arms in PLANNER_SOLVER_ARMS; empty for every other arm."""
    return {"planner_solver": planner_solver} if arm_id in PLANNER_SOLVER_ARMS else {}


def plan07_arm_kwargs(stores_dir: Path | str | None = None, extractor_id: str | None = None) -> dict[str, Any]:
    """Store arguments every arm built by the plan07 runner gets: plan07 extractor id, stores root (one place).
    ``extractor_id`` overrides the store version (e.g. ``gliner_relex_v8_2`` for ``babilong_qa1_scaling``)."""
    return {"extractor_id": extractor_id or PLAN07_EXTRACTOR_ID, "stores_dir": Path(stores_dir or DEFAULT_STORES_DIR)}


ROUTING_MODES: tuple[str, ...] = ("wavefront_prior_debiased", "wavefront_only", "kev_0.8b")  # the router's modes
STREAM2_MODES: tuple[str, ...] = ("wavefront_ppr", "hybrid")
DEFAULT_STREAM2_MODE: str = "wavefront_ppr"


def arm_routing_mode(arm_id: str, routing_mode: str | None) -> str | None:
    """Run-level routing mode an arm runs with: the Dentate family gets ``routing_mode`` (None = engine default),
    every baseline ``None``. An unknown mode is an error."""
    if routing_mode is not None and routing_mode not in ROUTING_MODES:
        raise ValueError(f"unknown routing mode {routing_mode!r}; known: {list(ROUTING_MODES)}")
    return routing_mode if arm_id in DENTATE_FAMILY else None


def arm_stream2_mode(arm_id: str, stream2_mode: str = DEFAULT_STREAM2_MODE) -> str:
    """Run-level Stream 2 mode: Dentate family gets ``stream2_mode``, baselines get ``DEFAULT_STREAM2_MODE``."""
    if stream2_mode not in STREAM2_MODES:
        raise ValueError(f"unknown stream2_mode {stream2_mode!r}; known: {list(STREAM2_MODES)}")
    return stream2_mode if arm_id in DENTATE_FAMILY else DEFAULT_STREAM2_MODE


def arm_levers(arm_id: str, levers: dict[str, Any] | None) -> dict[str, Any]:
    """Lever dict an arm runs with. Baselines: ``{}`` always. Dentate and ``dentate_minus_{m,r,v}``: the run's
    ``--levers`` set. ``dentate_minus_<lever>`` (lX, rb2, p8k, ...): that set without the lever (an error when ``X`` is not in it, so a typo or a
    forgotten ``--levers`` cannot silently turn the ablation into a no-op)."""
    from src.verification.g2d import G2D_LEVERS

    if levers and any(k in levers for k in G2D_LEVERS):
        from src.retrieval.levers import lever_value

        lever_value(levers, "G2D_RANDOM")  # a bare / out-of-range control rate is refused now, not mid-run
    if arm_id not in DENTATE_FAMILY:
        # plan08 §2d: the sufficiency gate is the same for EVERY budgeted arm, so these two levers (and only these) reach
        # the baselines and critic arms too; every other lever stays Dentate-family only
        return {k: v for k, v in sorted((levers or {}).items()) if k in G2D_LEVERS}
    lv = dict(sorted((levers or {}).items()))
    if arm_id == SWAP_ARM:  # plan08 R-SWAP: first-stage / packing-order levers do not apply to Hybrid candidates
        lv = {k: v for k, v in lv.items() if k not in SWAP_FORCED_OFF_LEVERS}
    what = ABLATION_ARMS.get(arm_id)
    from src.evaluation.exp37_retrieval import KNOWN_LEVERS

    if what and what in KNOWN_LEVERS:  # a lever name (L2, L8, RB2, P8K, ...); M / R / V / S1 are module ablations
        if what not in lv:
            raise ValueError(
                f"arm {arm_id!r} removes lever {what}, but --levers is {sorted(lv) or 'empty'}; pass --levers including {what}"
            )
        del lv[what]
    return lv


def tuned_arm_kwargs(arm_id: str, path: Path | str | None = None) -> dict[str, Any]:
    """``tuned_config`` constructor argument of the arms that read the dev-tuned (chunk size, k) file (Dense RAG, Hybrid
    RAG, LLM-Modulo with tools); empty for every other arm. The file may be absent (pre-tuning state: arm defaults)."""
    return {"tuned_config": Path(path or DEFAULT_TUNED_PATH)} if arm_id in TUNED_KEY_OF_ARM else {}


def validate_tuned_config(arms: list[str], split_name: str, split_hash: str, path: Path | str | None = None) -> None:
    """plan07 S4.3 / G16: a TEST-split run of an arm that reads the tuned (chunk size, k) file refuses when the file is
    missing (the test numbers would carry untuned hyper-parameters) or was tuned on a different split. Dev runs may
    use the arms' defaults (that is the pre-tuning state the tuning itself needs)."""
    tuned = [a for a in arms if a in TUNED_KEY_OF_ARM]
    if split_name != "test" or not tuned:
        return
    p = Path(path or DEFAULT_TUNED_PATH)
    if tuned_file_sha256(p) is None:
        raise ValueError(
            f"test-split run of {tuned} refused: the dev-tuned config {p} is missing "
            "(run scripts/exp36_tune_dense_hybrid.py on the dev split first, plan07 S4.3 / G16)"
        )
    try:
        cfg = load_tuned_config(p)
    except TunedConfigError as exc:
        raise ValueError(f"test-split run of {tuned} refused: {exc}") from exc
    if cfg is not None and cfg.split_hash != split_hash:
        raise ValueError(
            f"test-split run of {tuned} refused: {p} was tuned on split_hash {cfg.split_hash[:12]}, "
            f"the current split is {split_hash[:12]}"
        )


def budget_label(budget: int | None) -> str:
    return "full" if budget is None else str(int(budget))


CRITIC_ROUNDS_SWEEP_ARMS: frozenset[str] = frozenset({"llm_modulo_tools", "llm_modulo_raw"})


def compute_cell_hash(
    arm_id: str,
    spec: Any,
    budget: int | None,
    split_hash: str,
    reader_settings: dict[str, Any] | None = None,
    addendum_sha256: str | None = None,
    tuned_sha256: str | None = None,
    planner_solver: str | None = None,
    levers: dict[str, Any] | None = None,
    extractor_id: str | None = None,
    routing_mode: str | None = None,
    final_config_sha256: str | None = None,
    lme_dates: bool = False,
    stream2_mode: str = DEFAULT_STREAM2_MODE,
    pack_whole_unit: bool = False,
    critic_loop: bool = True,
    tt: bool = False,
    arv: bool = False,
    s3: str = "off",
    critic_rounds: int | None = None,
    token_match_ref_sha256: str | None = None,
    token_match_ref_runs: Sequence[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """``(cell_hash, parts)``. ``reader_settings`` (reasoning contract id, thinking budget, prompt style, render
    mode, max tokens) also decide outputs, so they are hashed too. ``addendum_sha256`` (test cells of a suite with a
    test addendum only) binds the cell to the addendum version; ``None`` leaves the hash exactly as before.
    ``tuned_sha256`` (arms that read the dev-tuned chunk size / k file, only when the file exists) binds the cell to
    that file, so a re-tuning changes the cell; ``None`` (absent file or another arm) leaves the hash as before.
    ``planner_solver`` (rule D3: ``general`` | ``domain_specific``) binds the cells of the arms in
    ``PLANNER_SOLVER_ARMS`` to the source of the planner spec; the default ``general`` (and ``None``) leaves the hash
    exactly as before. ``levers`` (the arm's effective lever dict, ``arm_levers``; Dentate family only) is hashed when
    non-empty, so lever-on and lever-off cells never resume into each other; ``{}`` leaves the hash as before.
    ``extractor_id`` (store version override) defaults to ``PLAN07_EXTRACTOR_ID``, i.e. the hash as before.
    ``routing_mode`` (run-level router mode, Dentate family only) is hashed when set; ``None`` leaves the hash as before.
    ``final_config_sha256`` (plan08 S7.0 ``--final-config``; every arm) is hashed when set; ``None`` leaves the hash as before."""
    if stream2_mode not in STREAM2_MODES:
        raise ValueError(f"unknown stream2_mode {stream2_mode!r}; known: {list(STREAM2_MODES)}")
    if s3 not in ("off", "a", "b"):
        raise ValueError(f"unknown s3 {s3!r}; expected 'off', 'a', or 'b'")
    if critic_rounds is not None and int(critic_rounds) < 0:
        raise ValueError(f"critic_rounds must be >= 0, got {critic_rounds}")
    parts = {
        "arm_id": arm_id,
        "extractor_id": extractor_id or PLAN07_EXTRACTOR_ID,
        "arm_code": arm_code_digests(arm_id),
        "prompts": prompt_digests(),
        "model": model_identity(spec),
        "budget": budget_label(budget),
        "split_hash": split_hash,
        "reader_settings": dict(reader_settings or {}),
    }
    if addendum_sha256 is not None:
        parts["test_addendum_sha256"] = addendum_sha256
    if arm_id in ABLATION_ARMS:
        parts["ablation"] = ABLATION_ARMS[arm_id]
    hashed_lv = dict(sorted(levers.items())) if levers and arm_id in DENTATE_FAMILY else {
        k: v for k, v in sorted((levers or {}).items()) if k in ("G2D", "G2D_RANDOM")  # plan08 §2d reaches every arm
    }
    if hashed_lv:
        parts["levers"] = hashed_lv
    if routing_mode is not None and arm_id in DENTATE_FAMILY:
        parts["routing_mode"] = arm_routing_mode(arm_id, routing_mode)
    if final_config_sha256 is not None:
        parts["final_config_sha256"] = final_config_sha256
    if tuned_sha256 is not None and arm_id in TUNED_KEY_OF_ARM:
        parts["tuned_config_sha256"] = tuned_sha256
    if planner_solver is not None and planner_solver != DEFAULT_PLANNER_SOLVER and arm_id in PLANNER_SOLVER_ARMS:
        parts["planner_solver"] = planner_solver
        tool_file = "src/tools/domain_specific_solver.py"
        parts["planner_solver_code"] = {tool_file: file_digest(tool_file)}
    if lme_dates:
        parts["lme_dates"] = True
    if arm_id in DENTATE_FAMILY:
        if stream2_mode != DEFAULT_STREAM2_MODE:
            parts["stream2_mode"] = stream2_mode
            for extra_f in (_EMB_CACHE, _TUNED):
                if extra_f not in parts["arm_code"]:
                    parts["arm_code"][extra_f] = file_digest(extra_f)
            if tuned_sha256 is not None:
                parts["tuned_config_sha256"] = tuned_sha256
        if pack_whole_unit:
            parts["pack_whole_unit"] = True
            if _WHOLE_UNIT not in parts["arm_code"]:
                parts["arm_code"][_WHOLE_UNIT] = file_digest(_WHOLE_UNIT)
        if not critic_loop:
            parts["critic_loop"] = False
        if tt:
            parts["tt"] = True
        if arv:
            parts["arv"] = True
        if s3 != "off":
            parts["s3"] = s3
    if critic_rounds is not None and arm_id in CRITIC_ROUNDS_SWEEP_ARMS:
        parts["critic_rounds"] = int(critic_rounds)
    if arm_id in TOKEN_MATCHED_ARMS and token_match_ref_sha256 is not None:
        parts["token_match_ref_sha256"] = str(token_match_ref_sha256)
        if token_match_ref_runs:
            parts["token_match_ref_runs"] = list(token_match_ref_runs)
    canon = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest(), parts


# --------------------------------------------------------------------------- budget / arms validation


def parse_budget(arg: str | int | None) -> int | None:
    """``None`` / ``"full"`` -> None (no packing); a positive integer string -> B."""
    if arg is None:
        return None
    if isinstance(arg, str) and arg.strip().lower() == "full":
        return None
    try:
        b = int(arg)
    except (TypeError, ValueError):
        raise ValueError(f"--budget must be 'full' or a positive integer, got {arg!r}") from None
    if b <= 0:
        raise ValueError(f"--budget must be positive, got {b}")
    return b


def resolve_arms(arg: str | list[str] | None) -> list[str]:
    items = [arg] if isinstance(arg, str) else list(arg or [])
    names = [a.strip() for item in items for a in item.split(",") if a.strip()]
    if not names or names == ["all"]:
        return list(ALL_ARMS)
    unknown = [a for a in names if a not in ARM_FILE_MAP]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; known: {list(KNOWN_ARMS)}")
    return list(dict.fromkeys(names))


def validate_arms_for_budget(arms: list[str], budget: int | None) -> None:
    """G3 / G10: budget-only arms need a numeric B; arms that cannot honour B refuse it (no silent ignore)."""
    for a in arms:
        if a not in ARM_FILE_MAP:
            raise ValueError(f"unknown arm {a!r}; known: {list(KNOWN_ARMS)}")
        if budget is None and a in BUDGET_REQUIRED_ARMS:
            raise ValueError(f"arm {a!r} is only defined under a numeric token budget: pass --budget <B> (not 'full')")
        if budget is not None and a in NO_BUDGET_ARMS:
            raise ValueError(
                f"arm {a!r} takes no token budget, so B={budget} would not be honoured (G3); "
                f"use --budget full, or base_llm_window for the equal-budget Base LLM"
            )


# --------------------------------------------------------------------------- split-ordered sampling (G16)


class SplitLeakError(AssertionError):
    """A dev id reached a test run (or the split's dev/test lists overlap)."""


def addendum_rows(suite: str) -> list[dict[str, Any]]:
    """Rows of the suite's test-only addendum file (``TEST_ADDENDA``); ``[]`` for a suite without one."""
    path = TEST_ADDENDA.get(suite)
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"test addendum file for suite {suite!r} is missing: {path}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def addendum_sha256(suite: str) -> str | None:
    """sha256 of the suite's addendum file, ``None`` for a suite without one."""
    path = TEST_ADDENDA.get(suite)
    return None if path is None else file_digest_abs(Path(path))


def file_digest_abs(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def addendum_ids(split: dict[str, Any], suite: str) -> list[str]:
    """Ids of the suite's test addendum, after asserting they are in neither the split's dev nor test list and that
    no addendum document is a dev document."""
    rows = addendum_rows(suite)
    if not rows:
        return []
    entry = split["suites"][suite]
    ids = [r["sample_id"] for r in rows]
    clash = set(ids) & (set(entry["dev"]) | set(entry["test"]))
    if clash:
        raise SplitLeakError(f"{suite}: addendum id(s) already in the split file: {sorted(clash)[:3]}")
    if len(set(ids)) != len(ids):
        raise SplitLeakError(f"{suite}: duplicate ids in the test addendum")
    dev_docs = {i.rsplit(":", 1)[0] for i in entry["dev"]}
    add_docs = {(r.get("metadata") or {}).get("source_doc_id") or r["sample_id"].rsplit(":", 1)[0] for r in rows}
    if add_docs & dev_docs:
        raise SplitLeakError(f"{suite}: addendum document(s) shared with dev: {sorted(add_docs & dev_docs)[:3]}")
    dev_hashes = {entry.get("doc_hashes", {}).get(i) for i in entry["dev"]}
    for r in rows:
        if hashlib.sha256((r.get("context_text") or "").encode("utf-8")).hexdigest() in dev_hashes:
            raise SplitLeakError(f"{suite}: addendum context equals a dev document: {r['sample_id']}")
    return ids


SCALING_SUITES: frozenset[str] = frozenset({"babilong_qa1_scaling"})  # suites with haystack tiers (--n-per-tier)
SCALING_STORE_EXTRACTOR_ID = "gliner_relex_v8_2"  # the scale track's stores (S5); v8_3 has none for these suites
_TIER_RE = re.compile(r"^.+?_qa\d+_(?P<tier>\d+[kKmM])_\d+$")


def tier_of(sample_id: str) -> str | None:
    """``babilong_qa1_scaling_qa1_128k_035`` -> ``128k`` (None when the id carries no tier)."""
    m = _TIER_RE.match(sample_id)
    return m.group("tier") if m else None


def first_n_per_tier(ids: list[str], n: int) -> list[str]:
    """The first ``n`` ids of every tier, kept in the order of ``ids`` (split order). An id without a tier is an error."""
    if n < 0:
        raise ValueError("--n-per-tier must be >= 0")
    seen: dict[str, int] = {}
    out = []
    for i in ids:
        t = tier_of(i)
        if t is None:
            raise ValueError(f"--n-per-tier: sample id {i!r} has no haystack tier")
        if seen.get(t, 0) < n:
            seen[t] = seen.get(t, 0) + 1
            out.append(i)
    return out


def split_ids(
    split: dict[str, Any], suite: str, which: str, n: int | None = None, n_per_tier: int | None = None
) -> list[str]:
    """The first ``n`` ids of the suite's ``which`` list, in split order (n=None: all). A later run with a larger
    ``n`` extends an earlier one. ``test`` = the split's test ids followed by the suite's test addendum ids
    (``TEST_ADDENDA``); ``dev`` never includes addendum ids."""
    if which not in SPLITS:
        raise ValueError(f"--split must be one of {SPLITS}, got {which!r}")
    if suite not in split["suites"]:
        raise KeyError(f"suite {suite!r} is not in the split file")
    entry = split["suites"][suite]
    overlap = set(entry["dev"]) & set(entry["test"])
    if overlap:
        raise SplitLeakError(f"{suite}: {len(overlap)} id(s) are in both dev and test, e.g. {sorted(overlap)[:3]}")
    ids = list(entry[which])
    if which == "test":
        ids += addendum_ids(split, suite)
    if n_per_tier is not None:
        if suite not in SCALING_SUITES:
            raise ValueError(f"--n-per-tier only applies to scaling suites {sorted(SCALING_SUITES)}, not {suite!r}")
        if n is not None:
            raise ValueError("--n-per-tier and --n-per-suite cannot be combined")
        ids = first_n_per_tier(ids, n_per_tier)
    if n is not None:
        if n < 0:
            raise ValueError("--n-per-suite must be >= 0")
        ids = ids[:n]
    return ids


def select_split_samples(
    samples: list[Any], split: dict[str, Any], suite: str, which: str, n: int | None = None,
    n_per_tier: int | None = None,
) -> list[Any]:
    """The samples of ``split_ids`` in split order. For ``which == "test"`` asserts that no dev id got through."""
    picked = c4.select_dev_samples(samples, split_ids(split, suite, which, n, n_per_tier))
    if which == "test":
        dev = set(split["suites"][suite]["dev"])
        leaked = [s.sample_id for s in picked if s.sample_id in dev]
        if leaked:
            raise SplitLeakError(f"{suite}: dev id(s) in a test run: {leaked[:3]}")
    return picked


def with_structmemeval_splits(
    split: dict[str, Any],
    suites: Iterable[str] | None = None,
    *,
    sme_split_doc: dict[str, Any] | None = None,
    rows_by_suite: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Merge dev/test sample-id lists for requested StructMemEval suites from ``plan09_structmemeval_split.json``.

    Returns a new split dict without mutating ``split`` or any existing suite entry (G21); callers must compute the
    plan07 ``split_hash`` before merging so existing cell hashes stay byte-identical.
    """
    from src.evaluation.plan07_suites import structmemeval as sm

    existing = split.get("suites", {})
    targets = [
        s for s in (suites if suites is not None else sm.STRUCTMEMEVAL_SUITES)
        if sm.is_structmemeval_suite(s) and s not in existing
    ]
    if not targets:
        return split
    doc = sme_split_doc if sme_split_doc is not None else sm.load_split(sm.default_split_path())
    merged = dict(existing)
    for suite in targets:
        rows = rows_by_suite[suite] if rows_by_suite is not None else sm.load_suite_rows(suite)
        cat = sm.category_of(suite)
        dev_cases = set(doc["categories"][cat]["dev"])
        test_cases = set(doc["categories"][cat]["test"])
        overlap_cases = dev_cases & test_cases
        if overlap_cases:
            raise SplitLeakError(f"{suite}: case(s) in both dev and test: {sorted(overlap_cases)[:3]}")
        dev_ids = [r["sample_id"] for r in rows if r["metadata"]["case_key"] in dev_cases]
        test_ids = [r["sample_id"] for r in rows if r["metadata"]["case_key"] in test_cases]
        overlap_ids = set(dev_ids) & set(test_ids)
        if overlap_ids:
            raise SplitLeakError(f"{suite}: sample_id(s) in both dev and test: {sorted(overlap_ids)[:3]}")
        merged[suite] = {"dev": dev_ids, "test": test_ids}
    return {**split, "suites": merged}


def load_sample_ids_file(path: Path | str) -> dict[str, list[str]]:
    """``--sample-ids-file``: ``{"sample_ids": {suite: [id, ...]}}`` (or the bare suite map); order kept."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = doc.get("sample_ids", doc) if isinstance(doc, dict) else None
    if not isinstance(ids, dict) or not all(isinstance(v, list) for v in ids.values()):
        raise ValueError(f"{path}: expected a JSON object {{suite: [ids]}} (optionally under 'sample_ids')")
    return {str(k): [str(i) for i in v] for k, v in ids.items()}


def load_cell_samples(
    suite: str,
    split: dict[str, Any],
    which: str,
    n: int | None,
    loader: Callable[[str], list[Any]] | None = None,
    n_per_tier: int | None = None,
    include_dev_ext: bool = False,
    dev_ext_loader: Callable[[str], list[dict[str, Any]]] | None = None,
    sample_ids: list[str] | None = None,
) -> list[Any]:
    """Samples of one suite for ``--split which``. Corpus suites (R3) load like any suite; every sample must carry its
    ``metadata.context_ref`` (the arms retrieve over the shared corpus store it names).

    ``include_dev_ext`` (plan08 S5, dev only, G16): the plan07 dev ids in split order, then the suite's ``dev_ext`` rows
    (``plan08_dev_ext.load_dev_ext``, hash-verified) deduplicated by id; ``n`` then cuts the combined list. Off = the
    call is exactly as before.

    ``sample_ids`` (plan08 S7 ``--sample-ids-file``): exactly these ids, in the given order; each must be in the suite's
    ``which`` list of the split (so a test run never reaches a dev id). ``None`` = as before."""
    if loader is None:
        from src.evaluation.benchmarks import CanonicalIJCAISuiteLoader

        loader = CanonicalIJCAISuiteLoader(offline_mode=True).load_plan07_suite
    if sample_ids is not None:
        if include_dev_ext or n is not None or n_per_tier is not None:
            raise ValueError("--sample-ids-file cannot be combined with --n-per-suite / --n-per-tier / --include-dev-ext")
        if suite not in split["suites"]:
            raise KeyError(f"suite {suite!r} is not in the split file")
        allowed = set(split["suites"][suite][which])
        bad = [i for i in sample_ids if i not in allowed]
        ext_pool: list[Any] = []
        if bad and which == "dev":
            # plan09 EXP-62: dev-only ids may also come from the plan08 dev_ext rows (dev-only, G16); test never does
            ext_pool = dev_ext_extra_samples(suite, set(), dev_ext_loader)
            ext_ids = {x.sample_id for x in ext_pool}
            bad = [i for i in bad if i not in ext_ids]
        if bad:
            raise ValueError(f"{suite}: {len(bad)} id(s) not in the split's {which} list, e.g. {bad[:3]}")
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError(f"{suite}: duplicate ids in the sample ids file")
        samples = c4.select_dev_samples(loader(suite) + ext_pool if ext_pool else loader(suite), list(sample_ids))
        for smp in samples:
            if c4.is_corpus_suite(suite, smp) and corpus_ref_of(smp) is None:
                raise ValueError(corpus_message(suite, smp.sample_id))
        return samples
    if include_dev_ext:
        if which != "dev":
            raise ValueError("dev_ext is dev-only (G16): --include-dev-ext needs --split dev")
        if n_per_tier is not None:
            raise ValueError("--include-dev-ext cannot be combined with --n-per-tier")
        samples = select_split_samples(loader(suite), split, suite, which, None, None) if suite in split["suites"] else []
        samples = samples + dev_ext_extra_samples(suite, {s.sample_id for s in samples}, dev_ext_loader)
        if n is not None:
            if n < 0:
                raise ValueError("--n-per-suite must be >= 0")
            samples = samples[:n]
    else:
        samples = select_split_samples(loader(suite), split, suite, which, n, n_per_tier)
    for smp in samples:
        if c4.is_corpus_suite(suite, smp) and corpus_ref_of(smp) is None:
            raise ValueError(corpus_message(suite, smp.sample_id))
    return samples


def dev_ext_extra_samples(
    suite: str, seen: set[str], dev_ext_loader: Callable[[str], list[dict[str, Any]]] | None = None
) -> list[Any]:
    """The ``dev_ext`` samples of ``suite`` whose ids are not in ``seen`` (split order, dev-only). Suites without
    dev_ext give []."""
    from src.evaluation.benchmarks import BenchmarkSample

    if dev_ext_loader is None:
        from src.evaluation.plan08_dev_ext import load_dev_ext

        def dev_ext_loader(s: str) -> list[dict[str, Any]]:
            return load_dev_ext(s, "dev")

    out: list[Any] = []
    seen = set(seen)
    for row in dev_ext_loader(suite):
        if row["sample_id"] not in seen:
            seen.add(row["sample_id"])
            out.append(BenchmarkSample.from_dict(row))
    return out


def corpus_message(suite: str, sample_id: str = "") -> str:
    return (
        f"suite {suite!r} is a corpus suite (R3 open-corpus setting) but sample {sample_id!r} has no "
        f"metadata.context_ref.corpus_file: there is no shared corpus to retrieve over; refusing to run it empty"
    )


def corpus_refs(samples_by_suite: dict[str, list[Any]]) -> dict[str, CorpusRef]:
    """``{suite: CorpusRef}`` for the corpus suites among ``samples_by_suite`` (one corpus per suite)."""
    out: dict[str, CorpusRef] = {}
    for suite, smp in samples_by_suite.items():
        refs = {r for r in (corpus_ref_of(x) for x in smp) if r is not None}
        if len(refs) > 1:
            raise ValueError(f"suite {suite!r} names {len(refs)} different corpora; one shared corpus per suite expected")  # noqa: E501
        if refs:
            out[suite] = next(iter(refs))
    return out


def validate_arms_for_suites(arms: list[str], suites: list[str], corpus_suites: Iterable[str]) -> None:
    """G10: arms that cannot retrieve over a shared corpus refuse the corpus suites instead of running on nothing."""
    corpus = set(corpus_suites)
    if not corpus:
        return
    bad = [a for a in arms if a in NO_CORPUS_ARMS]
    if bad:
        raise ValueError(
            f"arm(s) {bad} cannot run on corpus suite(s) {sorted(corpus & set(suites))}: they chunk "
            f"sample.context_text, which is empty there. Use dense_rag / hybrid_rag / hipporag2 / dentate / "
            f"llm_modulo_tools (retrieval), base_llm* (head_tail window) or oracle_* (gold passages)"
        )


GRAPHITI_SCOPE_SUITES: tuple[str, ...] = ("longmemeval_s", "babilong_qa1", "babilong_qa2", "babilong_qa3")  # plan08 RA1 scope


def validate_graphiti_scope(arms: list[str], suites: list[str]) -> None:
    """RA1 / RA1b scope guard at plan time: the Graphiti arms run only on LongMemEval_S and BABILong qa1-3 (the arm
    itself raises ``GraphitiScopeError`` on any other sample, and on BABILong samples above 16K tokens)."""
    if not any(a in GRAPHITI_ARMS for a in arms):
        return
    bad = [s for s in suites if s not in GRAPHITI_SCOPE_SUITES]
    if bad:
        raise ValueError(f"Graphiti arms are only defined on {list(GRAPHITI_SCOPE_SUITES)} (plan08 RA1); got suite(s) {bad}")


GRAPH_ARMS: frozenset[str] = frozenset(
    {"hipporag2", *DENTATE_FAMILY, "llm_modulo_tools", "oracle_critics", "base_llm_critics", "base_llm_critics_window",
     "graphiti_gliner", "supersession_filter"}  # RA1b reads the per-sample v9 store; RA1 (graphiti_llm) reads none
)  # need the corpus graph store (Dentate/critics: the extracted graph; HippoRAG 2: the cached triples)
EMBEDDING_ARMS: frozenset[str] = frozenset({"dense_rag", "hybrid_rag", "hipporag2", "llm_modulo_tools", SWAP_ARM, "supersession_filter", "date_recency_hybrid", *TOKEN_MATCHED_ARMS})


def corpus_preflight(
    refs: dict[str, CorpusRef], arms: list[str], stores_dir: Path | str = DEFAULT_STORES_DIR,
    extractor_id: str = PLAN07_EXTRACTOR_ID, embed_model: str | None = None,
    stream2_mode: str = DEFAULT_STREAM2_MODE,
) -> list[str]:
    """G4 preflight, before any model is loaded: what a live run under --require-cache would miss (empty = ready)."""
    from src.core.lmstudio_client import LMStudioConfig
    from src.evaluation.corpus_store import hipporag_dir

    model = embed_model or LMStudioConfig().embed_model
    needs_emb = any(a in EMBEDDING_ARMS for a in arms) or (
        stream2_mode == "hybrid" and any(a in DENTATE_FAMILY for a in arms)
    )
    problems: list[str] = []
    for suite, ref in refs.items():
        st = CorpusStore(ref, stores_dir, extractor_id)
        info = st.status()
        if any(a in GRAPH_ARMS for a in arms) and info["state"] != "complete":
            problems.append(f"{suite}: corpus graph store {info['state']} ({info['done']}/{info['n_passages']}) at {info['dir']}")  # noqa: E501
        if needs_emb and not st.embeddings_complete(model):
            problems.append(f"{suite}: dense embeddings ({model}) not cached at {st.embedding_dir(model)}")
        if "hipporag2" in arms and not (hipporag_dir(st, model) / "meta.json").exists():
            problems.append(f"{suite}: HippoRAG 2 corpus graph not cached at {hipporag_dir(st, model)}")
    return problems


def sample_store_lines(
    samples_by_suite: dict[str, list[Any]], arms: list[str], extractor_id: str | None = None,
    stores_dir: Path | str = DEFAULT_STORES_DIR,
) -> list[str]:
    """Dry-run lines: how many per-sample graph stores exist for the non-corpus suites (graph arms only)."""
    from src.evaluation.literature_baselines import store_filename

    if not any(a in GRAPH_ARMS for a in arms):
        return []
    ext = extractor_id or PLAN07_EXTRACTOR_ID
    lines = []
    for suite, smp in samples_by_suite.items():
        if any(corpus_ref_of(x) is not None for x in smp):
            continue
        have = sum((Path(stores_dir) / ext / suite / store_filename(x.sample_id)).exists() for x in smp)
        lines.append(f"per-sample graph stores {suite}: {have}/{len(smp)} present under {ext}")
    return lines


def corpus_store_lines(
    refs: dict[str, CorpusRef], stores_dir: Path | str = DEFAULT_STORES_DIR, extractor_id: str = PLAN07_EXTRACTOR_ID
) -> list[str]:
    """Dry-run lines: corpus id, whether its store exists, and its size (read from the refs, nothing loaded)."""
    lines = []
    for suite, ref in refs.items():
        st = CorpusStore(ref, stores_dir, extractor_id).status()
        est = estimate_ingestion(ref)
        lines.append(
            f"corpus {suite}: id={ref.corpus_id} store={st['state']} ({st['done']}/{st['n_passages']} passages) "
            f"extractor={extractor_id} {est['passages']} passages {est['tokens']} tokens dir={st['dir']}"
        )
    return lines


# --------------------------------------------------------------------------- cells and resume


@dataclass
class Cell:
    suite: str
    arm_id: str
    backbone: str
    budget: int | None
    cell_hash: str
    split: str
    split_hash: str
    n: int = 0
    parts: dict[str, Any] = field(default_factory=dict)
    levers: dict[str, Any] = field(default_factory=dict)  # effective lever dict of the arm ({} = lever-off / baseline)
    routing_mode: str | None = None  # run-level router mode of a Dentate-family cell (None = engine default)
    stream2_mode: str = DEFAULT_STREAM2_MODE  # run-level Stream 2 mode (Dentate family only)
    pack_whole_unit: bool = False  # S.5 whole-unit packing (Dentate family only)
    critic_loop: bool = True  # A.17 in-loop critic back-prompting (Dentate family only)
    tt: bool = False  # plan09 S.2 transaction-time anchoring lever TT (Dentate family only)
    arv: bool = False  # plan09 ARV answer re-ingestion verifier lever ARV (Dentate family only)
    s3: str = "off"  # plan09 S.3 certified views lever S3 ('off', 'a', or 'b'; Dentate family only)
    critic_rounds: int | None = None  # EXP-62 K-sweep override (llm_modulo_tools / llm_modulo_raw only)

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.suite, self.arm_id, self.backbone, budget_label(self.budget))


def make_cells(
    suites: list[str],
    arms: list[str],
    spec: Any,
    budget: int | None,
    split_name: str,
    split_hash: str,
    reader_settings: dict[str, Any] | None = None,
    tuned_path: Path | str | None = None,
    planner_solver: str | None = None,
    levers: dict[str, Any] | None = None,
    extractor_id: str | None = None,
    routing_mode: str | None = None,
    final_config_sha256: str | None = None,
    lme_dates: bool = False,
    stream2_mode: str = DEFAULT_STREAM2_MODE,
    pack_whole_unit: bool = False,
    critic_loop: bool = True,
    tt: bool = False,
    arv: bool = False,
    s3: str = "off",
    critic_rounds: int | None = None,
    token_match_ref_sha256: str | None = None,
    token_match_ref_runs: Sequence[str] | None = None,
) -> list[Cell]:
    """Arm-by-arm order (arm outer loop, suite inner). One hash per arm, except that test cells of a suite with a
    test addendum also hash the addendum file (so the hash then differs per such suite)."""
    cells: list[Cell] = []
    tuned_sha = tuned_file_sha256(tuned_path)  # None while the tuning has not run
    for arm in arms:
        arm_lv = arm_levers(arm, levers)
        arm_rm = arm_routing_mode(arm, routing_mode)
        arm_s2 = arm_stream2_mode(arm, stream2_mode)
        arm_pwu = bool(pack_whole_unit) if arm in DENTATE_FAMILY else False
        arm_cl = bool(critic_loop) if arm in DENTATE_FAMILY else True
        arm_tt = bool(tt) if arm in DENTATE_FAMILY else False
        arm_arv = bool(arv) if arm in DENTATE_FAMILY else False
        arm_s3 = s3 if arm in DENTATE_FAMILY else "off"
        arm_cr = int(critic_rounds) if (critic_rounds is not None and arm in CRITIC_ROUNDS_SWEEP_ARMS) else None
        hashed: dict[str | None, tuple[str, dict[str, Any]]] = {}
        for suite in suites:
            add_sha = addendum_sha256(suite) if split_name == "test" else None
            if add_sha not in hashed:
                hashed[add_sha] = compute_cell_hash(
                    arm, spec, budget, split_hash, reader_settings, add_sha, tuned_sha, planner_solver, arm_lv, extractor_id,
                    arm_rm, final_config_sha256, lme_dates=lme_dates, stream2_mode=stream2_mode,
                    pack_whole_unit=pack_whole_unit, critic_loop=critic_loop, tt=tt, arv=arv, s3=s3,
                    critic_rounds=critic_rounds,
                    token_match_ref_sha256=token_match_ref_sha256,
                    token_match_ref_runs=token_match_ref_runs,
                )
            h, parts = hashed[add_sha]
            cells.append(Cell(
                suite, arm, spec.key, budget, h, split_name, split_hash, parts=parts, levers=dict(arm_lv),
                routing_mode=arm_rm, stream2_mode=arm_s2, pack_whole_unit=arm_pwu, critic_loop=arm_cl,
                tt=arm_tt, arv=arm_arv, s3=arm_s3, critic_rounds=arm_cr,
            ))
    return cells


def done_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str, str, str]]:
    """``(suite, arm_id, sample_id, cell_hash)`` of every stored scored row. Call errors and rows without a
    ``cell_hash`` never count."""
    return {
        (r["suite"], r["arm_id"], r["sample_id"], r["cell_hash"])
        for r in rows
        if r.get("cell_hash") and "sample_id" in r and "suite" in r and "arm_id" in r and not c4.is_call_error(r)
    }


def dedupe_first_wins(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read-side rule for runs that hold duplicate rows: per ``(suite, arm_id, sample_id, cell_hash)`` the FIRST row in
    file order wins (the same row ``--resume`` would have counted as done); later ones are returned as dropped. Call
    errors and rows without a key field are kept as they are (never deduplicated). Order of kept rows is preserved.
    Returns ``(kept, dropped)``."""
    seen: set[tuple[str, str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for r in rows:
        if not (r.get("cell_hash") and "sample_id" in r and "suite" in r and "arm_id" in r) or c4.is_call_error(r):
            kept.append(r)
            continue
        k = (r["suite"], r["arm_id"], r["sample_id"], r["cell_hash"])
        if k in seen:
            dropped.append(r)
        else:
            seen.add(k)
            kept.append(r)
    return kept, dropped


def current_rows(rows: list[dict[str, Any]], cells: list[Cell]) -> list[dict[str, Any]]:
    """Rows to analyse: same cell_hash as the current cell, no call errors, last row wins per (suite, arm, sample).
    Rows with an old hash stay on disk and are ignored here."""
    want = {(c.suite, c.arm_id): c.cell_hash for c in cells}
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        if want.get((r.get("suite"), r.get("arm_id"))) != r.get("cell_hash") or c4.is_call_error(r):
            continue
        out[(r["suite"], r["arm_id"], r["sample_id"])] = r
    return list(out.values())


# --------------------------------------------------------------------------- trace capture (--trace-level full)


def _fast_resources() -> dict[str, Any]:
    """vram + psutil only (no slow shared-GPU perf counter)."""
    out: dict[str, Any] = {"vram_mb": None, "shared_gpu_mb": None, "ram_used_mb": None, "process_rss_mb": None}
    try:
        from src.core.lmstudio_client import VRAMMonitor

        v = VRAMMonitor.query_current_vram_mb()
        out["vram_mb"] = float(v) if v else None
    except Exception:  # noqa: BLE001 - telemetry only
        pass
    try:
        import psutil

        out["ram_used_mb"] = psutil.virtual_memory().used / 1048576.0
        out["process_rss_mb"] = psutil.Process().memory_info().rss / 1048576.0
    except Exception:  # noqa: BLE001
        pass
    return out


def _probe_shared_gpu_mb() -> float | None:
    from src.core.lmstudio_client import VRAMMonitor

    s = VRAMMonitor.get_shared_gpu_usage_mb()
    return float(s) if s is not None else None


class ResourceSampler:
    """Daemon thread refreshing a resource snapshot every ``interval_s``; readers get a copy without blocking
    (the Windows shared-GPU perf counter alone costs ~1.4 s and must never run on the asyncio event loop)."""

    def __init__(self, interval_s: float = 5.0) -> None:
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._snap: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _sample_once(self) -> None:
        snap = _fast_resources()
        try:
            snap["shared_gpu_mb"] = _probe_shared_gpu_mb()
        except Exception:  # noqa: BLE001
            pass
        snap["sampled_at"] = time.time()
        with self._lock:
            self._snap = snap

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample_once()
            except BaseException:  # noqa: BLE001 - the sampler must never die
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="resource-sampler", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout)
        with self._lock:
            self._thread = None
            self._snap = None

    def get(self) -> dict[str, Any]:
        self.start()
        with self._lock:
            snap = dict(self._snap) if self._snap is not None else None
        if snap is None:  # first sample still running: fast partial snapshot
            try:
                snap = _fast_resources()
            except Exception:  # noqa: BLE001
                snap = {"vram_mb": None, "shared_gpu_mb": None, "ram_used_mb": None, "process_rss_mb": None}
            snap["sampled_at"] = time.time()
        snap["age_s"] = max(0.0, time.time() - snap["sampled_at"])
        return snap


_RESOURCE_SAMPLER = ResourceSampler()


def stop_resource_sampler() -> None:
    _RESOURCE_SAMPLER.stop()


def default_resources() -> dict[str, Any]:
    """VRAM, shared GPU memory and RAM (MB) from the background sampler (non-blocking; ``sampled_at``/``age_s`` give
    staleness). ``None`` = not measurable on this machine (never a fake zero)."""
    return _RESOURCE_SAMPLER.get()


def _default_resources_sync() -> dict[str, Any]:
    """Old blocking implementation, kept for reference/benchmarking."""
    out: dict[str, Any] = {"vram_mb": None, "shared_gpu_mb": None, "ram_used_mb": None, "process_rss_mb": None}
    try:
        from src.core.lmstudio_client import VRAMMonitor

        v = VRAMMonitor.query_current_vram_mb()
        out["vram_mb"] = float(v) if v else None
        s = VRAMMonitor.get_shared_gpu_usage_mb()
        out["shared_gpu_mb"] = float(s) if s is not None else None
    except Exception:  # noqa: BLE001 - telemetry only
        pass
    try:
        import psutil

        out["ram_used_mb"] = psutil.virtual_memory().used / 1048576.0
        out["process_rss_mb"] = psutil.Process().memory_info().rss / 1048576.0
    except Exception:  # noqa: BLE001
        pass
    return out


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str, ensure_ascii=False))


_ACTIVE_CAPTURE: contextvars.ContextVar["TraceCapture | None"] = contextvars.ContextVar("active_trace_capture", default=None)
_INSTALL_LOCK = threading.Lock()
_CLIENT_HOOKS: dict[int, list[Any]] = {}  # id(client) -> [refcount, restore()]
_PACK_HOOK: list[Any] = [0, None]  # [refcount, restore()]


def _install_client_hook(client: Any) -> Callable[[], None]:
    """Wrap ``client.complete_chat`` once; every wrapped call is recorded on the capture active in *its* asyncio
    context (a sample's task), so overlapping samples never see each other's calls."""
    orig = client.complete_chat
    had_own = "complete_chat" in getattr(client, "__dict__", {})

    async def wrapped(*a: Any, **kw: Any) -> Any:
        cap = _ACTIVE_CAPTURE.get()
        if cap is None:
            return await orig(*a, **kw)
        t0 = time.perf_counter()
        rec: dict[str, Any] = {
            "prompt": kw.get("prompt", a[0] if a else None),
            "system_prompt": kw.get("system_prompt"),
            "max_tokens": kw.get("max_tokens"),
            "reasoning_schema": getattr(kw.get("reasoning_schema"), "config_id", None),
        }
        try:
            comp = await orig(*a, **kw)
        except Exception as exc:
            rec.update(error=f"{type(exc).__name__}: {exc}", ms=(time.perf_counter() - t0) * 1000.0)
            cap.calls.append(rec)
            raise
        content = getattr(comp, "content", None)
        parsed = None
        if isinstance(content, str):
            try:
                from src.core.reasoning_schemas import parse_reader_json

                parsed = parse_reader_json(content)
            except ValueError:
                parsed = None
        rec.update(
            ms=(time.perf_counter() - t0) * 1000.0,
            raw_output=getattr(comp, "raw_content", None) or content,
            content=content,
            parsed_json=parsed,
            finish_reason=getattr(comp, "finish_reason", None),
            prompt_tokens=getattr(comp, "prompt_tokens", None),
            completion_tokens=getattr(comp, "completion_tokens", None),
        )
        cap.calls.append(rec)
        return comp

    client.complete_chat = wrapped
    return (
        (lambda: setattr(client, "complete_chat", orig))
        if had_own
        else (lambda: client.__dict__.pop("complete_chat", None))
    )


def _install_pack_hook() -> Callable[[], None]:
    from src.evaluation import literature_baselines as lb

    undo: list[Callable[[], None]] = []
    for name in ("pack_first_fit_exact", "pack_window_exact"):
        fn = getattr(lb, name)

        def make(fn_: Callable[..., Any]) -> Callable[..., Any]:
            def timed(*a: Any, **kw: Any) -> Any:
                cap = _ACTIVE_CAPTURE.get()
                t0 = time.perf_counter()
                try:
                    return fn_(*a, **kw)
                finally:
                    if cap is not None:
                        cap.pack_ms.append((time.perf_counter() - t0) * 1000.0)

            return timed

        setattr(lb, name, make(fn))
        undo.append(lambda n=name, f=fn: setattr(lb, n, f))

    def restore() -> None:
        for u in reversed(undo):
            u()

    return restore


class TraceCapture:
    """Pass-through recorder for ``--trace-level full``. While active it records

    * every ``client.complete_chat`` call (full rendered prompt, raw completion, parsed JSON, wall-clock ms);
    * ``literature_baselines.pack_first_fit_exact`` / ``pack_window_exact`` packing ms.

    The hooks are installed once (reference counted) and dispatch to the capture bound to the *current asyncio
    context*, so samples running concurrently in separate tasks each record only their own calls. Every wrapper
    returns exactly what the wrapped function returned (and re-raises its exceptions), so scored outputs cannot
    depend on the trace level. Nothing is patched unless ``full`` is requested.
    """

    def __init__(self, client: Any | None) -> None:
        self.client = client
        self.calls: list[dict[str, Any]] = []
        self.pack_ms: list[float] = []
        self._token: Any = None
        self._hooked_client: Any = None
        self._hooked_pack = False

    def reset(self) -> None:
        self.calls, self.pack_ms = [], []

    def __enter__(self) -> TraceCapture:
        with _INSTALL_LOCK:
            if self.client is not None and hasattr(self.client, "complete_chat"):
                ent = _CLIENT_HOOKS.get(id(self.client))
                if ent is None:
                    _CLIENT_HOOKS[id(self.client)] = [1, _install_client_hook(self.client)]
                else:
                    ent[0] += 1
                self._hooked_client = self.client
            if _PACK_HOOK[0] == 0:
                _PACK_HOOK[1] = _install_pack_hook()
            _PACK_HOOK[0] += 1
            self._hooked_pack = True
        self._token = _ACTIVE_CAPTURE.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            try:
                _ACTIVE_CAPTURE.reset(self._token)
            except ValueError:  # reset from a different context: fall back to clearing
                _ACTIVE_CAPTURE.set(None)
            self._token = None
        with _INSTALL_LOCK:
            if self._hooked_client is not None:
                ent = _CLIENT_HOOKS.get(id(self._hooked_client))
                if ent is not None:
                    ent[0] -= 1
                    if ent[0] <= 0:
                        ent[1]()
                        del _CLIENT_HOOKS[id(self._hooked_client)]
                self._hooked_client = None
            if self._hooked_pack:
                _PACK_HOOK[0] -= 1
                if _PACK_HOOK[0] <= 0 and _PACK_HOOK[1] is not None:
                    _PACK_HOOK[1]()
                    _PACK_HOOK[1] = None
                self._hooked_pack = False


def _norm_gold_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _stub_ingester(chunk_size_words: int = 150, chunk_overlap_words: int = 30) -> Any:
    from src.ingestion.neural_ingester import NeuralSpanRelationIngester
    from src.ingestion.span_relation_models import MockSpanRelationAdapter

    return NeuralSpanRelationIngester(
        adapter=MockSpanRelationAdapter(device="cpu"),
        chunk_size_words=int(chunk_size_words),
        chunk_overlap_words=int(chunk_overlap_words),
    )


def _chunker_for_arm(sample: Any, md: dict[str, Any], arm_id: str | None = None) -> Any:
    """Return the deterministic chunker used by ``arm_id`` on ``sample`` per the CH record."""
    ctx = str(getattr(sample, "context_text", "") or "")
    tuned_tok = md.get("tuned_chunk_tokens")
    if tuned_tok is not None:
        from src.evaluation.tuned_retrieval import chunker_for

        return chunker_for(_stub_ingester(), int(tuned_tok), ctx)
    csize = md.get("chunk_size")
    if csize is not None and int(csize) != 150:
        return _stub_ingester(chunk_size_words=int(csize), chunk_overlap_words=int(md.get("chunk_overlap", 30)))
    return _stub_ingester(chunk_size_words=150, chunk_overlap_words=30)


def _positions_are_arm_local(md: dict[str, Any]) -> bool:
    rs = str(md.get("retrieval_source") or "")
    return rs.startswith("dentate_") or rs == "oracle_gold"


def _packed_text_unlocated(sample: Any, md: dict[str, Any]) -> bool:
    """True when an arm-local packed passage cannot be found in the document (its gold flags are then unknown)."""
    from src.evaluation.metrics import NormalizedTextIndex

    raw = str(getattr(sample, "context_text", "") or "").strip()
    chunks = [str(c) for c in (md.get("retrieved_chunks") or []) if str(c).strip()]
    if not raw or not chunks or not _positions_are_arm_local(md):
        return False
    index = NormalizedTextIndex(raw)
    return any(index.find_span(c) is None for c in chunks)


def _resolve_packed_spans(
    sample: Any,
    md: dict[str, Any],
    *,
    arm_id: str | None = None,
) -> list[tuple[int, int]] | None:
    """Recompute packed character spans in ``sample.context_text.strip()`` from ``packed_positions`` or window/chunks."""
    from src.evaluation.metrics import NormalizedTextIndex

    raw = str(getattr(sample, "context_text", "") or "").strip()
    if not raw:
        return None
    rs = str(md.get("retrieval_source") or "")
    trunc = bool(md.get("truncated") or md.get("truncated_by_design"))

    if rs == "full_prompt":
        return [(0, len(raw))]
    if rs == "full_context" or ("truncated" in md and md.get("retrieved_chunks") is None and md.get("packed_positions") is None):
        if not trunc and not md.get("retrieved_chunks"):
            return [(0, len(raw))]
        if trunc and not md.get("retrieved_chunks") and md.get("packed_positions") is None:
            return None
    if rs == "window_head_tail":
        if not trunc:
            return [(0, len(raw))]
        if md.get("packed_text"):
            from src.evaluation.literature_baselines import window_visible_spans

            return window_visible_spans(raw, str(md["packed_text"]), whole_document=False)
        if not md.get("retrieved_chunks"):
            return None

    pos_raw = md.get("packed_positions")
    if _positions_are_arm_local(md) and md.get("retrieved_chunks") is not None:
        # plan09 A.1 (d): the ``packed_positions`` of Dentate and of the oracle index the ARM'S OWN passages, not the
        # chunks of the stub chunker the position path below rebuilds, so the flags come from the packed passages
        # themselves (found in the document).
        pos_raw = None
    if pos_raw is not None:
        chunker = _chunker_for_arm(sample, md, arm_id=arm_id)
        chunks_info = chunker.chunk_text(raw)
        if not chunks_info:
            chunks_info = [(0, len(raw), raw)]
        spans: list[tuple[int, int]] = []
        for p in pos_raw:
            idx = int(p)
            if 0 <= idx < len(chunks_info):
                spans.append((int(chunks_info[idx][0]), int(chunks_info[idx][1])))
        return spans

    if md.get("retrieved_chunks") is not None:
        raw_chunks = [str(c) for c in (md.get("retrieved_chunks") or []) if str(c).strip()]
        if not raw_chunks:
            return []
        index = NormalizedTextIndex(raw)
        spans = []
        for c in raw_chunks:
            sp = index.find_span(c)
            if sp is not None:
                spans.append(sp)
        return spans

    if md.get("golden_recall_at_b") is not None:
        return None
    return []


def _sample_supporting_facts(sample: Any) -> list[str]:
    facts = [str(x) for x in (getattr(sample, "supporting_facts", None) or []) if str(x).strip()]
    suite = str(getattr(sample, "suite", "") or "")
    if not facts and suite.startswith("babilong_"):
        from src.evaluation.plan07_suites import babilong

        facts = babilong.resolve_release_supporting_facts(sample)
    return facts


def _facts_covered_flags(
    facts: list[str],
    context_text: str,
    packed_spans: list[tuple[int, int]] | None,
    chunks: list[str] | None,
    golden_recall_fallback: float | None = None,
) -> tuple[bool | None, bool | None]:
    clean = [str(f).strip() for f in facts if str(f).strip()]
    if not clean:
        return None, None
    if packed_spans is not None and str(context_text or "").strip():
        from src.evaluation.metrics import facts_covered_in_spans

        return facts_covered_in_spans(context_text, clean, packed_spans)
    if chunks is not None:
        norm_chunks = [_norm_gold_text(c) for c in chunks]
        hits = []
        for f in clean:
            nf = _norm_gold_text(re.sub(r"^\s*\[[^\]]+\]\s*", "", f))
            hits.append(bool(nf) and any(nf in c for c in norm_chunks))
        return any(hits), all(hits)
    if golden_recall_fallback is None:
        return None, None
    rec = float(golden_recall_fallback)
    return rec > 0.0, rec >= 1.0 - 1e-9


def _facts_or_triples_flags(
    facts: list[str],
    triples: list[dict[str, Any]],
    context_text: str,
    packed_spans: list[tuple[int, int]] | None,
    chunks: list[str] | None,
    golden_recall_fallback: float | None = None,
) -> tuple[bool | None, bool | None]:
    if facts:
        return _facts_covered_flags(facts, context_text, packed_spans, chunks, golden_recall_fallback)
    if triples:
        raw = str(context_text or "").strip()
        if packed_spans is not None and raw:
            from src.evaluation.metrics import merge_char_spans

            union = merge_char_spans(raw, packed_spans)
            whole = _norm_gold_text(" ".join(raw[a:b] for a, b in union))
        elif chunks is not None:
            whole = _norm_gold_text(" ".join(chunks))
        else:
            if golden_recall_fallback is None:
                return None, None
            rec = float(golden_recall_fallback)
            return rec > 0.0, rec >= 1.0 - 1e-9
        hits = []
        for gt in triples:
            s_tok = _norm_gold_text(gt.get("subject", ""))
            o_tok = _norm_gold_text(gt.get("object", ""))
            hits.append((not s_tok or s_tok in whole) and (not o_tok or o_tok in whole))
        return any(hits), all(hits)
    return None, None


def compute_gold_flags(
    sample: Any,
    md: dict[str, Any],
    *,
    arm_id: str | None = None,
) -> tuple[bool | None, bool | None]:
    """Compute per-row ``(any_gold, all_gold)`` telemetry without mutating prompts or samples."""
    suite = str(getattr(sample, "suite", "") or "")
    md = md or {}
    eff_arm = arm_id or md.get("arm_id")
    fallback_recall = md.get("golden_recall_at_b")
    ctx = str(getattr(sample, "context_text", "") or "")
    if _packed_text_unlocated(sample, md):
        return None, None  # plan09 A.1 (d): unknown, not False
    packed_spans = _resolve_packed_spans(sample, md, arm_id=eff_arm)
    chunks: list[str] | None = (
        [str(c) for c in (md.get("retrieved_chunks") or [])]
        if md.get("retrieved_chunks") is not None
        else None
    )

    if suite.startswith("longmemeval"):
        from src.evaluation.plan07_suites import longmemeval

        return longmemeval.gold_presence_longmemeval(sample, md, packed_spans, fallback_recall)
    if suite in {"musique", "2wikimultihopqa", "hotpotqa"} or suite.endswith("_corpus"):
        from src.evaluation.plan07_suites import multihop

        return multihop.gold_presence_multihop(
            sample,
            md,
            lambda f, t: _facts_or_triples_flags(f, t, ctx, packed_spans, chunks, fallback_recall),
            arm_id=eff_arm,
        )
    facts = _sample_supporting_facts(sample)
    triples = list(getattr(sample, "gold_triples", None) or [])
    return _facts_or_triples_flags(facts, triples, ctx, packed_spans, chunks, fallback_recall)


def _items_with_flags(sample: Any, md: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrieved / packed chunks with exact cl100k token counts and a gold-evidence flag (None if no gold known)."""
    from src.evaluation.budget import TokenBudgeter
    from src.evaluation.metrics import compute_golden_recall_at_b

    facts = _sample_supporting_facts(sample)
    triples = list(getattr(sample, "gold_triples", None) or [])
    has_gold = bool(facts or triples)
    ids = md.get("packed_chunk_ids") or []
    pos = md.get("packed_positions") or []
    items = []
    for i, text in enumerate(md.get("retrieved_chunks") or []):
        rec = compute_golden_recall_at_b([text], facts, triples) if has_gold else None
        items.append(
            {
                "rank_in_pack": i,
                "chunk_id": ids[i] if i < len(ids) else None,
                "position": pos[i] if i < len(pos) else None,
                "tokens": TokenBudgeter.count_tokens(text),
                "gold": (rec > 0) if rec is not None else None,
                "text": text,
            }
        )
    return items


_RETRIEVAL_KEYS = (
    "retrieval_source", "ranking_hash", "ranking_chunk_ids", "ranking_positions", "kendall_tau_vs_doc_order",
    "n_chunks_total", "top_k", "fallback_events", "packed_chunk_ids", "packed_positions", "packed_token_count",
    "packed_exhausted", "packed_content_hash", "budget_utilization", "golden_recall_at_b", "token_budget",
    "stream1_tokens",
)  # fmt: skip


class TracePassageListError(ValueError):
    """A Dentate-family row packed passages (``packed_token_count`` > 0) but its metadata carries no passage list."""


def require_passage_list(arm_id: str, md: dict[str, Any]) -> None:
    """plan09 A.1 (c): a Dentate-family row that packed passages must carry the list (``retrieved_chunks``), otherwise
    the T4 / gold-flag consumers silently skip it (F19: 6 LongMemEval_S rows). Fail loudly instead of writing it."""
    if not str(arm_id).startswith("dentate"):
        return
    if int(md.get("packed_token_count") or 0) > 0 and not md.get("retrieved_chunks"):
        raise TracePassageListError(
            f"{arm_id}: packed_token_count={md.get('packed_token_count')} but no passage list (retrieved_chunks) in the metadata"
        )


def build_full_trace(
    row: dict[str, Any], sample: Any, res: Any, capture: TraceCapture, *, score_ms: float,
    before: dict[str, Any], after: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The S7.0 item 2 record for one row (sidecar line, linked by ``row_id``)."""
    md = res.metadata or {}
    require_passage_list(row["arm_id"], md)
    arv_keys = {  # plan09 ARV: only with the lever on (the verdict key is then always present); off = unchanged record
        k: _jsonable(md.get(k)) for k in ("arv_verdict", "arv_certificate", "arv_claims") if "arv_verdict" in md
    }
    return {
        "row_id": row["row_id"],
        "cell_hash": row["cell_hash"],
        "suite": row["suite"],
        "arm_id": row["arm_id"],
        "levers": row.get("levers", {}),
        "sample_id": row["sample_id"],
        **arv_keys,
        "reader_calls": _jsonable(capture.calls),
        "critic": _jsonable(
            {
                "verdicts": md.get("critic_verdicts", []),
                "back_prompt_critiques": md.get("critiques", []),
                "rounds": res.num_rounds,
                "final_critic": md.get("critic_name"),
                "final_passed": md.get("critic_passed"),
                "derivation": md.get("derivation_injected"),
            }
        ),
        "retrieval": _jsonable({k: md[k] for k in _RETRIEVAL_KEYS if k in md}),
        "items": _jsonable(_items_with_flags(sample, md)),
        "stage_ms": {
            "ingestion": md.get("ingestion_ms"),
            "ingestion_cached": md.get("cache_hit"),
            "retrieval": md.get("retrieval_ms"),
            "packing": sum(capture.pack_ms) if capture.pack_ms else None,
            "reader_calls": [c.get("ms") for c in capture.calls],
            "reader_total": md.get("reader_ms"),
            "critic_total": md.get("critic_ms"),
            "scoring": score_ms,
            "wall": row["wall_ms"],
        },
        "resources": {"before": before, "after": after},
        "metadata": _jsonable(md),
    }


# --------------------------------------------------------------------------- rows and the cell loop


class CallErrorGuard:
    """Shared across cells: abort after ``MAX_CONSECUTIVE_CALL_ERRORS`` failed Reader calls in a row."""

    def __init__(self) -> None:
        self.consecutive = 0

    def failed(self, sample_id: str) -> None:
        self.consecutive += 1
        if self.consecutive >= c4.MAX_CONSECUTIVE_CALL_ERRORS:
            raise c4.ReaderCallErrorAbort(
                f"{self.consecutive} consecutive Reader call errors (last {sample_id}); is the model loaded?"
            )

    def ok(self) -> None:
        self.consecutive = 0


def stream1_summary(derivation: str | None) -> dict[str, Any]:
    """Compact Stream 1 summary fields extracted from an injected symbolic derivation."""
    if not isinstance(derivation, str) or not derivation.strip():
        return {
            "stream1_derivation_present": False,
            "stream1_asserted_values": [],
            "stream1_timeline_len": 0,
            "stream1_ambiguous": False,
        }
    asserted: list[str] = []
    seen: set[str] = set()
    prefixes = ("Verified Current Active State:", "Verified Time-Scoped State:")  # the 2nd only under the RB2 lever
    if "[VERIFIED SYMBOLIC DERIVATION: QUESTION-SPECIFIC ANSWER]" in derivation:  # plan08 QP only
        prefixes += ("Verified Query Answer:",)
    if "[VERIFIED SYMBOLIC DERIVATION: WH-QUESTION DEDUCTION]" in derivation:  # plan08 P8-C only
        prefixes += ("Verified Deduction Answer:",)
    if "[VERIFIED SYMBOLIC DERIVATION: VARIABLE & POINTER CHAIN LIST]" in derivation:  # plan08 P8-M4 only
        prefixes += ("Verified List Answer:",)
    for line in derivation.splitlines():
        stripped = line.lstrip()
        prefix = next((p for p in prefixes if stripped.startswith(p)), None)
        if prefix is not None:
            val = stripped[len(prefix):].strip()
            if val and val not in seen:
                seen.add(val)
                asserted.append(val)
    timeline_len = (
        derivation.count("[ACTIVE CURRENT STATE]")
        + derivation.count("[HISTORICAL")
        + derivation.count("[STATE AT QUERY TIME]")
        + derivation.count("until time")
    )
    ambiguous = "Unclosed / Ambiguous Active States" in derivation
    out = {
        "stream1_derivation_present": True,
        "stream1_asserted_values": asserted,
        "stream1_timeline_len": timeline_len,
        "stream1_ambiguous": ambiguous,
    }
    qop = ""
    if "[VERIFIED SYMBOLIC DERIVATION: QUESTION-SPECIFIC ANSWER]" in derivation:  # only a QP derivation carries this header
        qop = next((ln.split(":", 1)[1].strip() for ln in derivation.splitlines() if ln.startswith("Query Operation:")), "")
    if qop:  # plan08 QP only: the typed query's operation (the key is absent with the lever off)
        out["qp_operation"] = qop
    return out


def reasoning_cap_chars() -> int:
    from src.core.reasoning_schemas import get_reasoning_cap

    return get_reasoning_cap()


def reasoning_cap_hits(raw: Any) -> int:
    from src.core.reasoning_schemas import reasoning_cap_hits as _hits

    return _hits(raw if isinstance(raw, str) else None)


def _g2d_row_fields(sample: Any, res: Any, md: dict[str, Any]) -> dict[str, Any]:
    """plan08 §2d row fields (absent with the levers off, so those rows are byte-identical): the gate / retry trace, the
    FIRST answer and its score by the same per-suite scorer as ``score`` (E9's paired "no retry" comparison)."""
    tr = md.get("g2d")
    if tr is None:
        return {}
    from src.evaluation.plan07_suites.registry import score_plan07

    first = md.get("g2d_first_answer", res.predicted_answer)
    return {"g2d": tr, "g2d_first_answer": first, "g2d_first_score": score_plan07(sample.suite, first, sample)}


def build_row(
    sample: Any, res: Any, cell: Cell, *, tag: str, wall_ms: float, trace_level: str, context_tokens: int | None,
    embed_fallback_events: list[str] | None = None,
) -> dict[str, Any]:
    """One ``sample_traces.jsonl`` line: plan06-style top-level fields (watchdog reads ``schema_valid``) plus the
    cell identity (``cell_hash``, ``split``, ``split_hash``, ``budget``)."""
    from src.evaluation.plan07_suites.registry import score_plan07, score_plan07_all

    md = res.metadata or {}
    suite = sample.suite
    now = dt.datetime.now().isoformat(timespec="seconds")
    score = score_plan07(suite, res.predicted_answer, sample)
    scores_all = score_plan07_all(suite, res.predicted_answer, sample)
    any_gold, all_gold = compute_gold_flags(sample, md, arm_id=cell.arm_id)
    row_id = hashlib.sha256(
        f"{cell.cell_hash}|{suite}|{sample.sample_id}|{now}|{time.perf_counter_ns()}".encode()
    ).hexdigest()[:20]
    arm_trace = {
        "arm_id": cell.arm_id,
        "passed": score >= 1.0,
        "prediction": res.predicted_answer,
        "raw_completion": res.raw_response,
        "schema_valid": md.get("schema_valid"),
        "finish_reason": md.get("finish_reason", ""),
        "total_latency_ms": res.latency_ms,
    }
    critic_verdicts = [
        {"critic": v.get("critic"), "passed": bool(v.get("passed"))}
        for v in (md.get("critic_verdicts") or [])
        if isinstance(v, dict)
    ]
    extra: dict[str, Any] = {}
    if embed_fallback_events:  # S6: embedding zero-fills of this sample; key absent otherwise (rows byte-identical)
        extra["meta"] = {"fallback_events": list(embed_fallback_events)}
    return {
        **extra,
        "row_id": row_id,
        "trace_level": trace_level,
        "cell_hash": cell.cell_hash,
        "split": cell.split,
        "split_hash": cell.split_hash,
        "budget": budget_label(cell.budget),
        "levers": dict(sorted(cell.levers.items())),
        **({"routing_mode_requested": cell.routing_mode} if cell.routing_mode else {}),
        "config_id": md.get("config_id", ""),
        "schema_valid": md.get("schema_valid"),
        "sample_id": sample.sample_id,
        "suite": suite,
        "backbone": cell.backbone,
        "tag": tag,
        "arm_id": cell.arm_id,
        "query": sample.query,
        "question_type": getattr(sample, "question_type", None),
        "ground_truth": sample.ground_truth,
        "prediction": res.predicted_answer,
        "raw_completion": res.raw_response,
        "score": score,
        "scores_all": scores_all,
        "prompt_tokens": int(md.get("prompt_tokens") or 0),
        "completion_tokens": int(md.get("completion_tokens") or 0),
        "reader_tokens": int(md.get("prompt_tokens") or 0) + int(md.get("completion_tokens") or 0),
        "reasoning_cap_chars": reasoning_cap_chars(),
        "reasoning_cap_hits": reasoning_cap_hits(res.raw_response),  # P8-M7: reasoning strings exactly at the cap
        "thinking_tokens": int(md.get("thinking_tokens") or 0),
        "thinking_truncated": bool(md.get("thinking_truncated", False)),
        "finish_reason": md.get("finish_reason", ""),
        "output_hit_ceiling": bool(md.get("output_hit_ceiling", False)),
        "max_tokens": md.get("max_tokens", 0),
        "num_rounds": res.num_rounds,
        "token_budget_applied": md.get("token_budget"),
        "token_budget_ignored": md.get("token_budget_ignored"),
        "packed_token_count": md.get("packed_token_count"),
        "packed_exhausted": md.get("packed_exhausted"),
        "golden_recall_at_b": md.get("golden_recall_at_b"),
        "any_gold": any_gold,
        "all_gold": all_gold,
        "ingestion_ms": md.get("ingestion_ms"),
        "cache_hit": md.get("cache_hit"),
        "retrieval_ms": md.get("retrieval_ms"),
        "critic_ms": md.get("critic_ms"),
        "critic_scope": md.get("critic_scope"),
        "critic_verdicts": critic_verdicts,
        **stream1_summary(md.get("derivation_injected")),
        **_g2d_row_fields(sample, res, md),
        # rule D3: planner solver of the arm ("general" | "domain_specific"); "n/a" without a planner critic
        "planner_solver": (
            cell.parts.get("planner_solver", DEFAULT_PLANNER_SOLVER) if cell.arm_id in PLANNER_SOLVER_ARMS else "n/a"
        ),
        "reader_ms": md.get("reader_ms", 0.0),
        "wall_ms": wall_ms,
        "truncated_input": bool(md.get("truncated_by_design") or md.get("truncated")),
        "truncation_error": md.get("truncation_error"),
        "context_tokens": context_tokens,
        "timestamp": now,
        "arm_traces": {cell.arm_id: arm_trace},
    }


def arm_accepts_budget(arm: Any) -> bool:
    try:
        return "token_budget" in inspect.signature(arm.evaluate_sample).parameters
    except (TypeError, ValueError):
        return False


#: Arms whose prompt at the full budget (``cell.budget is None``) is the whole loaded context (up to ~256K tokens, or the
#: R3 head_tail window of it). LM Studio's context is one unified KV pool shared by the parallel slots, so two LARGE such
#: prompts cannot be resident together. They run in their own phase (after the pooled cells) through a ``FifoTokenGate``:
#: small prompts (PlanBench, BABILong 4k..) share all the slots, a prompt needing (almost) the whole pool runs alone.
FULL_CONTEXT_ARMS = frozenset({"base_llm", "base_llm_window", "base_llm_critics", "base_llm_critics_window", "llm_modulo_raw"})


def effective_concurrency(arm_id: str, budget: int | None, parallel: int, requested: int | None = None) -> int:
    """Samples in flight for one cell: the Reader's parallel slots, capped by an explicit ``--concurrency`` and by the
    arm's ``ARM_ARCHITECTURE_CONFIGS`` cap. Full-context cells too: their KV safety is the ``FifoTokenGate`` (size-aware
    admission), not a pool of one. Never below 1."""
    from src.evaluation.literature_baselines import ARM_ARCHITECTURE_CONFIGS

    n = int(parallel)
    if requested:
        n = min(n, int(requested))
    cfg = ARM_ARCHITECTURE_CONFIGS.get(arm_id)
    if cfg is not None:
        n = min(n, int(cfg.concurrency))
    return max(1, n)


class FifoTokenGate:
    """Token-weighted, strictly FIFO admission: ``acquire(n)`` reserves ``n`` tokens against ``limit_tokens``.

    Only the head of the wait queue is admitted, so a large reservation submitted first is never overtaken (starved) by
    later small ones. A reservation is clamped to ``limit_tokens``, so one that needs (almost) everything runs alone.
    The sum of live reservations never exceeds ``limit_tokens`` unless a single clamped reservation is alone.
    ``acquire`` registers its place synchronously (no await before queueing), so tasks started in submission order are
    queued in submission order."""

    def __init__(self, limit_tokens: int) -> None:
        self.limit_tokens = max(1, int(limit_tokens))
        self.inflight = 0
        self.max_inflight = 0
        self.max_concurrent = 0
        self._live = 0
        self._waiters: collections.deque[tuple[int, asyncio.Future]] = collections.deque()

    def clamp(self, tokens: int) -> int:
        return min(max(1, int(tokens)), self.limit_tokens)

    def _fits(self, tokens: int) -> bool:
        return self.inflight == 0 or self.inflight + tokens <= self.limit_tokens

    def _take(self, tokens: int) -> None:
        self.inflight += tokens
        self._live += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        self.max_concurrent = max(self.max_concurrent, self._live)

    def _drain(self) -> None:
        while self._waiters and self._fits(self._waiters[0][0]):
            tokens, fut = self._waiters.popleft()
            if fut.done():
                continue
            self._take(tokens)
            fut.set_result(None)

    async def acquire(self, tokens: int) -> tuple[int, float]:
        """Reserve; returns (the clamped reservation to pass to ``release``, seconds waited)."""
        tokens = self.clamp(tokens)
        if not self._waiters and self._fits(tokens):
            self._take(tokens)
            return tokens, 0.0
        t0 = time.monotonic()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiters.append((tokens, fut))
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                self.release(tokens)  # granted just as we were cancelled
            else:
                fut.cancel()
                self._waiters = collections.deque(w for w in self._waiters if w[1] is not fut)
                self._drain()
            raise
        return tokens, time.monotonic() - t0

    def release(self, tokens: int) -> None:
        self.inflight = max(0, self.inflight - tokens)
        self._live = max(0, self._live - 1)
        self._drain()


class OccupancyMonitor:
    """S7.R occupancy heartbeat: every ``interval`` s appends one JSON line (slot occupancy, in-flight Reader/embedding
    requests, admission waits, event-loop lag) to ``path`` so an external monitor can tell our-side idle slots from
    server-side or expected gaps. Read-only observer: never touches prompts or scored outputs, never raises into the run.
    ``samples_pending`` = samples of the current phase not yet inside ``run_one`` (queued behind the pool or unsubmitted)."""

    def __init__(self, path: Path, *, client: Any = None, parallel_slots: int = 1, interval: float = 2.0,
                 probe: float = 0.1) -> None:  # fmt: skip
        self.path, self.client = Path(path), client
        self.parallel_slots, self.interval, self.probe = int(parallel_slots), float(interval), float(probe)
        self.phase, self.pool_size = "pooled", int(parallel_slots)
        self.pending = self.active = self.done = 0
        self.gate: Any = None
        self._open: dict[tuple[str, str], int] = {}  # (arm, suite) -> samples inside run_one
        self._max_lag = 0.0
        self._tasks: list[asyncio.Task] = []

    # -- hooks called by run_cells
    def begin_phase(self, phase: str, pool: int, pending: int, gate: Any = None) -> None:
        self.phase, self.pool_size, self.pending, self.active, self.done, self.gate = phase, int(pool), int(pending), 0, 0, gate
        self._open = {}

    def sample_started(self, arm_id: str, suite: str) -> None:
        self.pending, self.active = max(0, self.pending - 1), self.active + 1
        k = (arm_id, suite)
        self._open[k] = self._open.get(k, 0) + 1

    def sample_ended(self, arm_id: str, suite: str) -> None:
        self.active, self.done = max(0, self.active - 1), self.done + 1
        k = (arm_id, suite)
        if self._open.get(k, 0) <= 1:
            self._open.pop(k, None)
        else:
            self._open[k] -= 1

    # -- sampling
    def snapshot(self) -> dict[str, Any]:
        c = self.client
        waiting = int(getattr(c, "admission_waiting", 0) or 0)
        gate_w = len(getattr(self.gate, "_waiters", ())) if self.gate is not None else 0
        arms = sorted({a for a, _ in self._open})
        lag, self._max_lag = self._max_lag, 0.0
        return {
            "ts": dt.datetime.now().isoformat(timespec="milliseconds"), "phase": self.phase, "pool_size": self.pool_size,
            "parallel_slots": self.parallel_slots, "samples_pending": self.pending, "samples_active": self.active,
            "samples_done": self.done, "reader_inflight": int(getattr(c, "reader_inflight", 0) or 0),
            "embed_inflight": int(getattr(c, "embed_inflight", 0) or 0),
            "admission_waiting": waiting, "gate_waiting": gate_w, "loop_lag_ms": round(lag, 1),
            "cells_open": len(self._open), "arms": arms[:6],
        }  # fmt: skip

    def write_line(self) -> None:
        try:
            line = json.dumps(self.snapshot(), separators=(",", ":"))
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + chr(10))
                fh.flush()
        except Exception:  # noqa: BLE001 - observer must never break the run
            pass

    async def _probe_loop(self) -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(self.probe)
            self._max_lag = max(self._max_lag, (time.perf_counter() - t0 - self.probe) * 1000.0)

    async def _beat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            self.write_line()

    def start(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:  # noqa: BLE001
            pass
        self._tasks = [asyncio.ensure_future(self._probe_loop()), asyncio.ensure_future(self._beat_loop())]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        self.write_line()


@dataclass
class CellJob:
    """One cell for ``run_cells``: its samples and the most of them that may be in flight at once (arm cap)."""

    cell: Cell
    samples: list[Any]
    concurrency: int = 1


def is_exclusive_cell(cell: Cell) -> bool:
    """Full-context cells (whole loaded context as one prompt): one at a time, never beside other prompts, because the
    unified KV pool cannot hold them together. ``run_plan07`` runs them in their own sequential phase."""
    return cell.budget is None and cell.arm_id in FULL_CONTEXT_ARMS


def full_context_admission_error(cells: Iterable[Cell], admission_mode: str) -> str | None:
    """plan09 A.1 (f): ``base_llm_critics`` (full) on a corpus suite reads the same document window as ``base_llm``
    (full) only under exact admission (P8-E ``exact_tokenizer``: one shared reserve, ``fit_full_context_window``). In
    ratio mode the critics arm reserves Stream 1 and the repair tail that Base does not (S7 B9: 18,305 tokens shorter),
    so it refuses to start in any other mode, whether or not ``base_llm`` is in the same run. Dentate and Hybrid cells
    never enter this check. Returns the error text, or ``None``."""
    crit = [c for c in cells if c.budget is None and c.arm_id == "base_llm_critics" and c.suite.endswith("_corpus")]
    if crit and admission_mode != "exact_tokenizer":
        return (
            f"base_llm_critics (full) on a corpus suite needs --exact-admission with the Reader tokenizer loaded "
            f"(admission_mode={admission_mode!r}): in ratio mode it reads a smaller document window than base_llm"
        )
    return None


async def run_cells(
    jobs: list[CellJob],
    *,
    arm_for: Callable[[Cell], Any],
    pool: int,
    run_dir: Path,
    tag: str,
    resume: bool,
    trace_level: str = "normal",
    guard: CallErrorGuard | None = None,
    client: Any | None = None,
    context_tokens: int | None = None,
    resources: Callable[[], dict[str, Any]] = default_resources,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_cell_done: Callable[[CellJob, dict[str, int]], None] | None = None,
    token_gate: FifoTokenGate | None = None,
    reserve_tokens: Callable[[Cell, Any, Any], int] | None = None,
    monitor: OccupancyMonitor | None = None,
    phase: str = "pooled",
) -> list[dict[str, int]]:
    """Run all ``jobs`` through ONE pool of ``pool`` slots: a slot freed by any cell is refilled at once by the next
    pending (cell, sample), so there is no per-cell barrier or tail. Tasks are *submitted* in (job, sample) order;
    each job also respects its own ``concurrency`` cap. ``arm_for(cell)`` is called lazily, when the cell's first
    sample is about to start (only cells with pending samples), so only the arms at the current boundary are live.
    Semantics per cell are those of ``run_cell``; ``on_cell_done(job, stats)`` fires when a cell's last sample ends.
    With ``token_gate`` + ``reserve_tokens(cell, arm, sample)`` (estimated prompt + completion cap), each sample of a
    full-context cell reserves that many tokens from the FIFO gate before it starts (``admission_wait_ms`` in stats).
    Returns the per-job stats in job order. A guard abort / CacheMissError / cancellation stops all scheduling, cancels
    and awaits the in-flight samples, and re-raises."""
    if trace_level not in TRACE_LEVELS:
        raise ValueError(f"--trace-level must be one of {TRACE_LEVELS}, got {trace_level!r}")
    guard = guard or CallErrorGuard()
    run_dir = Path(run_dir)
    trace_path = run_dir / TRACE_NAME
    done = done_keys(c4.read_jsonl(trace_path)) if resume else set()
    pool = max(1, int(pool))

    class _St:
        def __init__(self, job: CellJob) -> None:
            self.job = job
            self.cap = max(1, int(job.concurrency))
            self.stats = {"done": 0, "skipped_resume": 0, "errors": 0, "call_errors": 0, "concurrency": self.cap}
            if token_gate is not None and is_exclusive_cell(job.cell):
                self.stats["admission_wait_ms"] = 0
            self.pending: list[Any] = []
            for smp in job.samples:
                if (job.cell.suite, job.cell.arm_id, smp.sample_id, job.cell.cell_hash) in done:
                    self.stats["skipped_resume"] += 1
                else:
                    self.pending.append(smp)
            self.next = 0
            self.inflight = 0
            self.remaining = len(self.pending)
            self.arm: Any = None

    states = [_St(j) for j in jobs]

    async def one(st: _St, s: Any) -> None:
        cell, stats, arm = st.job.cell, st.stats, st.arm
        if (cell.suite, cell.arm_id, s.sample_id, cell.cell_hash) in done:
            stats["skipped_resume"] += 1  # already stored (this run or a duplicate sample in the job list)
            return
        capture = TraceCapture(client) if trace_level == "full" else None
        before = resources() if capture else {}
        t0 = time.perf_counter()
        embed_events: list[str] = []
        cache_tally: Any = None
        try:
            if capture:
                capture.__enter__()
            try:
                from src.core.lmstudio_client import collect_embed_fallbacks
                from src.core.response_cache import reader_cache_scope

                with collect_embed_fallbacks() as embed_events, reader_cache_scope() as cache_tally:  # entered in this sample's task
                    res = await (
                        arm.evaluate_sample(s, token_budget=cell.budget)
                        if cell.budget is not None
                        else arm.evaluate_sample(s)
                    )
            finally:
                if capture:
                    capture.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001 - record, keep going; --resume retries it
            from src.core.types import CacheMissError

            stats["errors"] += 1
            c4.append_jsonl(
                run_dir / c4.ERRORS_NAME,
                {
                    "suite": cell.suite, "arm_id": cell.arm_id, "sample_id": s.sample_id, "backbone": cell.backbone,
                    "cell_hash": cell.cell_hash, "error": f"{type(exc).__name__}: {exc}",
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                },
            )  # fmt: skip
            if isinstance(exc, CacheMissError):
                raise  # G4: a cache miss under --require-cache means the preflight failed; do not grind on
            return
        wall_ms = (time.perf_counter() - t0) * 1000.0
        row = build_row(
            s, res, cell, tag=tag, wall_ms=wall_ms, trace_level=trace_level, context_tokens=context_tokens,
            embed_fallback_events=embed_events,
        )
        if cache_tally.hits + cache_tally.misses > 0:  # plan09 G36: key absent when the Reader cache was off / bypassed
            row["reader_cache_hit"] = cache_tally.all_hit
        if c4.is_call_error(row):
            stats["errors"] += 1
            stats["call_errors"] += 1
            c4.append_jsonl(
                run_dir / c4.ERRORS_NAME,
                {
                    "suite": cell.suite, "arm_id": cell.arm_id, "sample_id": s.sample_id, "backbone": cell.backbone,
                    "cell_hash": cell.cell_hash, "error": f"reader call error (finish_reason={c4.CALL_ERROR_FINISH})",
                    "timestamp": row["timestamp"],
                },
            )  # fmt: skip
            guard.failed(s.sample_id)
            return
        guard.ok()
        if capture:
            t_sc = time.perf_counter()
            from src.evaluation.plan07_suites.registry import score_plan07

            score_plan07(cell.suite, res.predicted_answer, s)  # timing only; the scored value is row["score"]
            score_ms = (time.perf_counter() - t_sc) * 1000.0
            try:
                full = build_full_trace(row, s, res, capture, score_ms=score_ms, before=before, after=resources())
            except TracePassageListError as exc:  # plan09 A.1 (c): loud, not silent; the row is not written (--resume retries)
                stats["errors"] += 1
                print(f"[TRACE] ERROR {cell.arm_id} {s.sample_id}: {exc}", file=sys.stderr, flush=True)
                c4.append_jsonl(
                    run_dir / c4.ERRORS_NAME,
                    {
                        "suite": cell.suite, "arm_id": cell.arm_id, "sample_id": s.sample_id, "backbone": cell.backbone,
                        "cell_hash": cell.cell_hash, "error": f"{type(exc).__name__}: {exc}",
                        "timestamp": row["timestamp"],
                    },
                )  # fmt: skip
                return
            c4.append_jsonl(run_dir / FULL_TRACE_NAME, full)  # sidecar first: a row never links a missing sidecar
        c4.append_jsonl(trace_path, row)
        done.add((cell.suite, cell.arm_id, s.sample_id, cell.cell_hash))
        stats["done"] += 1
        if on_row is not None:
            on_row(row)

    async def run_one(st: _St, s: Any) -> None:
        reserved = 0
        if monitor is not None:
            monitor.sample_started(st.job.cell.arm_id, st.job.cell.suite)
        try:
            if token_gate is not None and reserve_tokens is not None and is_exclusive_cell(st.job.cell):
                # sync estimate, then acquire: the queue position is taken before any await (submission order)
                reserved, waited = await token_gate.acquire(reserve_tokens(st.job.cell, st.arm, s))
                st.stats["admission_wait_ms"] = int(st.stats.get("admission_wait_ms", 0) + waited * 1000.0)
            await one(st, s)
        finally:
            if reserved:
                token_gate.release(reserved)
            if monitor is not None:
                monitor.sample_ended(st.job.cell.arm_id, st.job.cell.suite)
            st.inflight -= 1
        st.remaining -= 1
        if st.remaining == 0 and on_cell_done is not None:
            on_cell_done(st.job, st.stats)

    for st in states:
        if not st.pending and on_cell_done is not None:
            on_cell_done(st.job, st.stats)  # fully resumed cell: nothing to run

    def pick() -> tuple[_St, Any] | None:
        for st in states:
            if st.next >= len(st.pending) or st.inflight >= st.cap:
                continue
            if st.arm is None:
                cell = st.job.cell
                st.arm = arm_for(cell)
                if cell.budget is not None and not arm_accepts_budget(st.arm):
                    raise ValueError(f"arm {cell.arm_id!r} cannot take token_budget={cell.budget} (G3)")
            s = st.pending[st.next]
            st.next += 1
            st.inflight += 1
            return st, s
        return None

    running: set[asyncio.Future] = set()
    if monitor is not None:
        monitor.begin_phase(phase, pool, sum(len(st.pending) for st in states), token_gate)
    try:
        while True:
            while len(running) < pool:
                nxt = pick()
                if nxt is None:
                    break
                running.add(asyncio.ensure_future(run_one(*nxt)))
            if not running:
                break
            finished, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            running -= finished
            excs = [t.exception() for t in finished if not t.cancelled() and t.exception() is not None]
            if excs:
                raise excs[0]
    except BaseException:
        for t in running:
            t.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        raise
    return [st.stats for st in states]


async def run_cell(
    arm: Any,
    cell: Cell,
    samples: list[Any],
    *,
    run_dir: Path,
    tag: str,
    resume: bool,
    trace_level: str = "normal",
    guard: CallErrorGuard | None = None,
    client: Any | None = None,
    context_tokens: int | None = None,
    resources: Callable[[], dict[str, Any]] = default_resources,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    concurrency: int = 1,
) -> dict[str, int]:
    """Run ``arm`` on ``samples``, up to ``concurrency`` at a time (split order is the start order; rows are written
    in completion order), one trace line per scored sample. A single-cell ``run_cells``.

    ``resume`` skips a sample only when a stored scored row has the same ``cell_hash`` (see ``done_keys``). A failed
    Reader call (``finish_reason == "error"``) goes to ``errors.jsonl``, never to the trace; 3 in a row abort the
    run (``ReaderCallErrorAbort``): no new sample is started, in-flight ones are cancelled and awaited, and the
    exception propagates. Any other exception is logged to ``errors.jsonl`` and the sample is retried by the next
    ``--resume``. File appends are single synchronous writes on the event loop, so lines never interleave.
    """
    if cell.budget is not None and not arm_accepts_budget(arm):
        raise ValueError(f"arm {cell.arm_id!r} cannot take token_budget={cell.budget} (G3)")
    concurrency = max(1, int(concurrency))
    out = await run_cells(
        [CellJob(cell, samples, concurrency)], arm_for=lambda _c: arm, pool=concurrency, run_dir=run_dir, tag=tag,
        resume=resume, trace_level=trace_level, guard=guard, client=client, context_tokens=context_tokens,
        resources=resources, on_row=on_row,
    )  # fmt: skip
    return out[0]


# --------------------------------------------------------------------------- plan / dry run / pid files


def plan_rows(
    cells: list[Cell], samples_by_suite: dict[str, list[Any]], available: dict[str, int]
) -> list[dict[str, Any]]:
    rows = []
    for c in cells:
        smp = samples_by_suite[c.suite]
        rows.append(
            {
                "suite": c.suite, "arm": c.arm_id, "backbone": c.backbone, "budget": budget_label(c.budget),
                "split": c.split, "n": len(smp), "n_available": available.get(c.suite, len(smp)),
                "first_id": smp[0].sample_id if smp else "-", "last_id": smp[-1].sample_id if smp else "-",
                "cell_hash": c.cell_hash,
            }
        )  # fmt: skip
    return rows


def format_plan(rows: list[dict[str, Any]], split_hash: str, trace_level: str) -> str:
    out = [
        f"split_hash {split_hash}  |  trace_level {trace_level}",
        f"{'suite':<24}{'arm':<26}{'backbone':<11}{'B':>6}{'split':>6}{'n/avail':>9}  {'hash':<13}first .. last id",
    ]
    for r in rows:
        out.append(
            f"{r['suite']:<24}{r['arm']:<26}{r['backbone']:<11}{r['budget']:>6}{r['split']:>6}"
            f"{str(r['n']) + '/' + str(r['n_available']):>9}  {r['cell_hash'][:12]:<13}"
            f"{r['first_id']} .. {r['last_id']}"
        )
    out.append(f"TOTAL samples to score: {sum(r['n'] for r in rows)} in {len(rows)} cell(s)")
    return "\n".join(out)


def write_pid_files(
    logs_dir: Path, exp: str, tag: str, argv: list[str], script: str, executable: str, pid: int | None = None
) -> tuple[Path, Path]:
    """``<EXP>_<tag>.pid`` (own PID) and ``.pid.cmd`` (the exact command without ``--resume``), watchdog-compatible."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    pid_path = logs_dir / f"{exp}_{tag}.pid"
    cmd_path = logs_dir / f"{exp}_{tag}.pid.cmd"
    pid_path.write_text(str(os.getpid() if pid is None else pid), encoding="utf-8")
    cmd = " ".join([f'"{executable}"', f'"{script}"', *[a for a in argv if a != "--resume"]])
    cmd_path.write_text(cmd, encoding="utf-8")
    return pid_path, cmd_path


_TUNED_BASELINE_DOCS: dict[str, str] = {
    "dense_rag": "docs/baselines/dense_rag.md",
    "hybrid_rag": "docs/baselines/hybrid_rag.md",
    "dense_rag_tm": "docs/baselines/dense_rag.md",
    "hybrid_rag_tm": "docs/baselines/hybrid_rag.md",
    "llm_modulo_tools": "docs/baselines/llm_modulo.md",
    "dentate_hybrid_r": "docs/baselines/hybrid_rag.md",  # its first stage is the Hybrid arm's
    "supersession_filter": "docs/baselines/supersession_filter.md",
    "date_recency_hybrid": "docs/baselines/date_recency_hybrid.md",
}


def chunker_record_for_arms(
    arms: Iterable[str],
    *,
    budget: int | None = None,
    tuned_src: Any = DEFAULT_TUNED_PATH,
    has_corpus: bool = False,
    has_per_sample: bool = True,
    context_window_tokens: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Record each arm's chunker specification (Q13: shared 150w/30w segmentation unless a baseline spec sets its own)."""
    tuned_cfg = load_tuned_config(tuned_src) if (budget is not None and tuned_src is not None) else None
    out: dict[str, dict[str, Any]] = {}
    for arm in dict.fromkeys(arms):
        if arm in ("base_llm", "base_llm_window"):
            entry: dict[str, Any] = {
                "method": "none" if arm == "base_llm" else "head_tail_window",
                "unit": "tokens",
                "window": budget if (arm == "base_llm_window" and budget is not None) else context_window_tokens,
                "overlap": 0,
                "tuned_rule": None,
                "q13_basis": "baseline_spec:docs/baselines/base_llm.md",
            }
        elif has_corpus and not has_per_sample:
            entry = {
                "method": "corpus_passage_unit_text",
                "unit": "corpus_passage",
                "window": None,
                "overlap": 0,
                "tuned_rule": None,
                "q13_basis": "shared",
            }
        else:
            tkey = TUNED_KEY_OF_ARM.get(arm)
            setting = (
                tuned_cfg.setting(tkey, int(budget))
                if (tkey and tuned_cfg is not None and budget is not None and int(budget) in tuned_cfg.arms.get(tkey, {}))
                else None
            )
            if setting is not None:
                entry = {
                    "method": "paragraph_sentence_window",
                    "unit": "tokens",
                    "window": setting.chunk_tokens,
                    "overlap": round(0.2 * setting.chunk_tokens),
                    "tuned_rule": f"chunk_words_for_document({setting.chunk_tokens}, text); k={setting.k}",
                    "q13_basis": f"baseline_spec:{_TUNED_BASELINE_DOCS[arm]}",
                }
            else:
                entry = {
                    "method": "paragraph_sentence_window",
                    "unit": "words",
                    "window": 150,
                    "overlap": 30,
                    "tuned_rule": None,
                    "q13_basis": "shared",
                }
            if has_corpus and has_per_sample:
                entry["corpus_unit"] = "corpus_passage"
        out[arm] = entry
    return out


def chunker_record_for_cells(
    cells: Iterable[Any],
    *,
    corpora: dict[str, Any] | None = None,
    tuned_src: Any = DEFAULT_TUNED_PATH,
    context_window_tokens: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build per-arm chunker records from planned ``Cell`` objects and corpus metadata."""
    corpora = corpora or {}
    cell_list = list(cells)
    arms = list(dict.fromkeys(c.arm_id for c in cell_list))
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_cells = [c for c in cell_list if c.arm_id == arm]
        arm_budget = next((getattr(c, "budget", None) for c in arm_cells if getattr(c, "budget", None) is not None), None)
        arm_has_corpus = any(c.suite in corpora or c.suite.endswith("_corpus") for c in arm_cells)
        arm_has_per_sample = any(not (c.suite in corpora or c.suite.endswith("_corpus")) for c in arm_cells)
        if not arm_cells:
            arm_has_per_sample = True
        out.update(
            chunker_record_for_arms(
                [arm],
                budget=arm_budget,
                tuned_src=tuned_src,
                has_corpus=arm_has_corpus,
                has_per_sample=arm_has_per_sample,
                context_window_tokens=context_window_tokens,
            )
        )
    return out


def run_config_payload(**kw: Any) -> dict[str, Any]:
    return {"written": dt.datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0], **kw}
