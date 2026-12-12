"""plan08 S7.0: the frozen configuration (``config/plan08_final.json``) and its hash.

The adopted levers (S3-S5 decisions) live in one file; ``--final-config`` of ``scripts/run_v7_experiments.py`` applies
them and puts ``final_config_sha256`` into every cell hash. No method change after the freeze.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_FINAL_CONFIG = Path(__file__).resolve().parents[2] / "config" / "plan08_final.json"
REQUIRED_KEYS = ("levers", "routing_mode", "extractor_id", "budget", "reasoning_cap", "decisions")


def load_final_config(path: Path | str = DEFAULT_FINAL_CONFIG) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"final config {path}: missing key(s) {missing}")
    if not isinstance(cfg["decisions"], list) or not cfg["decisions"]:
        raise ValueError(f"final config {path}: 'decisions' must be a non-empty list")
    if isinstance(cfg["budget"], bool) or not isinstance(cfg["budget"], int) or cfg["budget"] <= 0:
        raise ValueError(f"final config {path}: 'budget' must be a positive integer")
    return cfg


def final_config_sha256(path: Path | str = DEFAULT_FINAL_CONFIG) -> str:
    """sha256 over the canonical JSON (sorted keys, no whitespace), so formatting changes do not change the hash."""
    canon = json.dumps(load_final_config(path), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def apply_final_config(args: Any, cfg: dict[str, Any]) -> None:
    """Set levers / routing mode / extractor id / budget (and the reasoning cap when it is not the default 500) on the
    parsed CLI namespace. A CLI value that differs from the file is an error (``--budget`` may be any entry of ``allowed_budgets``) (``ValueError``); an equal one is fine."""
    from src.core.reasoning_schemas import DEFAULT_CHUNK_CHARS
    from src.evaluation.exp37_retrieval import parse_levers
    from src.evaluation.run_config import parse_budget

    def _clash(flag: str, cli: Any, want: Any) -> None:
        raise ValueError(f"--final-config sets {flag}={want!r} but the command line gives {cli!r}; drop the flag")

    if (args.levers or "").strip() and parse_levers(args.levers) != parse_levers(cfg["levers"]):
        _clash("--levers", args.levers, cfg["levers"])
    args.levers = cfg["levers"]
    if args.routing_mode is not None and args.routing_mode != cfg["routing_mode"]:
        _clash("--routing-mode", args.routing_mode, cfg["routing_mode"])
    args.routing_mode = cfg["routing_mode"]
    if args.extractor_id is not None and args.extractor_id != cfg["extractor_id"]:
        _clash("--extractor-id", args.extractor_id, cfg["extractor_id"])
    args.extractor_id = cfg["extractor_id"]
    if args.budget is None:
        args.budget = str(cfg["budget"])
    else:
        # plan08 S7 blocks B7 (1024, 16384), B9 / B12 / B6 Base (full) run other budgets under the same frozen config
        allowed = {parse_budget(cfg["budget"]), *(parse_budget(b) for b in cfg.get("allowed_budgets", []))}
        if parse_budget(args.budget) not in allowed:
            _clash("--budget", args.budget, cfg["budget"] if len(allowed) == 1 else cfg["allowed_budgets"])
        args.budget = str(args.budget)
    cap = cfg["reasoning_cap"]
    if args.reasoning_cap is not None and int(args.reasoning_cap) != int(cap):
        _clash("--reasoning-cap", args.reasoning_cap, cap)
    if int(cap) != DEFAULT_CHUNK_CHARS:
        args.reasoning_cap = int(cap)
