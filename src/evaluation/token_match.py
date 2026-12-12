"""plan09 A.6: token-matched reference loader and validator for ``dense_rag_tm`` and ``hybrid_rag_tm``.

Lightweight, CPU-only module (no model or LLM client imports). Reads Dentate's per-row
``packed_token_count`` from one or more reference run directories so ``dense_rag_tm`` and
``hybrid_rag_tm`` pack up to Dentate's packed token count per ``(suite, sample_id)``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation import exp35_c4 as c4

TOKEN_MATCHED_ARMS: tuple[str, ...] = ("dense_rag_tm", "hybrid_rag_tm")
TOKEN_MATCH_PROMPT_RESERVE: int = 2048


class TokenMatchRefError(ValueError):
    """Missing, empty, conflicting, or incomplete token-match reference run."""


@dataclass(frozen=True)
class TokenMatchRef:
    """Resolved per-sample ``packed_token_count`` targets from reference Dentate run(s)."""

    counts: Mapping[tuple[str, str], int]
    ref_runs: tuple[dict[str, Any], ...]
    ref_sha256: str

    def target_for(self, suite: str, sample_id: str) -> int | None:
        val = self.counts.get((str(suite), str(sample_id)))
        return int(val) if (val is not None and int(val) > 0) else None

    def run_names(self) -> tuple[str, ...]:
        return tuple(r["run"] for r in self.ref_runs)


def _pinned_cell_hashes(run_dir: Path) -> dict[tuple[str, str], str]:
    cfg_path = run_dir / "run_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    pinned: dict[tuple[str, str], str] = {}
    for cell in cfg.get("cells") or []:
        if not isinstance(cell, Mapping):
            continue
        suite = cell.get("suite")
        arm = cell.get("arm") or cell.get("arm_id")
        ch = cell.get("cell_hash")
        if suite and arm and ch:
            pinned[(str(suite), str(arm))] = str(ch)
    return pinned


def load_token_match_ref(run_dirs: Sequence[Path | str], *, arm_id: str = "dentate") -> TokenMatchRef:
    """Load and validate reference ``packed_token_count`` values from ``run_dirs``."""
    if not run_dirs:
        raise TokenMatchRefError("at least one reference run directory is required")

    counts: dict[tuple[str, str], int] = {}
    ref_runs: list[dict[str, Any]] = []

    for raw_dir in run_dirs:
        # Optional suite scope: "<dir>@only=suiteA+suiteB" or "<dir>@skip=suiteA" (e.g. cal run for non-LME suites,
        # the dated lme run for longmemeval_s). Plain paths load every suite.
        only_suites: set[str] | None = None
        skip_suites: set[str] = set()
        raw_text_dir = str(raw_dir)
        if "@only=" in raw_text_dir:
            raw_text_dir, _, spec_ = raw_text_dir.partition("@only=")
            only_suites = {x for x in spec_.split("+") if x}
        elif "@skip=" in raw_text_dir:
            raw_text_dir, _, spec_ = raw_text_dir.partition("@skip=")
            skip_suites = {x for x in spec_.split("+") if x}
        rdir = Path(raw_text_dir)
        if not rdir.is_dir():
            raise TokenMatchRefError(f"reference run directory does not exist: {rdir}")
        trace_path = rdir / c4.TRACE_NAME
        if not trace_path.is_file():
            alt_path = rdir / "sample_traces_full.jsonl"
            if not alt_path.is_file():
                raise TokenMatchRefError(f"reference run directory {rdir} has no {c4.TRACE_NAME}")
            trace_path = alt_path

        pinned = _pinned_cell_hashes(rdir)
        seen_in_run: set[tuple[str, str]] = set()
        used_cell_hashes: set[str] = set()
        n_rows_used = 0

        # Split on LF only so U+2028 / U+2029 inside JSON strings never breaks a line.
        raw_text = trace_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        for line in raw_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, Mapping) or rec.get("arm_id") != arm_id:
                continue
            if c4.is_call_error(rec):
                continue

            suite = rec.get("suite")
            sample_id = rec.get("sample_id")
            if suite is None or sample_id is None:
                continue
            key = (str(suite), str(sample_id))
            if (only_suites is not None and str(suite) not in only_suites) or str(suite) in skip_suites:
                continue

            pinned_hash = pinned.get((str(suite), str(arm_id)))
            rec_hash = rec.get("cell_hash")
            if pinned_hash is not None and rec_hash != pinned_hash:
                continue

            if key in seen_in_run:
                continue  # first-wins deduplication within a run
            seen_in_run.add(key)

            raw_tok = rec.get("packed_token_count")
            if raw_tok is None:
                continue
            try:
                tok = int(raw_tok)
            except (TypeError, ValueError):
                continue
            if tok <= 0:
                continue

            prev = counts.get(key)
            if prev is not None and prev != tok:
                raise TokenMatchRefError(
                    f"conflicting packed_token_count for {key}: {prev} vs {tok} (in {rdir.name})"
                )
            counts[key] = tok
            n_rows_used += 1
            if rec_hash:
                used_cell_hashes.add(str(rec_hash))

        ref_runs.append(
            {
                "run": rdir.name,
                "cell_hashes": sorted(used_cell_hashes),
                "n_rows": n_rows_used,
            }
        )

    if not counts:
        raise TokenMatchRefError("no positive packed_token_count rows found in reference run(s)")

    ref_runs.sort(key=lambda r: (r["run"], tuple(r["cell_hashes"])))
    canon_payload = {
        "ref_runs": ref_runs,
        "counts": [[s, sid, tok] for (s, sid), tok in sorted(counts.items())],
    }
    ref_sha256 = hashlib.sha256(
        json.dumps(canon_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return TokenMatchRef(counts=counts, ref_runs=tuple(ref_runs), ref_sha256=ref_sha256)


def validate_token_match_ref(
    arms: Sequence[str],
    token_match_ref: TokenMatchRef | None,
    *,
    split_name: str,
    samples_by_suite: Mapping[str, Sequence[Any]] | None = None,
) -> None:
    """Validate CLI flag / arm consistency and G16 test-split completeness."""
    tm_arms = [a for a in arms if a in TOKEN_MATCHED_ARMS]
    if token_match_ref is not None and not tm_arms:
        raise ValueError(
            "--token-match-ref requires at least one token-matched arm (dense_rag_tm, hybrid_rag_tm) in --arms"
        )
    if tm_arms and token_match_ref is None:
        raise ValueError(f"arm(s) {tm_arms} require --token-match-ref RUN_DIR[,RUN_DIR...]")

    if split_name == "test" and token_match_ref is not None and samples_by_suite is not None:
        missing: list[tuple[str, str]] = []
        for suite, samples in samples_by_suite.items():
            for smp in samples:
                sid = str(getattr(smp, "sample_id", smp))
                if token_match_ref.target_for(str(suite), sid) is None:
                    missing.append((str(suite), sid))
        if missing:
            preview = ", ".join(f"({s}, {sid})" for s, sid in missing[:5])
            raise TokenMatchRefError(
                f"test-split token-match run refused (G16): {len(missing)} sample(s) missing Dentate ref "
                f"(first 5: {preview})"
            )


def lookup_token_match_target(ref: Any, sample: Any) -> int | None:
    """Per-(suite, sample_id) reference token count for ``sample`` (None when absent). Keyed lookup, not routing (G14)."""
    key = (str(sample.suite), str(sample.sample_id))
    if isinstance(ref, TokenMatchRef):
        return ref.target_for(*key)
    if isinstance(ref, Mapping):
        raw = ref.get(key)
        return int(raw) if (raw is not None and int(raw) > 0) else None
    return None
