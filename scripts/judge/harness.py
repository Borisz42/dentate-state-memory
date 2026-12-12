"""Blind, anchored LLM judge harness (plan08 J-H, G24).

Writes blind, deterministically shuffled call batches with fixed anchor items,
keeps un-blinded key mappings in a sibling ``<out_dir>_key/`` directory, invokes
``agy_task.py`` in ``plan`` mode with each call isolated to its own fresh
``--cwd``, ingests external Haiku fallback JSONL outputs, parses JSON-line
judgments, and computes inter-judge agreement and per-call anchor drift.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import string
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
PROTOCOLS_DIR = PACKAGE_DIR / "protocols"
REPO_ROOT = PACKAGE_DIR.parents[1]
AGY_TASK_SCRIPT = Path(os.environ.get("AGY_TASK_SCRIPT", "agy_task.py"))  # judge CLI wrapper (not included)
DEFAULT_MODEL = "gemini-4-hydrogen-low"

PROTOCOL_FIELD_ALLOWLISTS: dict[str, tuple[str, ...]] = {
    "triple_support": ("sentence", "triple"),
    "date_parse": ("sentence", "anchor_date", "parsed"),
    "closure_correctness": ("earlier_triple", "earlier_sentence", "later_triple", "later_sentence"),
    "update_policy": ("relation", "inferred_policy", "evidence"),
    "evidence_sufficiency": ("question", "context"),
    "longmemeval_yesno": ("question_type", "abstention", "question", "answer", "response"),
}

_CALL_DIR_RE = re.compile(r"^call_(\d+)$")
_FIELDS_HEADER_RE = re.compile(r"^\s*(?:#\s*)?fields\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_ITEMS_HEADER_RE = re.compile(r"^\s*Items\s*\([^)]*\bwith\b([^)]+)\)\s*:", re.IGNORECASE | re.MULTILINE)
_BAD_STATUSES = frozenset({"error", "failed", "failure", "timeout", "cancelled", "denied"})
_MAX_WORKERS = 4

# A.10 (plan09): every judge prompt must stay below this many characters so that the worker reads
# it inline (prompts of 142-164 K characters made the worker shell out to read the file; headless
# mode denies that and the call never returned).
MAX_PROMPT_CHARS = 24_000
_TRUNC_MIN_KEEP = 200
_TRUNC_HEAD_FRAC = 0.7
DEFAULT_MAX_ATTEMPTS = 2


class PromptTooLongError(ValueError):
    """A judge prompt exceeds ``MAX_PROMPT_CHARS`` even after deterministic truncation."""
_TRAILING_PUNCT = string.punctuation + " \t\r\n"

_AGREEMENT_EMPTY: dict[str, Any] = {
    "n": 0,
    "pearson_r": None,
    "exact_agreement": None,
    "within_one_agreement": None,
    "percent_agreement": None,
    "cohens_kappa": None,
}


def _agy_bin() -> str:
    """Return the configured ``agy`` binary path."""
    return os.environ.get("AGY_BIN") or "agy"


def _get_agy_version() -> str | None:
    """Return ``agy --version`` output, or ``None`` if unavailable or failing."""
    try:
        proc = subprocess.run(
            [_agy_bin(), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = (proc.stdout or proc.stderr or "").strip()
    return out or None


def _key_dir(out_path: Path) -> Path:
    """Return the sibling ``<out_dir>_key`` folder for un-blinded files."""
    if out_path.name:
        return out_path.parent / f"{out_path.name}_key"
    resolved = out_path.resolve()
    return resolved.parent / f"{resolved.name}_key"


def _key_file(out_path: Path) -> Path:
    """Return the ``key.json`` path inside ``<out_dir>_key/``."""
    return _key_dir(out_path) / "key.json"


def _resolve_protocol(protocol: str | Path) -> tuple[str, Path]:
    """Resolve a protocol name or file path to ``(protocol_name, path)``."""
    raw = str(protocol)
    candidate = Path(protocol)
    if isinstance(protocol, Path) or "/" in raw or "\\" in raw or raw.endswith(".md"):
        if candidate.is_file():
            return candidate.stem, candidate
        in_dir = PROTOCOLS_DIR / candidate.name
        if in_dir.is_file():
            return in_dir.stem, in_dir
        raise FileNotFoundError(f"Judge protocol file not found: {protocol}")
    path = PROTOCOLS_DIR / f"{raw}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown judge protocol {raw!r} (expected {path})")
    return raw, path


def _protocol_allowlist(protocol_name: str, protocol_text: str) -> tuple[str, ...]:
    """Return the allowlisted item fields for ``protocol_name``."""
    if protocol_name in PROTOCOL_FIELD_ALLOWLISTS:
        return PROTOCOL_FIELD_ALLOWLISTS[protocol_name]

    fields_match = _FIELDS_HEADER_RE.search(protocol_text)
    if fields_match:
        raw_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", fields_match.group(1))
        fields = tuple(dict.fromkeys(tok for tok in raw_tokens if tok != "id"))
        if fields:
            return fields

    items_match = _ITEMS_HEADER_RE.search(protocol_text)
    if items_match:
        quoted = re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', items_match.group(1))
        fields = tuple(dict.fromkeys(tok for tok in quoted if tok != "id"))
        if fields:
            return fields

    return ()


def _blind_item(
    item: Mapping[str, Any],
    opaque_id: str,
    allowlist: Sequence[str],
) -> dict[str, Any]:
    """Return a blind copy of ``item`` keeping only ``id`` and allowlisted fields."""
    blind: dict[str, Any] = {"id": opaque_id}
    for field in allowlist:
        if field in item:
            blind[field] = item[field]
    return blind


def _parse_longmemeval_templates(protocol_text: str) -> dict[str, str]:
    """Extract the official LongMemEval ``{}`` prompt templates from ``longmemeval_yesno.md``."""
    templates: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if current_key is not None:
            text = "\n".join(buf).strip("\r\n")
            if text:
                templates[current_key] = text

    for line in protocol_text.splitlines():
        if line.startswith("### "):
            _flush()
            buf = []
            if "abstention=true" in line:
                current_key = "abstention"
            elif "temporal-reasoning" in line:
                current_key = "temporal-reasoning"
            elif "knowledge-update" in line:
                current_key = "knowledge-update"
            elif "single-session-preference" in line:
                current_key = "single-session-preference"
            elif "single-session-user" in line:
                current_key = "standard"
            else:
                current_key = None
            continue
        if line.startswith("Items ("):
            _flush()
            current_key = None
            buf = []
            break
        if current_key is not None:
            buf.append(line)

    _flush()
    return templates


def _is_truthy_abstention(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _format_longmemeval_prompt(
    call_rows: Sequence[Mapping[str, Any]],
    protocol_text: str,
) -> str:
    """Fill the official LongMemEval template per item followed by JSONL output instructions."""
    templates = _parse_longmemeval_templates(protocol_text)
    required_keys = {"standard", "temporal-reasoning", "knowledge-update", "single-session-preference", "abstention"}
    missing_tpl = required_keys - set(templates.keys())
    if missing_tpl:
        raise ValueError(f"longmemeval_yesno.md missing templates: {sorted(missing_tpl)}")

    parts: list[str] = ["Answer directly from this message. Do not call any tools."]
    for row in call_rows:
        abstention = _is_truthy_abstention(row.get("abstention", False))
        qtype = str(row.get("question_type", ""))
        if abstention:
            template = templates["abstention"]
        elif qtype in ("single-session-user", "single-session-assistant", "multi-session"):
            template = templates["standard"]
        elif qtype in ("temporal-reasoning", "knowledge-update", "single-session-preference"):
            template = templates[qtype]
        else:
            raise ValueError(f"Unsupported LongMemEval question_type: {qtype!r}")

        for req in ("question", "answer", "response"):
            if req not in row:
                raise ValueError(f"LongMemEval item {row.get('id')!r} missing required field {req!r}")

        filled = template.format(row["question"], row["answer"], row["response"])
        parts.append(f"## Item {row['id']}\n{filled}")

    parts.append('Output one JSON object per line: {"id": <item id>, "label": "yes"|"no"}. No other text.')
    return "\n\n".join(parts) + "\n"


def _call_sort_key(name: str) -> tuple[int, str]:
    match = _CALL_DIR_RE.match(name)
    return (int(match.group(1)), name) if match else (sys.maxsize, name)


def _slugify_model(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _empty_parse_stats() -> dict[str, int]:
    return {
        "n_duplicates": 0,
        "n_unparsable": 0,
        "n_multiline_skipped": 0,
        "n_wrong_call": 0,
        "n_invalid_value": 0,
        "n_unknown_id": 0,
    }


def _check_and_prepare_dirs(out_path: Path, key_path: Path, *, overwrite: bool) -> None:
    """Refuse non-empty ``out_path`` (or ``key_path``) unless ``overwrite=True``."""
    for target in (out_path, key_path):
        if not target.exists():
            continue
        if not target.is_dir():
            raise FileExistsError(f"Path exists and is not a directory: {target}")
        if any(target.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory is non-empty: {target} (pass overwrite=True to clear it)"
                )
            shutil.rmtree(target)

    out_path.mkdir(parents=True, exist_ok=True)
    key_path.mkdir(parents=True, exist_ok=True)


def _truncate_text(text: str, keep: int) -> str:
    """Deterministic head+tail cut: 70 % head, 30 % tail, explicit marker with the dropped count."""
    if len(text) <= keep:
        return text
    head = int(keep * _TRUNC_HEAD_FRAC)
    tail = keep - head
    dropped = len(text) - head - tail
    return f"{text[:head]} [...TRUNCATED {dropped} chars...] {text[len(text) - tail:] if tail else ''}"


def _cap_call_rows(
    call_rows: Sequence[Mapping[str, Any]],
    render: Any,
    cap: int,
    call_name: str,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    """Return ``(rows, prompt_text, truncations)`` with ``len(prompt_text) <= cap`` or raise.

    Documented rule (A.10): if the rendered prompt is longer than ``cap``, every string field
    (except ``id``) of every NON-anchor row that is longer than ``B`` characters is cut to its first
    70 % / last 30 % of ``B`` characters plus a visible ``[...TRUNCATED n chars...]`` marker;
    ``B`` is the largest integer in ``[200, longest field]`` for which the prompt fits (binary
    search, deterministic). Anchor rows are never cut (drift comparability). Every cut is
    returned for the run metadata; if even ``B = 200`` does not fit, ``PromptTooLongError``.
    """
    rows = [dict(r) for r in call_rows]
    text = render(rows)
    if len(text) <= cap:
        return rows, text, []

    def _cut(b: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        out: list[dict[str, Any]] = []
        log: list[dict[str, Any]] = []
        for row in rows:
            new = dict(row)
            if not str(row.get("id", "")).startswith("anchor_"):
                for field, val in row.items():
                    if field != "id" and isinstance(val, str) and len(val) > b:
                        new[field] = _truncate_text(val, b)
                        log.append({
                            "call": call_name, "id": row.get("id"), "field": field,
                            "orig_chars": len(val), "kept_chars": b,
                        })
            out.append(new)
        return out, log

    longest = max(
        (len(v) for r in rows if not str(r.get("id", "")).startswith("anchor_")
         for k, v in r.items() if k != "id" and isinstance(v, str)),
        default=0,
    )
    lo, hi = _TRUNC_MIN_KEEP, max(_TRUNC_MIN_KEEP, longest)
    capped_lo, _ = _cut(lo)
    if len(render(capped_lo)) > cap:
        raise PromptTooLongError(
            f"{call_name}: prompt still {len(render(capped_lo))} > {cap} chars with every field cut to {lo}"
        )
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand, _ = _cut(mid)
        if len(render(cand)) <= cap:
            lo = mid
        else:
            hi = mid - 1
    final_rows, log = _cut(lo)
    final_text = render(final_rows)
    assert len(final_text) <= cap
    return final_rows, final_text, log


def prepare(
    items: Iterable[Mapping[str, Any]],
    protocol: str | Path,
    out_dir: str | Path,
    anchor_items: Iterable[Mapping[str, Any]] = (),
    per_call: int = 8,
    seed: int = 0,
    overwrite: bool = False,
    max_prompt_chars: int = MAX_PROMPT_CHARS,
) -> dict[str, Any]:
    """Create blind, shuffled call batches with fixed anchors and record run metadata.

    Every prompt is kept ``<= max_prompt_chars`` characters (default 24,000): over-long evidence is
    cut by the documented rule in ``_cap_call_rows`` and every cut is listed in ``meta['truncations']``;
    a prompt that cannot be made to fit raises ``PromptTooLongError`` (never silent).
    """
    if per_call < 1:
        raise ValueError(f"per_call must be >= 1, got {per_call}")

    protocol_name, protocol_path = _resolve_protocol(protocol)
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    protocol_text = protocol_bytes.decode("utf-8").rstrip()
    allowlist = _protocol_allowlist(protocol_name, protocol_text)

    item_list = list(items)
    anchor_list = list(anchor_items or ())

    out_path = Path(out_dir)
    key_dir_path = _key_dir(out_path)
    _check_and_prepare_dirs(out_path, key_dir_path, overwrite=overwrite)

    rng = random.Random(seed)
    shuffled_indices = list(range(len(item_list)))
    rng.shuffle(shuffled_indices)

    width = max(4, len(str(max(1, len(item_list)))))
    shuffled_pairs: list[tuple[str, Mapping[str, Any]]] = [
        (f"item_{pos:0{width}d}", item_list[orig_idx])
        for pos, orig_idx in enumerate(shuffled_indices)
    ]

    key_map: dict[str, dict[str, Any]] = {}
    truncations: list[dict[str, Any]] = []
    max_len = 0
    chunks = (
        [shuffled_pairs[i : i + per_call] for i in range(0, len(shuffled_pairs), per_call)]
        if shuffled_pairs
        else []
    )

    for call_idx, chunk in enumerate(chunks, start=1):
        call_name = f"call_{call_idx}"
        call_dir = out_path / call_name
        call_dir.mkdir(parents=True, exist_ok=True)

        call_rows: list[dict[str, Any]] = []
        for opaque_id, orig in chunk:
            key_map[opaque_id] = {
                "id": orig["id"],
                "arm": orig.get("arm", ""),
                "call": call_name,
                "is_anchor": False,
            }
            call_rows.append(_blind_item(orig, opaque_id, allowlist))

        for anc_idx, anc in enumerate(anchor_list):
            opaque_id = f"anchor_c{call_idx}_{anc_idx}"
            key_map[opaque_id] = {
                "id": anc["id"],
                "arm": anc.get("arm", "anchor"),
                "call": call_name,
                "is_anchor": True,
                "anchor_id": f"anchor_{anc_idx}",
            }
            call_rows.append(_blind_item(anc, opaque_id, allowlist))

        rng.shuffle(call_rows)

        def _render(rows: Sequence[Mapping[str, Any]]) -> str:
            if protocol_name == "longmemeval_yesno":
                return _format_longmemeval_prompt(rows, protocol_text)
            body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
            return f"{protocol_text}\n\n{body}" + ("\n" if rows else "")

        call_rows, prompt_text, cuts = _cap_call_rows(call_rows, _render, max_prompt_chars, call_name)
        truncations.extend(cuts)
        max_len = max(max_len, len(prompt_text))
        lines = [json.dumps(row, ensure_ascii=False) for row in call_rows]
        jsonl_text = "\n".join(lines) + ("\n" if lines else "")
        (call_dir / "items.jsonl").write_text(jsonl_text, encoding="utf-8")
        (out_path / f"prompt_{call_idx}.md").write_text(prompt_text, encoding="utf-8")

    _write_json(_key_file(out_path), key_map)

    meta = {
        "agy_version": _get_agy_version(),
        "model": None,
        "protocol": protocol_name,
        "protocol_sha256": protocol_sha256,
        "allowlist": list(allowlist),
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_items": len(item_list),
        "n_anchors": len(anchor_list),
        "per_call": per_call,
        "n_calls": len(chunks),
        "n_duplicates": 0,
        "parse_stats": _empty_parse_stats(),
        "max_prompt_chars": max_prompt_chars,
        "max_prompt_len": max_len,
        "n_truncated_fields": len(truncations),
        "truncations": truncations,
    }
    _write_json(out_path / "meta.json", meta)
    return meta


def _discover_calls(out_path: Path) -> list[tuple[int, str, Path, Path]]:
    """Return ``[(call_num, call_name, call_dir, prompt_file), ...]`` sorted by call number."""
    if not out_path.is_dir():
        return []
    calls: list[tuple[int, str, Path, Path]] = []
    for entry in out_path.iterdir():
        if not entry.is_dir():
            continue
        match = _CALL_DIR_RE.match(entry.name)
        if not match:
            continue
        call_num = int(match.group(1))
        prompt_file = out_path / f"prompt_{call_num}.md"
        calls.append((call_num, entry.name, entry, prompt_file))
    calls.sort(key=lambda item: item[0])
    return calls


def _is_agy_result_ok(raw: Mapping[str, Any], returncode: int) -> tuple[bool, str | None]:
    """Determine whether one JSON record returned by ``agy_task.py`` succeeded."""
    status = str(raw.get("status", ""))
    resp = str(raw.get("response", ""))
    bad_status = (
        status.lower() in _BAD_STATUSES
        or (status.startswith("exit ") and status != "exit 0")
    )
    if returncode != 0 or bad_status or resp.startswith("EMPTY: ") or not resp.strip():
        return False, resp or status or f"exit {returncode}"
    return True, None


def _run_single_call(
    call_num: int,
    call_name: str,
    call_dir: Path,
    prompt_file: Path,
    model: str,
) -> dict[str, Any]:
    """Run one call via ``agy_task.py`` with ``--cwd`` isolated to that call's items."""
    items_text = (call_dir / "items.jsonl").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix=f"agy_judge_{call_name}_", ignore_cleanup_errors=True) as tmp_root:
        fresh_cwd = Path(tmp_root) / call_name
        fresh_cwd.mkdir(parents=True, exist_ok=True)
        (fresh_cwd / "items.jsonl").write_text(items_text, encoding="utf-8")

        cmd = [
            sys.executable,
            str(AGY_TASK_SCRIPT),
            "--mode",
            "plan",
            "--cwd",
            str(fresh_cwd),
            "--model",
            model,
            "--prompt-file",
            str(prompt_file),
        ]

        stdout = ""
        stderr = ""
        returncode = -1
        exc_msg: str | None = None
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            returncode = proc.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            exc_msg = f"{type(exc).__name__}: {exc}"

    raw: dict[str, Any] | None = None
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            raw = parsed
            break

    if raw is not None:
        ok, err = _is_agy_result_ok(raw, returncode)
        return {
            "call": call_name,
            "call_index": call_num,
            "judge_model": str(raw.get("model") or model),
            "status": str(raw.get("status", f"exit {returncode}")),
            "ok": ok,
            "error": err,
            "response": str(raw.get("response", "")),
            "raw": raw,
        }

    err_detail = exc_msg or stderr.strip() or f"missing result line (exit {returncode})"
    return {
        "call": call_name,
        "call_index": call_num,
        "judge_model": model,
        "status": f"exit {returncode}",
        "ok": False,
        "error": err_detail,
        "response": "",
        "raw": None,
    }


def _run_with_retry(
    call_num: int,
    call_name: str,
    call_dir: Path,
    prompt_file: Path,
    model: str,
    max_attempts: int,
    max_prompt_chars: int,
    log_path: Path,
) -> dict[str, Any]:
    """Run one call with the A.10 retry policy and append every attempt to ``log_path`` (JSONL).

    Policy: a prompt longer than ``max_prompt_chars`` is refused up front (``prompt_too_long``, no
    attempt, no retry: retrying cannot help); otherwise up to ``max_attempts`` attempts, retrying only
    non-ok results; the record carries ``attempts``.
    """
    entries: list[dict[str, Any]] = []
    plen = len(prompt_file.read_text(encoding="utf-8")) if prompt_file.is_file() else -1
    if plen > max_prompt_chars:
        record = {
            "call": call_name, "call_index": call_num, "judge_model": model, "status": "prompt_too_long",
            "ok": False, "error": f"prompt_too_long: {plen} > {max_prompt_chars} chars", "response": "",
            "raw": None, "attempts": 0,
        }
        entries.append({"call": call_name, "attempt": 0, "ok": False, "status": "prompt_too_long",
                        "error": record["error"], "prompt_chars": plen})
    else:
        record = {}
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            record = _run_single_call(call_num, call_name, call_dir, prompt_file, model)
            entries.append({
                "call": call_name, "attempt": attempt, "ok": bool(record["ok"]), "status": record["status"],
                "error": record["error"], "prompt_chars": plen,
                "at": datetime.now(timezone.utc).isoformat(),
            })
            if record["ok"]:
                break
        record["attempts"] = len(entries)
    with log_path.open("a", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return record


def run(
    out_dir: str | Path,
    model: str = DEFAULT_MODEL,
    parallel: int = 4,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_prompt_chars: int = MAX_PROMPT_CHARS,
) -> list[dict[str, Any]]:
    """Invoke ``agy_task.py`` in ``plan`` mode for all prepared calls and store raw results.

    Retry policy (logged to ``results/<model>/retry_log.jsonl``) and the prompt-size guard are in
    ``_run_with_retry``.
    """
    out_path = Path(out_dir)
    calls = _discover_calls(out_path)
    max_workers = max(1, min(int(parallel), _MAX_WORKERS))

    meta_path = out_path / "meta.json"
    if meta_path.is_file():
        meta = _read_json(meta_path)
        meta["model"] = model
        _write_json(meta_path, meta)

    results_dir = out_path / "results" / _slugify_model(model)
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "retry_log.jsonl"

    def _one(c: tuple[int, str, Path, Path]) -> dict[str, Any]:
        return _run_with_retry(c[0], c[1], c[2], c[3], model, max_attempts, max_prompt_chars, log_path)

    if max_workers == 1 or len(calls) <= 1:
        records = [_one(c) for c in calls]
    else:
        with cf.ThreadPoolExecutor(max_workers=min(max_workers, len(calls))) as pool:
            records = list(
                pool.map(_one, calls)
            )

    for record in records:
        _write_json(results_dir / f"{record['call']}.json", record)

    _sync_parse_stats_to_meta(out_path)
    return records


def ingest_external(
    out_dir: str | Path,
    jsonl_path: str | Path,
    judge_model: str,
) -> dict[str, Any]:
    """Ingest external JSONL judgments (e.g., Claude Haiku fallback) into ``out_dir``."""
    out_path = Path(out_dir)
    ext_dir = out_path / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(jsonl_path)
    text = src_path.read_text(encoding="utf-8")

    existing = sorted(ext_dir.glob("external_*.json"))
    next_idx = len(existing) + 1
    target = ext_dir / f"external_{next_idx:03d}.json"
    while target.exists():
        next_idx += 1
        target = ext_dir / f"external_{next_idx:03d}.json"

    _write_json(
        target,
        {
            "judge_model": judge_model,
            "source": str(src_path),
            "text": text,
        },
    )

    meta_path = out_path / "meta.json"
    if meta_path.is_file():
        meta = _read_json(meta_path)
        if meta.get("model") is None:
            meta["model"] = judge_model
        ext_models = list(meta.get("external_judges") or [])
        if judge_model not in ext_models:
            ext_models.append(judge_model)
        meta["external_judges"] = ext_models
        _write_json(meta_path, meta)

    _sync_parse_stats_to_meta(out_path)
    return {
        "judge_model": judge_model,
        "source": str(src_path),
        "stored_at": str(target),
    }


def _parse_score_value(value: Any) -> int | None:
    """Validate score as integer in ``{0, 1, 2}`` (string ``"0"``/``"1"``/``"2"`` allowed)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value in (0, 1, 2) else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in ("0", "1", "2"):
            return int(stripped)
    return None


def _parse_label_value(value: Any) -> str | None:
    """Validate label in ``{yes, no}`` (case-insensitive, trailing punctuation stripped)."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().rstrip(_TRAILING_PUNCT).strip().lower()
    if normalized in ("yes", "no"):
        return normalized
    return None


def _extract_line_dicts(line: str) -> list[dict[str, Any]]:
    """Decode any JSON object(s) appearing anywhere on a single line."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    pos = 0
    length = len(line)
    while pos < length:
        brace_idx = line.find("{", pos)
        if brace_idx == -1:
            break
        try:
            decoded, end_idx = decoder.raw_decode(line, brace_idx)
        except ValueError:
            pos = brace_idx + 1
            continue
        if isinstance(decoded, dict):
            objs.append(decoded)
        pos = end_idx
    return objs


def _try_find_multiline_json_end(lines: Sequence[str], start: int) -> int | None:
    """Return closing line index if ``lines[start:]`` begins a multi-line pretty JSON value."""
    first = lines[start].strip()
    if not (first.startswith("{") or first.startswith("[")):
        return None
    limit = min(len(lines), start + 60)
    for end in range(start + 1, limit):
        if lines[end].strip().startswith("```"):
            break
        candidate = "\n".join(lines[start : end + 1])
        try:
            decoded = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(decoded, (dict, list)):
            return end
    return None


def _normalize_call_name(call_raw: Any) -> str | None:
    if call_raw is None:
        return None
    if isinstance(call_raw, int) and not isinstance(call_raw, bool):
        return f"call_{call_raw}"
    text = str(call_raw).strip()
    if not text:
        return None
    if text.isdigit():
        return f"call_{text}"
    return text


def _parse_json_lines(
    text: str,
    *,
    key_map: Mapping[str, Mapping[str, Any]],
    judge_model: str,
    default_call: str | None,
    include_anchors: bool,
    include_internal: bool = False,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Parse JSON-line judgments tolerating inline fences, prose prefixes, and duplicates."""
    parsed: list[dict[str, Any]] = []
    seen_opaque_ids: set[str] = set()
    lines = text.splitlines()
    idx = 0

    while idx < len(lines):
        line = lines[idx].strip()
        if not line or (line.startswith("```") and "{" not in line):
            idx += 1
            continue

        objs = _extract_line_dicts(line)
        if not objs:
            multiline_end = _try_find_multiline_json_end(lines, idx)
            if multiline_end is not None:
                if stats is not None:
                    stats["n_multiline_skipped"] += 1
                logger.warning(
                    "Skipped multi-line pretty JSON in judge output (%s, %s) at lines %d-%d",
                    judge_model,
                    default_call,
                    idx + 1,
                    multiline_end + 1,
                )
                idx = multiline_end + 1
                continue

            if stats is not None:
                stats["n_unparsable"] += 1
            logger.warning("Unparsable judge output line (%s, %s): %r", judge_model, default_call, line[:200])
            idx += 1
            continue

        idx += 1
        for obj in objs:
            raw_id = obj.get("id")
            if raw_id is None or str(raw_id) not in key_map:
                if stats is not None:
                    stats["n_unknown_id"] += 1
                logger.warning("Unknown or missing id in judge output (%s, %s): %r", judge_model, default_call, obj)
                continue

            opaque_id = str(raw_id)
            key_entry = key_map[opaque_id]
            expected_call = _normalize_call_name(key_entry.get("call"))
            obj_call = _normalize_call_name(obj.get("call"))

            if default_call is not None and expected_call is not None and expected_call != default_call:
                if stats is not None:
                    stats["n_wrong_call"] += 1
                logger.warning(
                    "Rejected id belonging to another call (%s: expected %s, got in %s): %r",
                    opaque_id,
                    expected_call,
                    default_call,
                    obj,
                )
                continue
            if obj_call is not None and expected_call is not None and obj_call != expected_call:
                if stats is not None:
                    stats["n_wrong_call"] += 1
                logger.warning(
                    "Rejected id with mismatched call field (%s: expected %s, got %s): %r",
                    opaque_id,
                    expected_call,
                    obj_call,
                    obj,
                )
                continue

            if opaque_id in seen_opaque_ids:
                if stats is not None:
                    stats["n_duplicates"] += 1
                logger.warning(
                    "Duplicate opaque id in judge output (%s, %s): %s",
                    judge_model,
                    default_call or expected_call,
                    opaque_id,
                )
                continue
            seen_opaque_ids.add(opaque_id)

            is_anchor = bool(key_entry.get("is_anchor", opaque_id.startswith("anchor_")))
            call_name = expected_call or default_call or obj_call or "unknown"

            row: dict[str, Any] = {
                "opaque_id": opaque_id,
                "id": key_entry["id"],
                "arm": key_entry.get("arm", ""),
                "call": call_name,
                "judge_model": str(obj.get("judge_model") or judge_model),
            }

            if "score" in obj and obj["score"] is not None:
                score_val = _parse_score_value(obj["score"])
                if score_val is None:
                    if stats is not None:
                        stats["n_invalid_value"] += 1
                    logger.warning("Invalid score in judge output (%s, %s): %r", judge_model, call_name, obj)
                    continue
                row["score"] = score_val
            elif "label" in obj and obj["label"] is not None:
                label_val = _parse_label_value(obj["label"])
                if label_val is None:
                    if stats is not None:
                        stats["n_invalid_value"] += 1
                    logger.warning("Invalid label in judge output (%s, %s): %r", judge_model, call_name, obj)
                    continue
                row["label"] = label_val
            else:
                if stats is not None:
                    stats["n_invalid_value"] += 1
                logger.warning("Missing score/label in judge output (%s, %s): %r", judge_model, call_name, obj)
                continue

            if is_anchor and not include_anchors:
                continue

            if include_internal:
                row["_is_anchor"] = is_anchor
                row["_anchor_id"] = key_entry.get("anchor_id")
            parsed.append(row)

    return parsed


def _load_key_map(out_path: Path) -> dict[str, dict[str, Any]]:
    key_path = _key_file(out_path)
    if not key_path.is_file():
        raise FileNotFoundError(f"Blind key map not found at {key_path}")
    return _read_json(key_path)


def _load_parsed_records(
    out_dir: str | Path,
    *,
    include_anchors: bool = False,
    include_internal: bool = False,
    emit_logs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out_path = Path(out_dir)
    key_map = _load_key_map(out_path)
    records: list[dict[str, Any]] = []
    stats = _empty_parse_stats()

    prev_disabled = logger.disabled
    if not emit_logs:
        logger.disabled = True
    try:
        results_root = out_path / "results"
        if results_root.is_dir():
            result_files = sorted(
                results_root.rglob("*.json"),
                key=lambda p: (str(p.parent), _call_sort_key(p.stem)),
            )
            for rf in result_files:
                payload = _read_json(rf)
                text = str(payload.get("response", ""))
                if not text.strip():
                    continue
                records.extend(
                    _parse_json_lines(
                        text,
                        key_map=key_map,
                        judge_model=str(payload.get("judge_model") or "unknown"),
                        default_call=str(payload.get("call") or rf.stem),
                        include_anchors=include_anchors,
                        include_internal=include_internal,
                        stats=stats,
                    )
                )

        ext_root = out_path / "external"
        if ext_root.is_dir():
            for ef in sorted(ext_root.glob("external_*.json")):
                payload = _read_json(ef)
                text = str(payload.get("text", ""))
                if not text.strip():
                    continue
                records.extend(
                    _parse_json_lines(
                        text,
                        key_map=key_map,
                        judge_model=str(payload.get("judge_model") or "unknown"),
                        default_call=None,
                        include_anchors=include_anchors,
                        include_internal=include_internal,
                        stats=stats,
                    )
                )
    finally:
        logger.disabled = prev_disabled

    return records, stats


def _sync_parse_stats_to_meta(out_path: Path, stats: dict[str, int] | None = None) -> None:
    meta_path = out_path / "meta.json"
    if not meta_path.is_file() or not _key_file(out_path).is_file():
        return
    if stats is None:
        _, stats = _load_parsed_records(out_path, include_anchors=True, include_internal=False, emit_logs=False)
    meta = _read_json(meta_path)
    meta["n_duplicates"] = stats["n_duplicates"]
    meta["parse_stats"] = stats
    _write_json(meta_path, meta)


def parse(out_dir: str | Path, *, include_anchors: bool = False) -> list[dict[str, Any]]:
    """Parse stored judge results and external JSONL inputs in ``out_dir``."""
    out_path = Path(out_dir)
    records, stats = _load_parsed_records(
        out_path,
        include_anchors=include_anchors,
        include_internal=False,
        emit_logs=True,
    )
    _sync_parse_stats_to_meta(out_path, stats)
    return records


def _filter_by_judge_model(
    labels: Sequence[Mapping[str, Any]] | Mapping[Any, Any],
    judge_model: str | None,
) -> Sequence[Mapping[str, Any]] | Mapping[Any, Any]:
    if judge_model is None:
        return labels
    if isinstance(labels, Mapping):
        filtered_map: dict[Any, Any] = {}
        for k, v in labels.items():
            if isinstance(v, Mapping) and "judge_model" in v:
                if v["judge_model"] == judge_model:
                    filtered_map[k] = v
            else:
                filtered_map[k] = v
        return filtered_map
    return [row for row in labels if row.get("judge_model") == judge_model]


def _to_id_arm_value_map(
    labels: Sequence[Mapping[str, Any]] | Mapping[Any, Any],
) -> dict[tuple[str, str], Any]:
    """Normalize ``list[{id, arm?, score|label, ...}]`` or ``{key: val}`` to ``{(id, arm): val}``."""
    out: dict[tuple[str, str], Any] = {}
    if isinstance(labels, Mapping):
        for k, v in labels.items():
            if isinstance(k, tuple) and len(k) == 2:
                key = (str(k[0]), str(k[1]))
            elif isinstance(v, Mapping) and ("id" in v or "arm" in v):
                key = (str(v.get("id", k)), str(v.get("arm", "")))
            else:
                key = (str(k), "")
            val = (v["score"] if "score" in v else v["label"]) if isinstance(v, Mapping) else v
            if key not in out:
                out[key] = val
        return out

    for row in labels:
        key = (str(row["id"]), str(row.get("arm", "")))
        val = row["score"] if "score" in row else row["label"]
        if key not in out:
            out[key] = val
    return out


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    cov = sum(a * b for a, b in zip(dx, dy))
    var_x = sum(a * a for a in dx)
    var_y = sum(b * b for b in dy)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return None
    return cov / denom


def _cohens_kappa(xs: Sequence[int], ys: Sequence[int]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    po = sum(1 for a, b in zip(xs, ys) if a == b) / n
    cats = set(xs) | set(ys)
    pe = sum((xs.count(c) / n) * (ys.count(c) / n) for c in cats)
    if pe >= 1.0 or math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1.0 - pe)


def agreement(
    labels_a: Sequence[Mapping[str, Any]] | Mapping[Any, Any],
    labels_b: Sequence[Mapping[str, Any]] | Mapping[Any, Any],
    judge_model: str | None = None,
    judge_model_b: str | None = None,
) -> dict[str, Any]:
    """Compute agreement metrics on shared ``(id, arm)`` pairs for scores or yes/no labels."""
    if judge_model_b is None:
        model_a = judge_model
        model_b = judge_model
    else:
        model_a = judge_model
        model_b = judge_model_b

    filtered_a = _filter_by_judge_model(labels_a, model_a)
    filtered_b = _filter_by_judge_model(labels_b, model_b)

    map_a = _to_id_arm_value_map(filtered_a)
    map_b = _to_id_arm_value_map(filtered_b)
    shared = [k for k in map_a if k in map_b]
    n = len(shared)
    if n == 0:
        return dict(_AGREEMENT_EMPTY)

    vals_a = [map_a[k] for k in shared]
    vals_b = [map_b[k] for k in shared]
    is_yesno = any(
        isinstance(v, str) and v.strip().lower() in ("yes", "no")
        for v in (*vals_a, *vals_b)
    )

    if is_yesno:
        bin_a = [1 if str(v).strip().lower() == "yes" else 0 for v in vals_a]
        bin_b = [1 if str(v).strip().lower() == "yes" else 0 for v in vals_b]
        exact = sum(1 for a, b in zip(bin_a, bin_b) if a == b) / n
        return {
            "n": n,
            "pearson_r": _pearson_r([float(v) for v in bin_a], [float(v) for v in bin_b]),
            "exact_agreement": exact,
            "within_one_agreement": None,
            "percent_agreement": exact,
            "cohens_kappa": _cohens_kappa(bin_a, bin_b),
        }

    num_a = [float(v) for v in vals_a]
    num_b = [float(v) for v in vals_b]
    exact = sum(1 for a, b in zip(num_a, num_b) if a == b) / n
    within_one = sum(1 for a, b in zip(num_a, num_b) if abs(a - b) <= 1.0) / n
    return {
        "n": n,
        "pearson_r": _pearson_r(num_a, num_b),
        "exact_agreement": exact,
        "within_one_agreement": within_one,
        "percent_agreement": None,
        "cohens_kappa": None,
    }


def _anchor_match_key(row: Mapping[str, Any]) -> Any:
    anchor_id = row.get("_anchor_id")
    if anchor_id is not None:
        return anchor_id
    return (str(row["id"]), str(row.get("arm", "")))


def drift(out_dir: str | Path, judge_model: str | None = None) -> dict[str, Any]:
    """Compute per-call anchor scores (keyed by opaque id) and deviation from ``call_1``."""
    out_path = Path(out_dir)
    all_records, _ = _load_parsed_records(out_path, include_anchors=True, include_internal=True, emit_logs=True)
    records = [r for r in all_records if r.get("_is_anchor")]

    prepared_calls = [call_name for _, call_name, _, _ in _discover_calls(out_path)]
    key_map = _load_key_map(out_path)
    has_configured_anchors = any(v.get("is_anchor") for v in key_map.values())

    selected_model = judge_model
    if selected_model is None:
        meta_path = out_path / "meta.json"
        meta_model = _read_json(meta_path).get("model") if meta_path.is_file() else None
        if records:
            available = [r["judge_model"] for r in records]
            selected_model = meta_model if meta_model in available else available[0]
        else:
            selected_model = meta_model

    if not records:
        if not has_configured_anchors or not prepared_calls:
            return {
                "judge_model": selected_model,
                "reference_call": None,
                "reference_missing": False,
                "missing_calls": [],
                "per_call": {},
                "mean_abs_deviation": None,
                "max_abs_deviation": None,
            }
        per_call_empty = {
            call_name: {
                "status": "missing",
                "missing": True,
                "scores": {},
                "mean_abs_deviation": None,
                "max_abs_deviation": None,
            }
            for call_name in prepared_calls
        }
        return {
            "judge_model": selected_model,
            "reference_call": None,
            "reference_missing": True,
            "missing_calls": list(prepared_calls),
            "per_call": per_call_empty,
            "mean_abs_deviation": None,
            "max_abs_deviation": None,
        }

    filtered = [r for r in records if r["judge_model"] == selected_model]
    by_call_opaque: dict[str, dict[str, float]] = {}
    by_call_slot: dict[str, dict[Any, float]] = {}
    for row in filtered:
        val = float(row["score"]) if "score" in row else (1.0 if row["label"] == "yes" else 0.0)
        call_name = row["call"]
        by_call_opaque.setdefault(call_name, {})[str(row["opaque_id"])] = val
        by_call_slot.setdefault(call_name, {})[_anchor_match_key(row)] = val

    all_call_names = sorted(set(prepared_calls) | set(by_call_opaque.keys()), key=_call_sort_key)
    scored_calls = [c for c in all_call_names if c in by_call_opaque]
    missing_calls = [c for c in all_call_names if c not in by_call_opaque]

    if not scored_calls:
        per_call_none = {
            call_name: {
                "status": "missing",
                "missing": True,
                "scores": {},
                "mean_abs_deviation": None,
                "max_abs_deviation": None,
            }
            for call_name in all_call_names
        }
        return {
            "judge_model": selected_model,
            "reference_call": None,
            "reference_missing": True,
            "missing_calls": missing_calls,
            "per_call": per_call_none,
            "mean_abs_deviation": None,
            "max_abs_deviation": None,
        }

    if "call_1" in by_call_opaque:
        ref_call = "call_1"
        reference_missing = False
    else:
        ref_call = scored_calls[0]
        reference_missing = True

    ref_slots = by_call_slot[ref_call]
    per_call: dict[str, dict[str, Any]] = {}
    all_devs: list[float] = []

    for call_name in all_call_names:
        if call_name not in by_call_opaque:
            per_call[call_name] = {
                "status": "missing",
                "missing": True,
                "scores": {},
                "mean_abs_deviation": None,
                "max_abs_deviation": None,
            }
            continue

        scores = by_call_opaque[call_name]
        if call_name == ref_call:
            entry: dict[str, Any] = {
                "status": "ok",
                "missing": False,
                "scores": scores,
                "mean_abs_deviation": 0.0,
                "max_abs_deviation": 0.0,
            }
            if reference_missing:
                entry["reference_fallback"] = True
            per_call[call_name] = entry
            continue

        call_slots = by_call_slot[call_name]
        devs = [abs(call_slots[slot] - ref_slots[slot]) for slot in call_slots if slot in ref_slots]
        all_devs.extend(devs)
        per_call[call_name] = {
            "status": "ok",
            "missing": False,
            "scores": scores,
            "mean_abs_deviation": (sum(devs) / len(devs)) if devs else None,
            "max_abs_deviation": max(devs) if devs else None,
        }

    if len(scored_calls) == 1:
        overall_mean: float | None = 0.0
        overall_max: float | None = 0.0
    elif all_devs:
        overall_mean = sum(all_devs) / len(all_devs)
        overall_max = max(all_devs)
    else:
        overall_mean = None
        overall_max = None

    return {
        "judge_model": selected_model,
        "reference_call": ref_call,
        "reference_missing": reference_missing,
        "missing_calls": missing_calls,
        "per_call": per_call,
        "mean_abs_deviation": overall_mean,
        "max_abs_deviation": overall_max,
    }


def _load_records_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return list(data)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint ``python -m scripts.judge.harness``."""
    parser = argparse.ArgumentParser(description="Dentate plan08 blind LLM judge harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Write blind shuffled call folders and metadata")
    p_prep.add_argument("--items", required=True, type=Path)
    p_prep.add_argument("--protocol", required=True)
    p_prep.add_argument("--out-dir", required=True, type=Path)
    p_prep.add_argument("--anchors", type=Path, default=None)
    p_prep.add_argument("--per-call", type=int, default=8)
    p_prep.add_argument("--seed", type=int, default=0)
    p_prep.add_argument("--overwrite", action="store_true")
    p_prep.add_argument("--max-prompt-chars", type=int, default=MAX_PROMPT_CHARS)

    p_run = sub.add_parser("run", help="Run agy_task.py in plan mode on prepared calls")
    p_run.add_argument("--out-dir", required=True, type=Path)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--parallel", type=int, default=4)
    p_run.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)

    p_ing = sub.add_parser("ingest", help="Ingest external JSONL judge outputs (e.g. Haiku fallback)")
    p_ing.add_argument("--out-dir", required=True, type=Path)
    p_ing.add_argument("--jsonl", required=True, type=Path)
    p_ing.add_argument("--judge-model", required=True)

    p_parse = sub.add_parser("parse", help="Parse judge outputs into JSONL records")
    p_parse.add_argument("--out-dir", required=True, type=Path)
    p_parse.add_argument("--out", type=Path, default=None)
    p_parse.add_argument("--include-anchors", action="store_true")

    p_agree = sub.add_parser("agreement", help="Compute inter-judge agreement on shared (id, arm) pairs")
    p_agree.add_argument("--labels-a", required=True, type=Path)
    p_agree.add_argument("--labels-b", required=True, type=Path)
    p_agree.add_argument("--judge-model", default=None)
    p_agree.add_argument("--judge-model-b", default=None)

    p_drift = sub.add_parser("drift", help="Compute per-call anchor drift from call_1")
    p_drift.add_argument("--out-dir", required=True, type=Path)
    p_drift.add_argument("--judge-model", default=None)

    args = parser.parse_args(argv)

    if args.command == "prepare":
        items = _load_records_file(args.items)
        anchors = _load_records_file(args.anchors) if args.anchors else []
        meta = prepare(
            items,
            args.protocol,
            args.out_dir,
            anchor_items=anchors,
            per_call=args.per_call,
            seed=args.seed,
            overwrite=args.overwrite,
            max_prompt_chars=args.max_prompt_chars,
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.command == "run":
        recs = run(args.out_dir, model=args.model, parallel=args.parallel, max_attempts=args.max_attempts)
        print(json.dumps({"n_calls": len(recs), "n_ok": sum(1 for r in recs if r["ok"])}, ensure_ascii=False))
    elif args.command == "ingest":
        res = ingest_external(args.out_dir, args.jsonl, args.judge_model)
        print(json.dumps(res, ensure_ascii=False))
    elif args.command == "parse":
        rows = parse(args.out_dir, include_anchors=args.include_anchors)
        out_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        if args.out:
            args.out.write_text(out_text, encoding="utf-8")
        else:
            sys.stdout.write(out_text)
    elif args.command == "agreement":
        res = agreement(
            _load_records_file(args.labels_a),
            _load_records_file(args.labels_b),
            judge_model=args.judge_model,
            judge_model_b=args.judge_model_b,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "drift":
        res = drift(args.out_dir, judge_model=args.judge_model)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
