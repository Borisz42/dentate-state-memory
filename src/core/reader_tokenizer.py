"""CPU Reader-tokenizer loading, chat-template token counting, and exact-admission context."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from src.core.backbones import BACKBONES, PRIMARY_BACKBONE, resolve_backbone

# Mirror calibrated intercepts from lmstudio_client.READER_TOKEN_CALIBRATION without a circular import.
_CALIBRATION_INTERCEPTS: dict[str, float] = {
    "lfm3": 513.1752451228949,
    "qwen": 521.6501021758274,
}

logger = logging.getLogger(__name__)

MODE_RATIO = "ratio"
MODE_EXACT_TOKENIZER = "exact_tokenizer"
MODE_OVERFLOW_RETRY = "overflow_retry"

_EXACT_ADMISSION_VAR: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "exact_admission_enabled", default=False
)
_ACTIVE_TOKENIZER_VAR: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "active_reader_tokenizer", default=None
)

_TOKENIZER_CACHE: dict[str, "TokenizerLoad"] = {}
_CACHE_LOCK = threading.Lock()


def _backbone_family(model_or_key: str | None) -> str:
    return "lfm3" if "lfm" in (model_or_key or "").lower() else "qwen"


def calibration_intercept_for(model_or_key: str | None) -> int:
    """Per-backbone chat-template/system-prompt intercept constant from calibration."""
    return int(math.ceil(_CALIBRATION_INTERCEPTS[_backbone_family(model_or_key)]))


def default_models_dir() -> Path | None:
    """Return configured LM Studio GGUF directory if accessible, else None."""
    env_dir = os.environ.get("LMSTUDIO_MODELS_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else [Path.home() / ".lmstudio" / "models"]
    for root in candidates:
        try:
            if root.exists() and root.is_dir():
                return root
        except (PermissionError, OSError):
            continue
    return None


_GGUF_LIST_CACHE: dict[str, list[Path]] = {}


def _list_ggufs(root: Path) -> list[Path]:
    """GGUF files under ``root`` (projector files excluded), listed once per process and root."""
    key = str(root)
    with _CACHE_LOCK:
        cached = _GGUF_LIST_CACHE.get(key)
    if cached is not None:
        return cached
    ggufs: list[Path] = []
    try:
        for path in root.rglob("*.gguf"):
            if "mmproj" in path.name.lower():
                continue
            try:
                if path.is_file():
                    ggufs.append(path)
            except (PermissionError, OSError):
                continue
    except (PermissionError, OSError):
        return []
    ggufs.sort()
    with _CACHE_LOCK:
        _GGUF_LIST_CACHE[key] = ggufs
    return ggufs


def resolve_gguf_path(
    model_or_key: str | None = None,
    models_dir: str | Path | None = None,
) -> Path | None:
    """Find the GGUF file of ``model_or_key`` under ``LMSTUDIO_MODELS_DIR`` or ``~/.lmstudio/models``.

    Strict (P8-E fix round): a known backbone matches only its exact ``lmstudio_config_stem`` file name; an unknown
    name matches only a file whose name equals it (with or without ``.gguf``). No fuzzy match, so another model's
    GGUF (e.g. a different quantisation or family) is never used silently; ``None`` means overflow_retry, recorded."""
    raw_path = Path(model_or_key) if model_or_key else None
    if raw_path is not None and raw_path.suffix.lower() == ".gguf":
        try:
            if raw_path.is_file():
                return raw_path
        except (PermissionError, OSError):
            return None

    root: Path | None = None
    if models_dir is not None:
        p = Path(models_dir)
        try:
            if p.exists() and p.is_dir():
                root = p
        except (PermissionError, OSError):
            return None
    else:
        root = default_models_dir()
    if root is None:
        return None

    raw = (model_or_key or "").strip()
    try:
        spec = resolve_backbone(raw or PRIMARY_BACKBONE)
    except (KeyError, ValueError):
        spec = None
    if spec is not None and spec.lmstudio_config_stem:
        wanted = {spec.lmstudio_config_stem.lower()}
    else:
        base = raw.split("@", 1)[0].split("/")[-1].lower()
        wanted = {base, f"{base}.gguf"} if base else set()
    matches = [p for p in _list_ggufs(root) if p.name.lower() in wanted]
    if not matches and wanted:  # a model downloaded after the first listing: list once more
        with _CACHE_LOCK:
            _GGUF_LIST_CACHE.pop(str(root), None)
        matches = [p for p in _list_ggufs(root) if p.name.lower() in wanted]
    if not matches:
        logger.warning("[ADMISSION] no GGUF named %s under %s (strict match)", sorted(wanted), root)
    if len(matches) > 1:
        logger.warning("[ADMISSION] %d GGUF files named %s; using %s", len(matches), sorted(wanted), matches[0])
    return matches[0] if matches else None


# Pre-tokenizer split patterns of llama.cpp's BPE pre-types, used with the GGUF's own vocab and merges. Only
# pre-types checked against LM Studio's reported prompt_tokens are listed (P8-E fix round, 2026-11-15: LFM3 "lfm2"
# 365/365 stored dev Reader prompts exact; Qwen3.5 "qwen35" 30/30 live dev prompts exact). Others -> llama-cpp path.
_GGUF_PRE_PATTERNS: dict[str, str] = {
    "lfm2": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "qwen35": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}


class GGUFVocabTokenizer:
    """Reader tokenizer rebuilt from a GGUF's ``tokenizer.ggml.*`` vocab and merges with the ``tokenizers`` library.

    Needed because llama-cpp-python 0.3.35 cannot load the LFM3 GGUF and transformers 5.22 rejects its architecture.
    BPE with ``ignore_merges`` (a pre-token that is itself a vocab entry is one token, as in llama.cpp), byte-level
    alphabet, control/user-defined tokens matched whole only when ``special=True``. The chat template is the GGUF's
    ``tokenizer.chat_template`` rendered with ``enable_thinking=False`` (the Reader contract, G9)."""

    def __init__(self, path: str | Path) -> None:
        from gguf import GGUFReader
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

        fields = GGUFReader(str(path)).fields

        def _str(key: str) -> str:
            f = fields[key]
            return bytes(f.parts[f.data[0]]).decode("utf-8")

        def _strs(key: str) -> list[str]:
            f = fields[key]
            return [bytes(f.parts[i]).decode("utf-8", errors="surrogatepass") for i in f.data]

        def _ints(key: str) -> list[int]:
            f = fields[key]
            return [int(f.parts[i][0]) for i in f.data]

        if _str("tokenizer.ggml.model") != "gpt2":
            raise ValueError(f"GGUF tokenizer model {_str('tokenizer.ggml.model')!r} is not BPE (gpt2)")
        pre = _str("tokenizer.ggml.pre")
        if pre not in _GGUF_PRE_PATTERNS:
            raise ValueError(f"GGUF pre-tokenizer {pre!r} has no checked split pattern")
        tokens = _strs("tokenizer.ggml.tokens")
        types = _ints("tokenizer.ggml.token_type")
        merges = [tuple(m.split(" ", 1)) for m in _strs("tokenizer.ggml.merges")]
        vocab = {t: i for i, t in enumerate(tokens)}
        specials = [t for t, ty in zip(tokens, types) if ty in (3, 4)]  # CONTROL, USER_DEFINED

        def _build(with_specials: bool) -> Any:
            tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True))
            tk.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(_GGUF_PRE_PATTERNS[pre]), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ])
            tk.decoder = decoders.ByteLevel()
            if with_specials:
                tk.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in specials])
            return tk

        self._tk_special = _build(True)
        self._tk_plain = _build(False)
        self.pre = pre
        self.bos_id = _ints("tokenizer.ggml.bos_token_id")[0] if "tokenizer.ggml.bos_token_id" in fields else None
        self.eos_id = _ints("tokenizer.ggml.eos_token_id")[0] if "tokenizer.ggml.eos_token_id" in fields else None
        tmpl = _str("tokenizer.chat_template") if "tokenizer.chat_template" in fields else ""
        self.metadata: dict[str, Any] = {
            "tokenizer.chat_template": tmpl,
            "tokenizer.ggml.bos_token": tokens[self.bos_id] if self.bos_id is not None else "",
            "tokenizer.ggml.eos_token": tokens[self.eos_id] if self.eos_id is not None else "",
            "tokenizer.ggml.pre": pre,
        }
        self._template = None
        if tmpl.strip():
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            env = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
            )

            def _raise(msg: str) -> None:
                raise ValueError(msg)

            env.globals["raise_exception"] = _raise
            # HF training-only tags ({% generation %}) are not Jinja; llama.cpp ignores them.
            self._template = env.from_string(re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl))

    def tokenize(self, raw: bytes, add_bos: bool = False, special: bool = False) -> list[int]:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        tk = self._tk_special if special else self._tk_plain
        ids = list(tk.encode(text, add_special_tokens=False).ids)
        if add_bos and self.bos_id is not None:
            ids.insert(0, self.bos_id)
        return ids

    def detokenize(self, ids: Sequence[int], special: bool = False) -> bytes:
        tk = self._tk_special if special else self._tk_plain
        return tk.decode(list(ids), skip_special_tokens=not special).encode("utf-8")

    def render_chat(self, messages: Sequence[dict[str, Any]], add_generation_prompt: bool = True) -> str | None:
        if self._template is None:
            return None
        return self._template.render(
            messages=[{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages],
            add_generation_prompt=add_generation_prompt,
            bos_token=self.metadata["tokenizer.ggml.bos_token"],
            eos_token=self.metadata["tokenizer.ggml.eos_token"],
            enable_thinking=False,
        )


class ReaderTokenizer:
    """Thin CPU wrapper around ``llama_cpp.Llama(..., vocab_only=True)`` or a compatible mock."""

    def __init__(self, llama_or_tok: Any, model_name: str = "") -> None:
        self._inner = llama_or_tok
        self.model_name = model_name
        meta = getattr(llama_or_tok, "metadata", None)
        self.metadata: dict[str, Any] = dict(meta) if isinstance(meta, dict) else {}

    def encode(self, text: str, *, add_bos: bool = False, special: bool = False) -> list[int]:
        if not text:
            return []
        inner = self._inner
        tok_fn = getattr(inner, "tokenize", None)
        if callable(tok_fn):
            raw = text.encode("utf-8")
            try:
                return list(tok_fn(raw, add_bos=add_bos, special=special))
            except TypeError:
                try:
                    return list(tok_fn(raw, add_bos=add_bos))
                except TypeError:
                    return list(tok_fn(raw))
        enc_fn = getattr(inner, "encode", None)
        if callable(enc_fn):
            return list(enc_fn(text))
        raise TypeError(f"Unsupported tokenizer object: {type(inner)!r}")

    def decode(self, token_ids: Sequence[int], *, special: bool = False) -> str:
        ids = list(token_ids)
        if not ids:
            return ""
        inner = self._inner
        detok_fn = getattr(inner, "detokenize", None)
        if callable(detok_fn):
            try:
                out = detok_fn(ids, special=special)
            except TypeError:
                out = detok_fn(ids)
            if isinstance(out, bytes):
                return out.decode("utf-8", errors="ignore")
            return str(out)
        dec_fn = getattr(inner, "decode", None)
        if callable(dec_fn):
            out = dec_fn(ids)
            if isinstance(out, bytes):
                return out.decode("utf-8", errors="ignore")
            return str(out)
        raise TypeError(f"Unsupported tokenizer object: {type(inner)!r}")

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        count_fn = getattr(self._inner, "count_tokens", None)
        if callable(count_fn) and not callable(getattr(self._inner, "tokenize", None)) and not callable(
            getattr(self._inner, "encode", None)
        ):
            return int(count_fn(text))
        return len(self.encode(text, add_bos=False, special=False))

    def truncate_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        ids = self.encode(text, add_bos=False, special=False)
        if len(ids) <= max_tokens:
            return text
        return self.decode(ids[:max_tokens])

    def _special_token_text(self, token_id_fn_name: str, meta_key: str) -> str:
        inner = self._inner
        fn = getattr(inner, token_id_fn_name, None)
        model_obj = getattr(inner, "_model", None)
        if callable(fn) and model_obj is not None and callable(getattr(model_obj, "token_get_text", None)):
            try:
                tid = int(fn())
                if tid >= 0:
                    return str(model_obj.token_get_text(tid))
            except Exception:
                pass
        val = self.metadata.get(meta_key)
        return str(val) if isinstance(val, str) else ""

    def render_chat_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
    ) -> tuple[str | None, str]:
        """Render ``messages`` with GGUF ``tokenizer.chat_template`` if exposed; else return ``(None, "")``."""
        if isinstance(self._inner, GGUFVocabTokenizer):
            try:
                text = self._inner.render_chat(messages, add_generation_prompt=add_generation_prompt)
            except Exception:
                text = None
            return (text, "gguf_chat_template_jinja") if isinstance(text, str) else (None, "")
        tmpl = self.metadata.get("tokenizer.chat_template")
        if not isinstance(tmpl, str) or not tmpl.strip():
            return None, ""
        try:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter

            eos = self._special_token_text("token_eos", "tokenizer.ggml.eos_token")
            bos = self._special_token_text("token_bos", "tokenizer.ggml.bos_token")
            formatter = Jinja2ChatFormatter(
                template=tmpl,
                eos_token=eos,
                bos_token=bos,
                add_generation_prompt=add_generation_prompt,
            )
            norm_msgs = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in messages
            ]
            rendered = formatter(messages=norm_msgs)
            prompt = getattr(rendered, "prompt", None)
            if isinstance(prompt, str):
                return prompt, "gguf_chat_template"
        except Exception:
            pass
        return None, ""

    def count_messages_tokens(
        self,
        messages: Sequence[dict[str, Any]],
        model_name: str | None = None,
        *,
        add_generation_prompt: bool = True,
    ) -> tuple[int, str]:
        """Count exact prompt tokens for ``messages`` and return ``(tokens, template_source)``."""
        prompt, source = self.render_chat_prompt(messages, add_generation_prompt=add_generation_prompt)
        if prompt is not None:
            bos = self._special_token_text("token_bos", "tokenizer.ggml.bos_token")
            add_bos = bool(bos) and not prompt.startswith(bos)
            try:
                ids = self.encode(prompt, add_bos=add_bos, special=True)
                return len(ids), source
            except Exception:
                return self.count_tokens(prompt), source

        non_sys = [str(m.get("content", "")) for m in messages if m.get("role") != "system"]
        sys_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
        non_sys_tokens = sum(self.count_tokens(t) for t in non_sys)
        sys_tokens = sum(self.count_tokens(t) for t in sys_msgs)
        intercept = calibration_intercept_for(model_name or self.model_name)
        overhead = max(intercept, sys_tokens + 16 + 8 * len(messages))
        return overhead + non_sys_tokens, "calibration_intercept"


def coerce_reader_tokenizer(obj: Any, model_name: str = "") -> ReaderTokenizer | None:
    """Wrap ``obj`` as ``ReaderTokenizer`` if compatible, else return ``None``."""
    if obj is None:
        return None
    if isinstance(obj, ReaderTokenizer):
        return obj
    from unittest.mock import NonCallableMock

    if isinstance(obj, NonCallableMock):
        # Ignore unconfigured auto-created MagicMock child attributes unless tokenizer methods were set.
        explicit = any(
            attr in getattr(obj, "__dict__", {}) or attr in getattr(obj, "_mock_children", {})
            for attr in ("tokenize", "encode", "count_tokens")
        )
        if not explicit:
            return None
    if any(callable(getattr(obj, attr, None)) for attr in ("tokenize", "encode", "count_tokens")):
        return ReaderTokenizer(obj, model_name=model_name)
    return None


@dataclasses.dataclass(frozen=True)
class TokenizerLoad:
    """Typed outcome of a Reader-tokenizer load: the tokenizer, or the reason it is unavailable (never silent)."""

    tokenizer: ReaderTokenizer | None
    reason: str
    path: str | None = None

    @property
    def ok(self) -> bool:
        return self.tokenizer is not None

    @property
    def mode(self) -> str:
        return MODE_EXACT_TOKENIZER if self.tokenizer is not None else MODE_OVERFLOW_RETRY


def load_reader_tokenizer(
    model_or_key: str | None = None,
    *,
    models_dir: str | Path | None = None,
    gguf_path: str | Path | None = None,
) -> TokenizerLoad:
    """Load and cache a CPU ``ReaderTokenizer`` from the GGUF vocab; on failure return the reason (logged once)."""
    path = Path(gguf_path) if gguf_path is not None else resolve_gguf_path(model_or_key, models_dir=models_dir)
    if path is None:
        cache_key = f"notfound:{model_or_key}"
    else:
        try:
            cache_key = str(path.resolve())
        except OSError:
            cache_key = str(path)

    with _CACHE_LOCK:
        cached = _TOKENIZER_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if path is None:
        result = TokenizerLoad(
            None,
            f"no GGUF file found for model {model_or_key!r} under the LM Studio models dir (strict match on the "
            "backbone's lmstudio_config_stem, or a file named exactly like the model)",
        )
    else:
        try:
            result = TokenizerLoad(
                ReaderTokenizer(GGUFVocabTokenizer(path), model_name=model_or_key or path.stem),
                "loaded (gguf vocab)", str(path),
            )
        except Exception as gguf_exc:  # unchecked pre-tokenizer or missing package: llama.cpp's own vocab loader
            try:
                import llama_cpp

                llama = llama_cpp.Llama(model_path=str(path), vocab_only=True, verbose=False)
                result = TokenizerLoad(
                    ReaderTokenizer(llama, model_name=model_or_key or path.stem),
                    f"loaded (llama-cpp; gguf vocab: {type(gguf_exc).__name__}: {gguf_exc})", str(path),
                )
            except Exception as exc:  # llama.cpp too old for the arch, missing package, corrupt file
                result = TokenizerLoad(
                    None,
                    f"gguf vocab: {type(gguf_exc).__name__}: {gguf_exc}; llama-cpp: {type(exc).__name__}: {exc}",
                    str(path),
                )
    with _CACHE_LOCK:
        if cache_key in _TOKENIZER_CACHE:
            return _TOKENIZER_CACHE[cache_key]
        _TOKENIZER_CACHE[cache_key] = result
    if result.ok:
        logger.info("[ADMISSION] Reader tokenizer loaded for %s from %s", model_or_key, result.path)
    else:
        logger.warning(
            "[ADMISSION] Reader tokenizer unavailable for %s (%s): admission mode overflow_retry",
            model_or_key, result.reason,
        )
    return result


def exact_admission_enabled(client: Any = None) -> bool:
    """True when exact tokenizer admission is active via ``client`` or contextvar."""
    if getattr(client, "exact_admission", False) is True:
        return True
    return bool(_EXACT_ADMISSION_VAR.get())


def active_reader_tokenizer(client: Any = None, model: str | None = None) -> ReaderTokenizer | None:
    """Return active ``ReaderTokenizer`` when exact admission is enabled, else ``None``."""
    client_tok = coerce_reader_tokenizer(getattr(client, "reader_tokenizer", None), model_name=model or "")
    if client_tok is not None and exact_admission_enabled(client):
        return client_tok
    ctx_tok = coerce_reader_tokenizer(_ACTIVE_TOKENIZER_VAR.get(), model_name=model or "")
    if ctx_tok is not None and exact_admission_enabled(client):
        return ctx_tok
    if not exact_admission_enabled(client):
        return None
    chosen = (
        model
        or getattr(client, "reader_model", None)
        or getattr(getattr(client, "config", None), "model", None)
        or PRIMARY_BACKBONE
    )
    return load_reader_tokenizer(str(chosen)).tokenizer


@contextlib.contextmanager
def exact_admission_context(enabled: bool = True, tokenizer: Any = None):
    """Scoped exact-admission toggle (and optional tokenizer override for callers/tests)."""
    wrapped = coerce_reader_tokenizer(tokenizer)
    # Without a tokenizer (overflow_retry mode) the scope stays on the ratio path: no wrong-model tokenizer is loaded.
    tok_flag = _EXACT_ADMISSION_VAR.set(bool(enabled) and wrapped is not None)
    tok_reader = _ACTIVE_TOKENIZER_VAR.set(wrapped)
    try:
        yield wrapped
    finally:
        _ACTIVE_TOKENIZER_VAR.reset(tok_reader)
        _EXACT_ADMISSION_VAR.reset(tok_flag)


def make_word_tokenizer_callback(tokenizer: Any) -> Callable[[str], list[int]]:
    """Return an ``encode(text)`` callable for ``TokenBudgeter``."""
    rt = coerce_reader_tokenizer(tokenizer)
    if rt is None:
        raise TypeError(f"Cannot adapt tokenizer: {type(tokenizer)!r}")
    return lambda s: rt.encode(s, add_bos=False, special=False)


def reader_admission_mode(client: Any = None, model: str | None = None) -> str:
    """``ratio`` (flag off), ``exact_tokenizer`` (Reader GGUF tokenizer usable) or ``overflow_retry`` (it is not)."""
    if not exact_admission_enabled(client):
        return MODE_RATIO
    return MODE_EXACT_TOKENIZER if active_reader_tokenizer(client, model) is not None else MODE_OVERFLOW_RETRY


def exact_tokenizer_active(client: Any = None, model: str | None = None) -> bool:
    return reader_admission_mode(client, model) == MODE_EXACT_TOKENIZER


def admission_report(model_keys: Sequence[str], enabled: bool = True) -> dict[str, dict[str, Any]]:
    """Start-up report ``{backbone: {admission_mode, tokenizer_reason, gguf_path}}`` (loads each tokenizer once)."""
    out: dict[str, dict[str, Any]] = {}
    for key in model_keys:
        if not enabled:
            out[key] = {"admission_mode": MODE_RATIO, "tokenizer_reason": "exact_admission off", "gguf_path": None}
            continue
        res = load_reader_tokenizer(key)
        out[key] = {"admission_mode": res.mode, "tokenizer_reason": res.reason, "gguf_path": res.path}
    return out
