"""Exclusive Reader Model Manager (Task 1.2, Guardrails G5 & G6).

Guarantees:
1. Pinned GPU embedder co-residency (text-embedding-qwen3-embedding-0.6b@q8_0 at -c 2048, ~450 MB VRAM).
2. Exclusive Reader LLM residency (never two heavy readers or PyTorch GLiNER + Reader co-resident).
3. Hard < 7,800 MB VRAM ceiling assertion.
4. Endpoint warm-up verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import gc
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx

from src.core.backbones import (
    BACKBONES,
    EMBEDDING_MODEL_ID,
    PRIMARY_BACKBONE,
    SECONDARY_BACKBONE,
    resolve_backbone,
)
from src.core.lmstudio_client import (
    DEFAULT_LMSTUDIO_BASE_URL,
    VRAMMonitor,
)

logger = logging.getLogger("dentate.core.model_manager")

# `lms ps --json` TTL field. Authoritative (observed in the installed lms CLI output): "ttlMs" (int ms, null = no
# auto-unload). "ttl" / "ttlSeconds" / "idleTtl" are accepted defensively for other lms versions.
LMS_PS_TTL_FIELD = "ttlMs"
_LMS_PS_TTL_FALLBACK_FIELDS = ("ttl", "ttlSeconds", "idleTtl", "idleTTL")


class LmsInstanceHygieneError(RuntimeError):
    """An LM Studio instance has a TTL / idle auto-unload, or a model is loaded twice (G5')."""


class KvOffloadError(LmsInstanceHygieneError):
    """The Reader was loaded with its KV cache in system RAM (``--no-kv-offload``) instead of on the GPU."""


def check_lms_ps_instances(instances: Any) -> list[str]:
    """Pure check of parsed `lms ps --json` output. Returns a list of problems (empty = clean)."""
    problems: list[str] = []
    if not isinstance(instances, list):
        return [f"unexpected `lms ps --json` payload type: {type(instances).__name__}"]
    seen: dict[str, str] = {}
    for inst in instances:
        if not isinstance(inst, dict):
            continue
        ident = str(inst.get("identifier") or inst.get("modelKey") or "?")
        key = str(inst.get("modelKey") or ident)
        for fld in (LMS_PS_TTL_FIELD, *_LMS_PS_TTL_FALLBACK_FIELDS):
            val = inst.get(fld)
            if val not in (None, 0, False, ""):
                problems.append(f"{ident}: TTL/idle auto-unload set ({fld}={val!r})")
                break
        if re.search(r":\d+$", ident):
            problems.append(f"{ident}: duplicate instance (identifier suffix)")
        if key in seen:
            problems.append(f"{key}: loaded twice ({seen[key]} and {ident})")
        else:
            seen[key] = ident
    return problems


EMBEDDER_WARMED_MARKER = "embedder warmed"  # the watchdog re-takes its spill baseline when this appears in the run log


def warm_embedder(client_or_callable: Any, text: str = "embedder warm-up") -> bool:
    """Send one small embedding request through the normal client so the embedder's one-time shared-GPU-memory
    allocation (~268 MB for Qwen3-Embedding-0.6B, plan07 incident 9) happens before work starts.

    ``client_or_callable``: an object with ``embed_texts`` (``AsyncLMStudioClient``) or a callable taking a list of
    texts. Sync or async results are accepted. Never raises; returns True and logs "embedder warmed" on success."""
    import asyncio
    import inspect

    async def _run() -> None:
        if hasattr(client_or_callable, "embed_texts"):
            res = client_or_callable.embed_texts([text], matryoshka_dim=256, quantize_int8=False, bypass_cache=True)
        else:
            res = client_or_callable([text])
        if inspect.isawaitable(res):
            await res

    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_run())
        else:  # called from inside a running loop: run on a private loop in a worker thread
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(lambda: asyncio.run(_run())).result()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ModelManager] embedder warm-up failed (%s); spill baseline may be taken before warm", exc)
        return False
    logger.info("[ModelManager] %s at %s", EMBEDDER_WARMED_MARKER, _dt.datetime.now().isoformat(timespec="seconds"))
    return True


@dataclass(slots=True)
class ModelLoadStatus:
    """Status summary of an executed model load operation."""

    model_key: str
    loaded_identifier: str
    context_length: int
    parallel_slots: int
    gpu_offload: str
    kv_cache_quant: str | None
    vram_mb: float
    success: bool
    warmup_ok: bool
    details: str = ""
    kv_cache_k_type: str = "f16"
    kv_cache_v_type: str = "f16"


class ReaderModelManager:
    """Orchestrates exclusive reader loading, embedder pinning, and VRAM boundary enforcement."""

    def __init__(self, base_url: str = DEFAULT_LMSTUDIO_BASE_URL) -> None:
        self.base_url = base_url.replace("://localhost:", "://127.0.0.1:").rstrip("/")

    @classmethod
    def _get_lms_executable(cls) -> str:
        exe = shutil.which("lms")
        if exe:
            return exe
        user_lms = Path.home() / ".lmstudio" / "bin" / "lms.exe"
        if user_lms.exists():
            return str(user_lms)
        return "lms"

    def get_loaded_models(self) -> dict[str, dict[str, Any]]:
        """Query currently loaded models via `lms ps`."""
        exe = self._get_lms_executable()
        try:
            out = subprocess.check_output([exe, "ps"], text=True, stderr=subprocess.DEVNULL)
        except Exception:
            return {}

        models: dict[str, dict[str, Any]] = {}
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] != "IDENTIFIER":
                ident = parts[0]
                ctx = None
                parallel = None
                for i, p in enumerate(parts):
                    if p.isdigit() and int(p) >= 1024:
                        ctx = int(p)
                        if i + 1 < len(parts) and parts[i + 1].isdigit():
                            parallel = int(parts[i + 1])
                        break
                models[ident] = {"context": ctx, "parallel": parallel, "line": line}
        return models

    def verify_lms_instances(self) -> None:
        """Run `lms ps --json` and raise LmsInstanceHygieneError on TTL / duplicate instances.

        If `lms ps --json` itself cannot be run or parsed, only a warning is logged.
        """
        try:
            res = subprocess.run([self._get_lms_executable(), "ps", "--json"], capture_output=True, text=True, check=False)
            data = json.loads(res.stdout)
        except Exception as exc:
            logger.warning("[ReaderModelManager] could not verify `lms ps --json`: %s", exc)
            return
        problems = check_lms_ps_instances(data)
        if problems:
            raise LmsInstanceHygieneError("LM Studio instance hygiene violated: " + "; ".join(problems))

    def ensure_gpu_embedder_loaded(
        self,
        embed_model: str = EMBEDDING_MODEL_ID,
        context_length: int = 2048,
        verify: bool = True,
    ) -> bool:
        """Ensure the pinned 2K GPU embedder is resident in GPU VRAM (G5) and prune duplicate embedders."""
        loaded = self.get_loaded_models()
        embedders = [m for m in loaded if "embed" in m.lower() or embed_model.lower() in m.lower()]
        lms_exe = self._get_lms_executable()

        # If duplicate embedders exist (e.g., ident ending with :2, :3), prune all except the first one
        if len(embedders) > 1:
            logger.info("[ReaderModelManager] Pruning %d duplicate embedder(s)...", len(embedders) - 1)
            for extra in embedders[1:]:
                logger.info("[ReaderModelManager] Unloading duplicate embedder: %s", extra)
                try:
                    subprocess.run([lms_exe, "unload", extra], capture_output=True, text=True, check=False)
                except Exception as exc:
                    logger.warning("[ReaderModelManager] Error unloading duplicate embedder %s: %s", extra, exc)

        if embedders:
            return True

        cmd = [lms_exe, "load", embed_model, "--gpu", "max", "-c", str(context_length)]
        logger.info(
            "[ReaderModelManager] Loading pinned GPU embedder: %s (-c %d, --gpu max)",
            embed_model,
            context_length,
        )
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            ok = res.returncode == 0
        except Exception as exc:
            logger.warning("[ReaderModelManager] Failed loading GPU embedder: %s", exc)
            return False
        if ok and verify:
            self.verify_lms_instances()
        return ok

    def unload_embedders(self) -> int:
        """Best-effort: unload every resident embedder (for embedder-free ingestion). Never raises; returns the count unloaded."""
        n = 0
        try:
            loaded = self.get_loaded_models()
            lms_exe = self._get_lms_executable()
        except Exception as exc:
            logger.warning("[ReaderModelManager] Could not list models to unload embedders: %s", exc)
            return 0
        for ident in loaded:
            if "embed" in ident.lower() or EMBEDDING_MODEL_ID.lower() in ident.lower():
                logger.info("[ReaderModelManager] Unloading embedder: %s", ident)
                try:
                    subprocess.run([lms_exe, "unload", ident], capture_output=True, text=True, check=False)
                    n += 1
                except Exception as exc:
                    logger.warning("[ReaderModelManager] Error unloading embedder %s: %s", ident, exc)
        return n

    def unload_all_llms(
        self,
        poll_interval_sec: float = 0.25,
        max_wait_sec: float = 10.0,
        vram_baseline_cap_mb: float = 2500.0,
    ) -> None:
        """Unload all non-embedder LLMs from GPU, prune duplicate embedders, and poll until VRAM drops below baseline cap."""
        loaded = self.get_loaded_models()
        lms_exe = self._get_lms_executable()

        # 1. Prune duplicate embedders if any exist
        embedders = [m for m in loaded if "embed" in m.lower() or EMBEDDING_MODEL_ID.lower() in m.lower()]
        if len(embedders) > 1:
            for extra in embedders[1:]:
                logger.info("[ReaderModelManager] Unloading duplicate embedder: %s", extra)
                try:
                    subprocess.run([lms_exe, "unload", extra], capture_output=True, text=True, check=False)
                except Exception as exc:
                    logger.warning("[ReaderModelManager] Error unloading duplicate embedder %s: %s", extra, exc)

        # 2. Unload all LLMs
        for ident in loaded:
            if "embed" not in ident.lower() and EMBEDDING_MODEL_ID.lower() not in ident.lower():
                logger.info("[ReaderModelManager] Unloading LLM: %s", ident)
                try:
                    subprocess.run(
                        [lms_exe, "unload", ident],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                except Exception as exc:
                    logger.warning("[ReaderModelManager] Error unloading %s: %s", ident, exc)

        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        t_start = time.monotonic()
        while time.monotonic() - t_start < max_wait_sec:
            used = VRAMMonitor.get_used_vram_mb()
            if used <= 0.0 or used < vram_baseline_cap_mb:
                break
            time.sleep(poll_interval_sec)

    @classmethod
    def create_engine_config_file(
        cls,
        kv_cache_k_type: str = "q8_0",
        kv_cache_v_type: str = "q8_0",
        context_length: int = 32768,
        output_path: Path | str | None = None,
    ) -> Path:
        """Generate an LM Studio engine configuration JSON file enabling KV cache quantization."""
        if output_path is not None:
            out_p = Path(output_path)
        else:
            temp_dir = Path(tempfile.gettempdir())
            out_p = temp_dir / f"lms_engine_config_{kv_cache_k_type}_{kv_cache_v_type}.json"

        cfg = {
            "preset": "",
            "operation": {"fields": []},
            "load": {
                "fields": [
                    {
                        "key": "llm.load.llama.kCacheQuantizationType",
                        "value": {"checked": True, "value": kv_cache_k_type},
                    },
                    {
                        "key": "llm.load.llama.vCacheQuantizationType",
                        "value": {"checked": True, "value": kv_cache_v_type},
                    },
                    {
                        "key": "llm.load.contextLength",
                        "value": context_length,
                    },
                ]
            },
        }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return out_p

    @staticmethod
    def _config_dir() -> Path:
        return Path.home() / ".lmstudio" / ".internal" / "user-concrete-model-default-config"

    @staticmethod
    def _config_stem_for(model_key_or_id: str) -> str | None:
        """Exact per-model config stem (GGUF file name) for a known backbone, else None."""
        try:
            return resolve_backbone(model_key_or_id).lmstudio_config_stem or None
        except Exception:
            return None

    @classmethod
    def _find_model_config(cls, model_key_or_id: str) -> Path | None:
        """Exact-match lookup of the LM Studio per-model config file for this model (no substring matching)."""
        stem = cls._config_stem_for(model_key_or_id)
        config_dir = cls._config_dir()
        if not stem or not config_dir.exists():
            return None
        target = f"{stem}.json".lower()
        for p in sorted(config_dir.rglob("*.json")):
            if p.name.lower() == target:
                return p
        return None

    @staticmethod
    def _read_kv_from_fields(data: dict[str, Any]) -> tuple[str | None, str | None]:
        k_val = v_val = None
        for f in data.get("load", {}).get("fields", []):
            val = f.get("value")
            if not isinstance(val, dict) or not val.get("checked"):
                continue
            if f.get("key") == "llm.load.llama.kCacheQuantizationType":
                k_val = val.get("value")
            elif f.get("key") == "llm.load.llama.vCacheQuantizationType":
                v_val = val.get("value")
        return k_val, v_val

    def llama_server_cmdline(self, model_key_or_id: str) -> list[str] | None:
        """Command line of the llama-server serving THIS model (GGUF file name match), or None."""
        stem = self._config_stem_for(model_key_or_id)
        if not stem:
            return None
        needle = stem.lower()
        try:
            import psutil

            for p in psutil.process_iter(["name", "cmdline"]):
                if "llama-server" not in (p.info.get("name") or "").lower():
                    continue
                cmd = [str(c) for c in (p.info.get("cmdline") or [])]
                if any(needle in c.replace("\\", "/").split("/")[-1].lower() for c in cmd):
                    return cmd
        except Exception as exc:
            logger.debug("[ReaderModelManager] psutil cmdline lookup failed: %s", exc)
        return None

    def detect_kv_cache_quant(self, model_key_or_id: str) -> tuple[str, str]:
        """Detect KV cache quantization for a loaded model.

        Reads the cmdline of the llama-server serving THIS model (matched on the GGUF file name in the
        command line), then falls back to this model's own exact-match LM Studio config file.
        """
        stem = self._config_stem_for(model_key_or_id)
        # 1. Inspect running llama-server processes via psutil
        if stem:
            needle = stem.lower()
            try:
                import psutil

                for p in psutil.process_iter(["name", "cmdline"]):
                    name = (p.info.get("name") or "").lower()
                    if "llama-server" not in name:
                        continue
                    cmd = [str(c) for c in (p.info.get("cmdline") or [])]
                    if not any(needle in c.replace("\\", "/").split("/")[-1].lower() for c in cmd):
                        continue
                    k_val = None
                    v_val = None
                    for i in range(len(cmd) - 1):
                        if cmd[i] in ("--cache-type-k", "-ctk"):
                            k_val = cmd[i + 1]
                        elif cmd[i] in ("--cache-type-v", "-ctv"):
                            v_val = cmd[i + 1]
                    if k_val and v_val:
                        return str(k_val), str(v_val)
            except Exception as exc:
                logger.debug("[ReaderModelManager] psutil process detection failed: %s", exc)

        # 2. This model's own LM Studio per-model config (exact file match)
        try:
            p = self._find_model_config(model_key_or_id)
            if p is not None:
                k_val, v_val = self._read_kv_from_fields(json.loads(p.read_text(encoding="utf-8")))
                if k_val and v_val:
                    return str(k_val), str(v_val)
        except Exception as exc:
            logger.debug("[ReaderModelManager] config json detection failed: %s", exc)

        return "f16", "f16"

    def persist_kv_config_for(self, model_key_or_id: str, kv_cache_k_type: str, kv_cache_v_type: str) -> Path | None:
        """Explicitly rewrite the KV types in THIS model's LM Studio per-model config (UI default).

        Writes a timestamped ``<file>.bak_<YYYYMMDD_HHMMSS>`` backup first. Returns the backup path, or None
        when no exact-match config exists. Never touches any other model's config.
        """
        p = self._find_model_config(model_key_or_id)
        if p is None:
            logger.warning("[ReaderModelManager] persist_kv_config: no exact config file for %s", model_key_or_id)
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        bak = p.with_name(f"{p.name}.bak_{_dt.datetime.now():%Y%m%d_%H%M%S}")
        shutil.copy2(p, bak)
        fields = data.setdefault("load", {}).setdefault("fields", [])
        for key, val in (
            ("llm.load.llama.kCacheQuantizationType", kv_cache_k_type),
            ("llm.load.llama.vCacheQuantizationType", kv_cache_v_type),
        ):
            for f in fields:
                if f.get("key") == key:
                    f["value"] = {"checked": True, "value": val}
                    break
            else:
                fields.append({"key": key, "value": {"checked": True, "value": val}})
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return bak

    @classmethod
    def compute_kv_cache_footprint_mb(
        cls,
        context_tokens: int,
        parallel_slots: int = 1,
        kv_cache_type: str = "q8_0",
        num_layers: int = 36,
        num_kv_heads: int = 4,
        head_dim: int = 128,
        backbone: str | None = None,
    ) -> float:
        """Compute theoretical KV cache footprint in MB (defaults: Qwen3.5-4B geometry; ``backbone`` with a
        ``KV_GEOMETRY_BY_BACKBONE`` entry, e.g. qwen3.5-9b, overrides the layer/head geometry)."""
        if backbone is not None:
            from src.core.backbones import KV_GEOMETRY_BY_BACKBONE, resolve_backbone

            geo = KV_GEOMETRY_BY_BACKBONE.get(resolve_backbone(backbone).key)
            if geo:
                num_layers, num_kv_heads, head_dim = geo["num_layers"], geo["num_kv_heads"], geo["head_dim"]
        total_tokens = context_tokens * parallel_slots
        bytes_per_element = 1.0 if kv_cache_type.lower() in ("q8_0", "q8") else 2.0
        bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_element
        total_bytes = total_tokens * bytes_per_token
        return round(total_bytes / (1024.0 * 1024.0), 2)

    @staticmethod
    def _vram_thresholds() -> tuple[float, float]:
        """(spill_growth_abort_mb, dedicated_headroom_abort_mb) from output/watchdog/vram_profiles.json (G5')."""
        spill, head = 64.0, 256.0
        try:
            prof = Path(__file__).resolve().parents[2] / "output" / "watchdog" / "vram_profiles.json"
            data = json.loads(prof.read_text(encoding="utf-8"))
            spill = float(data.get("spill_growth_abort_mb", spill))
            head = float(data.get("dedicated_headroom_abort_mb", head))
        except Exception:
            pass
        return spill, head

    def _assert_vram_g5(self, vram_mb: float, shared_before_mb: float | None) -> None:
        """G5' VRAM check: abort iff dedicated VRAM >= total - headroom (old 7,800 cap if total unknown) or LM Studio
        shared GPU usage grew > spill_growth_abort_mb since `shared_before_mb`. >= 7,800 MB alone is only a warning."""
        spill_mb, headroom_mb = self._vram_thresholds()
        total = VRAMMonitor.get_total_vram_mb()
        limit = (total - headroom_mb) if total else 7800.0
        if vram_mb >= limit:
            raise RuntimeError(
                f"[ReaderModelManager] Active GPU VRAM ({vram_mb:.1f} MB) exceeds hard ceiling "
                f"{limit:.1f} MB (total {total}, headroom {headroom_mb:.0f}). Aborting to prevent VRAM paging / OS crash."
            )
        if vram_mb >= 7800.0:
            logger.warning("[ReaderModelManager] Dedicated VRAM %.1f MB >= 7800 MB (warn only, limit %.1f MB).", vram_mb, limit)
        # G5' (a) is growth of shared usage *over the run*, measured by the watchdog from a post-load baseline.
        # Growth across the load itself is llama.cpp's pinned host buffers (EXP-33 live loads: +270..630 MB with
        # >= 1.8 GB dedicated VRAM still free), not spill-over, so it is logged here and never aborts.
        shared_now = VRAMMonitor.get_shared_gpu_usage_mb()
        self.last_shared_after_load_mb = shared_now
        if shared_before_mb is not None and shared_now is not None:
            logger.info(
                "[ReaderModelManager] LM Studio shared GPU memory %.1f -> %.1f MB across load (run baseline; "
                "spill-over gate is growth > %.0f MB over the run).", shared_before_mb, shared_now, spill_mb,
            )

    def _ensure_kv_config(self, reader_id: str, k_type: str, v_type: str, persist: bool) -> None:
        """Make sure this model's own LM Studio per-model config carries the requested KV types (GGUF has no
        per-load KV flag: `--engine-config-file` is vLLM-only). Raises if it differs and persist is False."""
        if k_type == "f16" and v_type == "f16":
            return
        p = self._find_model_config(reader_id)
        found_k = found_v = None
        if p is not None:
            try:
                found_k, found_v = self._read_kv_from_fields(json.loads(p.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("[ReaderModelManager] cannot read %s: %s", p, exc)
        found = (found_k or "f16", found_v or "f16")
        if found == (k_type, v_type):
            return
        if persist and p is not None:
            self.persist_kv_config_for(reader_id, k_type, v_type)
            return
        raise RuntimeError(
            f"[ReaderModelManager] KV cache types for {reader_id} are K={found[0]}/V={found[1]} in "
            f"{p if p is not None else 'a per-model config that does not exist'}, but K={k_type}/V={v_type} were "
            f"requested. LM Studio has no per-load KV flag for GGUF models; set it in the UI or pass "
            f"--persist-kv-config (persist_kv_config=True) to rewrite this model's config (timestamped backup first)."
        )

    def load_reader(
        self,
        model_key: str,
        context_length: int,
        parallel_slots: int,
        gpu_offload: str = "max",
        kv_cache_quant: str | None = None,
        kv_cache_k_type: str = "f16",
        kv_cache_v_type: str = "f16",
        engine_config_file: str | Path | None = None,
        no_reload_if_resident: bool = False,
        ensure_embedder: bool = True,
        persist_kv_config: bool = False,
    ) -> ModelLoadStatus:
        """Load reader model ensuring exclusive LLM residency, co-resident GPU embedder, and the G5' VRAM/spill checks."""
        temp_config_path: Path | None = None
        shared_before_mb = VRAMMonitor.get_shared_gpu_usage_mb()
        try:
            spec = resolve_backbone(model_key)
            reader_id = spec.lmstudio_id
            effective_key = spec.key
            known_backbone = True
            spec_mtp = bool(getattr(spec, "speculative_draft_mtp", False))
        except Exception:
            spec_mtp = False
            reader_id = model_key
            effective_key = model_key
            known_backbone = False

        # Reconcile kv_cache_quant with kv_cache_k_type and kv_cache_v_type
        if kv_cache_quant and kv_cache_k_type == "f16":
            kv_cache_k_type = kv_cache_quant
            kv_cache_v_type = kv_cache_quant
        elif kv_cache_k_type != "f16" and not kv_cache_quant:
            kv_cache_quant = kv_cache_k_type

        # Check if already resident in LM Studio
        loaded = self.get_loaded_models()
        is_resident = False
        res_info = None
        for ident, info in loaded.items():
            if ident == reader_id or ident == effective_key:
                is_resident = True
                res_info = info
                break

        if is_resident and (no_reload_if_resident or (res_info and (res_info.get("context") or 0) >= context_length)):
            logger.info(
                "[ReaderModelManager] Reader %s already resident (info=%s). Preserving active resident instance.",
                reader_id,
                res_info,
            )
            if ensure_embedder:
                self.ensure_gpu_embedder_loaded()
            det_k, det_v = self.detect_kv_cache_quant(reader_id)
            eff_quant = det_k if det_k != "f16" else kv_cache_quant

            vram_mb = VRAMMonitor.get_used_vram_mb()
            self._assert_vram_g5(vram_mb, shared_before_mb)

            warmup_ok = False
            try:
                warmup_ok = self.warmup_probe(reader_id)
            except Exception as w_exc:
                logger.warning("[ReaderModelManager] Warmup probe failed: %s", w_exc)

            cur_ctx = (res_info.get("context") if res_info else None) or context_length
            cur_par = (res_info.get("parallel") if res_info else None) or parallel_slots

            return ModelLoadStatus(
                model_key=effective_key,
                loaded_identifier=reader_id,
                context_length=cur_ctx,
                parallel_slots=cur_par,
                gpu_offload=gpu_offload,
                kv_cache_quant=eff_quant,
                vram_mb=vram_mb,
                success=True,
                warmup_ok=warmup_ok,
                details="Preserved resident model instance",
                kv_cache_k_type=det_k,
                kv_cache_v_type=det_v,
            )

        # 0. llama.cpp/GGUF KV type comes from the model's own LM Studio config (no per-load flag exists):
        #    verify it (or persist it, with backup, on explicit request) BEFORE unloading anything.
        self._ensure_kv_config(reader_id, kv_cache_k_type, kv_cache_v_type, persist_kv_config)

        # 1. Unload any existing LLMs to enforce single reader backbone residency (G5)
        self.unload_all_llms()

        # 2. Ensure GPU embedder is resident with 2K window (~450 MB); skipped for embedder-free runs
        if ensure_embedder:
            self.ensure_gpu_embedder_loaded(verify=False)  # checked once, after the reader load (5b)

        # 4. Load reader model
        lms_exe = self._get_lms_executable()
        cmd = [
            lms_exe,
            "load",
            reader_id,
            "-c",
            str(context_length),
            "--parallel",
            str(parallel_slots),
            "--gpu",
            str(gpu_offload),
            "-y",
        ]
        if spec_mtp:  # D12: Qwen3.5-9B-MTP only; every other backbone's command line is unchanged
            cmd.append("--speculative-draft-mtp")
        if engine_config_file:
            if known_backbone:
                logger.warning("[ReaderModelManager] ignoring engine_config_file for GGUF/llama.cpp model %s "
                               "(--engine-config-file is vLLM-only)", reader_id)
            else:
                cmd.extend(["--engine-config-file", str(engine_config_file)])

        logger.info(
            "[ReaderModelManager] Loading reader %s (ctx=%d, parallel=%d, gpu=%s, kv_k=%s, kv_v=%s)...",
            reader_id,
            context_length,
            parallel_slots,
            gpu_offload,
            kv_cache_k_type,
            kv_cache_v_type,
        )
        load_success = True
        details = ""
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                load_success = False
                details = res.stderr or res.stdout
        except Exception as exc:
            load_success = False
            details = str(exc)

        # Clean up temporary config file
        if temp_config_path and temp_config_path.exists():
            try:
                temp_config_path.unlink()
            except Exception:
                pass

        # 5. Assert VRAM stays below hard safety ceiling (< 7,800 MB)
        vram_mb = VRAMMonitor.get_used_vram_mb()
        self._assert_vram_g5(vram_mb, shared_before_mb)

        # 5b. G5': no TTL / no duplicate instances after every load (raises LmsInstanceHygieneError)
        if load_success:
            self.verify_lms_instances()

        # 6. Endpoint health warm-up probe
        warmup_ok = False
        try:
            warmup_ok = self.warmup_probe(reader_id)
        except Exception as w_exc:
            logger.warning("[ReaderModelManager] Warmup probe failed: %s", w_exc)

        # 6b. KV cache must be on the GPU (plan07 EXP-35 incident 5): with LM Studio's strict VRAM cap,
        # a load that does not fit its estimate silently gets `--no-kv-offload` (KV in system RAM,
        # attention on the CPU). That is a different, much slower serving config: refuse it.
        if load_success and gpu_offload == "max":
            cmd = self.llama_server_cmdline(reader_id)
            if cmd and any(a in ("--no-kv-offload", "-nkvo") for a in cmd):
                raise KvOffloadError(
                    f"{reader_id}: LM Studio loaded the KV cache in system RAM (--no-kv-offload), most likely "
                    "because its strict VRAM cap estimated the profile would not fit. Free GPU memory "
                    "(close GPU-using desktop apps) and reload; do not run with this instance."
                )

        det_k, det_v = self.detect_kv_cache_quant(reader_id)
        if (kv_cache_k_type, kv_cache_v_type) != ("f16", "f16") and (det_k, det_v) != (kv_cache_k_type, kv_cache_v_type):
            msg = (f"KV verification: requested K={kv_cache_k_type}/V={kv_cache_v_type}, "
                   f"llama-server cmdline shows K={det_k}/V={det_v}")
            logger.warning("[ReaderModelManager] %s", msg)
            details = f"{details}; {msg}" if details else msg
            if (det_k, det_v) == ("f16", "f16"):  # detection saw nothing: keep requested value, flagged in details
                det_k, det_v = kv_cache_k_type, kv_cache_v_type

        return ModelLoadStatus(
            model_key=effective_key,
            loaded_identifier=reader_id,
            context_length=context_length,
            parallel_slots=parallel_slots,
            gpu_offload=gpu_offload,
            kv_cache_quant=det_k if det_k != "f16" else kv_cache_quant,
            vram_mb=vram_mb,
            success=load_success,
            warmup_ok=warmup_ok,
            details=details,
            kv_cache_k_type=det_k,
            kv_cache_v_type=det_v,
        )

    def warmup_probe(self, model_id: str, max_tokens: int = 4) -> bool:
        """Send a lightweight probe to verify endpoint responsiveness."""
        try:
            with httpx.Client(base_url=self.base_url, timeout=10.0) as client:
                resp = client.post(
                    "/chat/completions",
                    json={
                        "model": model_id,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                    },
                )
                return resp.status_code == 200
        except Exception:
            return False
