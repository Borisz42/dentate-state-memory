"""Backbone registry: single source of truth for reader-model roles (v7.3)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BackboneSpec:
    key: str               # short slug used in run dir names, e.g. "lfm3-1.7b"
    lmstudio_id: str       # model identifier passed to LM Studio
    display_label: str     # human label, e.g. "LFM3-1.7B (Q8_0)"
    latex_label: str       # LaTeX-escaped label
    params_b: float
    gguf_gb: float
    max_context_tokens: int          # 262144 (256K) on LFM3-1.7B (~7.2 GB RAM/VRAM); 16384 on Qwen3.5-4B
    default_base_llm_words: int      # 180000 on LFM3-1.7B (zero truncation); 10500 on Qwen3.5-4B
    lmstudio_config_stem: str = ""   # exact GGUF file name (no .json) of the LM Studio per-model config, e.g. "LFM3-1.7B-Q8_0.gguf"
    speculative_draft_mtp: bool = False  # pass `--speculative-draft-mtp` to `lms load` (D12, Qwen3.5-9B-MTP only)


BACKBONES: dict[str, BackboneSpec] = {
    "lfm3-1.7b": BackboneSpec(
        "lfm3-1.7b", "lfm3-1.7b", "LFM3-1.7B (Q8_0)", "LFM3-1.7B (Q8\\_0)",
        1.7, 1.72, 262144, 180000, "LFM3-1.7B-Q8_0.gguf",
    ),
    "qwen3.5-4b": BackboneSpec(
        "qwen3.5-4b", "qwen3.5-4b-mtp@q5_k_m", "Qwen3.5-4B-MTP (Q5_K_M)", "Qwen3.5-4B-MTP (Q5\\_K\\_M)",
        4.0, 2.99, 16384, 10500, "Qwen3.5-4B-Q5_K_M.gguf",
    ),
    # D12 (plan08 S6). Opt-in only (`--backbone qwen3.5-9b`); not PRIMARY/SECONDARY. gguf_gb is GiB of
    # Qwen3.5-9B-Q3_K_M.gguf (4834783584 bytes). default_base_llm_words scales the 4B rule (10500 words per 16384-token
    # window) linearly with the window: 10500 * 32768 / 16384 = 21000.
    "qwen3.5-9b": BackboneSpec(
        "qwen3.5-9b", "qwen3.5-9b-mtp", "Qwen3.5-9B-MTP (Q3_K_M)", "Qwen3.5-9B-MTP (Q3\\_K\\_M)",
        9.0, 4.50, 32768, 21000, "Qwen3.5-9B-Q3_K_M.gguf", True,
    ),
    # plan09 A.15 / step 1.17 (E-R0). Opt-in only (`--backbone qwen3.5-2b`); not PRIMARY/SECONDARY, the default flip to
    # `R_dev` happens only if E-R0 passes. Mirrors the 9B entry: same Qwen3.5 family, MTP on, thinking off, contract R2.
    # gguf_gb is GiB of Qwen3.5-2B-Q8_0.gguf (2076675488 bytes); window 32768 / 21000 words as the 9B (4B rule scaled).
    "qwen3.5-2b": BackboneSpec(
        "qwen3.5-2b", "qwen3.5-2b-mtp@q8_0", "Qwen3.5-2B-MTP (Q8_0)", "Qwen3.5-2B-MTP (Q8\\_0)",
        2.0, 1.93, 32768, 21000, "Qwen3.5-2B-Q8_0.gguf", True,
    ),
}
PRIMARY_BACKBONE = "lfm3-1.7b"
SECONDARY_BACKBONE = "qwen3.5-4b"

# Index-time models are pinned and NEVER follow the reader swap (Guardrail 7)
EMBEDDING_MODEL_ID = "text-embedding-qwen3-embedding-0.6b@q8_0"
HIPPORAG_OPENIE_MODEL_ID = "qwen3.5-4b-mtp@q5_k_m"
GLINER_MODEL_ID = "knowledgator/gliner-relex-large-v1.0"

# Default reader interface configuration (determined by EXP-21 & EXP-29 ablation studies)
DEFAULT_RENDER_MODE = "hybrid_grounded"
DEFAULT_PROMPT_STYLE = "one_shot_exemplar"
DEFAULT_THINKING_BUDGET = 0  # native thinking is off everywhere (G9); reasoning lives inside the JSON schema
DEFAULT_ANSWER_BUDGET = 1024
DEFAULT_REASONING_DIRECTIVE = None
DEFAULT_MAX_TOKENS = 1024

# Task 6.3: Pre-registered thinking budget per backbone (EXP-29)
DEFAULT_THINKING_BUDGET_BY_BACKBONE: dict[str, int | str] = {
    "lfm3-1.7b": 0,
    "qwen3.5-4b": 0,
    "qwen3.5-9b": 0,  # same Qwen3.5 family as the 4B: native thinking off (G9)
    "qwen3.5-2b": 0,  # plan09 A.15: same family, native thinking off (G9)
}


# Task 6.4 / G9: schema-constrained Reader contract (src/core/reasoning_schemas.py).
# PLACEHOLDER (None = legacy FINAL_ANSWER contract) until EXP-29 persists its winner via
# `python scripts/run_exp29_json_cot.py --persist-winner`, which rewrites these two lines.
DEFAULT_REASONING_CONFIG: str | None = "R2"
DEFAULT_REASONING_CONFIG_BY_BACKBONE: dict[str, str | None] = {
    "lfm3-1.7b": "R2", "qwen3.5-4b": "R2",
    "qwen3.5-9b": "R2",  # same Qwen3.5 family and contract as the 4B (EXP-29 winner); explicit so it never falls back to the primary
    "qwen3.5-2b": "R2",  # plan09 A.15: same family and contract
}

# KV-cache geometry per backbone for ReaderModelManager.compute_kv_cache_footprint_mb(backbone=...).
# qwen3.5-9b read from the GGUF header (qwen35 arch, hybrid SSM/attention): block_count 33 = 32 main layers + 1 nextn (MTP)
# layer; full_attention_interval 4 -> 32/4 = 8 attention layers with KV, +1 MTP layer = 9; head_count_kv 4; key/value length 256.
KV_GEOMETRY_BY_BACKBONE: dict[str, dict[str, int]] = {
    "qwen3.5-9b": {"num_layers": 9, "num_kv_heads": 4, "head_dim": 256},
    # qwen3.5-2b (Qwen3.5-2B-Q8_0.gguf header): block_count 25 = 24 main layers + 1 nextn (MTP) layer; full_attention_interval 4
    # -> 24/4 = 6 attention layers with KV, +1 MTP layer = 7; head_count_kv 2; key/value length 256.
    "qwen3.5-2b": {"num_layers": 7, "num_kv_heads": 2, "head_dim": 256},
}


def set_default_thinking_budget(backbone_key: str, budget: int | str) -> None:
    """Updates DEFAULT_THINKING_BUDGET_BY_BACKBONE for the given backbone key/slug."""
    spec = resolve_backbone(backbone_key)
    DEFAULT_THINKING_BUDGET_BY_BACKBONE[spec.key] = budget
    if spec.key == PRIMARY_BACKBONE and isinstance(budget, int):
        global DEFAULT_THINKING_BUDGET
        DEFAULT_THINKING_BUDGET = budget


def resolve_backbone(role_or_key: str | None) -> BackboneSpec:
    if role_or_key in (None, "", "primary"):
        return BACKBONES[PRIMARY_BACKBONE]
    if role_or_key == "secondary":
        return BACKBONES[SECONDARY_BACKBONE]
    if role_or_key in BACKBONES:
        return BACKBONES[role_or_key]
    for spec in BACKBONES.values():
        if spec.lmstudio_id == role_or_key:
            return spec
    raise ValueError(f"Unknown backbone '{role_or_key}'. Known: {list(BACKBONES)}")
