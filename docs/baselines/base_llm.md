# Baseline spec: Base LLM, no retrieval (`base_llm`, `base_llm_window`)


There is **no paper** for this arm. It is the long-context control: the whole document goes into the Reader prompt, with no retrieval, no memory, and no critic. The "paper's algorithm" is therefore replaced by a definition of the control, and the deviation table lists the truncation policies as implemented.

Code: `src/evaluation/literature_baselines.py`
- `BaseLLMArm` L514-677 (full-document arm, plus the token-window variant used by EXP-35 / C4 and the Qwen secondary track).
- `BaseLLMWindowArm` L1966-1998 (`base_llm_window`, Section 8 budgeted variant).
- Registry: `ARM_ARCHITECTURE_CONFIGS["base_llm"]` L435-446.
- Packing: `src/evaluation/budget.py` (`TokenBudgeter.pack_window` L197-262, `pack_window_exact` L379-390).
- EXP-35 window setting: `scripts/run_c4_dev.py` L30 and L155-178.

## 1. Definition of the control

1. Take `sample.context_text` (the whole document) and the query.
2. If it fits the Reader's loaded context, send it verbatim as `Context:\n<document>\n\nQuestion: <query>\nAnswer:` (`BenchmarkSample.full_prompt_text`, `src/evaluation/benchmarks.py` L108-111).
3. If it does not fit, keep the head and the tail and drop the middle ("head_tail" packing), mark the sample `truncated_by_design`.
4. One Reader call through the shared JSON contract (`reader_turn`, `src/core/reader_call.py` L23; `DEFAULT_REASONING_CONFIG = "R2"`, `src/core/backbones.py` L55). No retrieval, no critic, `num_rounds = 0` (L672).

## 2. Variants as implemented

| Variant | Where | What it does |
|---|---|---|
| Full document, large window (LFM3-1.7B, 262,144 tokens) | `BaseLLMArm.evaluate_sample` branches L557-602; `max_context_words = 200000` L527; `BackboneSpec` context 262144 (`backbones.py` L21-23) | Document sent verbatim; if it exceeds 200,000 words on the large-context backbone it is **not** truncated, an `INPUT_CONTEXT_TRUNCATED` error is recorded and the full prompt is still sent (L592-600). |
| Token window, head_tail (EXP-35 / C4, and Qwen secondary) | `BaseLLMArm`, `context_window_tokens` branch L559-574 | `doc_budget = context_window_tokens - out_tokens - 2048` (L562), `out_tokens` = `schema.max_tokens` of the R2 contract or 1792 (L560-561). `TokenBudgeter(doc_budget).pack_window(..., mode="head_tail")` (L563). If the packer reports the whole document fits (`is_exhausted`), the original prompt is used verbatim; otherwise the packed text is used and the window cap is recorded (L564-574, flag `truncated_by_design` L660). |
| Window = loaded context / 1.03 | `scripts/run_c4_dev.py` L30 (`READER_TOKEN_RATIO_MARGIN = 1.03`), L176-178 (`context_window_tokens = int(loaded_context / 1.03)`) | The packer counts cl100k tokens; LFM3 prompt tokens are about 1.0175 x cl100k + 513 (EXP-35 reader-token calibration, 75th-percentile ratio 1.03, per the script comment L176-177). Dividing the loaded context by 1.03 keeps packed prompts inside `n_ctx`. |
| 16K secondary backbone, word cap | `BaseLLMArm` L575-591 | When `max_context_words < 100000` and the document is longer: first 72% of the words, a marker line, last 28% (L584-590). Legacy path, used when no `context_window_tokens` is given. |
| Budgeted window (`base_llm_window`, Section 8) | `BaseLLMWindowArm.pack_for_budget` L1972-1978; `pack_window_exact` `budget.py` L379-390 | Document truncated to at most B cl100k tokens with head_tail; the final packed text is re-counted and the reservation is raised until it fits (loop up to 64 times). Prompt `Context:\n...\n\nQuestion: ...\nAnswer:` (L1990). Refuses to run without a budget (L1981-1982). |

### head_tail packing (what "head_tail" means here)

`TokenBudgeter.pack_window` (`budget.py` L197-262): count cl100k tokens of the stripped document; if it fits `budget - reserved_generation_tokens` (minimum 50) return it verbatim and mark `is_exhausted`. Otherwise insert the separator `"[... middle omitted due to context budget ...]"` (L226), give 72% of the remaining token budget to the head and the rest (at least 10 tokens) to the tail (L233-235), decode both and join. Word-level fallback of the same split if tiktoken is missing (L243-250).

## 3. Deviation table

| Step | Definition (source) | Ours (file:function/line) | Deviation | Why / impact |
|---|---|---|---|---|
| Truncation of over-length documents | No paper; the natural control would use the model's own truncation or no truncation | head_tail 72/28 split with an omission marker (`budget.py` L226-235) | Our own policy, not from a paper | Keeps both the start (instructions, setup) and the end (latest state). The marker text is visible to the Reader. A different policy (head only, tail only, middle) would change scores on state-tracking suites. Not tuned. |
| Tokenizer | Reader's own tokenizer | cl100k_base via tiktoken (`budget.py` L90-110) | Count is approximate for LFM3 and Qwen | Handled with the 1.03 margin (above). A Qwen window needs its own calibration; not recorded here (O2). |
| Fixed overhead | n/a | 2,048 tokens reserved for system prompt, schema and slack (L562) | Constant, not measured per run | Safety margin. LFM3 calibration says about +513 tokens of fixed overhead (script comment L176), so 2,048 is generous; Qwen is not calibrated. |
| Output reserve | n/a | `schema.max_tokens` of R2, else 1792 (L560-561) | Depends on the reasoning config | If the schema's max_tokens changes, the window changes; record the value in the run config. |
| Over-length on the 256K backbone | Should not occur | L592-600 sends the whole prompt anyway after recording an error | Fail-open | Guardrail 11 comment in code; the error is surfaced through `TruncationMonitor`. |
| Section 8 window | n/a | `pack_window_exact` L379 | Re-counts and shrinks until <= B | Exact budget. |
| Order / format | n/a | `Context:` header (L574, L1990) | Differs from RAG arms (`Context Passages:` with `[Passage i]` labels) | Reader kind is "base" versus "rag" (`reader_turn(..., "base", ...)` L619). Shared system prompt builder `src/core/prompts.py`. |
| Retrieval, memory, critics | none by definition | `retrieval_ms = 0`, `critic_ms = 0` (L652-654) | none | Plan07 S4.7 adds separate arms `base_llm_critics` and `oracle_critics`; they are not this arm. |

## 4. Hyper-parameters

| Parameter | Paper value | Ours | Source of our value |
|---|---|---|---|
| Context window (LFM3-1.7B, loaded) | n/a | 262,144 tokens in the registry (`backbones.py` L21-23); EXP-35 uses the loaded context from the run's residency record, divided by 1.03 | `run_c4_dev.py` L176-178 |
| Context window (Qwen3.5-4B) | n/a | 16,384 tokens (`backbones.py` L24-27) | backbone registry |
| Reader-token margin | n/a | 1.03 | EXP-35 calibration, `run_c4_dev.py` L30 and comment L176-177 |
| Fixed overhead reserve | n/a | 2,048 tokens | `literature_baselines.py` L562 |
| Output reserve | n/a | `schema.max_tokens` (R2) or 1,792 | L560-561, L616 |
| Head share when truncating | n/a | 72% head / 28% tail | `budget.py` L233, L246; legacy words L584 |
| Word cap (16K legacy path) | n/a | 200,000 default (`max_context_words`, L527) | arm default |
| Thinking budget | n/a | 0 (native thinking off) | `backbones.py` DEFAULT_THINKING_BUDGET (`DEFAULT_THINKING_BUDGET = 0`) |

## Open questions recorded during development

- O1. The 72/28 head/tail split and the 2,048-token reserve have no recorded source or dev tuning. If a reviewer asks, the S3 dev split could test 50/50 and 90/10. This must stay on dev.
- O2. The 1.03 margin was calibrated for LFM3 only (EXP-35). The Qwen window path (`context_window_tokens` for Qwen, L541) has no calibration file that I could find; I did not look inside `output/`.
- O3. `backbones.py` L21-27: I read the context sizes from the `BackboneSpec` tuples (262144 and 16384); the exact tuple field names were not inspected, only the numbers.
- O4. L592-600 (over-length on the large-context backbone) sends the full prompt after logging an error. Confirm that no reported run hit this path (check `TruncationMonitor` output).
- O5. The `ARM_ARCHITECTURE_CONFIGS["base_llm"]` description (L443) says "256K direct long-context inference ... (16K on Qwen3.5-4B); zero retriever/extractor VRAM"; the EXP-35 policy (`run_c4_dev.py` L155-157) now says "loaded context / 1.03". The registry text is stale relative to EXP-35.

## Corpus setting (plan07 R3)

- On the corpus suites the Base LLM cannot read the document: the shared corpus is 0.68M to 1.35M tokens and the loaded context is far smaller. The arm is handed the corpus as one document (passages in file order, `title
text`, blank-line separated) under the existing over-length convention: `head_tail` packing with the window set to the loaded context / 1.03 (`corpus_window_tokens`, set by the runner like `context_window_tokens` in EXP-35), document budget `window - max_tokens - 2048`. The result is a few passages at the start and a few at the end of the corpus file; the paper must say that Base LLM numbers on R3 measure that, not long-context reading.
- Without `corpus_window_tokens` the arm raises `ArmFallbackError` for a corpus sample (no silent 10^6-token prompt). `base_llm_window` uses the same packer with B. `truncated_by_design` is True and `corpus_id` is in the metadata.
- `base_llm_critics` / `base_llm_critics_window`: the critic bank gets the extracted graph of the passages visible in that window, not the whole corpus graph (see `llm_modulo.md`, section 6).
- Cost note: the corpus text is re-tokenised per question (a few seconds per question for 1.35M tokens); it is cached as a string only.


## Fidelity summary (plan09 step 1.12)

- **Source and commit:** no paper and no code; the arm is the long-context control defined in section 1. Not named after a system.
- **Classified changes:** head_tail truncation (72 / 28 split with an omission marker) for over-length documents, cl100k token counting with the 1.03 margin, 2,048-token overhead reservation, `BaseLLMWindowArm` under B = 4096: budget-matching. Reader context window 262,144 tokens and the llama.cpp / LM Studio serving: hardware / platform. No method change.
