# Baseline spec: Dense RAG (`dense_rag`)

Code: `src/evaluation/literature_baselines.py` (`DenseRAGArm`, L684-891). Registry: `ARM_ARCHITECTURE_CONFIGS["dense_rag"]` (L447-458), `ALL_6_ARMS` (L2005), `create_evaluation_arm` (L2015, branch L2026).

## 1. Reference papers (what "Dense RAG" means)

There is no single "Dense RAG" algorithm. The arm is the retrieval half of two papers, with a different generator:

- Karpukhin et al. 2020, *Dense Passage Retrieval for Open-Domain QA* (arXiv 2004.04906), "DPR".
- Lewis et al. 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (arXiv 2005.11401), "RAG".

### 1.1 Algorithm, step by step (section numbers read from the arXiv HTML of each paper)

| # | Step | Source |
|---|---|---|
| 1 | Split every document into disjoint text blocks of 100 words, the retrieval unit. DPR also prepends the article title + `[SEP]`. Overlapping passages were not advantageous (DPR footnote 5). | DPR §4.1; RAG §3 (opening paragraph: "disjoint 100-word chunks") |
| 2 | Encode every passage once with a passage encoder E_P (BERT-base, CLS vector, d = 768) and index the vectors offline (FAISS). | DPR §3.1 "Encoders", "Inference" |
| 3 | At run time encode the question with a separate question encoder E_Q. | DPR §3.1 |
| 4 | Score `sim(q,p) = E_Q(q)^T E_P(p)` (inner product; cosine is equivalent for unit vectors; other similarity functions perform comparably). | DPR §3.1, Eq. (1); §5.2, App. B |
| 5 | Retrieve the top-k passages by that score (MIPS). DPR: k "usually small, such as 20-100". | DPR §3 (intro), §3.1; RAG §2.2 (MIPS) |
| 6 | Hand the top-k passages to a reader/generator. DPR: a BERT reader with passage-selection and span scores (up to k = 100). RAG: BART-large, query concatenated with each retrieved passage, then marginalised over the top-K documents (RAG-Sequence or RAG-Token). | DPR §6.1; RAG §2.1, §2.3, §2.5 |
| 7 | Choice of k at test time: RAG trains with k in {5, 10} and sets k for test time using dev data. Reported test k for open-domain QA: 15 (RAG-Token) and 50 (RAG-Sequence). | RAG §3; RAG Appendix A |

Both papers train the encoders and/or generator on QA data. That part does not apply to a frozen-embedder, in-context setting; it is listed as a deviation.

## 2. Our implementation (what the code does)

Per sample (`_compute_ranking`, L724-759; `_evaluate_sample_top_k`, L767-889):

1. Chunk `sample.context_text` with `NeuralSpanRelationIngester.chunk_text` (`src/ingestion/neural_ingester.py` L801-900): paragraph split, sentence-packed windows of up to 150 words, 30 words of sentence overlap (L789-790).
2. Embed `[query] + chunks` in one call with Qwen3-Embedding-0.6B (`EMBEDDING_MODEL_ID`, `src/core/backbones.py` L33), Matryoshka 256-d, float32 (`literature_baselines.py` L736, L791).
3. Cosine similarity (`_compute_chunk_similarities`, L104-120), full descending ranking over all chunks.
4. Section 7 path (no budget): top-5 chunks, re-ordered into document order (L797-798); documents with at most 5 chunks return all chunks (L784-786).
5. Section 8 path (budget B tokens): full ranking packed rank-order first-fit under `TokenBudgeter(B)`, rendered in document order (`_BudgetedPassageMixin`, L303-339; `pack_first_fit_exact`, `src/evaluation/budget.py` L318-376).
6. One Reader call: prompt `Context Passages:\n[Passage i] ...\n\nQuestion: ...\nAnswer:` (L816-821) through `reader_turn` (`src/core/reader_call.py` L23) with the persisted JSON contract (`DEFAULT_REASONING_CONFIG = "R2"`, `src/core/backbones.py` L55). All arms share this Reader contract.

## 3. Deviation table

| Step | Paper (section) | Ours (file:function/line) | Deviation | Why / impact |
|---|---|---|---|---|
| Passage unit | 100-word disjoint blocks, no overlap (DPR §4.1, fn 5; RAG §3) | `neural_ingester.py:chunk_text` L801; sizes L789-790 (150 words, 30-word overlap) | Larger unit, sentence/paragraph aware, overlapping; no title prefix | Shared chunker with all arms (equal evidence units). Plan07 S4.3 re-tunes chunk size in tokens (128/256/512) on dev. |
| Encoder | Trained BERT-base bi-encoder pair E_Q / E_P, d = 768 (DPR §3.1) | `backbones.py:EMBEDDING_MODEL_ID` L33; `literature_baselines.py` L736 | Frozen general-purpose Qwen3-Embedding-0.6B (q8_0), 256-d Matryoshka truncation, one shared encoder for query and passage | Machine constraint (LM Studio). Index-time models are pinned (`backbones.py` L32). Not trained on QA. |
| Query formatting | Separate question encoder (DPR §3.1) | `format_embedding_query` (`src/core/embedding_query.py`): query embedded as `Instruct: {task}\nQuery: {query}` with task `Given a question, retrieve relevant documents that best answer the question.`; passages raw | Qwen3-Embedding model-card format; task text is HippoRAG 2's official `query_to_passage` (`external/HippoRAG/src/hipporag/prompts/linking.py`). Decided in plan07 S4: **equal across all arms** (Dense, Hybrid dense half, HippoRAG 2 both query paths, DecisionRAG, LLM-Modulo raw/tools). Passage embeddings and their caches are unchanged. | Resolved (O1). Query embedding cache keys use the formatted text, so old raw-query entries are never reused. |
| Similarity | Inner product (DPR §3.1, Eq. 1) | `_compute_chunk_similarities` L104-120 | Cosine (equivalent for unit vectors, DPR §3.1) | None in practice. |
| k | 20-100 for the reader (DPR §3, §6.1); RAG k tuned on dev, 15 / 50 at test (RAG §3, App. A) | `DenseRAGArm.__init__` `top_k=5` L698; label "Top-5" L450 | Fixed k = 5 in Section 7; no dev tuning | k = 5 matches HippoRAG 2's QA top-5 (HippoRAG 2 §4.4) but not the dense papers' setting. A reviewer will ask whether top-5 was chosen to lose. Plan07 S4.3 tunes k per budget on dev only. |
| Section 8 budget | Not in the papers | `_BudgetedPassageMixin.pack_for_budget` L316-323; `budget.py:pack_first_fit_exact` L318 | Greedy rank-order first-fit to at most B cl100k tokens | Equal-budget protocol; k is implied by B. |
| Order of evidence | By retrieval score (DPR §6.1; RAG §2.5 weights by p(z given x)) | L798 (`sorted(ranking_idx)`); `pack_first_fit_exact` `ordered()` L334 | Chosen passages shown in document order, not score order | Document-order protocol shared by all passage arms. |
| Reader / generator | BERT span reader (DPR §6.1) or BART-large with marginalisation over documents (RAG §2.1, §2.3, §2.5) | L838-841 `reader_turn(..., "rag", ...)` | One decoder-only LLM sees all passages concatenated (no marginalisation, no fine-tuning); JSON reasoning contract R2 | Benchmark setup. Equal Reader contract across arms. |
| Corpus scope | One index of 21M Wikipedia passages built once (DPR §4.1; RAG §3) | Per-sample index over that sample's own document (`_compute_ranking` L724) | Ephemeral per-document index, no cross-document retrieval | Benchmark design (each sample carries its haystack). Embeddings are cached on disk by text (`src/core/lmstudio_client.py` `embed_texts` L1507). |
| Small documents | None | L784-786 | Retrieval is skipped when the document has at most 5 chunks | Dense equals "full document" on short samples; relevant to F12-style overlap counts (all arms return everything there). |
| Offline fallback | None | L741-748 and L799-812 (lexical overlap) | Only for unit tests; refuses under `require_cache` (L742, L800) | Never silently substitutes lexical for dense in a reported run. |

## 4. Hyper-parameters

| Parameter | Paper value (section) | Ours | Source of our value |
|---|---|---|---|
| Passage length | 100 words (DPR §4.1; RAG §3) | up to 150 words, 30-word overlap | `NeuralSpanRelationIngester` defaults (`neural_ingester.py` L789-790), shared by all arms. To be re-tuned in tokens on dev (S4.3). |
| Embedding dim | d = 768 (DPR §3.1) | 256 (Matryoshka) | `literature_baselines.py` L736, L791 |
| Similarity | inner product (DPR §3.1) | cosine | `literature_baselines.py` L104 |
| k (retrieved) | 20-100 (DPR §3, §6.1); dev-tuned 15 / 50 (RAG App. A) | 5 | `DenseRAGArm.__init__` L698; no recorded tuning |
| Token budget B | n/a | per run; packs to at most B cl100k tokens | `TokenBudgeter` (`budget.py` L79) |
| Reader max tokens | n/a | `schema.max_tokens` of R2; legacy path 1792 | `reader_turn` (`reader_call.py` L23); `literature_baselines.py` L836 |
| Query instruction | n/a | `Instruct: {task}\nQuery: {query}` with the `query_to_passage` task (all arms) | set |

## Open questions recorded during development

- O1 (resolved, plan07 S4). We decided that every arm embedding a query uses the Qwen3-Embedding model-card format `Instruct: {task}\nQuery: {query}` with HippoRAG 2's official task texts (`query_to_passage` for passage retrieval, `query_to_fact` for fact linking); documents, facts and entities are unformatted. One shared helper, `format_embedding_query` in `src/core/embedding_query.py`, is used by every query-embedding site and is in every query arm's cell hash (`ARM_FILE_MAP`); tests: `tests/test_embedding_query_instruction.py`. The treatment is equal across arms, so Dense RAG is no longer handicapped against HippoRAG 2. Dentate itself embeds no query.
- O2. `ARM_ARCHITECTURE_CONFIGS` description (L455) says "Qwen3-Embedding-0.6B in CPU RAM (639 MB)" while `embedder_device` is `"lmstudio_gpu"` (L453). Stale text; real residency not checked.
- O3. Whether the S4.3 dev grid for k should include the dense papers' larger values (20-100) is a design choice; they may not fit small B.
- O4. DPR's finding that overlapping passages are not advantageous (§4.1 fn 5) is about Wikipedia passage retrieval, not our sentence-packed 150-word windows; not re-tested here.

## Fidelity summary (plan09 step 1.12)

- **Source and commit:** no official code applies (DPR and RAG train their encoders / generators); re-implemented as the frozen-encoder retrieval half. Not named after a system beyond "Dense RAG".
- **Classified changes:**

| Change | Class |
|---|---|
| Qwen3-Embedding-0.6B (q8_0), 256-d Matryoshka cut, one shared encoder with the project's query-instruction rule, instead of trained BERT-base E_Q / E_P | method change (stated limitation) |
| Shared sentence-aware chunker (150 words, 30 overlap) instead of 100-word disjoint blocks; chunk size and k tuned on dev per budget | budget-matching |
| Section 8 packing: rank-order first-fit under B = 4096, shown in document order; shared Reader and R2 contract | budget-matching |
| A.6 token-matched variant: packing flag fills up to Dentate's packed-token count per row (arm added in step 3.9) | budget-matching |
| Local Reader, `s_dev` serving profile where used | hardware / platform |
