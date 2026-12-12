# Baseline spec: HippoRAG 2 (`hipporag2`)


- Paper: Gutierrez, Shu, Qi, Zhou, Su, *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models* (arXiv 2502.14802v2, ICML 2025). Section numbers below were read from the arXiv HTML.
- Official code: `external/HippoRAG`, commit `d5c8329422e0a0b834a15874545cb6a74b4f9b26` (2026-10-06, "feat(plugin): add Claude Code plugin and marketplace for the MCP server"). Paths below are relative to `external/HippoRAG/src/hipporag/`.
- Ours: `src/retrieval/hipporag2_faithful.py` (`FaithfulHippoRAG2Retriever`, L415-877) wrapped by `HippoRAG2Arm` in `src/evaluation/literature_baselines.py` (class `HippoRAG2Arm`; line numbers drift, grep). Registry: `ARM_ARCHITECTURE_CONFIGS["hipporag2"]` L459-470.

## 1. Algorithm in the paper, step by step

Offline indexing (paper §3.1 "Offline Indexing", §3.2):

1. OpenIE: an LLM extracts triples (subject, relation, object) from each passage, schema-less. Subjects and objects are "phrases" (§3.1 item 1). The extractor in the paper's experiments is Llama-3.3-70B-Instruct (§4.4).
2. Synonym edges: the retrieval encoder compares phrase pairs and adds a synonym edge when vector similarity exceeds a threshold (§3.1 item 2). Threshold 0.8 (App. G.1, Table 13).
3. Passage nodes: every passage becomes a passage node, connected by a "contains" context edge to all phrases extracted from it (§3.2). The KG is "phrase nodes + passage nodes" (§3.1 item 3).

Online retrieval (§3.1 "Online Retrieval", §3.3-§3.5, App. G.1):

4. Query to triple (§3.3): embed the whole query and match it to the triples (facts) of the graph with the embedding model; HippoRAG 2 uses this by default (query-to-triple beats NER-to-node and query-to-node, §6.1, Table 4).
5. Recognition memory (§3.4): take the top-k triples (top-5 by retriever, §4.4) and filter them with an LLM (DSPy MIPROv2-tuned prompt, Appendix A / Fig. 4); the filtered set T' is a subset of T.
6. Seed nodes (§3.5, App. G.1):
   - Phrase nodes come from the phrases of the filtered triples; at most 5 are kept (App. G.1 "Seed Node Selection" 1), each scored by the average score of the filtered triples it appears in.
   - If the filter returns nothing (no phrase node), HippoRAG 2 "directly returns top passages using the embedding model without any graph search" (§3.5; App. G.1 1).
   - Passage nodes: all passage nodes are seeds, scored by embedding similarity (§3.5; App. G.1 2).
7. Reset probabilities (App. G.1 "Reset Probability Assignment"; §6.2): phrase nodes get their ranking score; passage-node scores are multiplied by a weight factor, default 0.05 (§6.2; Table 5 tests 0.01, 0.05, 0.1, 0.3, 0.5).
8. Run Personalized PageRank with python-igraph (App. G.1 "PPR Execution"), damping 0.5 (Table 13). Rank passages by PageRank score.
9. QA: the top-5 retrieved passages go to the reader LLM (§4.4).

Other paper values: embedding model NV-Embed-v2, filter and extractor Llama-3.3-70B-Instruct, temperature 0.0, hyper-parameters tuned on 100 MuSiQue training examples (§4.4, App. G.1, Table 13).

## 2. Deviation table

Official line numbers refer to `external/HippoRAG/src/hipporag/` at the commit above.

| Step | Paper (section) | Ours (file:function/line) | Deviation | Why / impact |
|---|---|---|---|---|
| Extractor LLM | Llama-3.3-70B-Instruct (§4.4) | `HIPPORAG_OPENIE_MODEL_ID = "qwen3.5-4b-mtp@q5_k_m"` (`src/core/backbones.py` L34); used at `hipporag2_faithful.py` L475-511 | 4B model instead of 70B; pinned, does not follow the reader swap | Hardware. Weaker triples are the main uncontrolled difference to the paper. |
| Live extraction gate | Always runs the extractor on new passages | Live OpenIE runs only if the configured Reader model id equals the pinned OpenIE model (`hipporag2_faithful.py` L473-477); otherwise cache lookup or, with an LFM3 Reader and no cache entry, the heuristic fallback (L540-549); under `require_cache` a cache miss raises `CacheMissError` (L464-467) | Triples depend on which model is loaded as Reader | A run with an LFM3 Reader without a warmed OpenIE cache would silently build graphs from `associated_with` heuristics unless `require_cache` is on. Check the cache state for every reported run. |
| OpenIE prompts | Two-stage NER then triples (official `prompts/templates/ner.py`, `triple_extraction.py`; paper App. A) | One unified call, own system prompt and one demo (`hipporag2_faithful.py` L479-499; temperature 0, max 1024 tokens L507-509). The official prompt constants exist (L186-235) but are **not used** by `_extract_openie_for_passage` | Not the official prompts; NER and triples in one call; regex rescue parse (L527-535); heuristic fallback triples if empty (L540-549, `openie_model = "heuristic_fallback"`) | Guardrail 7 comment in code. Untested for parity (S4.2). The fallback fabricates `associated_with` edges between adjacent capitalised words. |
| Fact text normalisation | Triples are `text_processing`-normalised before storing (official `HippoRAG.py` L563, `utils/misc_utils.py` L91-97); embedded string is `str(fact)` of the normalised tuple (`HippoRAG.py` L572) | `normalise_fact` / `fact_embedding_text` in `hipporag2_faithful.py`, applied to every triple in `retrieve` and to the fact embedding text in `get_fact_scores` | **fixed (g)** (official `HippoRAG.py` L563, L572) | Facts, phrases and filter inputs are now lowercase and punctuation-free as in the official pipeline. |
| Text-processing helper | `text_processing(list)` returns a list (official `misc_utils.py` L91-93) | Returns one joined string (`hipporag2_faithful.py` L46-47) although the docstring says it matches upstream | Different behaviour on list input; only strings are passed today | Low risk now; trap for later reuse. |
| Entities / nodes | Phrase nodes = subjects and objects of triples only (`extract_entity_nodes`, official `misc_utils.py` L122-133) | Also adds the NER entity list as nodes and as passage-edge targets (`hipporag2_faithful.py` L727-732) | Extra phrase nodes and passage edges from NER entities that have no triple | Denser passage-phrase links than the official graph. Direction of effect on F12 unknown. |
| Embedding model | NV-Embed-v2 (§4.4) with query instructions (official `prompts/linking.py`: `query_to_fact`, `query_to_passage`; `embedding_model/NVEmbedV2.py` L76-78) | Qwen3-Embedding-0.6B, 256-d (`literature_baselines.py` L736; `hipporag2_faithful.py` L578, L833) | Smaller model, Matryoshka truncation. **Fixed (h), plan07 S4:** both query paths use the model-card format `Instruct: {task}\nQuery: {query}` through `format_embedding_query` (`src/core/embedding_query.py`) with the official `query_to_fact` and `query_to_passage` texts verbatim (`prompts/linking.py`); facts, passages and entities are embedded raw | Same instruction scheme as the official code, applied equally to every arm (Dense RAG O1). | Passage-node DPR seed scores now use the instruction too. |
| Synonym edges | Threshold 0.8 (`config_utils.py` L172-175); kNN k = 2047 (L160-163); at most 100 accepted neighbours per phrase (`HippoRAG.py` L1338); query phrases with 2 or fewer alphanumeric characters skipped (`HippoRAG.py` L1333) | Defaults `OFFICIAL_SYNONYMY_*` in `hipporag2_faithful.py`, rule in `add_synonymy_edges` | **fixed (e)** (official `config_utils.py` L160-175; `HippoRAG.py` L1333, L1338). The caller `HippoRAG2Arm` (`literature_baselines.py`, `CorpusHippoRAG2Retriever(...)`) passes no `synonymy_edge_topk`, so the official default applies (checked 2026-11-19, plan08 S7) | Per-sample graphs have far fewer than 2047 phrases, so k is effectively "all". |
| Synonym edge weight | similarity score, max with existing weight (`HippoRAG.py` L1348) | `max(existing, sim)` (`hipporag2_faithful.py` L796) | none | match |
| Fact edges | undirected, weight = count of triples between the pair (`HippoRAG.py` L1223) | undirected, `+= 1.0` per triple (`hipporag2_faithful.py` L748-760) | none | match |
| Passage edges | passage-phrase edge weight 1.0 (`HippoRAG.py` L1271) | weight 1.0 (L762-769) | none | match |
| Query to triple | Embed query with query-to-fact instruction, dot product with fact embeddings, min-max normalise (`HippoRAG.py` L1892-1928, `min_max_normalize` `misc_utils.py` L142) | Same idea (`hipporag2_faithful.py` L566-593; instruction: official `query_to_fact` text via `format_embedding_query`) | Embedder differs (above). Fact vectors are re-embedded per query (no persistent store; cached by text in `lmstudio_client.embed_texts`) | Functionally equivalent given the embedder. |
| Candidate triples for the filter | top `linking_top_k = 5` triples (`config_utils.py` L184-187; `HippoRAG.py` L2139, L2156; paper §4.4) | default `linking_top_k = OFFICIAL_LINKING_TOP_K = 5` in `hipporag2_faithful.py`; `HippoRAG2Arm` passes no `linking_top_k`, so the official 5 applies (checked 2026-11-19, plan08 S7) | **fixed (a)** in the retriever (official `config_utils.py` L184-187; `HippoRAG.py` L2139, L2156) | The caller passes nothing, so the fix is in effect. |
| Recognition-memory prompt | Official `DSPyFilter` (`rerank.py` L12-126): `best_dspy_prompt` (system prompt + 10 demos, as chat turns), query turn `one_input_template` with `json.dumps({"fact": [...]})`, `max_new_tokens=512`, no stop strings, `parse_filter` (`json.loads`, then `ast.literal_eval`, then raw string; `Fact` validation `list[list[str]]`; any failure -> empty), each generated fact mapped to the closest candidate (`difflib.get_close_matches(str(list), [str(tuple)], n=1, cutoff=0.0)`, duplicates kept) | **Deviation removed.** `hipporag2_faithful.py` `build_filter_messages`, `parse_filter_response`, `match_filter_facts`; prompt vendored verbatim in `src/retrieval/hipporag2_filter_prompt.py` (official `prompts/filter_default_prompt.py` @ d5c8329, equality tested). Sent through `complete_chat(messages=...)` with `max_tokens=512`, `temperature=0`, thinking off, no stop strings. Before: 3 of the 10 demos pasted into one user string, 1024 tokens, stop strings `


` / `Candidate facts:` / `Query:`, regex JSON extraction that dropped non-3-element facts, tuple-vs-tuple fuzzy match, de-duplication | Only the Reader model differs (small local Reader, not Llama-3.3-70B; the harness sends the same messages to the same Reader). `reasoning_effort`/`chat_template_kwargs` thinking-off is set by our client as in the parity chat adapter. Tests: `tests/test_hipporag2_filter_parity.py` (messages and parsing equal the official class). |
| Filter output cap | Filtered list truncated to `len_after_rerank = linking_top_k` = 5 (`rerank.py` L126; `HippoRAG.py` L2167) | `filtered_facts[: linking_top_k]` in `rerank_facts` | **fixed (b)** (official `rerank.py` L126; `HippoRAG.py` L2167) | none |
| Empty filter result | "No facts found after reranking, return DPR results": plain dense passage ranking, no graph (`HippoRAG.py` L762-765; paper §3.5, App. G.1 1) | `rerank_facts` returns `([], [])`; `retrieve` returns the dense passage ranking (`stats["hipporag2_dense_fallback"]`); `hipporag2_filter_empty` still recorded. Same for a filter exception (official `HippoRAG.py` `rerank_facts` except branch returns empty). With no Reader at all (offline) the dense candidates are kept so the graph path stays testable | **fixed (d)** (official `HippoRAG.py` L762-765) | The paper reports 18% of samples with zero filtered triples, so this path matters for F12. DPR uses the instruction-formatted query (row (h)). |
| Phrase seed cap | At most `link_top_k` = `linking_top_k` = 5 phrase nodes kept, others zeroed (`HippoRAG.py` L767, L2084-2087, `get_top_k_weights` L1993-2003) | Top `linking_top_k` phrase weights kept in `retrieve` | **fixed (c)** (official `HippoRAG.py` L2084-2087, L1993) | none |
| Phrase weight | fact score divided by the number of chunks containing the phrase, averaged over facts (`HippoRAG.py` L2065-2082) | same (`hipporag2_faithful.py` L810-824) | none | match |
| Passage-node weight factor | 0.05 (paper §6.2; `config_utils.py` L91-94) multiplied onto min-max-normalised DPR scores of all passages (`HippoRAG.py` L2090-2099) | 0.05 (`hipporag2_faithful.py` L423, L943); applied to min-max-normalised cosine scores of all passages (L837-844) | none in the formula; DPR scores come from the 256-d Qwen embedder with the query instruction | match in form. On a failure of the DPR embedding the code sets a constant 0.05 for all passages (L849-850) unless `require_cache`. |
| PPR | python-igraph, `damping=0.5`, `directed=False`, `weights='weight'`, prpack, reset = node weights (`HippoRAG.py` L2177-2210; paper App. G.1, Table 13) | igraph `personalized_pagerank`, `damping=0.5`, undirected, weights, prpack (`hipporag2_faithful.py` L333-377, L859-865); scipy fallback with the same damping | none | match. Unused `max_iter=15` in `HippoRAG2Arm.__init__` (L918, L929) does nothing. |
| Retrieved set and order | Rank order by PPR score; top `qa_top_k` = 5 to the reader (`config_utils.py` L203-206; `HippoRAG.py` L798, L1141) | Section 7: top-5, **re-sorted chronologically** (L868-877); Section 8: rank-order first-fit under B, shown in document order | Evidence order differs from the official prompt; budgeted path has no fixed k | Shared document-order protocol. |
| Small documents | Always retrieves | Returns all passages when `len(passages) <= top_k` (`hipporag2_faithful.py` L695-696; arm L1025-1027) | No graph search on short documents | Dense and HippoRAG 2 are identical there (relevant to F12 overlap counts). |
| Index scope | One graph over the corpus, built once (§3.1) | One graph per sample document, rebuilt per sample (`retrieve` L674-877); OpenIE cached per chunk (`HippoRAGOpenIECache`, L76-178) | Per-sample graph; small graphs | Benchmark design. Graph is much smaller than the paper's corpora (see F12 factor "graph size"). |
| Reader | Prompt "Wikipedia Title: ... Question ... Thought:" with a one-shot CoT demo, answer after "Answer:" (official `prompts/templates/rag_qa_musique.py`; `HippoRAG.py` L1141-1146 (prompt build L1145)) | Shared Reader (`reader_turn`, `reader_call.py` L23), prompt wrapper `HippoRAG Retrieved Passages:` (`literature_baselines.py` L1048-1052) in Section 7; `Context Passages:` in Section 8 (L332) | Different prompt, JSON contract R2 | Equal Reader across arms. The Section 7 and Section 8 wrappers differ by name only. |

### Deviation labels and status (plan07 S4 task 2, part 1)

(a) candidate count, (b) filter output cap, (c) phrase seed cap, (d) empty filter fallback, (e) synonym edges, (g) fact normalisation: fixed in `hipporag2_faithful.py` toward the official code, see the rows above. Parity tests: `tests/test_hipporag2_official_parity_rules.py`. Still deviating on purpose, each documented in the table above:

- (f) NER entities as extra phrase nodes: row "Entities / nodes".
- (h) query instruction on the query-to-passage (DPR) path: **fixed** in plan07 S4 (row "Embedding model"); the query-to-fact path moved from a raw `... Question: ` prefix to the formatted `Instruct:/Query:` string. Equal across arms.
- (i) extractor LLM, live-extraction gate and OpenIE prompts: rows "Extractor LLM", "Live extraction gate", "OpenIE prompts".
- (j) per-sample graph and small-document shortcut: rows "Index scope", "Small documents".
- (k) Reader, retrieved-set order and filter model (the prompt is now official): rows "Reader", "Retrieved set and order", "Recognition-memory prompt".

## 3. F12 suspects: for each factor, does ours match the official code?

F12: "On Qwen, Dense RAG and HippoRAG 2 return the same top-k on 13% of evaluable samples."

| Factor | Official (file:line) | Ours (file:line) | Matches? | Comment for the diagnosis (S4.2) |
|---|---|---|---|---|
| PPR damping | 0.5: `utils/config_utils.py` L192-195; `HippoRAG.py` L2177-2210 | 0.5: `hipporag2_faithful.py` L338, L359-374; arm L917, L939-948 | **Yes** | igraph "damping" is the probability of following an edge, so reset probability is 0.5 in both. Not a suspect. |
| Seed node weighting (phrase nodes) | At most 5 phrase seeds; weight = mean fact score / number of chunks containing the phrase: `HippoRAG.py` L2084-2087, `get_top_k_weights` L1970-2005 | Same formula and 5-phrase cap (`hipporag2_faithful.py`, `retrieve`) | **Yes** (cap fixed, (c)) | Seeds are bounded by `linking_top_k`. |
| Passage-node weight factor | 0.05 x min-max normalised DPR score on all passages: `config_utils.py` L91-94; `HippoRAG.py` L2090-2099 | 0.05 x min-max normalised cosine on all passages: `hipporag2_faithful.py` L423, L826-844 | **Yes** (value and formula) | If phrase mass is small (few or no seeds) the DPR term dominates PPR, and the ranking tends to follow the dense ranking. Check `hipporag2_filter_empty` and the sum of phrase weights per sample. |
| Recognition-memory filter | Top-5 candidates, DSPy filter, output capped at 5; **empty result returns plain DPR ranking**: `HippoRAG.py` L2139-2171, L762-765; `rerank.py` L103-126 | Retriever: `linking_top_k` candidates (default 5), output capped, empty result returns dense ranking. Caller `HippoRAG2Arm` still passes 15 until fixed in `literature_baselines.py` | **Yes in the retriever** ((a), (b), (d)); filter prompt, parsing, tokens now official; filter LLM still the small Reader | Per-sample logging: `hipporag2_filter_empty`, `hipporag2_dense_fallback`. |
| Synonym edges | threshold 0.8, k = 2047, 100-neighbour cap, skip phrases of 2 or fewer alphanumerics: `config_utils.py` L160-175; `HippoRAG.py` L1333-1347 | same rules, `add_synonymy_edges` in `hipporag2_faithful.py` | **Yes** (e); caller still passes k = 20 | Remove `synonymy_edge_topk=20` in the caller. |
| Passage nodes | one node per passage, linked to its phrases, weight 1.0: `HippoRAG.py` L1230-1275 | same, but phrase set also includes NER entities: `hipporag2_faithful.py` L727-732, L762-769 | **Partly** | Extra passage-phrase links. |
| Graph size / triple quality | 70B extractor, corpus-level graph | 4B extractor, per-sample graph, heuristic fallback triples | **No** | Short documents give few phrases; `heuristic_fallback` triples (L540-549) make PPR near-uniform. The share of fallback chunks is stored in the OpenIE cache (`openie_model` column, L101, L551). |

Suggested diagnostics, no code change here: per sample log (a) filter output size, (b) number of phrase seeds and their total weight versus the total passage weight, (c) share of `heuristic_fallback` chunks, (d) top-5 Jaccard against Dense RAG split by these flags.

## 4. Hyper-parameters

| Parameter | Paper value (section) | Ours | Source of our value |
|---|---|---|---|
| PPR damping | 0.5 (App. G.1, Table 13) | 0.5 | `hipporag2_faithful.py` L338, L421; `HippoRAG2Arm` L917 |
| Passage-node weight factor | 0.05 (§6.2, Table 5) | 0.05 | L423, `HippoRAG2Arm` L943 |
| Synonym threshold | 0.8 (App. G.1, Table 13) | 0.80 | L424, `HippoRAG2Arm` L944 |
| Synonym kNN k | not stated in the paper (official default 2047, cap 100: `config_utils.py` L160-163, `HippoRAG.py` L1338) | retriever default 2047 and cap 100; `HippoRAG2Arm` still passes 20 | `OFFICIAL_SYNONYMY_*` constants |
| Triples to the filter (linking_top_k) | top-5 (§4.4); official default 5 (`config_utils.py` L184-187) | retriever default 5; `HippoRAG2Arm` still passes 15 | `OFFICIAL_LINKING_TOP_K` |
| Max phrase seeds | at most 5 (App. G.1) | `linking_top_k` (5) | `retrieve`, official `HippoRAG.py` L2084-2087 |
| QA passages | top-5 (§4.4); official `qa_top_k` 5 (`config_utils.py` L203-206) | 5 in Section 7 (`HippoRAG2Arm.top_k` L919); packed to B in Section 8 | arm default |
| Retrieval depth | official `retrieval_top_k` 200 (`config_utils.py` L188-191) | full ranking of all chunks (`full_ranking=True`, L688-694) | needed for packing |
| Temperature | 0.0 (Table 13) | 0.0 for OpenIE (L508) and filter (L642) | code |
| Embedding model | NV-Embed-v2 (§4.4) | Qwen3-Embedding-0.6B, 256-d | `backbones.py` L33 |
| Extractor / filter LLM | Llama-3.3-70B-Instruct (§4.4) | Qwen3.5-4B (OpenIE), Reader model (filter) | `backbones.py` L34; L638 |
| Chunk | corpus passages as given | shared chunker, up to 150 words, 30 overlap | `neural_ingester.py` L789-790 |

## Open questions recorded during development

- O1. I could not read the appendix prompts (Appendix A / Fig. 4 are images/prompts in the HTML but not compared word-for-word with `DSPY_FILTER_SYSTEM`); the comparison was made against `external/HippoRAG/src/hipporag/rerank.py` and `prompts/` instead. Re-check the demos if a reviewer asks.
- O2. Which model answers the recognition-memory filter in runs? `rerank_facts` calls `client.complete_chat` without `model=` (L638), so it uses the configured Reader. Confirm from a run config for the numbers cited in F12.
- O3. The `OFFICIAL_NER_*` / `OFFICIAL_TRIPLE_*` constants (L186-235) are defined but unused by the live extraction path (L479-499). Dead code or intended? The file docstring (L5) claims "Official OpenIE NER and Triple Extraction prompt templates".
- O4. Resolved: the empty-filter path now returns the dense passage ranking as in `HippoRAG.py` L762-765, and the wrong "upstream behaviour" comment is gone.
- O5. The official repo at the pinned commit differs from the paper's release in places (e.g. `StateConsistencyError` checks at L2109 and a plugin/MCP layer). I did not diff it against the 2025 release, so some defaults (for example `synonymy_edge_topk` 2047) may not be the paper-time values.
- O6. Paper values `at most 5 phrase nodes` and `top-5 triples` appear as inline math in the HTML; I read them as 5 from App. G.1 and §4.4 text ("top-5 triples ranked by retriever"). The symbol k in §3.5 is the same quantity.
- O7. Official line numbers were taken with grep against the pinned commit; spot-check before quoting in the paper.

## Update plan09 step 1.12: fidelity status, why the official package is not wrapped

- **Source and commit:** official code `external/HippoRAG`, commit `d5c8329422e0a0b834a15874545cb6a74b4f9b26` (2026-10-06, MIT). Our arm is a re-implementation of its retrieval (`src/retrieval/hipporag2_faithful.py`), labelled "HippoRAG 2 (re-implementation, parity-checked)" in the paper unless the E-F1 parity fails, in which case the official package is wrapped as the arm and the change disclosed.
- **Why the official package is not wrapped (plan07 S4 / plan09 4.7):**
  1. *Dependency pins:* the package pins its own stack (`requirements.txt`) that conflicts with the project environment; the parity harness (`scripts/exp36_hipporag_parity.py`) runs it with the GPU hidden because LM Studio / llama-server owns it, and stubs the unused LLM clients.
  2. *Per-sample graphs:* the benchmarks (BABILong, RULER, LongMemEval, per-question documents) need one small graph per sample, rebuilt and cached per sample; the package assumes one corpus-level index with an on-disk working directory.
  3. *The OpenIE cache:* extraction runs once per chunk in a pinned extractor (`HIPPORAG_OPENIE_MODEL_ID`) and is cached (`HippoRAGOpenIECache`), with `require_cache` refusing live extraction; the package extracts through its own LLM client and cache layout.
  4. *Budgeted packing:* the equal-budget protocol (B = 4096, `pack_first_fit_exact`, document-order display, shared Reader and R2 contract) needs the full passage ranking; the package returns top-`qa_top_k` and has its own QA prompt and reader.
- **Classified changes:**

| Change | Class |
|---|---|
| Qwen3-Embedding-0.6B 256-d instead of NV-Embed-v2 | hardware / platform |
| Extractor Qwen3.5-4B (pinned, `qwen3.5-4b-mtp@q5_k_m`) instead of Llama-3.3-70B; recognition filter = the configured Reader | hardware / platform (weaker triples are the main uncontrolled difference; stated limitation) |
| One unified OpenIE call with our own prompt instead of the official NER then triple prompts (official constants exist but are unused, O3) | method change, measured by the OpenIE comparison (`output/v9_runs/EXP-62/parity_specs.md` section 2); heuristic-fallback share reported per run (0 under `require_cache` in S7) |
| NER entities added as extra phrase nodes | method change (stated; row "Entities / nodes") |
| Per-sample graph; all passages returned when `len(passages) <= top_k` | budget-matching / benchmark design |
| Section 8: rank-order first-fit under B, document-order display; Section 7: top-5 re-sorted chronologically; shared Reader and R2 contract | budget-matching |
| Caller parameters `linking_top_k` 5 and synonymy top-k 2047 (EXP-47, plan08 commit 6db4bd9) | resolved: now the official values |

- **Parity (E-F1):** Recall@5 within +-2 pp and top-5 Jaccard >= 0.85 vs the official package on musique_corpus, 2wikimultihopqa_corpus and hotpotqa_corpus (dev only). Existing evidence (plan07 EXP-36, `output/v7_runs/EXP-36/hipporag_parity.md`, two suites, tolerance then 3 pp / 0.8): recall@5 difference 0.0 pp on both suites, mean top-5 Jaccard 0.893 (musique) and 0.862 (2wiki). HotpotQA was not run and the plan09 tolerances were not applied. **The plan09 parity re-run on the plan08 frozen code including HotpotQA is specified but not run** (`output/v9_runs/EXP-62/parity_specs.md`). The note is complete as documentation; the parity gate is open.

## Update (2026-11-27): OpenIE comparison result (E-F1, report-only)
Ours (1 unified call) vs official (NER call + triple call), same pinned extractor `qwen3.5-4b-mtp@q5_k_m`, 50 dev passages (seed 20261123): triples per passage 13.22 vs 13.56, valid JSON 0.96 vs 1.00, fallback share 0 vs 0, mean phrase-node overlap 0.727, mean triple overlap 0.327. Classified change: method change with a measured, partial overlap; the official two-stage prompts are not used in the main-table arm. Files: `output/v9_runs/EXP-62/reports/openie_compare.{json,md}`. VAL parity and Graphiti `search_` parity: not checked.
