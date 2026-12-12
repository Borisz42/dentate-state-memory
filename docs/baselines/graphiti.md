# Fidelity note: Graphiti baselines (`graphiti_llm` = RA1, `graphiti_gliner` = RA1b, plan08 S6)

Graphiti (Zep's temporal knowledge-graph library, Apache-2.0) as the structured-memory baseline. Scope: LongMemEval_S and BABILong qa1-3 at <= 16K tokens; any other suite raises `GraphitiScopeError` (plan-time check `run_config.validate_graphiti_scope`, arm-time `graphiti_arm.check_scope`). Dev data only until S7. E12 pilot first (`scripts/plan08_e12_pilot.py`); the slice runs only if the pilot gates pass.

## Versions and isolation

- `graphiti-core` 0.31.2 (falkordb extra), pinned in the isolated venv `.venv-graphiti` (httpx 0.28.1 added because the release needs it). It is never installed in the main environment (it would upgrade `redis` and add `openai`).
- FalkorDB in Docker on 127.0.0.1:6379, one graph per sample (`group_id` = `dentate_<mode>_<sha1(suite|sample|reader)[:16]>`, so a second Reader never touches the first Reader's graphs).
- Process split: the arm (main env) calls `scripts/graphiti_worker.py` through `GraphitiWorkerClient` (subprocess, JSON request / response files, `ingest` and `search`). Packing, the Reader call and scoring stay in the main env. Code: `src/evaluation/graphiti_arm.py`, `scripts/graphiti_worker.py`; both are in the arm's cell hash.
- Telemetry off: `GRAPHITI_TELEMETRY_ENABLED=false` is set by the arm (subprocess env) and by the worker before `graphiti_core` is imported, and asserted. The worker accepts only 127.0.0.1 endpoints (LM Studio `http://127.0.0.1:1234/v1`, FalkorDB).

## Recipe

- **Extractor / invalidation LLM:** the local Reader through LM Studio, `OpenAIGenericClient` (native `json_schema` structured output), wrapped by a counting subclass. Temperature 0, `max_tokens` 4096 (Graphiti's defaults are 1 and 16384; changed for determinism and for the 16K per-slot context).
- **Embedder:** the OpenAI-compatible LM Studio endpoint, Qwen3-Embedding-0.6B (`OpenAIEmbedder`, 1024-D, the model's native size; Dense / Hybrid RAG use its 256-D MRL cut). Queries use the project's one query-instruction rule (`embedding_query.format_embedding_query`), embedded by Graphiti's embedder and passed to `search_` as `query_vector`; documents, facts and entity names are embedded raw (as Graphiti does).
- **Search (RRF recipe, no cross-encoder):** `SearchConfig(edge_config=BM25 + cosine, reranker=RRF; episode_config=BM25, reranker=RRF)`; no node, community or BFS search; the cross-encoder slot holds a stub that raises if called. Limits: 20 edges, 10 episodes.
- **Answering:** the same Reader and R2 contract as every other arm. The packer is the shared `pack_first_fit_exact(TokenBudgeter(B))` with B = 4096 under the Reader's tokenizer (P8-E), over the candidate list "edges (facts) in Graphiti's rank order, then episodes in Graphiti's rank order"; the packed items are shown in that rank order (passage id = rank), wrapped as numbered passages like Dense / Hybrid RAG. No Stream 1, no critics (P8-A). Fact line: `- fact (Date range: from - until|present)` (Zep's format) when `valid_at` is a real session date; under the synthetic clock only a superseded fact gets a ` (superseded)` mark, because the dates mean nothing to the Reader.
- **Trace:** retrieval source `graphiti_llm_rrf` / `graphiti_gliner_rrf`; `ranking_positions` are the document positions of each fact's source episode (unknown = past the end), so the doc-order fidelity check is meaningful; the arms are in `arm_fidelity.RETRIEVAL_ARMS` and `_OPTIONAL_ARMS` (reported, not distinctness-gated: their candidates are facts, not chunks). Per cell: ingest seconds, LLM calls, valid-output rate, calls per triple, search seconds.

## The 2 x 2 (extraction x invalidation)

| arm | extraction | invalidation | how |
|---|---|---|---|
| `graphiti_llm` (RA1) | LLM | LLM | `add_episode` per unit |
| `graphiti_gliner` (RA1b, **primary Graphiti comparison**) | GLiNER-Relex | LLM | `add_triplet` per cached triple |
| `dentate_minus_s1` / `dentate` | GLiNER-Relex | rule | Dentate's store and interval closure |

- **RA1 units.** LongMemEval_S: one episode per session (cut at turn boundaries above 600 words), `source=message`, reference time = the session date. BABILong: sentence chunks of about 150 words, `source=text`, reference time = `2000-01-01T00:00Z` + one minute per chunk. Episodes are added sequentially in document order (Graphiti requires it).
- **RA1b triples.** All edges of the cached store (`gliner_relex_v9_0`, closed intervals included: Graphiti's LLM decides invalidation, not Dentate's rule) that have a subject and an object; one `EntityEdge` per triple, `name` = the predicate, `fact` = the rendered proposition (`MemoryRenderer.render_edge_nl`), source and target `EntityNode`s by name (Graphiti's LLM and exact-name rule merge them). The source sentence (the sentence of the provenance chunk that names most of the edge's entities, `event_time.edge_sentence`) is saved as one `EpisodicNode` per distinct sentence and linked to the edge; episode search (BM25) runs over those sentences.
- **`valid_at` of an RA1b edge.** RB1 was not adopted (S4, E17 failed), so the time is `t_start`, the clock Dentate itself uses, mapped monotonically to a datetime and given to the edge (which skips Graphiti's LLM date extraction). LongMemEval_S: the session date of the edge's provenance (`session_anchor_ranges`) plus one second per distinct `t_start` within that session; an edge with no session carries the previous session's date. BABILong: `2000-01-01T00:00Z` + dense rank of `t_start` in minutes. `time_kind` (`session_date` / `synthetic_clock`) is recorded per sample.
- **Counting.** The wrapper (`make_counting_client_class`) records, per `generate_response` call, the prompt kind (`extract`, `dedup`, `invalidate`, `date`, `other`; from Graphiti's `prompt_name`, else the response model), valid structured output (the reply parses and validates against the response model; exceptions count invalid), latency, HTTP attempts and tokens, in `<state_dir>/<mode>/<group_id>.calls.jsonl`. `dedupe_edges.resolve_edge` is one call that decides duplicates and contradictions, so it is `invalidate`. RA1b records the triple index of every call, so calls per triple (and the cost of RA1b separately from RA1) come straight from the log. E12 gate (i) is taken over `extract`, `dedup`, `invalidate`, `date`.
- **Resume.** Ingestion is persistent: `<state_dir>/<mode>/<group_id>.marker.json` holds counts, the episode index, the LLM-call summary, ingest seconds and a config hash (mode, Reader, embedder, dimension, temperature, max tokens, Graphiti version, payload). A matching marker means the sample is not re-ingested; a stale marker clears the graph and re-ingests. A crash before the marker leaves no marker, so the next run starts the sample clean.

## What differs from Zep's published setup

- The extractor, entity merger and invalidation judge are a 1.7B-4B local Reader, not a hosted GPT-family model; the E12 valid-output rate measures exactly that.
- No cross-encoder reranking (the plan fixes the RRF recipe), no node / community / BFS search, no entity summaries in the answer context; Zep's published runs use a reranker and a different retrieval mix.
- FalkorDB instead of Neo4j; local Qwen3-Embedding-0.6B instead of a hosted embedder; temperature 0.
- Answering uses this project's Reader, R2 contract and 4096-token packing, not Zep's own prompt or answer model, so the numbers are a budget-matched comparison of memory structures, not a reproduction of Zep's reported scores.
- RA1b replaces Graphiti's LLM extraction by cached GLiNER-Relex triples and a mapped clock; it tests structure and invalidation, not extraction.
- Episode granularity (sessions, 150-word chunks) is ours; Graphiti leaves it to the caller.

## Native thinking off, 2026-11-16

Every Graphiti LLM request carries the same thinking-off fields as the Dentate Reader (`reasoning_effort: "none"`,
`chat_template_kwargs.enable_thinking: false`; worker config `native_thinking: false`, part of the marker hash).
Graphiti's prompts, response models and `max_tokens` (4096) are unchanged. The first E12 pilot ran without these fields:
LFM3-1.7B spent the 4096-token budget on native reasoning (73 of 142 calls hit the cap, 50 came back empty), valid
structured output 58-62 % on the 2 samples reached in 3 h. That run is kept as
`output/v8_runs/EXP-46/e12/invalid_thinking_on_lfm3-1.7b/` and is not an E12 result. One-call check: thinking on 889
completion tokens (860 reasoning) in 10.8 s, off 27 tokens in 0.5 s, the same JSON.

- **Concurrent ingestion and gate (ii).** `GraphitiArm` locks per `group_id` (the same sample is never ingested twice at once) and bounds in-flight ingestions with a shared semaphore (`ingest_concurrency`, default 1; the factory passes the arm's `concurrency`, 3). Episodes inside a sample stay sequential; parallelism comes from several samples (and both arms) at once, since LM Studio serves 6 slots. The pilot takes `--concurrency N` (default 3). The slice runs with the same N, so the gated projection is `total_hours` = `total_hours_sequential` (p90 per-sample seconds x count, or p90 rate x units) / N; thresholds are unchanged. The report records `concurrency`, `ingest_wall_seconds` and per-sample `ingest_seconds`.

## Fidelity summary (plan09 step 1.12)

- **Source and commit:** official package `getzep/graphiti`, tag v0.31.2, commit `d72407d` (Apache-2.0), `external/graphiti`, pinned as `graphiti-core` 0.31.2 in `.venv-graphiti`. The arm runs the official package's `add_episode` / `add_triplet` / `search_`.
- **TOKI N1 pin check (plan09 step 1.12, 2026-11-23):** TOKI's commit `c427615` (full sha `c427615044678f4bde026745d8d28a16504868c5`, "Bump the uv group across 2 directories with 4 updates (#1473)", 2026-05-07) is an ancestor of `d72407d`. GitHub REST compare `c427615...d72407d` (read-only, HTTP 200): `status: ahead`, `ahead_by: 211`, `behind_by: 0`, `total_commits: 211`, `merge_base_commit` = `c427615`. So v0.31.2 is **after** c427615 and satisfies "pinned to Graphiti commit >= c427615" (A_foundations 5.S.4 RA1b / N1). The local clone has d72407d only (a shallow clone: `git cat-file -t c427615` fails), which is why the API was used.
- **Classified changes:**

| Change | Class |
|---|---|
| Local Reader as extractor / invalidation LLM instead of a hosted GPT-family model; temperature 0 and `max_tokens` 4096 (defaults 1 and 16384) | hardware / platform |
| FalkorDB instead of Neo4j; Qwen3-Embedding-0.6B (1024-D) instead of a hosted embedder | hardware / platform |
| Native thinking off, telemetry off | hardware / platform |
| Answering with the shared Reader, R2 contract and 4096-token first-fit packing (not Zep's prompt or answer model) | budget-matching |
| Episode granularity (sessions, 150-word chunks); one graph per sample | budget-matching |
| Search = `SearchConfig` with BM25 + cosine edges and BM25 episodes, RRF reranker, no cross-encoder, no node / community / BFS search, 20 edges and 10 episodes | method change (stated limitation): differs from Zep's published retrieval mix |
| RA1b: cached GLiNER-Relex triples through `add_triplet`, mapped `valid_at` clock | method change by design (tests structure and invalidation, not extraction); the arm is labelled RA1b, not "Graphiti" alone |

- **Pending parity check (plan A_foundations 4.7 item 3):** a small `search_` parity check, official `EDGE_HYBRID_SEARCH_RRF` vs our recipe, is specified in `output/v9_runs/EXP-62/parity_specs.md` (not run; needs FalkorDB and the Reader).
- **Note status:** complete except that parity check (the check is an addition, not a gate of E-F1 text; E-F1 requires the note with source, commit and classified changes).

## K.5a E-K3 cloud pilot attempts (disclosure)

All E-K3 attempts keep the 6 rule clauses, thresholds, 5 dev 8K BABILong samples (`data/k5a_export/k5a_input.jsonl`), `graphiti-core` 0.31.2, `Qwen3.5-2B-Q8_0`, `Qwen3-Embedding-0.6B-Q8_0` (1024-D), prompts, and scoring unchanged:

1. **Kaggle 2xT4 (`falkordb-bin` 1.4.0 wheel, `output/v9_runs/EXP-65/e_k3/report.md`):** **FAIL** — `falkordb-bin` 1.4.0 segfaulted in `QueryNode_AddChildren`, invalidating timing/search/RDB clauses.
2. **Colab T4 #1 (2 vCPU / 12 GB, 1x6 Reader slots, `--mtp 0 --cache-ram 1024`, 60-triple prefix, official `falkordb.so` / Valkey 9.2.0, `output/v9_runs/EXP-65/colab_pilot/e_k3/report.md`):** **FAIL** — 12.50 s/triple (<= 4.0) and 100.0 % CPU (< 90 %); valid 100 % (1286/1286), 0 query timeouts, searches & RDB restore identical.
3. **Colab L4 #2 (12 vCPU / 52 GB, 1x6 Reader slots, `--mtp 0 --cache-ram 1024`, 60-triple prefix, official `falkordb.so` / Valkey 9.2.0, `output/v9_runs/EXP-65/colab_pilot/e_k3_l4/report.md`):** **FAIL** — 6.82 s/triple (<= 4.0); CPU 48.82 %, valid 100 % (1286/1286), 0 query timeouts, searches & RDB restore identical.
4. **Colab A100 #3 (approved deviation; prepared, not run):** `scripts/plan09/k5a_colab_run.py` extended for `2x6` (ports 18080/18081) or `1x12` Reader slots, `--mtp 0`, `--cache-ram 1024`, official `falkordb.so` / Valkey 9.2.0, `llama-server` b12211, `TIMEOUT_MAX`/`TIMEOUT_DEFAULT` 600000 ms, and `--full-triples` (final retry; FAIL = stay cost-only).
5. **GCP a3-highgpu-1g H100 Spot #5 (planned as the last attempt; 2026-11-29):** native sm_90 llama.cpp b12211 (commit 7d7f028), 2x6 Reader slots, MTP off, cache-ram 1024, full triples, 12 jobs. 1.78 s/triple, valid 1.0, 0 query timeouts, CPU 22 %, two searches identical 12/12, but only 3/12 graphs identical after RDB save/restore (9/12 differ) and 4 triples failed in 2 ok jobs. **E-K3 FAIL** (restore clause). Graphiti is reported from the local slice, cost only. Earlier attempts: Kaggle invalid (segfault), Colab T4 12.50 s, L4 6.82 s, A100 4.65 s per triple, Colab H100 refused. Note: `k5a_lib.build_spec` also ANDs failed triples into the two-searches clause; it does not change the outcome.
6. **GCP a3-highgpu-1g H100 Spot #6 (approved deviation DEV-C4, one attempt beyond the planned cap; 2026-11-29): E-K3 PASS under disclosed deviations.** Same setup as #5 (native sm_90 llama.cpp b12211, 2x6 slots, MTP off, full triples, 12 jobs). 1.76 s/triple, valid 1.0, 0 failed triples, 0 timeouts, CPU peak 21.5 %, searches identical 12/12 and identical after RDB save/restore 12/12 (#5: 3/12). This made the K.5b slice eligible to run.

**DEV-C4 disclosure:** graphiti-core 0.31.2 (unpatched on disk) with two runtime FalkorDB fulltext wrappers in `scripts/graphiti_worker.py`: (a) ingestion and search drop symbol-only words (e.g. a bare `_`) from the fulltext query, fixing an upstream RediSearch syntax error that dropped 4 triples in attempt 5 (valid queries unchanged); (b) search only: the `group_id` clause is dropped from the fulltext query string (the Cypher `group_id` filter stays; one graph holds one group) and a `uuid ASC` tie-break is added, because FalkorDB's fulltext scores for the stock query differ on every RDB load (0/12 graphs stable across four loads of one dump; 12/12 with the wrapper; top-5 edges overlap the stock result 3-5 of 5). It is not "unmodified stock FalkorDB search". Every K.5b / test Graphiti run must use the same worker (sha256 9b8116a2...), never stock and wrapped mixed. Attempts 1-6 are all reported.
