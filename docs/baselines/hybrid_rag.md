# Baseline spec: Hybrid RAG, BM25 + dense with RRF (`hybrid_rag`)

Status: written as the target design before the arm existed; the implemented arm is `HybridRAGArm` (token-matched variant `HybridRAGTokenMatchedArm`) in `src/evaluation/literature_baselines.py`. Line numbers below refer to the code at the time of writing.

## 1. Reference papers

- Cormack, Clarke, Buttcher 2009, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR '09 (2 pages; read from the author PDF at plg.uwaterloo.ca). Its sections are not numbered beyond "1. Reciprocal Rank Fusion"; cite as "RRF paper §1, Table 1".
- Karpukhin et al. 2020, DPR (arXiv 2004.04906): the BM25 + dense *linear* combination, as a second sourced hybrid design.
- Lewis et al. 2020, RAG (arXiv 2005.11401): a fixed BM25 retriever versus the learned dense one (§4.5 "Additional Results", paragraph "Retrieval Ablations", Table 6).
- Robertson and Zaragoza 2009 (BM25), cited by both; **not read** for this spec.

### 1.1 Algorithm, step by step

| # | Step | Source |
|---|---|---|
| 1 | Build two independent rankings R = {R_bm25, R_dense} over the same passages. | RRF paper §1 ("a set of rankings R, each a permutation on 1..\|D\|") |
| 2 | BM25 ranking: lexical word-overlap score. DPR used a Lucene BM25 with b = 0.4 and k1 = 0.9, tuned on dev sets. | DPR §5 (intro paragraph, footnote 9) |
| 3 | Dense ranking: DPR's inner-product retriever (see `dense_rag.md`). | DPR §3.1 |
| 4 | Fuse: `RRFscore(d) = sum over r in R of 1 / (k + r(d))`, where r(d) is the 1-based rank of d in ranking r; sort documents by that score. | RRF paper §1 |
| 5 | k = 60 "was fixed during a pilot investigation and not altered during subsequent validation"; in the pilot (Table 1) k = 60 "was near-optimal, but the choice was not critical". | RRF paper §1, Table 1 |
| 6 | Alternative hybrid in DPR: take the union of the top-2000 of each retriever and re-rank by `BM25(q,p) + lambda * sim(q,p)`, lambda = 1.1 tuned on dev. Reported as better than either alone on most datasets. | DPR §5 (intro), §5.1 "Main Results" |
| 7 | Motivation for lexical matching: BM25 is best on entity-centric FEVER claims. | RAG §4.5 "Retrieval Ablations" |

The RRF paper fuses rankings of whole documents, with no cut-off stated for the input lists.

## 2. Target design (ours, to be implemented in S4.3)

1. Chunk with the shared chunker (`NeuralSpanRelationIngester.chunk_text`, `src/ingestion/neural_ingester.py` L801), same as Dense RAG. Chunk size is tuned on dev (plan: 128/256/512 tokens).
2. BM25 index per sample with `rank-bm25` (`BM25Okapi`). **One tokenizer function shared by indexing and querying** (planned: lowercase, `\w+` regex, no stemming, no stop-word removal; choice to confirm, see O2). Score all chunks.
3. Dense ranking exactly as the Dense RAG arm: reuse `DenseRAGArm._compute_ranking` machinery (`literature_baselines.py` L724-759) so the dense half is identical to the Dense arm.
4. RRF over the two **full** rankings (every chunk has a rank in each list), k_rrf = 60. Ties broken by chunk position (earlier first) for determinism.
5. Then the usual pipeline: top-k (Section 7) or rank-order first-fit packing under B (Section 8, `pack_first_fit_exact`, `src/evaluation/budget.py` L318), shown in document order, one Reader call under the shared JSON contract. The arm should subclass `_BudgetedPassageMixin` (L303) and return `RankedCandidates` (L145) so `arms_distinct` and the fidelity traces work.

## 3. Deviation table (target design versus the papers)

| Step | Paper (section) | Ours (file:function/line) | Deviation | Why / impact |
|---|---|---|---|---|
| BM25 implementation | Lucene BM25 (DPR §5 fn 9); Wumpus-based rankers in RRF pilots (RRF paper §1) | planned: `rank-bm25` `BM25Okapi` in the new arm (not yet in code) | Pure-Python library instead of Lucene; no stemming/stop-words unless tuned | Plan implementer note (S4): `rank-bm25` added to `requirements.txt` and `pyproject.toml`. Scores differ slightly from Lucene. |
| BM25 parameters | b = 0.4, k1 = 0.9, tuned on dev (DPR §5 fn 9) | planned: `rank-bm25` defaults, optionally tuned on dev | Not yet fixed; package defaults are k1 = 1.5, b = 0.75 per my recollection of the package, **not verified in this environment** (package not installed) | O1. Dev tuning must stay on the dev split. |
| Dense half | Trained DPR bi-encoder (DPR §3.1) | Qwen3-Embedding-0.6B, 256-d, cosine (`literature_baselines.py` L736) | Same deviations as `dense_rag.md` | Identical dense half keeps "what hybrid adds over Dense" interpretable. |
| Fusion rule | RRF with k = 60 (RRF paper §1) | planned: RRF over full rankings, k_rrf = 60 | none planned | k = 60 is the only well-sourced value. Paper says the choice is not critical; a dev sweep over {10, 30, 60, 100} is optional, not required. |
| Fusion alternative | Linear score combination, lambda = 1.1 (DPR §5) | not used | RRF chosen by the plan (S4 task 3) | RRF needs no score calibration between BM25 and cosine scores. |
| Input depth | Whole rankings (RRF paper §1); DPR top-2000 union (DPR §5) | full rankings of all chunks of the sample | none beyond scale | Per-sample documents are small enough to rank everything. |
| Chunk unit and k | 100-word blocks (DPR §4.1) | tuned on dev: 128/256/512 tokens, k per budget (plan S4.3) | Tuned, not fixed | Dev split only, dev hash recorded in the run config. |
| Reader | n/a | shared Reader, JSON contract R2 (`src/core/reader_call.py` L23; `backbones.py` L55) | Same as every arm | Same contract for every arm. |
| Order of evidence | By fused rank | document order after selection | Same convention as the other passage arms | Shared protocol. |

## 4. Hyper-parameters

| Parameter | Paper value (section) | Ours | Source of our value |
|---|---|---|---|
| RRF constant k | 60 (RRF paper §1, Table 1) | 60 | the paper; no tuning planned |
| BM25 k1 | 0.9 (DPR §5 fn 9) | library default or dev-tuned | to be fixed in S4.3 (O1) |
| BM25 b | 0.4 (DPR §5 fn 9) | library default or dev-tuned | to be fixed in S4.3 (O1) |
| Tokenizer | Lucene analyzer (DPR §5) | lowercase `\w+`, shared by index and query | design choice, S4 implementer note requires index/query symmetry |
| Chunk size | 100 words (DPR §4.1) | {128, 256, 512} tokens, picked on dev | plan07 S4.3 |
| k / token budget B | 20-100 (DPR §3) | per budget, picked on dev | plan07 S4.3 |
| Linear weight lambda | 1.1 (DPR §5), only if the DPR variant is added | not used | n/a |

## Open questions recorded during development

- O1. `rank-bm25` defaults (k1, b, epsilon) and its tokenizer expectations are from memory; verify after `pip install` and record in the run config. DPR's tuned (0.9, 0.4) are a sourced alternative to try on dev.
- O2. The shared tokenizer (lowercase, `\w+`) is my proposal. Identifier-heavy suites (F5 decoys, numbers) may want to keep digits and hyphenated tokens; decide before indexing, because index and query must match.
- O3. Should chunk size apply to Dense RAG as well so Dense and Hybrid share the unit? The plan tunes both on dev; the spec assumes both use the tuned value per budget.
- O4. The RRF paper is a 2-page note whose only numbered heading is "1"; there are no finer section numbers to quote. Table 1 is the k sweep (MAP versus k, 0 to 500).
- O5. Hybrid is also the planned retrieval of the LLM-Modulo-with-tools arm (plan07 S4 task 5), so any change here propagates there.

## Update plan09 step 1.12 (stale header superseded)

The status line above is stale: the arm exists as `HybridRAGArm` (`src/evaluation/literature_baselines.py`, grep the class; line numbers drift), registered as `hybrid_rag`, `ARM_ARCHITECTURE_CONFIGS`, in `ALL_ARMS`. Implemented as designed: `rank_bm25.BM25Okapi` with the shared `bm25_tokenize` (index and query), full rankings fused with `rrf_fuse` (`RRF_K` = 60), dense half = `DenseRAGArm` machinery, chunk size and `top_k` per budget from `output/v7_runs/EXP-36/dense_hybrid_tuning.json` (dev only, split hash recorded). On corpus suites the BM25 index is built once per corpus (`corpus_store.bm25_scores`). Only chunks with BM25 score > 0 take part in the lexical ranking of the fusion. Open questions O1-O3 are resolved by the tuning file and the code; re-check the exact tokenizer and BM25 defaults against `bm25_tokenize` before the paper quotes them.

## Fidelity summary

- **Source and commit:** no official code for "Hybrid RAG"; re-implemented from Cormack et al. 2009 (RRF) with DPR / RAG as design references. Library: `rank-bm25` (`BM25Okapi`). Not named after a system.
- **Classified changes:**

| Change | Class |
|---|---|
| `rank-bm25` instead of Lucene BM25; package-default or dev-tuned BM25 parameters | hardware / platform (library choice) |
| Qwen3-Embedding-0.6B 256-d dense half instead of the trained DPR encoders | method change (stated limitation, same for `dense_rag`) |
| Chunk size and k chosen on dev per budget; packing under B = 4096 by `pack_first_fit_exact`; shown in document order | budget-matching |
| A.6 token-matched variant (plan09): packing flag fills the arm up to Dentate's packed-token count per row | budget-matching (control arm, to be added in step 3.9; same note applies) |
| Shared Reader and R2 contract | budget-matching |
