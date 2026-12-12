# Baseline spec: LLM-Modulo (`llm_modulo_raw`, planned `llm_modulo_tools`)


- Paper: Kambhampati, Valmeekam, Guan, Verma, Stechly, Bhambri, Saldyt, Murthy, *Position: LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks* (arXiv 2402.01817v3, ICML 2024 position track). Section numbers read from the arXiv HTML.
- Reference code (named in the arm docstring, `literature_baselines.py` L1303): `external/LLMs-Planning`, commit `fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284`. Its README line 6 identifies `llm_planning_analysis/back_prompting_parallel.py` as "an implementation of the LLM-Modulo framework".
- Ours: `LLMModuloRawArm` in `src/evaluation/literature_baselines.py` (L1302-1594). Registry: `ARM_ARCHITECTURE_CONFIGS["llm_modulo_raw"]` L483-494.

## 1. Algorithm in the paper

The paper is a position paper. It defines an architecture, not a numeric recipe, so the "algorithm" is the loop of §3 (Figure 3).

| # | Step | Section |
|---|---|---|
| 1 | The user (with LLM help) supplies a problem specification. | §3 (Fig. 3, step 1), §3.4 ("Third, ... incomplete problem specification (Step 1)") |
| 2 | The LLM generates a first candidate plan from the specification (step 2 in Fig. 3). "The loop starts with the LLM getting the problem specification and generating its first plan candidate." | §3, §3.4 |
| 3 | A bank of critics evaluates the candidate. **Hard critics** check correctness (causal, timeline, resource constraints, unit tests; for PDDL planning based on VAL; may be simulators). **Soft critics** check style/preferences and may be LLM-based. Soundness of the whole system is inherited from the hard critics. | §3.1 "Critics/Verifiers" |
| 4 | If all hard critics sign off, the candidate is returned. Otherwise critics give feedback at one of three levels: "No, try again" / "...here is one thing wrong" / "...here are all the things wrong", and may be **constructive** (suggest sub-plans, e.g. via partial planners). | §3.1 |
| 5 | Optional **reformulators** (LLM-supported) translate the candidate into each critic's formal representation. | §3.1 "LLMs as Reformulators" |
| 6 | The **Meta (Backprompt) Controller** pools the critiques and passes a processed version to the LLM as the next prompt: round-robin, LLM-summarised, or diversified prompts (step 5 in Fig. 3). Loop back to step 2. | §3.2, §3.4 |
| 7 | Humans take part only "once per domain" (acquiring the domain model for the critics) and "once per problem" (refining the spec), not in the inner loop. | §3.3 |
| 8 | Reported results: Blocksworld reaches 82% within 15 back-prompting rounds with VAL as critic, Logistics 70%, Mystery Blocksworld about 10%; travel planning with automated critics and a limit of 10 back-prompting cycles. | §4 |

Design statement quoted for the equal-tools rule: "the underlying architecture is a Generate-Test-Critique loop, with the LLM generating candidate plans and a bank of critics critiquing the candidate" (§3). Sound external critics are what makes it LLM-Modulo; an LLM that only critiques itself is explicitly excluded by §2.2 ("LLMs cannot verify plans and thus cannot improve by self-critiquing").

Reference implementation (not the paper): `external/LLMs-Planning/llm_planning_analysis/back_prompting.py` runs query, LLM response, plan extraction, VAL validation, validation message as next query, until valid or `threshold_feedback_amount = 15` rounds (function `get_repeated_verification` L366, loop L374; default 15 at L366).

## 2. What our current arm does (`llm_modulo_raw`)

Per sample (`evaluate_sample`, L1435-1594):

1. Chunk with the shared chunker (L1443), dense top-5 chunks by cosine (L1452-1465), document order (L1465). No hybrid, no budgeted path (the signature has no `token_budget`, L1435; the Section 8 mixin is not used).
2. One Reader call on `Context Passages: ... Question ... Answer:` (L1482-1487, L1506-1509), shared JSON contract.
3. **Critic** = `_critique_candidate` (L1339-1433), a set of string heuristics, no solver:
   - PlanBench (`planbench_mystery_relaxation`): if `plan_spec` exists, `evaluate_plan_validity` (`src/evaluation/metrics.py` L204) simulates the plan. This is the only real hard critic; it is an in-repo simulator, not VAL, and it also serves as the scorer-side validity check.
   - ProofWriter: output must be one of true/false/unknown (L1364-1372). Format check only; no logic.
   - Data-driven choices: answer must be one of `sample.metadata["choices"]` when present (L1375-1382).
   - Empty answer (L1385-1389).
   - "unknown" rejected when at least 2 query tokens appear in the retrieved text (L1394-1409).
   - Grounding: answer needs a 3+ character token present in the retrieved text unless yes/no (L1412-1418). Lexical, not logical.
   - Recency warning for state-tracking suites (babilong, longmemeval, long_variable_tracking...) when the answer appears only in the first retrieved chunk and update markers appear in the last (L1421-1431).
4. Repair loop: while the critique is not None and rounds < `max_repair_rounds` = 2 (L1318, L1524): re-prompt with the previous draft and the critique (L1527-1532), re-run the Reader, critique again.
5. If the Reader is offline it returns "unknown" and refuses under `require_cache` (L1553).

So the current "critics" are weak and mostly lexical. Only PlanBench has a simulator. There is no ledger resolver, no Horn solver, no planner, and no memory. Dentate's strong critics are not available to this arm.

## 3. Deviation table (current arm versus the paper)

| Step | Paper (section) | Ours (file:function/line) | Deviation | Why / impact |
|---|---|---|---|---|
| Hard critics | Sound external verifiers (VAL, simulators, unit tests) (§3.1) | `_critique_candidate` L1339-1433: one simulator (PlanBench) plus lexical/format checks | Mostly not verifiers; most suites have no sound critic | The arm is "LLM plus heuristics". It does not give the soundness property of §3.1, so it is not a fair LLM-Modulo baseline. Fixed by the equal-tools rule below. |
| Critic domain knowledge | Critics hold a domain model, acquired once per domain (§3.3) | Suite names hard-coded in the critic (L1351, L1364, L1421) | Suite-keyed switches | A baseline-side hardcoding audit (plan07 S4.8) flags this. |
| Soft critics | Optional, may be LLM-based (§3.1) | none | none needed | Allowed by the paper. |
| Feedback level | Up to "all the things wrong" (§3.1) | One critique string per round (L1527-1532) | Single message, not pooled | Meta controller reduced to "append the first critique". |
| Meta controller | Round-robin, LLM-summarised or diversified prompts (§3.2) | Fixed template: draft plus critique (L1527-1532) | No pooling, no diversification | Weaker than the paper; matches the reference code's simple "validation message as next query". |
| Reformulators | LLM translates candidates into critic formats (§3.1) | none; the critic parses the raw answer string | Absent | PlanBench plan parsing is inside `evaluate_plan_validity`. |
| Loop length | 15 back-prompting rounds for Blocksworld, 10 for travel (§4); reference code 15 (`back_prompting.py` L366) | `max_repair_rounds = 2` (L1318) | 2 instead of 10-15 | Chosen to equal Dentate's K <= 2 (`modulo_critics.py` docstring L8). Equal-effort with Dentate, but far below the paper's loop length. Open question O2. |
| Spec / context | Problem spec given in full (§3) | Dense top-5 chunks only (L1452-1465) | Evidence is retrieved, not the full spec | Plan07 S4.5 changes retrieval to the hybrid arm's. For PlanBench the spec (domain description) must not be dropped by retrieval. |
| Budgeting | n/a | No Section 8 path | Cannot run under the equal-budget protocol | Needs the `_BudgetedPassageMixin` interface (L303) or a wrapper, S4.5. |
| Reader | n/a | shared Reader, R2 (`reader_call.py` L23; `backbones.py` L55) | none | Same contract for every arm. |

## 4. Plan07 target: LLM-Modulo with tools

- Equal-tools rule (plan07): any symbolic tool Dentate uses at inference time (planner, ledger resolver, Horn fixpoint) is also available to the LLM-Modulo arm through the same critic interface. This matches the paper: critics are external and sound (§3.1).
- Interface: `CriticVerdict` (`src/verification/modulo_critics.py` L46; fields `passed`, `critic_name`, `symbolic_derivation`, `conflict_explanation`, `constructive_backprompt`, `metadata`; deliberately no `replacement_answer`). Critics: `QuantitativeLedgerCritic` (L117), `ASPHornLogicCritic` (L589), `StateTransitionBFSCritic` (L1369), coordinated by `MemoryGroundedModuloBank` (L1739; `verify_candidate` L1785, `pre_decode_derivation` L1752).
- New arm `llm_modulo_tools`: hybrid retrieval (S4.3) + the same critic objects, with `constructive_backprompt` fed back as the next prompt (paper §3.2). The unit test required by the S4 gate: it calls the same critic objects as Dentate.
- `llm_modulo_raw` stays only as the "no tools" ablation row.
- Memory-internal critics (S5b, acting inside retrieval over Dentate's memory) are not given to LLM-Modulo, which has no memory.
- Difference to keep in mind: the bank's `verify_candidate` takes memory structures (`edges`, `nodes_by_cid`, `unary_attributes`; L1785-1793) that Dentate builds at ingestion. A memoryless baseline has to produce them some other way (see O1).

## 5. Hyper-parameters

| Parameter | Paper value (section) | Ours | Source of our value |
|---|---|---|---|
| Max back-prompt rounds | 15 (Blocksworld, §4); 10 (travel, §4); reference code 15 | 2 | `LLMModuloRawArm.__init__` L1318; chosen to match Dentate K <= 2 (no recorded tuning) |
| Retrieved chunks | n/a (full spec) | 5 (dense) | L1452-1465 |
| Hard critic | VAL (PDDL) (§3.1) | in-repo simulator for PlanBench only | `metrics.py` L204 |
| Feedback granularity | three levels (§3.1) | one message | L1527-1532 |
| Reader contract | n/a | R2 JSON | `backbones.py` L55 |

## Open questions recorded during development

- O1. How does a memoryless LLM-Modulo arm obtain `edges` / `nodes_by_cid` for `MemoryGroundedModuloBank.verify_candidate` (L1785)? Options: run the same ingestion (then it has Dentate's extractor and is no longer "raw"), or give the critics a text-only entry point. This decides whether "same critics" is literal. Not decided here.
- O2. Is K <= 2 acceptable for the faithful row? The paper and the reference code use 10-15. A K sweep (2, 5, 10) on dev would show whether the baseline is under-looped. If compute is limited, state K = 2 as an equal-effort choice.
- O3. The paper is a position paper with no released benchmark protocol for our non-planning suites; the faithful part is only the loop and the sound-critic requirement. Say so in the paper.
- O4. The reference code scores plans with VAL (`get_val_feedback`), whereas our PlanBench critic uses the in-repo simulator `evaluate_plan_validity`. Whether VAL (`external/LLMs-Planning/planner_tools`) is wired for scoring is in plan07 The parity scope and was not checked here.
- O5. `ARM_ARCHITECTURE_CONFIGS["llm_modulo_raw"]` says "Raw text chunks + generate-test-critique self-correction loop (K<=2)" (L491); "self-correction" contradicts §2.2 of the paper if the critic is the LLM itself. In the code it is not (the critic is deterministic), so only the label is misleading.
- O6. I did not read Valmeekam et al. 2023c (Table 4 results cited in §4), nor the travel-planning follow-up; only what the position paper says about them.

## 6. Corpus setting (plan07 R3: musique_corpus, 2wikimultihopqa_corpus, hotpotqa_corpus)

- The R3 suites use the HippoRAG 2 open-corpus protocol: every question retrieves over one shared corpus (musique 11,656 passages / 1.35M tokens; 2wiki 6,119 / 0.68M; hotpotqa 9,811 / 1.30M), with the passage as the unit. The corpus is ingested once into a shared store (`data/cache/stores/<extractor_id>/corpus/<corpus_id>/`, `src/evaluation/corpus_store.py`, built by `scripts/ingest_all.py`).
- `llm_modulo_tools` keeps its hybrid retrieval, now over the whole corpus (BM25 index and passage embeddings built once per corpus). Its critics do NOT get the whole corpus graph: a 1.35M-token graph is not "the document". They get the extracted graph of the passages the arm retrieved (the first-fit packing of its hybrid ranking under B, or the top-k without a budget), so the critic sees what the Reader sees, as in the per-question setting. `critic_graph_source` is `corpus_subgraph` in the trace.
- The same rule holds for `oracle_critics` (graph of the gold passages) and `base_llm_critics*` (graph of the passages visible in the head_tail window). Stream 1 is computed from that scoped graph before packing, so the final window can lose an edge passage whose facts stay in the critic graph (the graph is a superset of the visible text).
- `llm_modulo_raw` (and `decision_rag`) chunk `sample.context_text`, which is empty on corpus suites; the runner refuses them there rather than run them on nothing.


## Update plan09 step 1.12: stale statements and fidelity status

- **Stale status above:** `llm_modulo_tools` now exists (`LLMModuloToolsArm`: hybrid retrieval plus the shared critic bank `MemoryGroundedModuloBank`; grep the class, line numbers drift); `llm_modulo_raw` stays as the no-tools ablation row; section 4 is implemented (`tests/test_plan07_arms.py::test_critic_arms_use_the_same_bank_on_the_full_store` passed in EXP-36). O1 (how the memoryless arm gets `edges` / `nodes_by_cid`) was resolved in plan07 by the rule of section 6: critics get the extracted graph of the passages the arm retrieved.
- **State plainly (plan09 4.7 item 2):** `llm_modulo_tools` uses **Dentate's critic bank** (every symbolic tool Dentate uses at inference time is given to the LLM-Modulo arm through the same interface). It is LLM-Modulo with Dentate's critics, not with the reference code's VAL-only critic, except that VAL is the reference critic for PlanBench (parity specs section 3).
- **Source and commit:** the paper is a position paper (arXiv 2402.01817v3); no official implementation of our setting exists. Reference code `external/LLMs-Planning`, commit `fc638a1aff7df3fe7a1a1d289fa2c04cc24dc284` (`llm_planning_analysis/back_prompting.py`, VAL in `planner_tools/VAL`): read-only reference; the loop is re-implemented. Arms are named `llm_modulo_raw` / `llm_modulo_tools` and called "LLM-Modulo style" in the paper text.
- **Classified changes:**

| Change | Class |
|---|---|
| Local Reader instead of GPT-4 class models; llama-server / LM Studio serving | hardware / platform |
| K = 2 back-prompt rounds (`MAX_CRITIC_ROUNDS`) instead of 10 to 15 | budget-matching (equal to Dentate's K <= 2). The K sweep 2 / 5 / 10 / 15 on dev (`parity_specs.md` section 3) reports whether the baseline is under-looped; E-F1: the paper uses the K the sweep shows at the shared budget, or states K = 2 as a budget limitation |
| Hybrid retrieval and packing under B = 4096 instead of the full problem spec | budget-matching |
| Critic bank = Dentate's `MemoryGroundedModuloBank` (not VAL) outside PlanBench; `llm_modulo_raw` critics are lexical / format heuristics plus the in-repo simulator on PlanBench | method change (disclosed; the equal-tools rule requires it) |
| One critique message per round instead of pooled / round-robin / summarised meta-controller | method change (matches the reference code's "validation message as next query") |
| No reformulators, no soft critics | method change (allowed by the paper) |
| PlanBench scored by the in-repo simulator `evaluate_plan_validity`, not VAL | method change until the VAL parity (section 3 of the specs) passes |

- **Critic-bank sibling arms (same classification):** `base_llm_critics`, `base_llm_critics_window` (head_tail window plus the shared bank, K <= 2) and `oracle_critics` (gold passages plus the bank) are controls built from the same critic mixins; they are named after what they are, not after LLM-Modulo. Shared bank: method change by design; K <= 2 and B = 4096: budget-matching; local Reader: hardware / platform.
- **Parity of validation messages vs `back_prompting.py`:** specified, not run (`output/v9_runs/EXP-62/parity_specs.md` section 3). The K sweep needs a separate flag; the constant `MAX_CRITIC_ROUNDS` and the range check in `LLMModuloToolsArm` must not be changed.
