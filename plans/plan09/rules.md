# plan09 decision rules and budgets (pre-registered)

> Committed unchanged in step 0.5 (session A), together with `output/v9_runs/predictions.md`, before any plan09 run
> (G18). After that commit this file is **never edited**; a rule that proves unworkable goes to `decision-auditor`
> and the deviation is logged in `output/v9_runs/notes.md` and the handoff. Each session file lists the rules it applies. Copy a rule
> verbatim into every worker brief and Opus packet that depends on it. Section references (§5.U, step numbers) are
> explained in `README.md` ("Old section numbers").
>
> **Timing disclosure (state it in the paper).** E-S6 and E-N4 were written before any plan08 S7 result. Every
> other rule here — in particular E-P1 (row groups), E-R0, E-D1, every E-A* rule, E-O1d, E-A17 and E-K4 — was
> written on 2026-11-19 … 2026-11-23, after the plan08 S7 test numbers were seen. They are pre-registered for
> plan09 (committed before any plan09 run) and decide on dev data only (G16).


**Row groups and Reader (§1, §5.A)**

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-P1** | Row groups | Written 2026-11-22, after the plan08 S7 results were seen (stated in the paper). Headline groups as in "Definitions". On state groups: Dentate − best baseline with paired 95 % CI. On controls: non-inferiority, lower 95 % CI bound of Dentate − best baseline ≥ −3 pp per row (−2 pp pooled). The plan08 seven-row macros are reported in the supplement for every block. |
| **E-D1** | A.16 deterministic serving | On the grid (50 prompts × 3 repeats, cache bypassed): `S_dev` = the fastest cell whose raw output is identical across all 3 repeats on ≥ 98 % of prompts **and** whose score flips on ≤ 1 % of prompts. If no cell qualifies: the cell with the lowest score-flip rate whose throughput is ≥ 50 % of the fastest cell's; then every dev decision on a changed-prompt set under 200 rows is read on the mean of 2 runs per prompt (cache bypassed for the second run), and the paper reports the measured flip rate. A switch from LM Studio to `llama-server` is a platform change (G40): step 3.0 re-runs the plan08 configuration on `S_dev`, and no plan08 number is mixed with a plan09 number in one comparison. |
| **E-R0** | A.15 Reader switch | On the 50 prompts, served with `S_dev`, cache bypassed: (i) thinking off honoured (no reasoning content after A.1 extraction) and R2 parse rate ≥ 99 %; (ii) MTP on × 2 vs MTP off × 2: cross-condition answer disagreement ≤ within-condition disagreement + 5 pp, and accuracy difference CI inside ± (run-to-run difference + 3 pp); (iii) the longest LongMemEval_S dev Base (full) prompt is served without truncation with at least 1 slot (full-context arms then run at the largest slot count whose per-slot context fits, G42, recorded in notes); (iv) median s/question ≤ LFM3's at the same slots. Pass all → `R_dev` = Qwen3.5-2B. (ii) fails → retry once with MTP off (then (iv) is re-measured); (i) or (iii) fails → LFM3 stays `R_dev`, Qwen3.5-2B becomes a test block in 4.4. (iv) alone fails → `R_dev` = Qwen3.5-2B anyway, the slower throughput is logged and the D-GPU projection uses it (the user may revert in a later session). If `R_dev` = LFM3, the E-D1 grid is re-run for LFM3 (≈ 1 h) and `S_dev` is LFM3's cell. |
| **E-R1** | Transfer check | A guard, not a selection: no lever is chosen on Qwen3.5-4B or LFM3. On 30 dev ids per main row, for each of the two Readers, the candidate plan09 configuration must not lose to the plan08 frozen configuration by more than 5 pp pooled (lower bound of the paired 95 % CI ≥ −5 pp); the state-natural delta vs Hybrid is reported against plan08's −5.5 pp (Qwen3.5-4B). If pooled loses > 5 pp, the `decision-auditor` names the responsible item from the per-row deltas; NO-GO removes it; the user may overrule; the result is flagged "Reader-specific". |

**Typed store (§5.U)** — all decided on dev data, before any test row is read

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-O1** | U.1 typed gate | CPU. On the judged T5 set (the plan08 pairs plus the step 1.18 extension; every clause that names genuine updates is read only if the set holds ≥ 30 judge-2 pairs, else reported as counts and decided on the precision clauses alone): precision of retained closures ≥ 2× the base precision and ≥ 20 %; bAbI–bAbI retention ≥ 95 %; G14 and G33 clean. Pass → default view and certificate filter (flagged; G21 equality with the flag off). |
| **E-O1b** | U.1b modality gate | On the judged T5 set (as E-O1) + the 200-item modality stress slice (step 1.18). Modality Leakage Rate (MLR) = share of the slice's non-asserted items (negation, hedge, question / future) whose edge would open or close a Tier-1 interval: Modality Leakage Rate falls ≥ 60 % relative (or to ≤ 10 % absolute) AND T5 closure precision rises (paired CI above 0) while retaining ≥ 95 % of judge-confirmed genuine updates and of bAbI–bAbI assertions; G33 clean. Pass → enabled on Tier-1 writes (flagged). The encoder (Q18) is chosen on the stress slice's first half and the rule read on the second half. |
| **E-O1d** | U.1d contradiction-gated closure | On the judged T5 set (as E-O1). τ fixed on the first half of the judged T5 pairs (maximise closure precision subject to ≥ 90 % retention of judge-confirmed genuine updates on that half). On the second half: closure precision rises (paired CI above 0) and FSR falls ≥ 30 % relative, with ≥ 90 % of genuine updates retained; on bAbI–bAbI pairs ≥ 95 % of updates retained. If only the bAbI clause fails, the gate is limited to relations the cardinality audit marks uncertain and the rule is re-read once on that scope. Pass → enabled before closure (flagged; G21 off-equality). Stacked after U.1b; their joint effect is what 3.2 measures. |
| **E-O1c** | U.1c pre-closure canonicalisation | Open-slot alias duplicates on LongMemEval dev fall ≥ 15 % OR Boxes `AmbiRef` Stream 1 accuracy rises ≥ 2 pp, with 0 false merges on bAbI–bAbI and no regression on Boxes base. Pass → enabled before closure (flagged). |
| **E-O2** | U.2 v10 + two tiers | **Sample gate** (300 chunks per R1–R4 row + LongMemEval dev, the 100-fact RTPC slice, Boxes RA3): (i) gold-triple recall of **Tier 1 ∪ Tier 2** ≥ v9 − 2 pp (Tier-1-only recall reported; if step 3.1b removed graph retrieval, (i) and (iv) are void and the gate is (ii) + (iii) — the K.2 build caches raw scores, so the tiers are assembled on CPU after 3.1b and 2.4 never waits for it); (ii) Tier-1 T5 closure precision ≥ 50 % (and ≥ 5× v9's 6.0 %) with FSR down ≥ 50 % relative, while retaining ≥ 90 % of judge-confirmed genuine updates and ≥ 95 % of bAbI–bAbI updates; (iii) mean RTPC Jaccard ≥ 0.70 and above v9; (iv) only if graph retrieval survived 3.1b: Tier 1 + Tier 2 average degree and clustering ≥ 90 % of v9. Pass → K.2 full builds. **Adopt** if the dev Reader run (3.2) gives pooled R1–R4 + LongMemEval_S non-inferiority (lower 95 % CI ≥ −1 pp), BABILong qa1–3 lower bound ≥ −2 pp, and LongMemEval_S + Boxes Layer-3 `r_cur` rises. Else v9 stays and the property file is reported as declarative only. |
| **E-L3** | Layer-3 + 4-bucket reporting | Report-only (0 Reader GPU h): `r_cur`, `r_stale`, FSR, `value_at(t)`, `closure_F1`, `ledger_EM`, `abstention_F1`, Boxes RA3 (all splits), Layer-2 topology and the 4-bucket decomposition for v9 vs v10 and every arm with a store; LongMemEval values labelled "proxy" (§5.U). |

**ARV (§5.V)** — decided in step 3.3, on the decision baseline after 3.2

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-V1** | ARV verdict quality | On dev (all R1–R4 ids + LongMemEval_S dev), decision baseline after 3.2. **Certified precision** = share of CERTIFIED answers correct under the official scorer. Pass if ≥ 95 % pooled, ≥ 90 % on every state-natural row with ≥ 20 certified answers, coverage ≥ 40 % pooled, and CONTRADICTED precision (share of contradicted answers that are wrong) ≥ 80 %. Hybrid + ARV reported alongside. Fail → ARV is reported as a diagnostic with its numbers (H4 fallback). Re-read once on the frozen configuration in 4.2 (report-only). |
| **E-V1b** | V.2b NLI check | GLiNER-only ARV vs GLiNER + `mDeBERTa-v3-base-mnli-xnli`. Adopt V.2b if it catches ≥ 10 % more wrong answers (or raises CONTRADICTED recall ≥ 5 pp) while keeping certified precision at the E-V1 bar and false contradictions on correct answers ≤ 2 %. |
| **E-V3** | Claim-level faithfulness | ARV per-claim verdicts vs the G24 judge on 300 sampled reasoning claims. Reader-independent faithfulness metric if Cohen's κ ≥ 0.6, else diagnostic only. |
| **E-N2** | V.6 certificate faithfulness | Report-only. Soundness violations (a value not derivable from its witness) = 0, else bug reports; necessity and sufficiency rates per suite for Dentate and the RA1b slice. Strengthens E-V1 if necessity separates certified correct from certified wrong answers (≥ 80 % vs ≤ 50 %). |

**Publication strength (§5.S)**

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-S1** | S.1 fidelity (all arms, G37) | Not a lever; adopted when its checks pass. (i) Judge: Gemini Flash (G24, calibrated by A.14) with LongMemEval's official per-type `evaluate_qa` prompts; agreement with a 60-item Opus spot check on dev (stratified by type, incl. 10 abstention, 6 preference) κ ≥ 0.75, else Haiku fallback, else EM stays primary and the judge is diagnostic. (ii) `unknown` counts as abstention; unit test on the 6 dev `_abs` rows. (iii) Timestamps in every arm's passages and the question date in every arm's prompt, official format; G21 test that suites without metadata timestamps are byte-identical. Report EM and judge, old and new, for every arm. |
| **E-S2** | S.2 TT | Headroom first (CPU): share of LongMemEval_S dev KU + TR rows where TT produces a view ≥ 15 %; else stop, "no headroom". Adopt if, against the decision baseline with S.1, judge accuracy on dev KU + TR rises (paired CI above 0), no other LongMemEval type drops > 5 pp, and every suite without metadata timestamps is byte-identical. |
| **E-S3** | S.3 CV | On all R1–R4 dev + LongMemEval_S dev: (i) authority precision (share of authority-marked Stream 1 values equal to the gold-consistent value, plan08 A.5 T2 protocol) rises; (ii) pooled accuracy non-inferior (lower bound of the paired 95 % CI ≥ −0.5 pp); (iii) qa1 + qa2 + qa3 accuracy drops ≤ 2 pp (E21a changed-prompt clause). Adopt if all three hold. Render variant: (b) "uncertified omitted" is chosen unless (a) beats (b) on the state rows with a paired 95 % CI above 0 (fewer tokens and the by-construction fallback win ties). (iv) Reported, not deciding: the same comparison on the LFM3-1.7B and Qwen3.5-4B slices, Dentate − Hybrid with and without S.3. |
| **E-S4** | S.4 KM postulates | Report-only. Pass if Dentate violates 0 of the pre-written U1–U6 property cases and 0 of the separate-property cases (frame persistence, shuffle convergence, update vs correction), the reference spec equals the frozen views on 100 % of dev Stream 1 values with a slot, and the proof of U1–U8 for ◇ is checked by Op:spec-author and the `decision-auditor`. A violation is fixed byte-identically on frozen dev traces, or becomes a lever under E21 / E21a. RA1b Graphiti violation rates (incl. TOKI N1) are descriptive. |
| **E-S5** | S.5 PU (with A.13) | Adopt if LongMemEval_S + corpus-row dev pooled accuracy rises (paired CI above 0) OR T4 judge sufficiency rises ≥ 4 pp with pooled accuracy non-inferior (lower 95 % CI ≥ −0.5 pp), and no R1–R4 dev suite drops > 2 pp. Secondary, reported: T4 sufficiency and RA2 yes-rate vs Hybrid / HippoRAG 2. |
| **E-S6** | S.6 best-baseline reading | Written before any plan08 S7 result. If on BABILong the CI of Dentate − LLM-Modulo (tools) contains 0 or favours LLM-Modulo, claim H1 becomes "derived views carry the gain and are portable across retrieval stacks", and "beats the best baseline" is not claimed on that row. Otherwise both statements are made. |
| **E-S7** | S.7 StructMemEval | Measurement only (G22); prediction committed before the first run (G18); every equal-budget arm, frozen plan09 configuration on test; reported per category (Tree / State / Ledger) with Layer-3, whatever the sign. Dev results (3.7) may reveal defects (fixed under E-A1), never tune levers. |
| **E-S8** | S.8 render vs mechanism | Report-only, pre-registered: render term and mechanism residual with paired 95 % CIs, per question class (current / provenance) and pooled. Mechanism residual CI above 0 → "the interval / functional-slot mechanism adds accuracy beyond presentation"; CI spans 0 → H1 fallback wording; the binary-flag arm decides whether intervals matter for provenance questions. |
| **E-S9** | S.9 baselines | Report-only; predictions committed first. All three arms join the main tables with paired CIs against Dentate. If the supersession filter is within the CI of Dentate on the state rows, the paper may not claim that stating the current value adds anything beyond filtering stale evidence; if date-recency Hybrid is within the CI on LongMemEval KU + TR, the paper attributes the KU / TR gain to the dates (S.1), not to the store; if EdgeMem-style is within the CI on the state-natural rows, the paper says state tracking does not help there. |

**Analyses (§5.N), language (§5.M), fidelity (§5.F)**

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-N3** | N.3 SEV (Tier 2) | (i) CPU on decision-baseline traces: proceed only if ≥ 30 % of remaining qa1–qa3 + LongMemEval errors answer a value from a sentence the audit marks stale, and ≤ 2 % of correct answers have a stale tag on their supporting sentence. (ii) One GPU dev run: pooled R1–R4 + LongMemEval_S dev accuracy rises (paired CI above 0), qa1–qa3 pooled accuracy rises ≥ 2 pp, E21a clause holds. |
| **E-N4** | N.4 dose–response | Pre-registered before any S7 number was read: on the plan08 S7 traces the slope of stale-value leakage against k is lower for Dentate than for Hybrid and Base (full) (bootstrap CI of the slope difference excludes 0). Reported whatever the sign; plan09 test blocks descriptive. |
| **E-M0** | M.1 audit + G33 lint | Pass when `tests/test_language_neutrality.py` (created in step 1.3) passes on branch `plan09` with all new plan09 code, with zero new lexical rules outside the audited allowlist. |
| **E-F1** | Baseline fidelity | Each arm in a main table has a fidelity note with source + commit and classified changes (G41) before its test run. HippoRAG 2 parity: Recall@5 within ±2 pp and top-5 Jaccard ≥ 0.85 vs official on all three corpus suites, else the official package is wrapped as the arm and re-run in 4.2, with the change disclosed. LLM-Modulo: the K sweep is reported; the paper uses the K the sweep shows at the shared budget, or states K = 2 as a budget limitation. |

**plan08 follow-ups (§5.A)** — written 2026-11-22 after the S7 results; committed in step 0.5; dev data only

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-A1** | A.1 harness fixes | Pass when each defect has a failing-then-passing test and every unaffected row's first prompt is byte-identical (G21). Touched S7 rows re-scored on CPU; old → new logged; plan08 numbers stay in the plan08 report. |
| **E-A2** | A.2 Qwen triage | Report-only. Expectation: ≥ 50 % of Qwen3.5-4B's natural-row losses to Hybrid are rows where the precedence sentence was present and the Stream 1 value was not gold. If so, E-S3 (iv) is the test; if not, the loss is stated as unexplained. |
| **E-A4** | A.4 fired-row ablations | Report-only. Per module: fire rate per suite, paired accuracy difference on fired rows (95 % CI), Stream 1 tokens. A module whose fired-row CI lies within ±2 pp on every suite where it fires is described as "no measured contribution". |
| **E-A5** | A.5 budget / NIAH triage | Report-only. A defect is fixed under E-A1 rules; a design effect is described with its numbers. |
| **E-A6** | A.6 token-matched control | Report-only; predictions first. If Dentate − token-matched Hybrid has a paired CI containing 0 on a row where Dentate beat Hybrid, the paper attributes that row's margin to packed tokens and does not claim it. |
| **E-A7** | A.7 contract check | Measurement only. Per arm the free − bounded accuracy difference and Kendall τ of the arm ranking. τ < 0.6 goes to the user (Q17); the contract is not changed by rule. |
| **E-A8** | A.8 efficiency | Measurement only: cold GPU-hours and LLM calls per arm, per-stage query time (median, p90), P8-D on vs off. |
| **E-A10** | A.10 judge harness | Pass when no judge prompt exceeds 24 K characters, a test enforces it, and the 5 re-judged calls return; reported as an addendum. |
| **E-A11** | A.11 checker | Pass when a mutation suite (wrong value with a correct anchor, correct value with a wrong anchor, swapped numbers, an unknown benchmark name, every plan08 mutation) is caught 100 % and the plan09 paper passes. |
| **E-A13** | A.13 Stream-2 simplification | Step 1 (CPU): report `wavefront_ppr` vs Hybrid on 2Wiki / corpus / LongMemEval with P8-C separated. Step 2 (GPU dev, 3.1b): adopt Hybrid Stream 2 (and remove `wavefront_ppr` from the configuration) if pooled R1–R4 + LongMemEval_S accuracy is non-inferior to `wavefront_ppr` (lower 95 % CI ≥ −1 pp) and no R1–R4 suite drops > 3 pp; a tie goes to the simpler, faster Hybrid. T4 sufficiency, RA2 yes-rate and median non-Reader time are reported. If Hybrid loses by more than that, the Tier-2 graph boost on top of Hybrid is tested after 3.2 and adopted globally (never per row, G14) if it removes the loss with pooled non-inferiority; otherwise `wavefront_ppr` stays and the paper reports the accuracy–latency trade-off. |
| **E-A17** | A.17 critic loop off | Adopt (loop off) if pooled R1–R4 + LongMemEval_S dev accuracy is non-inferior (lower 95 % CI ≥ −0.5 pp) and no suite drops > 2 pp. A tie removes the loop. |
| **E-A14** | A.14 human calibration | Report-only. Pass when the required files (`closure_correctness`, `longmemeval_yesno`) carry human labels on every item ("unsure" items excluded and counted) and per-file exact agreement + Cohen's κ vs the Flash judge are logged; the optional files are reported when labelled. Target κ ≥ 0.70; below it, or with the required files incomplete at session F, the gap is a stated limitation. |

**Kaggle (§5.K)**

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **E-K1** | Mixing Kaggle and local stores / caches | Extraction: on ≥ 300 dev chunks, edge-set agreement ignoring confidence ≥ 99.5 %, **and** on all R1–R4 + LongMemEval_S dev questions, packed evidence and Stream 1 views identical on ≥ 99 % when the Kaggle extraction replaces the local one. Embeddings: cosine ≥ 0.999 on 200 dev texts and identical top-10 retrieval on ≥ 99 % of dev queries. Pass → Kaggle may extend that store or cache type; fail → Kaggle builds only self-contained store versions. |
| **E-K2** | Kaggle Reader parity | On the 50 K.1 prompts: cross-platform answer disagreement not larger than local within-platform disagreement by more than 5 pp, **and** the Kaggle − local accuracy difference has a paired 95 % CI inside ± (local run-to-run difference + 3 pp). Pass → whole comparisons may run on Kaggle (G40); fail → Kaggle for K.2 and K.4 only. |
| **E-K3** | Graphiti on Kaggle (K.5a) | Go for K.5b if: BABILong ≤ 4 s per triple per job at 12 concurrent jobs; valid structured output ≥ 95 %; 0 query timeouts; two searches of the same graph identical, and identical after RDB save / restore; CPU < 90 %. Otherwise Graphiti stays reported from the local slice (cost only). |
| **E-K4** | K.6 Mem0 pilot | Go for answers and the 20-conversation slice if: ≥ 9 of 10 dev conversations ingest within one 11 h session in total, valid structured output ≥ 95 %, and the projected slice cost ≤ 15 Kaggle h. Otherwise report the pilot's cost numbers only. |
| **D-K** | Kaggle quota | ≤ 25 of the ≈ 30 weekly GPU hours; sessions ≤ 11 h. No full-length Kaggle run without the README §2.5 pilot ladder (local pilot → ≤ 1 h Kaggle pilot with concurrency sweep → p90 projection ≤ quota left − 2 h, logged in `output/v9_runs/kaggle_ledger.md`); the full run resumes from a valid pilot's checkpoint, and a fix that changes the output hash needs a new pilot first; when quota or a gate fails, the job takes its README §2.5 local fallback. Weekly plan (Kaggle weeks, from the first push): **week 1** (session A) K.1 (≈ 1 h) + K.4 + K.5a (≤ 3 h) + A.8 (≈ 3 h), ≤ 12 h; **week 2** (sessions B–C) K.2 (≈ 7–10 h) first, then K.5b starts (checkpointed); **week 3** K.5b rest, K.3 if E-K2 passed, K.6 if above the cut line. A job that does not fit its week moves to the next or takes its local fallback. Kaggle hours do not count toward D-GPU. |

**Budgets**

| Rule | Item | Decision |
| :-- | :-- | :-- |
| **D-GPU** | Local GPU for phases 1–3 (dev) | **Target ≤ 36 h, hard cap 40 h** of Reader / dev-run wall time at p90 (local store-build extraction as a K.2 fallback is logged separately, capped at 12 h, and scheduled overnight or in GPU gaps) (overnight runs allowed; G-rules on long unattended runs from plan08 §4.7). The list below is in priority order; the user may set a cut line before phase 3; default: run from the top until the projection reaches 36 h. The projection comes from measured throughput after 3.0 and is re-done after each run. Items below the cut line are logged "not tested (budget)". |
| **D-T** | Local GPU for phase 4 (test) | `R_dev` block (4.2 + 4.3): projected from 3.0 throughput before 4.1, set by the user; the BABILong n increase (20 → 50 per task) is the first thing cut if it does not fit. Extra Reader blocks (4.6): set by the user from the 4.4 pilot. |

**D-GPU priority list** (p90 hours, estimates; re-measured after 3.0 with `R_dev`):

| Rank | Item | Step | h | Cum. h | Why this priority |
| --: | :-- | :-- | --: | --: | :-- |
| | **Budget tier 1: the paper** | | | | |
| 1 | E-D1 serving grid + E-R0 Reader check | 1.17 | 2.5 | 2.5 | fixes the noise floor and the dev Reader |
| 2 | Reader calibration (plan08 config on `R_dev` / `S_dev`) | 3.0 | 4.0 | 6.5 | the decision baseline |
| 3 | S.1 LongMemEval fidelity, all arms | 3.1 | 3.0 | 9.5 | measurement for every arm; S.2 needs it |
| 4 | A.13 + S.5 + A.17 (simplify Stream 2, packing, loop off) | 3.1b | 2.5 | 12.0 | W3, W7–W9; fewer components |
| 5 | U.2 + U.1 + U.1b + U.1c + U.1d dev run | 3.2 | 2.0 | 14.0 | H3, the natural-data fix |
| 6 | S.2 TT | 3.4 | 0.5 | 14.5 | natural temporal result |
| 7 | S.3 certified views, two render variants (+ LFM3 and Qwen3.5-4B slices) | 3.5 | 3.5 | 18.0 | one authority rule; W6 |
| 8 | A.7 contract check (promoted) | 3.6 | 2.0 | 20.0 | "the cap cripples the baselines" objection (F17) |
| 9 | S.7 StructMemEval dev | 3.7 | 2.0 | 22.0 | natural state row |
| 10 | S.8 render-matched + binary flag | 3.8 | 2.0 | 24.0 | ESR control (H1) |
| 11 | S.9 filter + EdgeMem-style + date-recency | 3.8 | 4.0 | 28.0 | the cheap-baseline objections |
| 12 | E-F1 parity runs | 1.12 | 2.0 | 30.0 | valid baselines (G41) |
| 13 | Kaggle preflights + K.1 local half + K.5b local answering | 1.9, 3.12 | 2.5 | 32.5 | Kaggle hours; Graphiti accuracy (H2) |
| 14 | A.4 fired-row ablations + A.6 token-matched (dev) | 3.9 | 2.0 | 34.5 | W3, W2, W8 |
| 15 | Transfer check, Qwen3.5-4B + LFM3 slices (0 local h if K.3 runs it) | 3.10 | 3.0 | 37.5 | E-R1 guard |
| | **Budget tier 2: if budget remains** | | | | |
| 16 | N.3 SEV (only if E-N3 (i) passes) | 3.11 | 1.5 | 39.0 | evidence-side stale tags |
| 17 | K.6 Mem0 pilot: local answering only (ingestion on Kaggle) | 3.11 | 0.5 | 39.5 | second LLM-memory point for the Pareto plot (H2) |

Rank 15 crosses the 36 h target: with E-K2 passed it runs on Kaggle (0 local h, ranks 1–14 = 34.5 h); otherwise it
is cut by default and the user may raise the target (Q16). If E-A13 triggers the Tier-2 graph-boost test, it runs
inside rank 5 (+ ≈ 1 h). If E-D1 needs 2 runs per prompt, the projection after 3.0 decides
the cut line again.

CPU-only and extraction-only items (A.1, A.2, A.5, A.10, A.11, A.14, M.1, U.1, U.1b, U.1c, the U.2 sample gate, ARV +
V.2b, V.6, Layer-3, S.4, N.4) cost 0 Reader GPU hours.

