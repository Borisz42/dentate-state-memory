# Fidelity note: date-recency Hybrid (`date_recency_hybrid`; plan09 S.9c, added 2026-11-22)

Status: written in plan09 step 1.12 before any dev run (step 3.8); implemented as `DateRecencyHybridArm` (`src/evaluation/literature_baselines.py`) and `src/retrieval/date_recency.py` (with S.1 timestamps).

## Source and commit

- **Source:** none. This is a control proposed by the plan, not a published system: "dates alone do what the store
  does" once S.1 gives every arm the session dates. No official code exists; nothing in `external/` applies.
- Name rule: `date_recency_hybrid`; no system is named.

## Definition

Hybrid retrieval (BM25 + dense, RRF k = 60, tuned Hybrid config) with the S.1 session timestamps in the passages,
packed **in chronological order**; among candidates whose embeddings are near-duplicates (rank-1 margin rule) the
**latest** is kept. LLM-free; no Stream 1; no store. Then the shared packer, B = 4096, one Reader call under R2.

## Classified changes

| Change | Class | Note |
|---|---|---|
| New control, no source system | method change by design | Tests the "dates alone" explanation. Rule E-S9: within the CI of Dentate on LongMemEval KU + TR means the paper attributes the KU / TR gain to the dates (S.1), not to the store. |
| Near-duplicate rule (rank-1 margin) | method change (parameter fixed by the plan) | The margin is fixed in the SPEC before the dev run; no tuning on test. |
| Chronological packing instead of Hybrid's document order | method change by design | Equal to document order when sessions are in order; recorded per row. |
| Same Reader, R2 contract, judge, data | budget-matching | Equal-budget protocol. |
| Local Reader, `s_dev` profile where used | hardware / platform | Platform named in the tables. |

Tests: new arm id only; existing arm hashes unchanged.
