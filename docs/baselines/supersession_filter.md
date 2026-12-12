# Fidelity note: supersession filter (`supersession_filter`; plan09 S.9a)

Status: written in plan09 step 1.12 before any dev run (step 3.8); implemented as `SupersessionFilterArm` in `src/evaluation/literature_baselines.py`.

## Source and commit

- **Source:** NuggetIndex / MemStrata-style "drop stale evidence" baseline. Neither paper releases a reusable filter, so
  the arm is **re-implemented from the idea and labelled style**; it is not named NuggetIndex or MemStrata.
- **Official code (reference, paper baselines only):** `external/sigir26-nuggetindex`, commit `94429a0` (MIT); the repo
  holds the paper's baselines, not a supersession filter. `external/memstrata-lme500-harness` is a LongMemEval harness,
  read only. Nothing is wrapped.
- **Arm name rule:** `supersession_filter`; the paper text says "supersession-filter baseline in the style of ...".

## Definition

Hybrid retrieval (BM25 + dense, RRF k = 60, the tuned Hybrid config) minus every chunk **all of whose store edges are
superseded at `t_q`** (edges with `t_end != ACTIVE_INFINITY` at the question time). No Stream 1. Chunks with no store
edge, or with at least one live edge, stay. Then the shared packer `pack_first_fit_exact(TokenBudgeter(B))`, B = 4096,
document order, one Reader call under R2.

## Classified changes

| Change | Class | Note |
|---|---|---|
| Re-implemented from the idea, no official filter exists | method change (disclosed) | Named "-style". |
| Filter reads Dentate's store (`gliner_relex_v9_0`) edges | method change by design | This is the control: filtering stale evidence with Dentate's own supersession signal, without stating the current value. Rule E-S9: if within the CI of Dentate on the state rows, the paper does not claim that stating the current value adds anything beyond filtering. |
| Retrieval, packing, Reader, R2, judge, B | budget-matching | Identical to `hybrid_rag.md`. |
| Local Reader, `s_dev` profile where used | hardware / platform | Platform named in the tables. |

Tests: new arm id only; existing arm hashes unchanged.
