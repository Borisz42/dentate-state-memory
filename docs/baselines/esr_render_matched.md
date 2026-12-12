# Fidelity note: ESR render-matched and binary-flag arms (`esr_render_matched`, `binary_flag`; plan09 S.8)

Status: written before any dev run, as the specification the arms were built against. The implemented arms are
`ESRRenderMatchedArm` and `BinaryFlagArm` in `src/evaluation/literature_baselines.py`.

## Source and commit

- **Source:** controls, not re-implementations of a published system. They answer ESR (arXiv 2607.16019, "most
  structured-memory gain is presentation"). Name rule: both are named after the control they are, never after ESR.
- **Official code:** `external/ESR-pipeline`, commit `4a802f9` (MIT). It is a dataset pipeline only; it contains no memory
  system to run. Read only; nothing is wrapped.
- **Paper text read:** the ESR methods and the unread parts listed in `plans/plan09_related_work_notes.md` are re-read in
  step 5.0; this note takes the control definition from `plans/plan09/C_dev.md` S.8 and must be re-checked against ESR's
  presentation condition then (open item O1).
- **Graphiti precedent for the binary flag:** `src/evaluation/graphiti_arm.py` `render_edge` (live / dead per edge);
  Graphiti `graphiti-core` 0.31.2, `getzep/graphiti` d72407d (see `graphiti.md`, which records d72407d is 211 commits
  after TOKI's c427615).

## Definition

| Arm | What it does | What it keeps equal to Dentate |
|---|---|---|
| `esr_render_matched` (a) | Identical Stream 1 layout, markers and token reserve as Dentate; supersession **off**: every told value is listed as if current (no interval closure, no functional-slot logic). | Store, retrieval, Stream 2, packing, B = 4096, Reader, R2 contract, critics setting, judge. |
| `binary_flag` (b) | Graphiti-style live / dead flag per edge: closed edges rendered as "no longer valid", open edges as live; no intervals, no functional-slot logic, no ordering by `t_start`. | As (a). |

Reported quantities (rule E-S8, report-only): render term = render-matched minus Hybrid; mechanism residual = Dentate
minus render-matched; separately for current-value and provenance questions; the binary-flag arm decides whether
intervals matter for provenance questions.

## Classified changes

| Change | Class | Note |
|---|---|---|
| New arms built on Dentate's engine with a rendering / closure switch | method change by design | They are controls for Dentate's own mechanism. No claim of being ESR. |
| Same Reader, B, R2 contract, judge, data, S.1 dates as every arm | budget-matching | Equal-budget protocol. |
| Graphiti-style live / dead flag without Graphiti's LLM invalidation | method change (stated limitation) | The flag comes from Dentate's closed intervals; it tests the representation, not Graphiti's extraction or invalidation judge. |
| Local Reader, llama-server serving profile where used | hardware / platform | `s_dev` profile; platform named in every table. |

Open items: O1 re-check ESR's presentation condition in step 5.0 (the control definition above is the plan's reading).
Tests: new arm ids only, existing arm hashes unchanged (`tests/test_s6_arms.py`, `tests/test_plan07_arms.py`).
