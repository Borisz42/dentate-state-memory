# Fidelity note: Dentate -S1 (`dentate_minus_s1`, plan08 RA1-C)

Dentate with Stream 1 ablated (engine flag `ablate_stream1`, ablation label "S1"). Stream 1 is neither generated, nor reserved from B, nor shown (no `[STREAM 1 ...]` banner; the evidence block starts at `[STREAM 2: SOURCE PASSAGES]`). Memory, retrieval, L2 packer, critics and the repair loop are unchanged, so the passages get the whole budget B. Used on the RA1 slice: RA1b (Graphiti, which packs its own search results) is compared with this arm, i.e. memory plus retrieval without the derived state.

## Fidelity summary (plan09 step 1.12)

- **Source and commit:** the project's own ablation (engine flag `ablate_stream1`); no external code.
- **Classified changes:** Stream 1 removed and its token reserve returned to the passages (method change by design: an ablation); everything else unchanged and budget B equal (budget-matching).
