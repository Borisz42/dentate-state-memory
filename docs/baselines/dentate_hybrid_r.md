# Fidelity note: Dentate with Hybrid retrieval swap (`dentate_hybrid_r`, plan08 S6 R-SWAP)

Control arm for "why is your retrieval there". Code: `DentateHybridRArm` (`src/evaluation/literature_baselines.py`), `DentateV7Engine.with_candidates` (`src/pipeline/dentate_engine.py`).

- **Swapped:** the first-stage candidates and their ranks. They come from the tuned Hybrid arm (BM25 + dense, RRF k = 60) with the same `tuned_config`: chunk size and top-k at budget B. The tuned file's sha256 is in the cell hash. Under B the arm is only defined with a numeric budget.
- **Mapping to the packer:** Dentate packs `passage_info` (id -> text, score, coverage units). Each Hybrid chunk (best first, cut to tuned k) becomes one entry: score = rank position, no coverage units, so pack order is the Hybrid rank order. Ids start above every Dentate provenance id, so Stream 1 branches never get a spurious "(see Passage n)" pointer.
- **`source_idx`:** the chunk's position in the Hybrid chunking (corpus suites: the corpus passage index). The critic scope rule (P8-A) uses it to build the graph of the packed passages; packed positions in the trace use it too.
- **Levers:** first-stage / packing-order levers (L1, L3, L2, L2r, L2_context, L2_redundancy) are forced off (`rc.arm_levers`), so the effective lever dict in the cell hash, rows and run_config shows them absent. Graph-search levers (L4, L5, L8, C1, C2, rb5_cooc, u2_sparsity_tau) stay: they shape Dentate's memory view that feeds Stream 1.
- **Stays Dentate:** store v9 memory, Stream 1 (computed from Dentate's memory, never from Hybrid chunks), its token reserve, prompt assembly, critics and repair loop, budget B.
- **Traces:** retrieval / ranking fields are Hybrid's; `retrieval_swap`, `swap_candidates` and the tuned-config fields are added. Hybrid's top-k set equals `hybrid_rag`'s by construction, so `arms_distinct` reports but does not gate that pair.

## Fidelity summary (plan09 step 1.12)

- **Source and commit:** the project's own arm (Dentate engine plus the tuned Hybrid first stage); no external code. Name says what it is: "Dentate with Hybrid retrieval".
- **Classified changes:** Hybrid first-stage candidates and packing order replace Dentate's retrieval (method change by design, a control); first-stage / packing levers forced off; Stream 1, critics and budget B unchanged (budget-matching). No hardware change beyond the shared serving profile.
