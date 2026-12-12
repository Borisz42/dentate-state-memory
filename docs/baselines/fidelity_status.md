# Baseline fidelity status (plan09 step 1.12, rule E-F1)

Checked 2026-11-23; the last column was updated once the S.8 / S.9 and token-matched arms were built. Complete = a note with source and commit, classified changes (hardware / platform, budget-matching, method change) and no stale statement. Parity gates are separate (last column).

| Arm (main table) | Note | Source and commit | Note complete | Open gate |
|---|---|---|---|---|
| `base_llm`, `base_llm_window` | `base_llm.md` | control, no source | yes | none |
| `dense_rag` (+ A.6 token-matched) | `dense_rag.md` | re-implemented (DPR / RAG) | yes | none (token-matched arm built later) |
| `hybrid_rag` (+ A.6 token-matched) | `hybrid_rag.md` | re-implemented (RRF) | yes (stale header fixed) | none (token-matched arm built later) |
| `hipporag2` | `hipporag2.md` | `external/HippoRAG` d5c8329, re-implementation | yes | plan09 parity re-run, HotpotQA and OpenIE comparison not run |
| `llm_modulo_raw`, `llm_modulo_tools` | `llm_modulo.md` | reference `external/LLMs-Planning` fc638a1, loop re-implemented | yes (stale text fixed) | K sweep and VAL parity not run |
| `base_llm_critics*`, `oracle_critics` | `llm_modulo.md` (sibling arms) | project controls | yes | none |
| `graphiti_llm`, `graphiti_gliner` | `graphiti.md` | official `getzep/graphiti` v0.31.2 d72407d (211 commits after TOKI c427615) | yes | `search_` parity check not run |
| `dentate` | `dentate.md` | own method | yes | none |
| `dentate_minus_s1` | `dentate_minus_s1.md` | own ablation | yes | none |
| `dentate_hybrid_r` | `dentate_hybrid_r.md` | own control | yes | none |
| S.8 `esr_render_matched`, `binary_flag` | `esr_render_matched.md` | control; ESR-pipeline 4a802f9 is data only | yes (before dev run) | none (arms built later) |
| S.9a `supersession_filter` | `supersession_filter.md` | re-implemented, "-style"; sigir26-nuggetindex 94429a0 reference | yes | none (arm built later) |
| S.9b `edgemem_style` | `edgemem_style.md` | re-implemented from the paper, "-style"; edgemem 4610234 and PyPI 0.1.3 reference only | yes | none (arm built later) |
| S.9c `date_recency_hybrid` | `date_recency_hybrid.md` | no source (plan control) | yes | none (arm built later, with S.1 dates) |
| StructMemEval loader (not an arm) | `structmemeval_loader.md` | `external/StructMemEval` | not reviewed here | n/a |
