# MANIFEST

Every file in this repository and the path it has in the private Dentate development codebase (the paper's source folder there is `paper_1b/` and its scripts folder `scripts/paper1b/`; here they are `paper/` and `scripts/paper/`). Files were copied byte for byte unless they are listed under *Changed on copy*.

## Added for this release

| File | What |
| :-- | :-- |
| `LICENSE` | Apache License 2.0 (text identical to apache.org), appendix copyright line filled in |
| `NOTICE` | copyright and third-party summary |
| `THIRD_PARTY_NOTICES.md` | HippoRAG (MIT), RULER and BABILong metrics (Apache 2.0), ACL style files (paper build) |
| `README.md` | release README |
| `MANIFEST.md` | this file |
| `requirements.txt` | dependencies for this subset |
| `.gitignore` | Python caches, LaTeX build files |
| `.gitattributes` | no line-ending conversion (the claims file stores each record's sha256) |
| `.github/workflows/verify-claims.yml` | GitHub Actions workflow running the stdlib Level 1 verification checks |
| `scripts/paper/check_claims_export.py` | rebuilds paper_claims.json from the records and compares (ignores the post-hoc raw.p1b_* blocks) |

## Changed on copy

| File | Change |
| :-- | :-- |
| `docs/baselines/base_llm.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/date_recency_hybrid.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/dense_rag.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/dentate.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/dentate_hybrid_r.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/dentate_minus_s1.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/edgemem_style.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/esr_render_matched.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/fidelity_status.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/graphiti.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/hipporag2.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/hybrid_rag.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/llm_modulo.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/structmemeval_loader.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `docs/baselines/supersession_filter.md` | development-process wording removed (agent roles, internal gate codes, stale "not built" status); technical content unchanged |
| `output/v9_runs/EXP-53/reports/E-S2.json` | absolute local path in a string value made repo-relative (no number changed) |
| `output/v9_runs/EXP-63/a8/a8_profile.json` | local paths inside a logged compiler error string replaced (`<TEMP>`, `<HOME>`, `gcc`) |
| `output/v9_runs/EXP-65/k5b/local_answers/k5b_summary.json` | absolute local path in a string value made repo-relative (no number changed) |
| `output/v9_runs/EXP-74/reports_fx/arv_t42/arv_decide_test.json` | absolute local path in a string value made repo-relative (no number changed) |
| `output/v9_runs/EXP-74/reports_fx/arv_t46_lfm3-1.7b/arv_decide_test.json` | absolute local path in a string value made repo-relative (no number changed) |
| `output/v9_runs/EXP-74/reports_fx/arv_t46_qwen3.5-4b/arv_decide_test.json` | absolute local path in a string value made repo-relative (no number changed) |
| `output/v9_runs/paper_claims.json` | absolute local paths and a compiler path removed from string values; `_meta` sha256 of the sources recomputed for the cleaned records (no numeric cell changed) |
| `paper/decomp_2x2.md` | generated note: script path `scripts.paper1b` -> `scripts.paper` |
| `paper/judge_calibration.md` | generated note: script path `scripts.paper1b` -> `scripts.paper` |
| `paper/store_reader_split.md` | generated note: script path `scripts.paper1b` -> `scripts.paper` |
| `scripts/judge/harness.py` | judge CLI location from `AGY_TASK_SCRIPT` / `AGY_BIN` (was a path under the developer's home folder) |
| `scripts/paper/decomp_2x2.py` | data location from `DENTATE_MAIN` (was a hardcoded local path); paths `paper_1b/` -> `paper/` |
| `scripts/paper/fig_decomp.py` | paths `paper_1b/` -> `paper/`, module `scripts.paper1b` -> `scripts.paper` |
| `scripts/paper/fig_length_recall.py` | paths `paper_1b/` -> `paper/`, module `scripts.paper1b` -> `scripts.paper` |
| `scripts/paper/fx_merge.py` | data location from `DENTATE_MAIN` (was a hardcoded local path) |
| `scripts/paper/judge_kappa.py` | paths `paper_1b/` -> `paper/`, module `scripts.paper1b` -> `scripts.paper` |
| `scripts/paper/paper1b_diagnostics.py` | data location from `DENTATE_MAIN` (was a hardcoded local path); paths `paper_1b/` -> `paper/` |
| `scripts/paper/qa15_plural.py` | module `scripts.paper1b` -> `scripts.paper` |
| `scripts/paper/store_reader_split.py` | data location from `DENTATE_MAIN` (was a hardcoded local path); paths `paper_1b/` -> `paper/` |
| `scripts/plan09/export_paper_claims.py` | comment: script path `scripts/paper1b/` -> `scripts/paper/` |
| `scripts/verify_claims_plan08.py` | `paper_files` resolves paths, so a relative `--main paper/main.tex` works |
| `src/evaluation/plan07_suites/ruler.py` | NVIDIA copyright line added at the vendored RULER metric |
| `src/retrieval/hipporag2_faithful.py` | HippoRAG MIT notice added at the top |
| `src/retrieval/hipporag2_filter_prompt.py` | HippoRAG MIT notice added at the top |

## Paper source (5)

| File | Source path |
| :-- | :-- |
| `paper/acl.sty` | `paper_1b/acl.sty` |
| `paper/acl_natbib.bst` | `paper_1b/acl_natbib.bst` |
| `paper/citation_check.md` | `paper_1b/citation_check.md` |
| `paper/main.tex` | `paper_1b/main.tex` |
| `paper/main_review.tex` | `paper_1b/main_review.tex` |
| `paper/Computed-State-Presentation-or-Task-Modules-review-copy.pdf` | `paper_1b/main_review.pdf` (built) |
| `paper/references.bib` | `paper_1b/references.bib` |

## Paper figure (5)

| File | Source path |
| :-- | :-- |
| `paper/figures/fig9_dentate_tikz.tex` | `paper_1b/figures/fig9_dentate_tikz.tex` |
| `paper/figures/fig_decomp.pdf` | `paper_1b/figures/fig_decomp.pdf` |
| `paper/figures/fig_decomp.png` | `paper_1b/figures/fig_decomp.png` |
| `paper/figures/fig_length_recall.pdf` | `paper_1b/figures/fig_length_recall.pdf` |
| `paper/figures/fig_length_recall.png` | `paper_1b/figures/fig_length_recall.png` |

## Generated table (11)

| File | Source path |
| :-- | :-- |
| `paper/tables/p9_allowlist.tex` | `paper_1b/tables/p9_allowlist.tex` |
| `paper/tables/p9_arms_state.tex` | `paper_1b/tables/p9_arms_state.tex` |
| `paper/tables/p9_audit.tex` | `paper_1b/tables/p9_audit.tex` |
| `paper/tables/p9_ledger.tex` | `paper_1b/tables/p9_ledger.tex` |
| `paper/tables/p9_macro.tex` | `paper_1b/tables/p9_macro.tex` |
| `paper/tables/p9_modules.tex` | `paper_1b/tables/p9_modules.tex` |
| `paper/tables/p9_rowgroups.tex` | `paper_1b/tables/p9_rowgroups.tex` |
| `paper/tables/p9_rows_t42.tex` | `paper_1b/tables/p9_rows_t42.tex` |
| `paper/tables/p9_rows_t46_4b.tex` | `paper_1b/tables/p9_rows_t46_4b.tex` |
| `paper/tables/p9_rows_t46_lfm3.tex` | `paper_1b/tables/p9_rows_t46_lfm3.tex` |
| `paper/tables/p9_sme.tex` | `paper_1b/tables/p9_sme.tex` |

## Analysis output (10)

| File | Source path |
| :-- | :-- |
| `paper/decomp_2x2.json` | `paper_1b/decomp_2x2.json` |
| `paper/decomp_2x2.md` (changed) | `paper_1b/decomp_2x2.md` |
| `paper/diagnostics/edge_id_answer.jsonl` | `paper_1b/diagnostics/edge_id_answer.jsonl` |
| `paper/diagnostics/fixid_compare.md` | `paper_1b/diagnostics/fixid_compare.md` |
| `paper/diagnostics_summary.md` | `paper_1b/diagnostics_summary.md` |
| `paper/judge_calibration.json` | `paper_1b/judge_calibration.json` |
| `paper/judge_calibration.md` (changed) | `paper_1b/judge_calibration.md` |
| `paper/length_recall.json` | `paper_1b/length_recall.json` |
| `paper/store_reader_split.json` | `paper_1b/store_reader_split.json` |
| `paper/store_reader_split.md` (changed) | `paper_1b/store_reader_split.md` |

## Claims JSON / table input (3)

| File | Source path |
| :-- | :-- |
| `config/language_allowlist.json` | `config/language_allowlist.json` |
| `output/v9_runs/EXP-54/predictions_ledger.json` | `output/v9_runs/EXP-54/predictions_ledger.json` |
| `output/v9_runs/paper_claims.json` (changed) | `output/v9_runs/paper_claims.json` |

## Run record (claims source) (43)

| File | Source path |
| :-- | :-- |
| `output/v8_runs/EXP-46/ra1b_slice/slice_report.json` | `output/v8_runs/EXP-46/ra1b_slice/slice_report.json` |
| `output/v9_runs/EXP-49/arv_decide/arv_decide.json` | `output/v9_runs/EXP-49/arv_decide/arv_decide.json` |
| `output/v9_runs/EXP-49/arv_decide_nli/arv_decide.json` | `output/v9_runs/EXP-49/arv_decide_nli/arv_decide.json` |
| `output/v9_runs/EXP-49/arv_decide_rerun/arv_decide.json` | `output/v9_runs/EXP-49/arv_decide_rerun/arv_decide.json` |
| `output/v9_runs/EXP-50/reports/E-N4.json` | `output/v9_runs/EXP-50/reports/E-N4.json` |
| `output/v9_runs/EXP-53/reports/E-S1_3_1.json` | `output/v9_runs/EXP-53/reports/E-S1_3_1.json` |
| `output/v9_runs/EXP-53/reports/E-S1_3_1_verdict.json` | `output/v9_runs/EXP-53/reports/E-S1_3_1_verdict.json` |
| `output/v9_runs/EXP-53/reports/E-S2.json` (changed) | `output/v9_runs/EXP-53/reports/E-S2.json` |
| `output/v9_runs/EXP-53/reports/E-S3.json` | `output/v9_runs/EXP-53/reports/E-S3.json` |
| `output/v9_runs/EXP-53/reports/E-S7_dev.json` | `output/v9_runs/EXP-53/reports/E-S7_dev.json` |
| `output/v9_runs/EXP-54/paper_facts.json` | `output/v9_runs/EXP-54/paper_facts.json` |
| `output/v9_runs/EXP-54/predictions_ledger_counts.json` | `output/v9_runs/EXP-54/predictions_ledger_counts.json` |
| `output/v9_runs/EXP-57/layer3/v9_baseline.json` | `output/v9_runs/EXP-57/layer3/v9_baseline.json` |
| `output/v9_runs/EXP-57/reports/e_o1_v2_summary.json` | `output/v9_runs/EXP-57/reports/e_o1_v2_summary.json` |
| `output/v9_runs/EXP-57/reports/e_o1c_summary.json` | `output/v9_runs/EXP-57/reports/e_o1c_summary.json` |
| `output/v9_runs/EXP-57/reports/u1b_u1d_verdicts.json` | `output/v9_runs/EXP-57/reports/u1b_u1d_verdicts.json` |
| `output/v9_runs/EXP-58/E-D1/e_d1_verdict.json` | `output/v9_runs/EXP-58/E-D1/e_d1_verdict.json` |
| `output/v9_runs/EXP-58/E-R0/e_r0_verdict.json` | `output/v9_runs/EXP-58/E-R0/e_r0_verdict.json` |
| `output/v9_runs/EXP-58/u2/sample/sample_report.json` | `output/v9_runs/EXP-58/u2/sample/sample_report.json` |
| `output/v9_runs/EXP-59/reports/E-S4_part_abc.md` | `output/v9_runs/EXP-59/reports/E-S4_part_abc.md` |
| `output/v9_runs/EXP-61/a13_verdict.json` | `output/v9_runs/EXP-61/a13_verdict.json` |
| `output/v9_runs/EXP-61/a17_verdict.json` | `output/v9_runs/EXP-61/a17_verdict.json` |
| `output/v9_runs/EXP-61/s5_verdict.json` | `output/v9_runs/EXP-61/s5_verdict.json` |
| `output/v9_runs/EXP-63/a8/a8_profile.json` (changed) | `output/v9_runs/EXP-63/a8/a8_profile.json` |
| `output/v9_runs/EXP-65/e_k3_gcp6/e_k3_verdict.json` | `output/v9_runs/EXP-65/e_k3_gcp6/e_k3_verdict.json` |
| `output/v9_runs/EXP-65/k5b/local_answers/k5b_summary.json` (changed) | `output/v9_runs/EXP-65/k5b/local_answers/k5b_summary.json` |
| `output/v9_runs/EXP-65/k5b/slice_paired.json` | `output/v9_runs/EXP-65/k5b/slice_paired.json` |
| `output/v9_runs/EXP-66/reports/baseline_report.json` | `output/v9_runs/EXP-66/reports/baseline_report.json` |
| `output/v9_runs/EXP-67/reports/E-A7.json` | `output/v9_runs/EXP-67/reports/E-A7.json` |
| `output/v9_runs/EXP-68/layer3_test/layer3_test.json` | `output/v9_runs/EXP-68/layer3_test/layer3_test.json` |
| `output/v9_runs/EXP-69/reports/E-S7_test.json` | `output/v9_runs/EXP-69/reports/E-S7_test.json` |
| `output/v9_runs/EXP-70/reader_lfm3-1.7b/layer3/layer3_test.json` | `output/v9_runs/EXP-70/reader_lfm3-1.7b/layer3/layer3_test.json` |
| `output/v9_runs/EXP-70/reader_qwen3.5-4b/layer3/layer3_test.json` | `output/v9_runs/EXP-70/reader_qwen3.5-4b/layer3/layer3_test.json` |
| `output/v9_runs/EXP-70/reports/pilot_4_4.json` | `output/v9_runs/EXP-70/reports/pilot_4_4.json` |
| `output/v9_runs/EXP-74/reports_fx/a46/E-A4_E-A6.json` | `output/v9_runs/EXP-74/reports_fx/a46/E-A4_E-A6.json` |
| `output/v9_runs/EXP-74/reports_fx/arv_t42/arv_decide_test.json` (changed) | `output/v9_runs/EXP-74/reports_fx/arv_t42/arv_decide_test.json` |
| `output/v9_runs/EXP-74/reports_fx/arv_t46_lfm3-1.7b/arv_decide_test.json` (changed) | `output/v9_runs/EXP-74/reports_fx/arv_t46_lfm3-1.7b/arv_decide_test.json` |
| `output/v9_runs/EXP-74/reports_fx/arv_t46_qwen3.5-4b/arv_decide_test.json` (changed) | `output/v9_runs/EXP-74/reports_fx/arv_t46_qwen3.5-4b/arv_decide_test.json` |
| `output/v9_runs/EXP-74/reports_fx/s89/E-S8_E-S9.json` | `output/v9_runs/EXP-74/reports_fx/s89/E-S8_E-S9.json` |
| `output/v9_runs/EXP-74/reports_fx/t42/test_tables.json` | `output/v9_runs/EXP-74/reports_fx/t42/test_tables.json` |
| `output/v9_runs/EXP-74/reports_fx/t46_lfm3-1.7b/test_tables.json` | `output/v9_runs/EXP-74/reports_fx/t46_lfm3-1.7b/test_tables.json` |
| `output/v9_runs/EXP-74/reports_fx/t46_qwen3.5-4b/test_tables.json` | `output/v9_runs/EXP-74/reports_fx/t46_qwen3.5-4b/test_tables.json` |
| `plans/plan09/rules.md` | `plans/plan09/rules.md` |

## Baseline spec (cited by the paper) (15)

| File | Source path |
| :-- | :-- |
| `docs/baselines/base_llm.md` (changed) | `docs/baselines/base_llm.md` |
| `docs/baselines/date_recency_hybrid.md` (changed) | `docs/baselines/date_recency_hybrid.md` |
| `docs/baselines/dense_rag.md` (changed) | `docs/baselines/dense_rag.md` |
| `docs/baselines/dentate.md` (changed) | `docs/baselines/dentate.md` |
| `docs/baselines/dentate_hybrid_r.md` (changed) | `docs/baselines/dentate_hybrid_r.md` |
| `docs/baselines/dentate_minus_s1.md` (changed) | `docs/baselines/dentate_minus_s1.md` |
| `docs/baselines/edgemem_style.md` (changed) | `docs/baselines/edgemem_style.md` |
| `docs/baselines/esr_render_matched.md` (changed) | `docs/baselines/esr_render_matched.md` |
| `docs/baselines/fidelity_status.md` (changed) | `docs/baselines/fidelity_status.md` |
| `docs/baselines/graphiti.md` (changed) | `docs/baselines/graphiti.md` |
| `docs/baselines/hipporag2.md` (changed) | `docs/baselines/hipporag2.md` |
| `docs/baselines/hybrid_rag.md` (changed) | `docs/baselines/hybrid_rag.md` |
| `docs/baselines/llm_modulo.md` (changed) | `docs/baselines/llm_modulo.md` |
| `docs/baselines/structmemeval_loader.md` (changed) | `docs/baselines/structmemeval_loader.md` |
| `docs/baselines/supersession_filter.md` (changed) | `docs/baselines/supersession_filter.md` |

## Run config (2)

| File | Source path |
| :-- | :-- |
| `config/plan08_final.json` | `config/plan08_final.json` |
| `config/plan09_final.json` | `config/plan09_final.json` |

## Run config (EXP-36 tuned retrieval & EXP-74 fixed-id runs) (4)

| File | Source path |
| :-- | :-- |
| `output/v7_runs/EXP-36/dense_hybrid_tuning.json` | `output/v7_runs/EXP-36/dense_hybrid_tuning.json` |
| `output/v7_runs/EXP-74/final_fixid.json` | `output/v7_runs/EXP-74/final_fixid.json` |
| `output/v7_runs/EXP-74/plan08_final_fixid.json` | `output/v7_runs/EXP-74/plan08_final_fixid.json` |
| `output/v7_runs/EXP-74/plan09_final_fixid.json` | `output/v7_runs/EXP-74/plan09_final_fixid.json` |

## Split ids (7)

| File | Source path |
| :-- | :-- |
| `data/splits/plan07_dev_test.json` | `data/splits/plan07_dev_test.json` |
| `data/splits/plan08_dev_ext.json` | `data/splits/plan08_dev_ext.json` |
| `data/splits/plan08_main_ids_lfm3.json` | `data/splits/plan08_main_ids_lfm3.json` |
| `data/splits/plan08_main_ids_qwen4b.json` | `data/splits/plan08_main_ids_qwen4b.json` |
| `data/splits/plan08_main_ids_qwen9b.json` | `data/splits/plan08_main_ids_qwen9b.json` |
| `data/splits/plan08_main_rows.json` | `data/splits/plan08_main_rows.json` |
| `data/splits/plan09_structmemeval_split.json` | `data/splits/plan09_structmemeval_split.json` |

## Code (143)

| File | Source path |
| :-- | :-- |
| `scripts/audit_hardcoded_heuristics.py` | `scripts/audit_hardcoded_heuristics.py` |
| `scripts/graphiti_worker.py` | `scripts/graphiti_worker.py` |
| `scripts/ingest_all.py` | `scripts/ingest_all.py` |
| `scripts/judge/__init__.py` | `scripts/judge/__init__.py` |
| `scripts/judge/build_jv_items.py` | `scripts/judge/build_jv_items.py` |
| `scripts/judge/harness.py` (changed) | `scripts/judge/harness.py` |
| `scripts/paper/__init__.py` | `scripts/paper1b/__init__.py` |
| `scripts/paper/decomp_2x2.py` (changed) | `scripts/paper1b/decomp_2x2.py` |
| `scripts/paper/fig_decomp.py` (changed) | `scripts/paper1b/fig_decomp.py` |
| `scripts/paper/fig_length_recall.py` (changed) | `scripts/paper1b/fig_length_recall.py` |
| `scripts/paper/fx_merge.py` (changed) | `scripts/paper1b/fx_merge.py` |
| `scripts/paper/judge_kappa.py` (changed) | `scripts/paper1b/judge_kappa.py` |
| `scripts/paper/paper1b_diagnostics.py` (changed) | `scripts/paper1b/paper1b_diagnostics.py` |
| `scripts/paper/qa15_plural.py` (changed) | `scripts/paper1b/qa15_plural.py` |
| `scripts/paper/store_reader_split.py` (changed) | `scripts/paper1b/store_reader_split.py` |
| `scripts/plan08_ra3_boxes.py` | `scripts/plan08_ra3_boxes.py` |
| `scripts/plan08_s5_compare.py` | `scripts/plan08_s5_compare.py` |
| `scripts/plan08_t5.py` | `scripts/plan08_t5.py` |
| `scripts/plan09/__init__.py` | `scripts/plan09/__init__.py` |
| `scripts/plan09/a4_a6_decide.py` | `scripts/plan09/a4_a6_decide.py` |
| `scripts/plan09/arv_decide.py` | `scripts/plan09/arv_decide.py` |
| `scripts/plan09/export_paper_claims.py` (changed) | `scripts/plan09/export_paper_claims.py` |
| `scripts/plan09/layer3_adapters.py` | `scripts/plan09/layer3_adapters.py` |
| `scripts/plan09/layer3_baseline.py` | `scripts/plan09/layer3_baseline.py` |
| `scripts/plan09/make_paper_tables.py` | `scripts/plan09/make_paper_tables.py` |
| `scripts/plan09/pilot_report.py` | `scripts/plan09/pilot_report.py` |
| `scripts/plan09/predictions_ledger_counts.py` | `scripts/plan09/predictions_ledger_counts.py` |
| `scripts/plan09/s31_judge.py` | `scripts/plan09/s31_judge.py` |
| `scripts/plan09/s3_decide.py` | `scripts/plan09/s3_decide.py` |
| `scripts/plan09/s89_decide.py` | `scripts/plan09/s89_decide.py` |
| `scripts/plan09/sme_report.py` | `scripts/plan09/sme_report.py` |
| `scripts/plan09/test_tables.py` | `scripts/plan09/test_tables.py` |
| `scripts/plan09_rules/__init__.py` | `scripts/plan09_rules/__init__.py` |
| `scripts/plan09_rules/common.py` | `scripts/plan09_rules/common.py` |
| `scripts/plan09_rules/e_p1.py` | `scripts/plan09_rules/e_p1.py` |
| `scripts/plan09_rules/e_s3.py` | `scripts/plan09_rules/e_s3.py` |
| `scripts/plan09_rules/stats.py` | `scripts/plan09_rules/stats.py` |
| `scripts/run_v7_experiments.py` | `scripts/run_v7_experiments.py` |
| `scripts/verify_claims.py` | `scripts/verify_claims.py` |
| `scripts/verify_claims_plan08.py` (changed) | `scripts/verify_claims_plan08.py` |
| `scripts/verify_claims_plan09.py` | `scripts/verify_claims_plan09.py` |
| `src/__init__.py` | `src/__init__.py` |
| `src/core/__init__.py` | `src/core/__init__.py` |
| `src/core/arm_ids.py` | `src/core/arm_ids.py` |
| `src/core/backbones.py` | `src/core/backbones.py` |
| `src/core/embedding_query.py` | `src/core/embedding_query.py` |
| `src/core/gates.py` | `src/core/gates.py` |
| `src/core/graph_store.py` | `src/core/graph_store.py` |
| `src/core/lmstudio_client.py` | `src/core/lmstudio_client.py` |
| `src/core/model_manager.py` | `src/core/model_manager.py` |
| `src/core/paths.py` | `src/core/paths.py` |
| `src/core/prompts.py` | `src/core/prompts.py` |
| `src/core/reader_call.py` | `src/core/reader_call.py` |
| `src/core/reader_tokenizer.py` | `src/core/reader_tokenizer.py` |
| `src/core/reasoning_schemas.py` | `src/core/reasoning_schemas.py` |
| `src/core/response_cache.py` | `src/core/response_cache.py` |
| `src/core/truncation_monitor.py` | `src/core/truncation_monitor.py` |
| `src/core/types.py` | `src/core/types.py` |
| `src/evaluation/__init__.py` | `src/evaluation/__init__.py` |
| `src/evaluation/arm_fidelity.py` | `src/evaluation/arm_fidelity.py` |
| `src/evaluation/benchmarks.py` | `src/evaluation/benchmarks.py` |
| `src/evaluation/budget.py` | `src/evaluation/budget.py` |
| `src/evaluation/corpus_store.py` | `src/evaluation/corpus_store.py` |
| `src/evaluation/coverage_packer.py` | `src/evaluation/coverage_packer.py` |
| `src/evaluation/embedding_matrix_cache.py` | `src/evaluation/embedding_matrix_cache.py` |
| `src/evaluation/exp30_campaign.py` | `src/evaluation/exp30_campaign.py` |
| `src/evaluation/exp35_c4.py` | `src/evaluation/exp35_c4.py` |
| `src/evaluation/exp36_tuning.py` | `src/evaluation/exp36_tuning.py` |
| `src/evaluation/exp37_retrieval.py` | `src/evaluation/exp37_retrieval.py` |
| `src/evaluation/final_config.py` | `src/evaluation/final_config.py` |
| `src/evaluation/forensic_logger.py` | `src/evaluation/forensic_logger.py` |
| `src/evaluation/graphiti_arm.py` | `src/evaluation/graphiti_arm.py` |
| `src/evaluation/layer3.py` | `src/evaluation/layer3.py` |
| `src/evaluation/literature_baselines.py` | `src/evaluation/literature_baselines.py` |
| `src/evaluation/lme_dates.py` | `src/evaluation/lme_dates.py` |
| `src/evaluation/metrics.py` | `src/evaluation/metrics.py` |
| `src/evaluation/plan07_suites/__init__.py` | `src/evaluation/plan07_suites/__init__.py` |
| `src/evaluation/plan07_suites/babilong.py` | `src/evaluation/plan07_suites/babilong.py` |
| `src/evaluation/plan07_suites/boxes.py` | `src/evaluation/plan07_suites/boxes.py` |
| `src/evaluation/plan07_suites/longmemeval.py` | `src/evaluation/plan07_suites/longmemeval.py` |
| `src/evaluation/plan07_suites/multihop.py` | `src/evaluation/plan07_suites/multihop.py` |
| `src/evaluation/plan07_suites/planbench.py` | `src/evaluation/plan07_suites/planbench.py` |
| `src/evaluation/plan07_suites/registry.py` | `src/evaluation/plan07_suites/registry.py` |
| `src/evaluation/plan07_suites/ruler.py` (changed) | `src/evaluation/plan07_suites/ruler.py` |
| `src/evaluation/plan07_suites/structmemeval.py` | `src/evaluation/plan07_suites/structmemeval.py` |
| `src/evaluation/plan07_suites/weakness.py` | `src/evaluation/plan07_suites/weakness.py` |
| `src/evaluation/plan08_dev_ext.py` | `src/evaluation/plan08_dev_ext.py` |
| `src/evaluation/plan08_stats.py` | `src/evaluation/plan08_stats.py` |
| `src/evaluation/run_config.py` | `src/evaluation/run_config.py` |
| `src/evaluation/run_index.py` | `src/evaluation/run_index.py` |
| `src/evaluation/store_naming.py` | `src/evaluation/store_naming.py` |
| `src/evaluation/token_match.py` | `src/evaluation/token_match.py` |
| `src/evaluation/tuned_retrieval.py` | `src/evaluation/tuned_retrieval.py` |
| `src/evaluation/whole_unit_packer.py` | `src/evaluation/whole_unit_packer.py` |
| `src/ingestion/__init__.py` | `src/ingestion/__init__.py` |
| `src/ingestion/event_time.py` | `src/ingestion/event_time.py` |
| `src/ingestion/label_induction.py` | `src/ingestion/label_induction.py` |
| `src/ingestion/neural_ingester.py` | `src/ingestion/neural_ingester.py` |
| `src/ingestion/nli_encoder.py` | `src/ingestion/nli_encoder.py` |
| `src/ingestion/ontology.py` | `src/ingestion/ontology.py` |
| `src/ingestion/policy_algebra_v10.py` | `src/ingestion/policy_algebra_v10.py` |
| `src/ingestion/policy_inference.py` | `src/ingestion/policy_inference.py` |
| `src/ingestion/raw_score_cache.py` | `src/ingestion/raw_score_cache.py` |
| `src/ingestion/reconsolidate.py` | `src/ingestion/reconsolidate.py` |
| `src/ingestion/span_relation_models.py` | `src/ingestion/span_relation_models.py` |
| `src/ingestion/type_gate.py` | `src/ingestion/type_gate.py` |
| `src/pipeline/__init__.py` | `src/pipeline/__init__.py` |
| `src/pipeline/complexity.py` | `src/pipeline/complexity.py` |
| `src/pipeline/dentate_engine.py` | `src/pipeline/dentate_engine.py` |
| `src/pipeline/memory_renderer.py` | `src/pipeline/memory_renderer.py` |
| `src/retrieval/__init__.py` | `src/retrieval/__init__.py` |
| `src/retrieval/ann_index.py` | `src/retrieval/ann_index.py` |
| `src/retrieval/cooc_edges.py` | `src/retrieval/cooc_edges.py` |
| `src/retrieval/date_recency.py` | `src/retrieval/date_recency.py` |
| `src/retrieval/decision_rag.py` | `src/retrieval/decision_rag.py` |
| `src/retrieval/edgemem_style.py` | `src/retrieval/edgemem_style.py` |
| `src/retrieval/entity_canonicalisation.py` | `src/retrieval/entity_canonicalisation.py` |
| `src/retrieval/entropy_router.py` | `src/retrieval/entropy_router.py` |
| `src/retrieval/graph_search.py` | `src/retrieval/graph_search.py` |
| `src/retrieval/hipporag2_faithful.py` (changed) | `src/retrieval/hipporag2_faithful.py` |
| `src/retrieval/hipporag2_filter_prompt.py` (changed) | `src/retrieval/hipporag2_filter_prompt.py` |
| `src/retrieval/hybrid_first_stage.py` | `src/retrieval/hybrid_first_stage.py` |
| `src/retrieval/levers.py` | `src/retrieval/levers.py` |
| `src/retrieval/proposition_index.py` | `src/retrieval/proposition_index.py` |
| `src/retrieval/sparsity_fallback.py` | `src/retrieval/sparsity_fallback.py` |
| `src/retrieval/wavefront_ppr.py` | `src/retrieval/wavefront_ppr.py` |
| `src/tools/__init__.py` | `src/tools/__init__.py` |
| `src/tools/domain_specific_solver.py` | `src/tools/domain_specific_solver.py` |
| `src/verification/__init__.py` | `src/verification/__init__.py` |
| `src/verification/arv.py` | `src/verification/arv.py` |
| `src/verification/arv_extractor.py` | `src/verification/arv_extractor.py` |
| `src/verification/arv_wiring.py` | `src/verification/arv_wiring.py` |
| `src/verification/functional_state.py` | `src/verification/functional_state.py` |
| `src/verification/g2d.py` | `src/verification/g2d.py` |
| `src/verification/modulo_critics.py` | `src/verification/modulo_critics.py` |
| `src/verification/p8c.py` | `src/verification/p8c.py` |
| `src/verification/p8ja.py` | `src/verification/p8ja.py` |
| `src/verification/p8k.py` | `src/verification/p8k.py` |
| `src/verification/p8m4.py` | `src/verification/p8m4.py` |
| `src/verification/question_parse.py` | `src/verification/question_parse.py` |
| `src/verification/store_noise.py` | `src/verification/store_noise.py` |
| `src/verification/strips_domain.py` | `src/verification/strips_domain.py` |
| `src/verification/time_scope.py` | `src/verification/time_scope.py` |

Copied: 247 files; added: 9.
