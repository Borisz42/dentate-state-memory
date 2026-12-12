# StructMemEval loader (plan09 step 1.16, S.7)

Module `src/evaluation/plan07_suites/structmemeval.py`; builder `scripts/plan09/build_structmemeval.py`;
tests `tests/test_plan09_structmemeval_loader.py`. Measurement only; no Dentate scoring here.

- Source: `yandex-research/StructMemEval` (Apache-2.0), shallow clone at `external/StructMemEval` (gitignored),
  commit `64d2c9b242deb394e3ef94a318868a55261e141b`.
- Suites: `structmemeval_tree` (22 cases, 701 queries), `structmemeval_state` (56 cases, 1 query each),
  `structmemeval_ledger` (15 cases, 1 query each; reference answers are alternative settlements). Registered in
  `STRUCTMEMEVAL_SUITES` (not in `PLAN07_SUITES`, so `tests/test_plan07_registry.py` is unchanged). Message counts:
  tree 250, state 18-58, ledger 50 (EXP-51 licence log).
- Split: `data/splits/plan09_structmemeval_split.json`, by case, stratified per category, seed 20261123, floor(n/2) dev:
  tree 11/11, state 28/28, ledger 7/8. Written once, before any run (the writer refuses to overwrite). Embedded
  `content_sha256` = `51ff063de78e1472476555058761f7fbbe12e7721d3e20848cbf8ddc8a5015d4` (checked by `load_split`);
  file sha256 = `91868d5baef4217189f7e6aeb48f31adc0ea5a5cad210778d359c085a9e924c2`.
- Scoring: normalised EM (primary), `contains`, ledgers also `settlement_set_match`; `judge_payload` is the hook for LLM judging.

| Category | Suite | Layer-3 metric | Gold |
| :-- | :-- | :-- | :-- |
| State Tracking | `structmemeval_state` | `r_cur` | reference answer at query time (current state value) |
| Transaction Ledgers | `structmemeval_ledger` | `ledger_EM` | reference settlement as a set of (payer, payee, amount) |
| Tree Structures | `structmemeval_tree` | `closure_F1` | reference answer as closure / structure gold |
