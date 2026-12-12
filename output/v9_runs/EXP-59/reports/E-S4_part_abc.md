# E-S4 (S.4 KM postulates), parts (a)-(c): first run on the frozen operator (2026-11-23, CPU, synthetic streams only)

Tests committed before running (8b8a687): output/v9_runs/EXP-59/hidden_tests/test_km_properties.py (63 cases, seed 20261123).
Result: 49 passed, **14 failed** (raw list: test_run_1.txt). Rule E-S4 is report-only; its pass condition (0 violated U1-U6 and separate-property cases; reference spec equal to the frozen views on 100 % of dev Stream 1 values) is **not met on the synthetic cases**.

Violations (root causes, from the spec author's code reading, confirmed by the failing cases):
1. U1 on `points_to` and the ledger: the document-level dedup signature `_state_event_sig` ignores time and source, so A->B->A (return to an earlier target), a reset to an earlier balance and a second deposit of the same amount are dropped (the new fact does not hold afterwards).
2. U3 / U2 / U6 on `holds_role`: Guard 3 does not close the old value, two roles stay open (functional key with two open values).
3. U5 on the ledger (conjunctive update) follows from 1.
4. Reference-vs-views mismatches on raw streams (ptr, role, ledger) have the same causes (the reference implements the spec; the views deviate).
Outside the tested language (reported only): a move into a room closes the city but not the reverse; `norm_value` strips English articles (G33 allowlist).

Consequence (rule text): a violation is "fixed byte-identically on frozen dev traces, or becomes a lever under E21 / E21a". Fixes touch core files (neural_ingester dedup, reconsolidate Guard 3) and need spec-author + core-reviewer + a frozen-trace byte-identity check; they are NOT part of session A (scope discipline). Decision deferred to session B/C: recorded as an open item in handoff_A.md. The paper must not claim "satisfies U1-U6" for the current operator; it can claim the postulates hold for the Functional location / succeeded_by classes (those cases pass).
Part (d) (RA1b Graphiti slice stores, FalkorDB) not run yet.


## Auditor correction (2026-11-23)
Part (c) ran on synthetic streams only; the dev-trace differential, part (d) and the proof check are open. Make no U1-U8 claim in any scope until the fixes and those checks are done; per-class pass counts are descriptive only. Any earlier sentence saying the Functional location / succeeded_by classes may be claimed is withdrawn.
