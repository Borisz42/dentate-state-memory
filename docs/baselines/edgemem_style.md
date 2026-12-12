# Fidelity note: EdgeMem-style memory (`edgemem_style`; plan09 S.9b)

Status: written in plan09 step 1.12 before any dev run (step 3.8); implemented as `EdgeMemStyleArm` (`src/evaluation/literature_baselines.py`) and `src/retrieval/edgemem_style.py`.

## Source and commit

- **Source:** the EdgeMem paper, **re-implemented from the paper** and labelled "-style". The arm is **never called
  EdgeMem** (no arm is named after a system unless it runs that system's code).
- **Reference code, read only, differs from the paper:**
  - `external/edgemem` = `Soullesskid/edgemem`, commit `4610234` (Apache-2.0): differs from the EdgeMem paper.
  - PyPI `edgemem` 0.1.3, `external/edgemem-pypi` (Apache-2.0): not the paper's system.
  Neither is run or wrapped; both are reference only.

## Definition (from the paper)

spaCy NER and keywords, `rank_bm25`, `dateparser`; three retrieval channels: **time**, **co-occurrence**, **episode**,
with the paper's quotas k = 14 / 4 / 2 and an 18-item cap; budget matched to B = 4096 by the shared packer. Items are
rendered as plain passages (no Stream 1, no Dentate store). Dependencies: `rank_bm25`, `dateparser`, spaCy (check
`pyproject.toml` in step 3.8 before implementing; adding a dependency needs the licence check).

## Classified changes

| Change | Class | Note |
|---|---|---|
| Re-implemented from the paper, not the repo or package | method change (disclosed) | "-style"; the repo and PyPI package differ from the paper (above). Open item O1: re-read the paper's channel definitions before the spec is written. |
| 18-item cap kept, then packed to B = 4096 | budget-matching | The cap and the quotas are the paper's; B is the shared equal budget. If the cap binds below B, tokens go unused; reported, not tuned. |
| Same Reader, R2 contract, judge, data, S.1 dates | budget-matching | Equal-budget protocol. |
| Local Reader, `s_dev` profile where used | hardware / platform | Platform named in the tables. |

Rule E-S9: if within the CI of Dentate on the state-natural rows, the paper says state tracking does not help there.
Tests: new arm id only; existing arm hashes unchanged.
