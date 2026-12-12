# Computed State, Presentation, or Task Modules? Decomposing a State Memory's Gain for Small Language Models

**Paper (PDF, review copy):** [`paper/Computed-State-Presentation-or-Task-Modules-review-copy.pdf`](paper/Computed-State-Presentation-or-Task-Modules-review-copy.pdf). This is a line-numbered draft for feedback, so comments
can cite line numbers. It is built from `paper/main_review.tex`, which wraps `paper/main.tex`; the published
version will be built from `main.tex` without line numbers.

This is the reproducibility release for the paper. It contains the subset of the Dentate research codebase that the
paper needs, together with the run records behind every reported number, table and figure. The full Dentate
codebase is not public. [`MANIFEST.md`](MANIFEST.md) lists every file here and the path it has in that codebase.

The memory system is called Dentate in the code. The name comes from the dentate gyrus, a region of the hippocampal
formation in the brain's temporal lobe that helps process incoming information for memory formation, pattern
separation and mood regulation.

The paper's arms are:

- **Dentate**: a typed store with interval closure, a state view and derived task modules.
- **Render-matched**: the same store, with interval closure off before retrieval and rendering.
- **Binary flag**: closure kept, but intervals are rendered as "no longer valid" markers.
- **Oracle evidence**: the gold chunks only.
- **Baselines**: Base (window), Dense, Hybrid, HippoRAG 2, LLM-Modulo, supersession filter, EdgeMem-style,
  date-recency Hybrid, and token-matched variants.

The paper cites [`docs/baselines/`](docs/baselines/), which specifies each baseline and every change made to a ported
one.

Internal ids such as `EXP-*`, `plan09` and `p9_*` are kept as they were during development. They preserve provenance,
and the run records store sha256 hashes over the paths and files that use them.

License: Apache 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Third-party material is listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate  on Linux/macOS
pip install -r requirements.txt
```

Python 3.11+ (the paper's original runs used Python 3.11). Level 1 below needs only the standard library, plus
`matplotlib` for the figures (`pip install matplotlib`). The full `requirements.txt` is needed for Levels 2 and 3.

## What you can reproduce, at three levels

| Level | What | Needs | Time |
| :-- | :-- | :-- | :-- |
| 1 | Check every number in the paper against the run records; rebuild all tables and both result figures | Python 3.11+ (+ matplotlib) | seconds |
| 2 | Rebuild the run records (report JSONs) from per-item traces | the traces (not included, about 7 GB); full requirements | minutes to hours |
| 3 | Produce the traces: build stores, run every arm with the three Readers | benchmarks, GGUF Readers, llama.cpp server, one GPU | days |

### Level 1: check the paper against the records (self-contained)

```
python scripts/verify_claims_plan09.py --main paper/main.tex
python scripts/plan09/make_paper_tables.py --out-dir paper/tables --check
python scripts/paper/check_claims_export.py
python scripts/paper/fig_decomp.py
python scripts/paper/fig_length_recall.py
```

- **`verify_claims_plan09.py`** checks every printed number in `paper/main.tex` against its anchor in
  `output/v9_runs/paper_claims.json`. Each number carries a `% claim:<path>` comment or a `\claim{<path>}{<value>}`
  macro. The script also checks that every baseline the paper names has a spec file. Expected output:
  `verify_claims_plan09: PASSED`.
- **`make_paper_tables.py --check`** rebuilds the `paper/tables/p9_*.tex` tables from the claims file and compares
  them with the files on disk. Expected output: `ok`.
- **`check_claims_export.py`** rebuilds the claims file from the run records under `output/` with
  `scripts/plan09/export_paper_claims.py`, then compares the result with the file on disk.
  - Expected output: `check_claims_export: OK`.
  - Five post-hoc blocks (`raw.p1b_*`, see Level 2) come from the traces and are not rebuilt here.
  - `export_paper_claims.py --check` on its own reports `STALE`, because those five blocks are on disk but not in the
    rebuild.
- **The two figure scripts** redraw Figure 2 (`paper/figures/fig_decomp.*`, from `paper/decomp_2x2.json`) and
  Figure 3 (`paper/figures/fig_length_recall.*`, from `paper/length_recall.json`). Re-running reproduces both figures
  deterministically (PNG bytes are identical on the same OS/`matplotlib` stack; PDFs embed the creation date).

To build the paper PDF, run this in `paper/` (the ACL style files are included):

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

### Level 2: run records from traces (traces not included)

The per-item traces total about 7 GB: one `sample_traces.jsonl` / `sample_traces_full.jsonl` per run folder. They
also repeat benchmark text, so they are not included here. If you have them, set `DENTATE_MAIN` to the folder that
holds `output/benchmark_runs/` and `data/exp74_merged_runs/`. It defaults to this repository's root.

1. **`scripts/paper/fx_merge.py`** builds `data/exp74_merged_runs`. It takes the published run folders and swaps in
   the rows rerun on the rebuilt stores (store ids fixed: the derived-edge id fix described in the paper's
   Limitations).
2. **Report builders** write the records under `output/v9_runs/`:
   - `scripts/plan09/test_tables.py`: test tables, row groups, and the E-P1 paired bootstrap.
   - `s89_decide.py`: the E-S8/E-S9 mechanism decomposition.
   - `a4_a6_decide.py`: E-A4/E-A6.
   - `arv_decide.py`: the answer audit.
   - `layer3_baseline.py`.
   - `sme_report.py`: StructMemEval.
   - `pilot_report.py`.

   The bootstrap and the rule implementations are in `scripts/plan09_rules/` (`stats.py`, `e_p1.py`, and so on).
3. **Post-hoc paper analyses** each write a JSON into `paper/` and a `raw.p1b_*` block into the claims file:
   - `scripts/paper/decomp_2x2.py`: the 2×2 decomposition (Figure 2).
   - `store_reader_split.py`: the store × Reader split.
   - `paper1b_diagnostics.py`: the length/recall data (Figure 3) and diagnostics.
   - `qa15_plural.py`.
   - `judge_kappa.py`: human–judge agreement. It also needs the blind human label files, which are not included.
     Its output, `paper/judge_calibration.json`, is included.
4. **`scripts/plan09/export_paper_claims.py`** then rebuilds `output/v9_runs/paper_claims.json` from the records.

The development-phase decision records (EXP-49 to EXP-67) were produced by scripts that are not in this subset. Their
output JSONs are included, so every number the paper cites from them can still be checked at Level 1.

Judging: LongMemEval_S answers were scored by `gemini-4-hydrogen-low` (the CLI model slug recorded during the
Nov–Dec 2026 runs), and the stored labels are part of the run records. `scripts/judge/harness.py` prepares judge items
and parses stored labels, and the report builders use it for that. Producing new judgments needs the external judge
CLI that the harness calls (`AGY_BIN`, `AGY_TASK_SCRIPT`), which is not included.

### Level 3: rerunning the experiments

The entry point is `scripts/run_v7_experiments.py`; every part of `src/` that it imports is included. The paper's
test runs used:

```
python scripts/run_v7_experiments.py --exp EXP-74 --split test \
    --sample-ids-file data/splits/plan08_main_ids_lfm3.json \
    --final-config output/v7_runs/EXP-74/final_fixid.json \
    --backbone qwen3.5-2b --serving-profile s_dev --require-cache --trace-level full \
    --lme-dates --suites <suites> --arms <arm> --tag <tag>
```

- **`--sample-ids-file`**: `data/splits/plan08_main_ids_lfm3.json` holds the full test split (`"head": "full"`, 740
  questions across 11 suites) used for all three Readers (the `plan08_main_ids_qwen4b.json` file is an earlier
  50-per-suite subset).
- **`--final-config`** is `config/plan09_final.json` with only the store version changed (`gliner_relex_v9_0_fixid`).
  That config is the frozen configuration: levers RB2, P8K, P8C and P8M4, wavefront routing, a token budget of 4,096
  and GLiNER-Relex extraction.
- **`--arms`** takes arm ids such as `dentate`, `esr_render_matched`, `binary_flag`, `oracle_evidence`,
  `hybrid_rag`, `dense_rag`, `base_llm_window` and `hipporag2`.
- **`--backbone`** is `qwen3.5-2b`, `qwen3.5-4b` or `lfm3-1.7b`.
- **Stores** are built with `scripts/ingest_all.py` (GLiNER-Relex extraction, `src/ingestion/`), for example:
  ```
  DENTATE_DATA_WRITE=1 python scripts/ingest_all.py --plan07 \
      --extractor-id gliner_relex_v9_0_fixid --suites <suites> --split-select test:all
  ```
- **Tuned retrieval config**: `dense_rag`, `hybrid_rag`, `supersession_filter`, `date_recency_hybrid`, `llm_modulo_tools`, `dense_rag_tm` and `hybrid_rag_tm` read their dev-tuned `(chunk_tokens, k)` settings from [`output/v7_runs/EXP-36/dense_hybrid_tuning.json`](output/v7_runs/EXP-36/dense_hybrid_tuning.json) (`src/evaluation/tuned_retrieval.py`; included here — at `B = 4,096`, `chunk_tokens = 128`, `k = 27` for Dense and `k = 29` for Hybrid).
- **Graphiti**: the arm (`src/evaluation/graphiti_arm.py`) runs `scripts/graphiti_worker.py` in a separate
  environment with `graphiti-core` 0.31.2 and FalkorDB.

Environment:

- **`DENTATE_DATA_ROOT`** points to an absolute data folder holding the `raw/` benchmark files, the stores, the caches
  and `splits/` (copy `data/splits/` there). When `DENTATE_DATA_ROOT` is set, writes under it are blocked by default
  (`src/core/paths.py`); set **`DENTATE_DATA_WRITE=1`** when building stores with `scripts/ingest_all.py` or running
  fresh experiments that populate caches.
- **`DENTATE_EXTERNAL_ROOT`** points to an absolute folder with clones of the upstream repositories listed below.
- **Embeddings** are configured with `DENTATE_EMBED_MODE` (`lmstudio`, `sidecar`, or `cache_only`). In `sidecar` mode,
  point `DENTATE_EMBED_SIDECAR_URL` (must use `127.0.0.1`, default `http://127.0.0.1:8765`) at an OpenAI-compatible
  `/v1/embeddings` endpoint serving Qwen3-Embedding-0.6B (e.g., `llama-server --embeddings --port 8765 -m <model>.gguf`).

The paper's runs read cached stores and responses (`--require-cache`). For a fresh run without pre-built caches, omit
`--require-cache`; the runner will call the Reader and embedding endpoints instead, and Reader nondeterminism across
different hardware or llama.cpp builds can shift individual rows.

## Benchmarks (not included; download them from these sources)

| Benchmark | Source | Version used | Place under |
| :-- | :-- | :-- | :-- |
| BABILong qa1, qa2, qa3, qa15, qa16 (8K–128K) | Hugging Face `RMT-team/babilong`; code `github.com/booydar/babilong` | dataset revision `ee0d588794c7ac098062ee0d247c733d62e94fe2`; code `7a6efee` | `$DENTATE_DATA_ROOT/raw/babilong/release/`, `$DENTATE_EXTERNAL_ROOT/babilong` |
| bAbI tasks 1-20 v1.2 (en-10k), used to annotate BABILong rows | Facebook bAbI release | v1.2 | `$DENTATE_DATA_ROOT/raw/babilong/babi/tasks_1-20_v1-2/en-10k/` |
| LongMemEval_S (cleaned) | Hugging Face `xiaowu0162/longmemeval-cleaned`; code `github.com/xiaowu0162/LongMemEval` | data `98d7416c24c778c2fee6e6f3006e7a073259d48f`; code `9e0b455f4ef0e2ab8f2e582289761153549043fc` | `$DENTATE_DATA_ROOT/raw/longmemeval/longmemeval_s_cleaned.json` |
| RULER variable tracking & NIAH multi-key (generated by RULER's own scripts) | `github.com/NVIDIA/RULER` | `db43f92ff634bbce1c33d1fb15858aec4bba509a` | `$DENTATE_EXTERNAL_ROOT/RULER` |
| MuSiQue, 2WikiMultihopQA, HotpotQA (pooled control corpora) | HippoRAG 2 dataset files (`github.com/OSU-NLP-Group/HippoRAG`) | `d5c8329422e0a0b834a15874545cb6a74b4f9b26` | `$DENTATE_EXTERNAL_ROOT/HippoRAG` |
| StructMemEval | `github.com/yandex-research/StructMemEval` | `64d2c9b242deb394e3ef94a318868a55261e141b` | `$DENTATE_EXTERNAL_ROOT/StructMemEval` |

Baseline code: HippoRAG 2 (`github.com/OSU-NLP-Group/HippoRAG`, `d5c8329422e0a0b834a15874545cb6a74b4f9b26`) and
Graphiti (`github.com/getzep/graphiti`, `d72407dcedac911e1be9fc15b55e8c05a3efcc36`).

The test and development question ids are in `data/splits/`. These files hold ids only, no benchmark text.

## Models and hardware

- **Readers** (GGUF files, served by one `llama-server` from llama.cpp b12211 at `http://127.0.0.1:8080`):
  - Qwen3.5-2B Q8_0 with MTP speculative decoding (the development Reader).
  - Qwen3.5-4B Q5_K_M with MTP.
  - LFM3-1.7B Q8_0.
- **Serving profile `s_dev`**: `-np 1 -c 16384 --jinja --spec-type draft-mtp`, thinking off, temperature 0, top-k 1,
  seed 20261123, prompt cache on.
- **Extraction**: `knowledgator/gliner-relex-large-v1.0`.
- **NLI**: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`.
- **Embeddings**: Qwen3-Embedding-0.6B (Q8_0).
- **Hardware**: one NVIDIA GeForce RTX 3070 (8 GB) on Windows 11, Python 3.11. One Graphiti baseline slice ran on a
  rented cloud GPU.

## Layout

```
paper/                 paper source, generated tables (p9_*.tex), figures, post-hoc analysis outputs
                       (review copy: paper/Computed-State-Presentation-or-Task-Modules-review-copy.pdf)
output/v9_runs/        run records: the report JSONs the claims are anchored to, and paper_claims.json
output/v8_runs/        one earlier record the paper cites (RA1b slice)
output/v7_runs/        final run configs (EXP-74) and dev-tuned Dense/Hybrid retrieval config (EXP-36)
plans/plan09/rules.md  the pre-registered decision rules (source of four quoted thresholds)
config/                frozen configs, language allowlist (a table input)
data/splits/           question ids of the dev/test splits
docs/baselines/        baseline specifications
src/                   memory system, baselines, evaluation (imported by the runner)
scripts/               runner, ingestion, report builders, analyses, tables, claim checker
```

## Citation

```bibtex
@misc{borbely2026computedstate,
  title         = {Computed State, Presentation, or Task Modules? Decomposing a State Memory's Gain for Small Language Models},
  author        = {Borb{\'e}ly, D{\'a}vid},
  year          = {2026},
  eprint        = {TBD},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
