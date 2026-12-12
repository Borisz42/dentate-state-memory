# Third-party notices

This repository is licensed under the Apache License 2.0 (see `LICENSE`). It includes or derives from the
third-party material below, which keeps its own license.

## HippoRAG (MIT License)

Source: https://github.com/OSU-NLP-Group/HippoRAG, commit `d5c8329422e0a0b834a15874545cb6a74b4f9b26`.

Files:
- `src/retrieval/hipporag2_filter_prompt.py`: verbatim copy of the recognition-memory filter prompt
  (`src/hipporag/prompts/filter_default_prompt.py`).
- `src/retrieval/hipporag2_faithful.py`: a re-implementation adapted from HippoRAG 2's retrieval code. Prompts,
  constants and the graph construction follow upstream.

```
MIT License

Copyright (c) 2025 OSU Natural Language Processing

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## RULER (Apache License 2.0)

Source: https://github.com/NVIDIA/RULER, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`.
Copyright (c) 2024, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.

- `src/evaluation/plan07_suites/ruler.py`: the official metric functions, copied verbatim from
  `scripts/eval/synthetic/constants.py`.

## BABILong (Apache License 2.0)

Source: https://github.com/booydar/babilong, commit `7a6efee29f5cac03c3c410e6799c80fd2ffe3610`. Licensed under the
Apache License, Version 2.0.

- `src/evaluation/plan07_suites/babilong.py`: the official metric (`compare_answers`, `TASK_LABELS`), copied verbatim
  from `babilong/metrics.py`.

## ACL style files (paper build only)

- `paper/acl.sty`: the official *ACL LaTeX style file from https://github.com/acl-org/acl-style-files, distributed
  under that repository's terms. It is unmodified.
- `paper/acl_natbib.bst`: the ACL BibTeX style. It is based on `acl_natbib_basic.bst` (Copyright 1994-2011 Patrick W
  Daly), with urlbst modifications (Copyright 2002-23 Norman Gray), and is distributed under the LaTeX Project Public
  License (LPPL), as stated in the file header. It is unmodified.

These files are needed only to build the paper PDF. They are not part of the Apache-2.0-licensed code.

## Not included

Benchmarks (BABILong, bAbI, LongMemEval, RULER, StructMemEval) and the baseline systems' code (HippoRAG, Graphiti,
LLMs-Planning) are not redistributed. The README lists where to get them.
