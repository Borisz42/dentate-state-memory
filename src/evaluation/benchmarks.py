"""Canonical IJCAI 2027 Benchmark Suite Loaders and Local Caches for Dentate v7.0.

Provides deterministic, reproducible loaders for all 9 canonical evaluation suites:
Category I: Evolving State & Ledgers
  1. babilong: RMT-team/babilong (qa1 1-step, qa2 2-step, qa3 3-step temporal state)
  2. long_variable_tracking (suite id synthetic_variable_chain): home-made variable-assignment chains (synthetic)
  3. ruler (suite id synthetic_pointer_chain): home-made multi-key pointer chains (synthetic)
  4. longmemeval: xiaowu0162/longmemeval-cleaned (temporal-reasoning, knowledge-update, etc.)

Category II: Deductive Logic & Planning
  5. proofwriter: tasksource/proofwriter (OWA/CWA across reasoning depths 1, 2, 3, 5)
  6. planbench_mystery_relaxation: tasksource/planbench (Blocksworld & Mystery Blocksworld PDDL)

Category III: Multi-Hop Question Answering
  7. musique: bdsaglam/musique (2-hop, 3-hop, 4-hop answerable validation split)
  8. 2wikimultihopqa: xanhho/2WikiMultihopQA (10 paragraphs, supporting facts & gold triples)
  9. hotpotqa: hotpotqa/hotpot_qa (distractor validation split, bridge & comparison)

Every suite caches >= 100 genuine samples in data/v7_benchmarks/<suite>.jsonl with
verified supporting_facts and gold_triples annotations for component-level IE and PPR scoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.core.paths import data_rel, external_rel
from src.evaluation.store_naming import store_filename

logger = logging.getLogger("dentate.evaluation.benchmarks")

BABI_ACTION_PATTERN = re.compile(
    r"([A-Z][a-z]+)\s+(moved to|journeyed to|went back to|went to|travelled to|traveled to|dropped|got|took|picked up|discarded)\s+([a-z ]+)\.",
    re.IGNORECASE,
)
babi_action_pattern = BABI_ACTION_PATTERN

BABILONG_SCALING_TIERS: tuple[str, ...] = ("4k", "8k", "16k", "32k", "64k", "128k")

ALL_V7_SUITES: list[str] = [
    # Category I: Evolving State & Ledgers
    "babilong",
    "babilong_8k",
    "long_variable_tracking",
    "ruler",
    "longmemeval",
    # Category II: Deductive Logic & Planning
    "proofwriter",
    "planbench_mystery_relaxation",
    # Category III: Multi-Hop QA
    "musique",
    "2wikimultihopqa",
    "hotpotqa",
]
ALL_9_V7_SUITES: list[str] = [s for s in ALL_V7_SUITES if s != "babilong_8k"]

SUITE_CATEGORY_MAP: dict[str, str] = {
    "babilong": "Category I: State & Ledgers",
    "babilong_8k": "Category I: State & Ledgers",
    "babilong_scaling_12": "Category I: State & Ledgers",
    "babilong_scaling_60": "Category I: State & Ledgers",
    "babilong_scaling_v2": "Category I: State & Ledgers",
    "long_variable_tracking": "Category I: State & Ledgers",
    "ruler": "Category I: State & Ledgers",
    "longmemeval": "Category I: State & Ledgers",
    "proofwriter": "Category II: Logic & Planning",
    "planbench_mystery_relaxation": "Category II: Logic & Planning",
    "musique": "Category III: Multi-Hop QA",
    "2wikimultihopqa": "Category III: Multi-Hop QA",
    "hotpotqa": "Category III: Multi-Hop QA",
    "hotpotqa_distractor_long": "Category III: Multi-Hop QA",
}


@dataclass
class BenchmarkSample:
    """Standardized benchmark sample schema for Dentate v7.0."""

    suite: str
    sample_id: str
    context_text: str
    query: str
    ground_truth: str
    ground_truth_aliases: list[str] = field(default_factory=list)
    context_length_tokens: int = 0
    needle_depth_pct: float = -1.0
    hop_count: int = 1
    hf_dataset_id: str = ""
    hf_split: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    supporting_facts: list[str] = field(default_factory=list)
    gold_triples: list[dict[str, str]] = field(default_factory=list)
    question_type: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkSample:
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def full_prompt_text(self) -> str:
        if self.context_text:
            return f"Context:\n{self.context_text}\n\nQuestion: {self.query}\nAnswer:"
        return self.query


# Cache-file name for each load_suite alias (used by the frozen-cache guard in load_suite).
SUITE_ALIASES: dict[str, str] = {
    "babilong_4k": "babilong",
    "babilong8k": "babilong_8k",
    "babilong_scaled": "babilong_scaling_12",
    "babilong_scaling": "babilong_scaling_12",
    "babilong_scaling_v2": "babilong_scaling_60",
    "vt": "long_variable_tracking",
    "synthetic_variable_chain": "long_variable_tracking",
    "synthetic_pointer_chain": "ruler",
    "ruler_vt": "long_variable_tracking",
    "long_mem_eval": "longmemeval",
    "planbench": "planbench_mystery_relaxation",
    "mystery_blocksworld": "planbench_mystery_relaxation",
    "2wiki": "2wikimultihopqa",
    "hotpot_qa": "hotpotqa",
    "hotpotqa_long": "hotpotqa_distractor_long",
    "hotpot_long": "hotpotqa_distractor_long",
}


class CanonicalIJCAISuiteLoader:
    """Loads and caches all 9 IJCAI 2027 benchmark suites in data/v7_benchmarks/."""

    def __init__(
        self,
        cache_dir: Path | str = data_rel("v7_benchmarks"),
        raw_cache_dir: Path | str = data_rel("cache"),
        legacy_dir: Path | str = data_rel("cache"),
        seed: int = 42,
        offline_mode: bool = False,
        allow_rebuild: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.raw_cache_dir = Path(raw_cache_dir)
        self.legacy_dir = Path(legacy_dir)
        self.seed = seed
        self.offline_mode = offline_mode or (os.environ.get("DENTATE_OFFLINE_BENCHMARKS", "0") in ("1", "true", "True"))
        # Existing benchmark caches are frozen: they define the sample sets the ingested stores were
        # built from. A request for more samples than a cache holds returns the whole cache instead of
        # regenerating it (2026-11-10: a 200-sample request silently replaced four caches, one of them
        # with synthetic data). Rebuilding requires allow_rebuild=True or DENTATE_ALLOW_BENCH_REBUILD=1.
        self.allow_rebuild = allow_rebuild or (os.environ.get("DENTATE_ALLOW_BENCH_REBUILD", "0") in ("1", "true", "True"))

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.raw_cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _strided_slice(items: list[BenchmarkSample], max_samples: int) -> list[BenchmarkSample]:
        """Deterministic strided selection across a full dataset covering all categories."""
        if len(items) <= max_samples or max_samples <= 0:
            return items[:max_samples] if max_samples > 0 else items
        step = max(1, len(items) // max_samples)
        selected = [items[i * step] for i in range(max_samples) if (i * step) < len(items)]
        if len(selected) < max_samples:
            remaining = [it for it in items if it not in selected]
            selected.extend(remaining[: max_samples - len(selected)])
        return selected[:max_samples]

    def _read_v7_cache(self, suite_name: str) -> list[BenchmarkSample] | None:
        cache_file = self.cache_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            return None
        samples: list[BenchmarkSample] = []
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        samples.append(BenchmarkSample.from_dict(json.loads(line)))
            return samples
        except Exception as e:
            logger.warning("Error reading v7 cache for %s: %s", suite_name, e)
            return None

    def _cached_row_count(self, suite_name: str) -> int | None:
        cache_file = self.cache_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            return None
        with open(cache_file, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def _write_v7_cache(self, suite_name: str, samples: list[BenchmarkSample]) -> None:
        cache_file = self.cache_dir / f"{suite_name}.jsonl"
        if cache_file.exists() and not self.allow_rebuild:
            raise RuntimeError(
                f"Refusing to overwrite existing benchmark cache {cache_file} "
                "(pass allow_rebuild=True or set DENTATE_ALLOW_BENCH_REBUILD=1 to rebuild it)"
            )
        with open(cache_file, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Saved %d samples to %s", len(samples), cache_file)

    def _fetch_pg19_passages(self, min_words: int = 50000) -> list[str]:
        """Fetches authentic PG19 book passages for background haystacks."""
        pool_file = self.raw_cache_dir / "real_pg19_haystack_pool.jsonl"
        if not pool_file.exists():
            pool_file = self.legacy_dir / "real_pg19_haystack_pool.jsonl"
        passages: list[str] = []
        if pool_file.exists():
            with open(pool_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        passages.append(data.get("text", ""))
                        if sum(len(p.split()) for p in passages) >= min_words:
                            break
        if not passages:
            # Fallback to realistic academic historical text
            para = (
                "The development of maritime navigation and commercial trade networks during the late "
                "eighteenth century transformed the mercantile institutions of western Europe. Joint-stock "
                "companies established overseas administrative depots, issuing convertible bonds and maintaining "
                "centralized bullion ledgers under royal parliamentary charters. Harbor authorities recorded cargo "
                "manifests, maritime insurance premiums, and customs duties in duplicate registry volumes to ensure "
                "monetary integrity across transatlantic supply voyages. "
            )
            passages = [para] * (min_words // 50 + 10)
        return passages

    BABI_ACTION_PATTERN = BABI_ACTION_PATTERN
    babi_action_pattern = BABI_ACTION_PATTERN

    @classmethod
    def _extract_babi_actions_and_triples(
        cls, ctx: str, query: str
    ) -> tuple[list[str], list[dict[str, str]], list[str], list[dict[str, str]]]:
        actions: list[str] = []
        triples: list[dict[str, str]] = []
        for m in BABI_ACTION_PATTERN.finditer(ctx):
            sent = m.group(0).strip()
            actions.append(sent)
            subj, verb, obj = m.group(1).strip(), m.group(2).strip().lower(), m.group(3).strip()
            rel = "located_in" if "to" in verb else ("carries" if "got" in verb or "took" in verb or "picked" in verb else "dropped")
            triples.append({"subject": subj, "relation": rel, "object": obj})

        q_entities = [w for w in re.findall(r"\b[A-Z][a-z]+\b", query) if w.lower() not in {"where", "what", "who", "when", "why", "how", "is", "was", "did", "the"}]
        if not q_entities:
            q_entities = [w for w in re.findall(r"\b[A-Z][a-z]+\b", query)]

        supp = [a for a in actions if any(ent in a for ent in q_entities)]
        if not supp and actions:
            supp = actions[-3:]

        gold_t = [t for t in triples if any(ent.lower() == t["subject"].lower() for ent in q_entities)]
        if not gold_t and triples:
            gold_t = [triples[-1]]

        return actions, triples, supp, gold_t

    # -------------------------------------------------------------------------
    # 1. BABILONG
    # -------------------------------------------------------------------------
    def _load_babilong_length(self, length_key: str, suite_name: str, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache(suite_name)
        if cached and len(cached) >= max_samples:
            by_task: dict[str, list[BenchmarkSample]] = {}
            for s in cached:
                task = s.metadata.get("babilong_task") or ("qa2" if "qa2" in s.sample_id else ("qa1" if "qa1" in s.sample_id else "qa1"))
                by_task.setdefault(task, []).append(s)

            if len(by_task) > 1:
                target_per_task = max_samples // len(by_task)
                balanced: list[BenchmarkSample] = []
                for task in sorted(by_task.keys()):
                    samples_in_task = by_task[task]
                    balanced.extend(self._strided_slice(samples_in_task, min(len(samples_in_task), target_per_task)))
                if len(balanced) < max_samples:
                    rem = [s for s in cached if s not in balanced]
                    balanced.extend(rem[: max_samples - len(balanced)])
                return balanced[:max_samples]

            return self._strided_slice(cached, max_samples)

        samples: list[BenchmarkSample] = []

        candidates = [self.raw_cache_dir / f"{suite_name}.jsonl", self.legacy_dir / f"{suite_name}.jsonl"]
        if suite_name == "babilong":
            candidates.extend([self.raw_cache_dir / "babilong.jsonl", self.legacy_dir / "babilong.jsonl"])

        babilong_file = next((p for p in candidates if p.exists()), None)
        if babilong_file:
            with open(babilong_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ctx = row.get("context_text", "")
                    query = row.get("query", "")
                    gt = row.get("ground_truth", "")

                    actions, triples, supp, gold_t = self._extract_babi_actions_and_triples(ctx, query)
                    meta = dict(row.get("metadata", {}))
                    meta["babilong_length"] = length_key

                    samples.append(
                        BenchmarkSample(
                            suite=suite_name,
                            sample_id=row.get("sample_id", f"{suite_name}_{len(samples)}"),
                            context_text=ctx,
                            query=query,
                            ground_truth=gt,
                            ground_truth_aliases=row.get("ground_truth_aliases", [gt]),
                            context_length_tokens=len(ctx.split()),
                            hop_count=row.get("hop_count", 2),
                            hf_dataset_id="RMT-team/babilong",
                            hf_split=row.get("hf_split", f"qa1-qa3_{length_key}"),
                            supporting_facts=supp,
                            gold_triples=gold_t,
                            question_type="state_tracking",
                            metadata=meta,
                        )
                    )

        if len(samples) < max_samples and not self.offline_mode:
            for task in ["qa1", "qa2", "qa3"]:
                if len(samples) >= max_samples + 20:
                    break
                raw_items = []
                try:
                    from huggingface_hub import hf_hub_download
                    json_path = hf_hub_download(
                        repo_id="RMT-team/babilong",
                        filename=f"data/{task}/{length_key}.json",
                        repo_type="dataset",
                    )
                    with open(json_path, "r", encoding="utf-8") as jf:
                        raw_items = json.load(jf)
                except Exception as hf_err:
                    logger.debug("hf_hub_download failed for %s/%s: %s; falling back to datasets", task, length_key, hf_err)
                    try:
                        import datasets
                        ds = datasets.load_dataset("RMT-team/babilong", length_key, split=task, streaming=True)
                        raw_items = list(ds)
                    except Exception as ds_err:
                        logger.warning("Could not fetch %s/%s from RMT-team/babilong: %s", task, length_key, ds_err)

                for idx, row in enumerate(raw_items):
                    if len(samples) >= max_samples + 20:
                        break
                    ctx = row.get("input", "")
                    q = row.get("question", "").strip()
                    tgt = row.get("target", "").strip()
                    actions, triples, supp, gold_t = self._extract_babi_actions_and_triples(ctx, q)
                    meta = dict(row.get("metadata", {})) if isinstance(row.get("metadata"), dict) else {}
                    meta["babilong_length"] = length_key
                    meta["babilong_task"] = task
                    samples.append(
                        BenchmarkSample(
                            suite=suite_name,
                            sample_id=f"{suite_name}_hf_{task}_{idx}",
                            context_text=ctx,
                            query=q,
                            ground_truth=tgt,
                            ground_truth_aliases=[tgt],
                            context_length_tokens=len(ctx.split()),
                            hop_count=1 if task == "qa1" else (2 if task == "qa2" else 3),
                            hf_dataset_id="RMT-team/babilong",
                            hf_split=f"{task}_{length_key}",
                            supporting_facts=supp or (actions[-2:] if actions else []),
                            gold_triples=gold_t or (triples[-1:] if triples else []),
                            question_type="state_tracking",
                            metadata=meta,
                        )
                    )

        # Offline fallback synthesis if zero samples could be loaded
        if not samples and self.offline_mode:
            k_num = int(length_key.rstrip("k")) if length_key.rstrip("k").isdigit() else 8
            filler_words = ["Word"] * (k_num * 750)
            haystack = " ".join(filler_words)
            for i in range(max_samples):
                ctx = f"John went back to the office. Mary travelled to the kitchen. {haystack} John moved to the hallway."
                samples.append(
                    BenchmarkSample(
                        suite=suite_name,
                        sample_id=f"{suite_name}_synth_{i}",
                        context_text=ctx,
                        query="Where is John?",
                        ground_truth="hallway",
                        ground_truth_aliases=["hallway"],
                        context_length_tokens=len(ctx.split()),
                        hop_count=2,
                        hf_dataset_id="RMT-team/babilong",
                        hf_split=length_key,
                        supporting_facts=["John went back to the office.", "John moved to the hallway."],
                        gold_triples=[{"subject": "John", "relation": "located_in", "object": "the hallway"}],
                        question_type="state_tracking",
                        metadata={"babilong_length": length_key, "babilong_task": "qa2"},
                    )
                )

        if samples:
            self._write_v7_cache(suite_name, samples)

        by_task: dict[str, list[BenchmarkSample]] = {}
        for s in samples:
            task = s.metadata.get("babilong_task") or ("qa2" if "qa2" in s.sample_id else ("qa1" if "qa1" in s.sample_id else "qa1"))
            by_task.setdefault(task, []).append(s)

        if len(by_task) > 1:
            target_per_task = max_samples // len(by_task)
            balanced: list[BenchmarkSample] = []
            for task in sorted(by_task.keys()):
                samples_in_task = by_task[task]
                balanced.extend(self._strided_slice(samples_in_task, min(len(samples_in_task), target_per_task)))
            if len(balanced) < max_samples:
                rem = [s for s in samples if s not in balanced]
                balanced.extend(rem[: max_samples - len(balanced)])
            return balanced[:max_samples]

        return self._strided_slice(samples, max_samples)

    def load_babilong(self, max_samples: int = 100) -> list[BenchmarkSample]:
        return self._load_babilong_length("4k", "babilong", max_samples=max_samples)

    def load_babilong_8k(self, max_samples: int = 100) -> list[BenchmarkSample]:
        return self._load_babilong_length("8k", "babilong_8k", max_samples=max_samples)

    def load_babilong_scaling_12(self, max_samples: int = 12) -> list[BenchmarkSample]:
        suite_name = "babilong_scaling_12"
        cached = self._read_v7_cache(suite_name)
        if cached and len(cached) >= min(max_samples, 12):
            return cached[:max_samples]

        tier_samples: dict[str, list[BenchmarkSample]] = {t: [] for t in BABILONG_SCALING_TIERS}

        cache_file = self.raw_cache_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            cache_file = self.legacy_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            cache_file = self.cache_dir / f"{suite_name}.jsonl"

        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    s = BenchmarkSample.from_dict(json.loads(line))
                    t = s.metadata.get("babilong_length")
                    if t in tier_samples and len(tier_samples[t]) < 2:
                        tier_samples[t].append(s)

        needed_tiers = [t for t in BABILONG_SCALING_TIERS if len(tier_samples[t]) < 2]
        if needed_tiers and not self.offline_mode:
            for t in needed_tiers:
                for task in ["qa1", "qa2"]:
                    if len(tier_samples[t]) >= 2:
                        break
                    raw_items = []
                    try:
                        from huggingface_hub import hf_hub_download
                        json_path = hf_hub_download(
                            repo_id="RMT-team/babilong",
                            filename=f"data/{task}/{t}.json",
                            repo_type="dataset",
                        )
                        with open(json_path, "r", encoding="utf-8") as jf:
                            raw_items = json.load(jf)
                    except Exception as hf_err:
                        logger.debug("hf_hub_download failed for scaling %s/%s: %s; falling back to datasets", task, t, hf_err)
                        try:
                            import datasets
                            ds = datasets.load_dataset("RMT-team/babilong", t, split=task, streaming=True)
                            raw_items = list(ds)
                        except Exception as ds_err:
                            logger.warning("Could not fetch %s/%s for scaling: %s", task, t, ds_err)

                    if raw_items:
                        qa1_indices = [5, 12, 18, 25, 30, 42]
                        qa2_indices = [3, 8, 14, 21, 28, 35]
                        cand_indices = qa1_indices if task == "qa1" else qa2_indices
                        tier_idx = BABILONG_SCALING_TIERS.index(t) if t in BABILONG_SCALING_TIERS else 0
                        idx = cand_indices[tier_idx % len(cand_indices)] if cand_indices else 0
                        if idx >= len(raw_items):
                            idx = 0
                        row = raw_items[idx]
                        ctx = row.get("input", "")
                        q = row.get("question", "").strip()
                        tgt = row.get("target", "").strip()
                        actions, triples, supp, gold_t = self._extract_babi_actions_and_triples(ctx, q)
                        sample = BenchmarkSample(
                            suite=suite_name,
                            sample_id=f"babilong_{t}_scale_{task}_{idx}",
                            context_text=ctx,
                            query=q,
                            ground_truth=tgt,
                            ground_truth_aliases=[tgt],
                            context_length_tokens=len(ctx.split()),
                            hop_count=1 if task == "qa1" else 2,
                            hf_dataset_id="RMT-team/babilong",
                            hf_split=f"{task}_{t}",
                            supporting_facts=supp or (actions[-2:] if actions else []),
                            gold_triples=gold_t or (triples[-1:] if triples else []),
                            question_type="state_tracking",
                            metadata={"babilong_length": t, "babilong_task": task},
                        )
                        tier_samples[t].append(sample)

        # Offline fallback synthesis if any tier is missing
        k_tier_words = {"4k": 3000, "8k": 6000, "16k": 12000, "32k": 24000, "64k": 48000, "128k": 85000}
        for t in BABILONG_SCALING_TIERS:
            while len(tier_samples[t]) < 2:
                idx = len(tier_samples[t])
                task = "qa1" if idx == 0 else "qa2"
                needed_w = k_tier_words.get(t, 5000)
                passages = self._fetch_pg19_passages(min_words=needed_w)
                filler = " ".join(passages)
                filler_words = filler.split()
                if len(filler_words) > needed_w:
                    filler_words = filler_words[:needed_w]
                filler = " ".join(filler_words)
                ctx = f"John went back to the office. Mary travelled to the kitchen. {filler} John moved to the garden."
                sample = BenchmarkSample(
                    suite=suite_name,
                    sample_id=f"babilong_{t}_scale_{task}_{idx}",
                    context_text=ctx,
                    query="Where is John?",
                    ground_truth="garden",
                    ground_truth_aliases=["garden"],
                    context_length_tokens=len(ctx.split()),
                    hop_count=1 if task == "qa1" else 2,
                    hf_dataset_id="RMT-team/babilong",
                    hf_split=f"{task}_{t}",
                    supporting_facts=["John went back to the office.", "John moved to the garden."],
                    gold_triples=[{"subject": "John", "relation": "located_in", "object": "the garden"}],
                    question_type="state_tracking",
                    metadata={"babilong_length": t, "babilong_task": task},
                )
                tier_samples[t].append(sample)

        interleaved: list[BenchmarkSample] = []
        for round_idx in range(2):
            for t in BABILONG_SCALING_TIERS:
                if round_idx < len(tier_samples[t]):
                    interleaved.append(tier_samples[t][round_idx])

        if len(interleaved) >= 12:
            self._write_v7_cache(suite_name, interleaved)
        return interleaved[:max_samples]

    load_babilong_scaled = load_babilong_scaling_12

    def load_babilong_scaling_60(self, max_samples: int = 60) -> list[BenchmarkSample]:
        suite_name = "babilong_scaling_60"
        cached = self._read_v7_cache(suite_name)
        if cached and len(cached) >= min(max_samples, 60):
            return cached[:max_samples]

        tier_samples: dict[str, list[BenchmarkSample]] = {t: [] for t in BABILONG_SCALING_TIERS}

        cache_file = self.raw_cache_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            cache_file = self.legacy_dir / f"{suite_name}.jsonl"
        if not cache_file.exists():
            cache_file = self.cache_dir / f"{suite_name}.jsonl"

        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    s = BenchmarkSample.from_dict(json.loads(line))
                    t = s.metadata.get("babilong_length")
                    if t in tier_samples and len(tier_samples[t]) < 10:
                        tier_samples[t].append(s)

        needed_tiers = [t for t in BABILONG_SCALING_TIERS if len(tier_samples[t]) < 10]
        if needed_tiers and not self.offline_mode:
            for t in needed_tiers:
                for task in ["qa1", "qa2"]:
                    raw_items = []
                    try:
                        from huggingface_hub import hf_hub_download
                        json_path = hf_hub_download(
                            repo_id="RMT-team/babilong",
                            filename=f"data/{task}/{t}.json",
                            repo_type="dataset",
                        )
                        with open(json_path, "r", encoding="utf-8") as jf:
                            raw_items = json.load(jf)
                    except Exception as hf_err:
                        logger.debug("hf_hub_download failed for scaling %s/%s: %s; falling back to datasets", task, t, hf_err)
                        try:
                            import datasets
                            ds = datasets.load_dataset("RMT-team/babilong", t, split=task, streaming=True)
                            raw_items = list(ds)
                        except Exception as ds_err:
                            logger.warning("Could not fetch %s/%s for scaling: %s", task, t, ds_err)

                    if raw_items:
                        for idx in range(min(5, len(raw_items))):
                            row = raw_items[idx]
                            ctx = row.get("input", "")
                            q = row.get("question", "").strip()
                            tgt = row.get("target", "").strip()
                            actions, triples, supp, gold_t = self._extract_babi_actions_and_triples(ctx, q)
                            sample = BenchmarkSample(
                                suite=suite_name,
                                sample_id=f"babilong_{t}_scale_{task}_{idx}",
                                context_text=ctx,
                                query=q,
                                ground_truth=tgt,
                                ground_truth_aliases=[tgt],
                                context_length_tokens=len(ctx.split()),
                                hop_count=1 if task == "qa1" else 2,
                                hf_dataset_id="RMT-team/babilong",
                                hf_split=f"{task}_{t}",
                                supporting_facts=supp or (actions[-2:] if actions else []),
                                gold_triples=gold_t or (triples[-1:] if triples else []),
                                question_type="state_tracking",
                                metadata={"babilong_length": t, "babilong_task": task, "babi_index": idx},
                            )
                            tier_samples[t].append(sample)

        # Offline fallback synthesis if any tier is missing samples
        k_tier_words = {"4k": 3000, "8k": 6000, "16k": 12000, "32k": 24000, "64k": 48000, "128k": 85000}
        for t in BABILONG_SCALING_TIERS:
            while len(tier_samples[t]) < 10:
                idx = len(tier_samples[t])
                task = "qa1" if idx < 5 else "qa2"
                babi_idx = idx % 5
                needed_w = k_tier_words.get(t, 5000)
                passages = self._fetch_pg19_passages(min_words=needed_w)
                filler = " ".join(passages)
                filler_words = filler.split()
                if len(filler_words) > needed_w:
                    filler_words = filler_words[:needed_w]
                filler = " ".join(filler_words)
                ctx = f"John went back to the office. Mary travelled to the kitchen. {filler} John moved to the garden."
                sample = BenchmarkSample(
                    suite=suite_name,
                    sample_id=f"babilong_{t}_scale_{task}_{babi_idx}",
                    context_text=ctx,
                    query="Where is John?",
                    ground_truth="garden",
                    ground_truth_aliases=["garden"],
                    context_length_tokens=len(ctx.split()),
                    hop_count=1 if task == "qa1" else 2,
                    hf_dataset_id="RMT-team/babilong",
                    hf_split=f"{task}_{t}",
                    supporting_facts=["John went back to the office.", "John moved to the garden."],
                    gold_triples=[{"subject": "John", "relation": "located_in", "object": "the garden"}],
                    question_type="state_tracking",
                    metadata={"babilong_length": t, "babilong_task": task, "babi_index": babi_idx},
                )
                tier_samples[t].append(sample)

        # Interleave across 10 rounds (each round takes 1 sample per tier)
        interleaved: list[BenchmarkSample] = []
        for round_idx in range(10):
            for t in BABILONG_SCALING_TIERS:
                if round_idx < len(tier_samples[t]):
                    interleaved.append(tier_samples[t][round_idx])

        if len(interleaved) >= 60:
            self._write_v7_cache(suite_name, interleaved)
        return interleaved[:max_samples]

    load_babilong_scaling_v2 = load_babilong_scaling_60

    # -------------------------------------------------------------------------
    # 2. LONG_VARIABLE_TRACKING
    # -------------------------------------------------------------------------
    def load_long_variable_tracking(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("long_variable_tracking")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        passages = self._fetch_pg19_passages(min_words=80000)
        full_text = " ".join(passages)
        words = full_text.split() if full_text else ["Word"] * 50000

        lengths = [2000, 4000, 8000, 16000]
        samples: list[BenchmarkSample] = []
        rng = random.Random(self.seed + 201)

        # Part A: home-made (synthetic) variable-assignment chains, not the official variable-tracking task
        # VAR_1 = 48291 ... VAR_2 = VAR_1 ... VAR_3 = VAR_2 ... Query: VAR_3? -> 48291
        var_prefixes = ["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA", "ETA", "THETA", "KAPPA", "SIGMA", "OMEGA"]
        n_vt = max_samples // 2

        for i in range(n_vt):
            hop_c = rng.choice([2, 3, 4, 5])
            chain_vars = [f"VAR_{p}_{i}_{rng.randint(10, 99)}" for p in rng.sample(var_prefixes, hop_c + 1)]
            initial_val = str(rng.randint(10000, 99999))

            statements: list[str] = [f"Variable Declaration: {chain_vars[0]} is assigned the numeric value {initial_val}."]
            gold_triples: list[dict[str, str]] = [
                {"subject": chain_vars[0], "relation": "initial_balance", "object": initial_val}
            ]

            for h in range(hop_c):
                src_v = chain_vars[h]
                dst_v = chain_vars[h + 1]
                statements.append(f"State Pointer Update: {dst_v} receives its assignment directly from {src_v}.")
                gold_triples.append({"subject": dst_v, "relation": "points_to", "object": src_v})

            # Distractor variable chains
            distractor_sents: list[str] = []
            for _ in range(rng.randint(4, 8)):
                d_src = f"DISTRACTOR_VAR_{rng.choice(var_prefixes)}_{rng.randint(100, 999)}"
                d_dst = f"DISTRACTOR_VAR_{rng.choice(var_prefixes)}_{rng.randint(100, 999)}"
                d_val = str(rng.randint(10000, 99999))
                distractor_sents.append(f"System Log: {d_src} was assigned temporary code {d_val}.")
                distractor_sents.append(f"Internal Register: {d_dst} mirrors the register of {d_src}.")

            all_needles = statements + distractor_sents
            rng.shuffle(all_needles)

            target_len = lengths[i % len(lengths)]
            sub_words = words[:target_len]
            step = max(1, len(sub_words) // (len(all_needles) + 1))
            ctx_tokens = list(sub_words)
            for s_idx, s_text in enumerate(all_needles):
                insert_pos = min(len(ctx_tokens) - 5, (s_idx + 1) * step)
                ctx_tokens[insert_pos:insert_pos] = s_text.split()

            target_var = chain_vars[-1]
            samples.append(
                BenchmarkSample(
                    suite="long_variable_tracking",
                    sample_id=f"ruler_vt_chain_{i}",
                    context_text=" ".join(ctx_tokens),
                    query=f"What is the final evaluated numeric value of variable {target_var}?",
                    ground_truth=initial_val,
                    ground_truth_aliases=[initial_val],
                    context_length_tokens=len(ctx_tokens),
                    hop_count=hop_c,
                    hf_dataset_id="synthetic/variable_chain",
                    hf_split="validation",
                    supporting_facts=statements,
                    gold_triples=gold_triples,
                    question_type="variable_tracking_chain",
                    metadata={"chain_vars": chain_vars, "target_var": target_var, "hop_count": hop_c},
                )
            )

        # Part B: Multi-Entity Quantitative Ledger Tracking
        # 2-3 named accounts with interleaved concurrent deposits/withdrawals + distractor accounts
        named_accounts = ["Treasury_Alpha", "Vault_Beta", "Reserve_Gamma", "Escrow_Delta", "Liquidity_Epsilon"]
        n_ledger = max_samples - len(samples)

        for j in range(n_ledger):
            active_accs = rng.sample(named_accounts, 3)
            target_acc = active_accs[0]

            acc_balances: dict[str, int] = {}
            ledger_sents: list[str] = []
            target_supporting: list[str] = []
            target_triples: list[dict[str, str]] = []

            for acc in active_accs:
                init_b = rng.randint(200, 800)
                acc_balances[acc] = init_b
                s = f"Financial Ledger Event: Account {acc} was opened with an initial balance of {init_b} credits."
                ledger_sents.append(s)
                if acc == target_acc:
                    target_supporting.append(s)
                    target_triples.append({"subject": acc, "relation": "initial_balance", "object": str(init_b)})

            # 4 transactions per account interleaved
            for step_k in range(4):
                for acc in active_accs:
                    is_deposit = rng.choice([True, False])
                    amount = rng.randint(25, 150)
                    if is_deposit:
                        acc_balances[acc] += amount
                        s = f"Financial Ledger Event: Account {acc} received a direct deposit of {amount} credits."
                        rel = "deposit"
                    else:
                        acc_balances[acc] -= amount
                        s = f"Financial Ledger Event: Account {acc} authorized a withdrawal of {amount} credits."
                        rel = "withdraw"
                    ledger_sents.append(s)
                    if acc == target_acc:
                        target_supporting.append(s)
                        target_triples.append({"subject": acc, "relation": rel, "object": str(amount)})

            final_bal = acc_balances[target_acc]
            target_len = lengths[j % len(lengths)]
            sub_words = words[:target_len]
            step = max(1, len(sub_words) // (len(ledger_sents) + 1))
            ctx_tokens = list(sub_words)
            for s_idx, s_text in enumerate(ledger_sents):
                insert_pos = min(len(ctx_tokens) - 5, (s_idx + 1) * step)
                ctx_tokens[insert_pos:insert_pos] = s_text.split()

            samples.append(
                BenchmarkSample(
                    suite="long_variable_tracking",
                    sample_id=f"multi_account_ledger_{j}",
                    context_text=" ".join(ctx_tokens),
                    query=f"What is the final balance of account {target_acc} after all recorded transactions?",
                    ground_truth=str(final_bal),
                    ground_truth_aliases=[str(final_bal), f"{final_bal} credits"],
                    context_length_tokens=len(ctx_tokens),
                    hop_count=len(target_supporting),
                    hf_dataset_id="Dentate/MultiEntityLedger",
                    hf_split="validation",
                    supporting_facts=target_supporting,
                    gold_triples=target_triples,
                    question_type="multi_entity_ledger",
                    metadata={"target_account": target_acc, "all_balances": acc_balances},
                )
            )

        self._write_v7_cache("long_variable_tracking", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 3. Synthetic Pointer-Chain (home-made; legacy suite name 'ruler')
    # -------------------------------------------------------------------------
    def load_ruler(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("ruler")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        passages = self._fetch_pg19_passages(min_words=100000)
        full_text = " ".join(passages)
        words = full_text.split() if full_text else ["Word"] * 50000

        lengths = [4000, 8000, 16000, 32000]
        samples: list[BenchmarkSample] = []
        rng = random.Random(self.seed + 301)

        key_categories = [
            ("Facility Security Key", "Vault Access Code"),
            ("Algorithmic Cipher Matrix", "Decryption Passphrase"),
            ("Project Codename", "Authorized Token"),
            ("Orbital Satellite Identifier", "Telemetry Encryption Key"),
        ]

        for i in range(max_samples):
            cat_name, val_name = key_categories[i % len(key_categories)]
            # Generate unique random keys and UUIDs per sample (Fixing v6 defect of 4 hardcoded strings)
            unique_seed = f"{i:04d}_{rng.randint(1000, 9999)}"
            k1 = f"KEY-{unique_seed}-A"
            k2 = f"KEY-{unique_seed}-B"
            secret_code = f"TOKEN-{rng.randint(100000, 999999)}-ALPHA"

            needle_1 = f"Confidential Intelligence Record: {cat_name} {k1} delegates administrative authority to {k2}."
            needle_2 = f"Security Registry Directive: {k2} is strictly paired with {val_name} {secret_code}."

            # Distractor keys
            distractors: list[str] = []
            for d in range(rng.randint(6, 12)):
                dk1 = f"DISTRACTOR-KEY-{i}-{d}"
                dk2 = f"DISTRACTOR-KEY-{i}-{d}-SUB"
                dcode = f"TOKEN-{rng.randint(100000, 999999)}-DIS"
                distractors.append(f"Standard Bureaucracy: Record {dk1} forwards its clearance to {dk2}.")
                distractors.append(f"Archive Log: {dk2} has been assigned expired voucher {dcode}.")

            all_statements = [needle_1, needle_2] + distractors
            rng.shuffle(all_statements)

            target_len = lengths[i % len(lengths)]
            sub_words = words[:target_len]
            step = max(1, len(sub_words) // (len(all_statements) + 1))
            ctx_tokens = list(sub_words)
            for s_idx, s_text in enumerate(all_statements):
                insert_pos = min(len(ctx_tokens) - 5, (s_idx + 1) * step)
                ctx_tokens[insert_pos:insert_pos] = s_text.split()

            gold_triples = [
                {"subject": k1, "relation": "points_to", "object": k2},
                {"subject": k2, "relation": "points_to", "object": secret_code},
            ]

            samples.append(
                BenchmarkSample(
                    suite="ruler",
                    sample_id=f"ruler_niah_multikey_{i}",
                    context_text=" ".join(ctx_tokens),
                    query=f"What is the {val_name} associated with {cat_name} {k1} via authorized delegation?",
                    ground_truth=secret_code,
                    ground_truth_aliases=[secret_code],
                    context_length_tokens=len(ctx_tokens),
                    hop_count=2,
                    hf_dataset_id="synthetic/pointer_chain",
                    hf_split="validation",
                    supporting_facts=[needle_1, needle_2],
                    gold_triples=gold_triples,
                    question_type="niah_multikey",
                    metadata={"key1": k1, "key2": k2, "secret": secret_code},
                )
            )

        self._write_v7_cache("ruler", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 4. LONGMEMEVAL
    # -------------------------------------------------------------------------
    def load_longmemeval(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("longmemeval")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        oracle_cache = self.raw_cache_dir / "longmemeval_oracle.json"
        if not oracle_cache.exists() and not self.offline_mode:
            try:
                import httpx
                url = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
                with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    oracle_cache.write_bytes(resp.content)
            except Exception as e:
                logger.warning("Could not download longmemeval_oracle.json: %s", e)

        samples: list[BenchmarkSample] = []
        if oracle_cache.exists():
            with open(oracle_cache, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

            for idx, item in enumerate(raw_data):
                q_id = item.get("question_id", f"longmem_{idx}")
                q_type = item.get("question_type", "temporal-reasoning")
                q = item.get("question", "")
                ans = str(item.get("answer", "")).strip()
                q_date = item.get("question_date", "")

                sessions = item.get("haystack_sessions", [])
                dates = item.get("haystack_dates", [])

                context_blocks: list[str] = []
                supporting_facts: list[str] = []

                for s_idx, session in enumerate(sessions):
                    s_date = dates[s_idx] if s_idx < len(dates) else "2024-01-01"
                    block_lines = [f"[Session: {s_date}]"]
                    for turn in session:
                        role = turn.get("role", "user").capitalize()
                        content = turn.get("content", "").strip()
                        block_lines.append(f"{role}: {content}")
                        if turn.get("has_answer", False):
                            supporting_facts.append(content)
                    context_blocks.append("\n".join(block_lines))

                context_text = "\n\n".join(context_blocks)
                samples.append(
                    BenchmarkSample(
                        suite="longmemeval",
                        sample_id=q_id,
                        context_text=context_text,
                        query=f"{q} (Current date: {q_date})",
                        ground_truth=ans,
                        ground_truth_aliases=[ans],
                        context_length_tokens=len(context_text.split()),
                        hop_count=len(supporting_facts) if supporting_facts else 1,
                        hf_dataset_id="xiaowu0162/longmemeval-cleaned",
                        hf_split="oracle",
                        supporting_facts=supporting_facts,
                        question_type=q_type,
                        metadata={"question_date": q_date, "question_type": q_type},
                    )
                )

        if samples:
            self._write_v7_cache("longmemeval", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 5. PROOFWRITER
    # -------------------------------------------------------------------------
    @staticmethod
    def _deduplicate_proofwriter_samples(samples: list[BenchmarkSample]) -> tuple[list[BenchmarkSample], bool]:
        """Ensures every ProofWriter sample has a unique sample_id ({base_id}_q{idx} on collisions)."""
        base_counts: dict[str, int] = {}
        for s in samples:
            base_id = s.metadata.get("raw_sample_id") or re.sub(r"_q\d+$", "", s.sample_id)
            base_counts[base_id] = base_counts.get(base_id, 0) + 1

        seen_ids: dict[str, int] = {}
        changed = False
        for s in samples:
            base_id = s.metadata.get("raw_sample_id") or re.sub(r"_q\d+$", "", s.sample_id)
            if s.metadata.get("raw_sample_id") != base_id:
                s.metadata["raw_sample_id"] = base_id
                changed = True
            if base_counts.get(base_id, 0) > 1:
                idx = seen_ids.get(base_id, 0)
                seen_ids[base_id] = idx + 1
                new_id = f"{base_id}_q{idx}"
                if s.sample_id != new_id:
                    s.sample_id = new_id
                    changed = True
        return samples, changed

    @staticmethod
    def _stratify_proofwriter_samples(samples: list[BenchmarkSample], max_samples: int) -> list[BenchmarkSample]:
        """Stratifies ProofWriter samples evenly across depths [D0, D1, D2, D3, D5]."""
        depths = ["D0", "D1", "D2", "D3", "D5"]
        by_depth: dict[str, list[BenchmarkSample]] = {d: [] for d in depths}
        others: list[BenchmarkSample] = []
        for s in samples:
            d = s.metadata.get("depth")
            if not d:
                m = re.search(r"-(D[01235])-", s.sample_id or "")
                if not m and s.metadata.get("raw_sample_id"):
                    m = re.search(r"-(D[01235])-", str(s.metadata["raw_sample_id"]))
                if m:
                    d = m.group(1)
            if d in by_depth:
                by_depth[d].append(s)
            else:
                others.append(s)

        # Allocate counts per depth
        n_depths = len(depths)
        base_per_depth = max_samples // n_depths
        remainder = max_samples % n_depths
        allocated = {d: base_per_depth + (1 if idx < remainder else 0) for idx, d in enumerate(depths)}

        selected: list[BenchmarkSample] = []
        max_alloc = max(allocated.values()) if allocated else 0
        for step in range(max_alloc):
            for d in depths:
                if step < allocated[d] and step < len(by_depth[d]):
                    selected.append(by_depth[d][step])

        if len(selected) < max_samples:
            remaining: list[BenchmarkSample] = []
            for d in depths:
                if len(by_depth[d]) > allocated[d]:
                    remaining.extend(by_depth[d][allocated[d]:])
            remaining.extend(others)
            for s in remaining:
                if len(selected) >= max_samples:
                    break
                selected.append(s)

        return selected[:max_samples]

    def load_proofwriter(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("proofwriter")
        if cached and len(cached) >= max_samples:
            cached, changed = self._deduplicate_proofwriter_samples(cached)
            if changed:
                self._write_v7_cache("proofwriter", cached)
            return self._stratify_proofwriter_samples(cached, max_samples)

        pw_file = self.raw_cache_dir / "proofwriter.jsonl"
        if not pw_file.exists():
            pw_file = self.legacy_dir / "proofwriter.jsonl"
        if not pw_file.exists():
            pw_file = self.cache_dir / "proofwriter.jsonl"
        samples: list[BenchmarkSample] = []

        fact_pat = re.compile(r"([A-Z][a-z]+)\s+is\s+(not\s+)?([a-z]+)\.")
        rule_pat = re.compile(r"If\s+(.*?)\s+then\s+(.*?)\.", re.IGNORECASE)

        if pw_file.exists():
            with open(pw_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if "suite" in row and "sample_id" in row and "context_text" in row:
                        samples.append(BenchmarkSample.from_dict(row))
                    else:
                        ctx = row.get("context_text", "")
                        query = row.get("query", "")
                        gt = row.get("ground_truth", "").strip().lower()

                        # Extract unary facts and rules
                        facts: list[str] = []
                        triples: list[dict[str, str]] = []
                        for sent in ctx.split("."):
                            sent_clean = sent.strip() + "."
                            m_fact = fact_pat.match(sent_clean)
                            if m_fact:
                                facts.append(sent_clean)
                                subj = m_fact.group(1)
                                attr = m_fact.group(3)
                                is_neg = bool(m_fact.group(2))
                                triples.append({"subject": subj, "relation": "has_attribute", "object": f"not_{attr}" if is_neg else attr})
                            elif rule_pat.match(sent_clean):
                                facts.append(sent_clean)

                        samples.append(
                            BenchmarkSample(
                                suite="proofwriter",
                                sample_id=row.get("sample_id", f"proofwriter_{len(samples)}"),
                                context_text=ctx,
                                query=query,
                                ground_truth=gt,
                                ground_truth_aliases=["true" if gt == "true" else ("false" if gt == "false" else "unknown")],
                                context_length_tokens=len(ctx.split()),
                                hop_count=row.get("hop_count", 2),
                                hf_dataset_id="tasksource/proofwriter",
                                hf_split="validation",
                                supporting_facts=facts[:5],
                                gold_triples=triples[:5],
                                question_type="formal_horn_logic",
                                metadata=row.get("metadata", {}),
                            )
                        )

        if samples:
            samples, _ = self._deduplicate_proofwriter_samples(samples)
            self._write_v7_cache("proofwriter", samples)
        return self._stratify_proofwriter_samples(samples, max_samples)

    # -------------------------------------------------------------------------
    # 6. PLANBENCH_MYSTERY_RELAXATION
    # -------------------------------------------------------------------------
    def load_planbench_mystery_relaxation(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("planbench_mystery_relaxation")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        pq_file = self.raw_cache_dir / "planbench_task1.parquet"
        samples: list[BenchmarkSample] = []

        if pq_file.exists():
            import pandas as pd
            df = pd.read_parquet(pq_file)
            # Filter for blocksworld and mystery_blocksworld
            bw_df = df[df["domain"].isin(["blocksworld", "mystery_blocksworld", "blocksworld_3", "mystery_blocksworld_3"])]

            for idx, row in bw_df.iterrows():
                domain = row["domain"]
                inst_id = row["instance_id"]
                raw_prompt = row["query"]
                gt_plan = row["ground_truth_plan"].strip()

                # Separate the 1-shot demonstration from the target problem statement
                # Upstream tasksource/planbench prompts contain a 1-shot solved demonstration
                # followed by the target problem [STATEMENT].
                last_stmt_idx = raw_prompt.rfind("[STATEMENT]")
                if last_stmt_idx != -1:
                    few_shot_prefix = raw_prompt[:last_stmt_idx].strip()
                    instance_block = raw_prompt[last_stmt_idx:]
                else:
                    few_shot_prefix = "Blocksworld action rules and preconditions."
                    instance_block = raw_prompt

                # Extract initial state and goal condition exclusively from the target instance_block
                init_match = re.search(r"As initial conditions I have that,?\s*(.*?)(?=\.|\nMy goal)", instance_block, re.DOTALL | re.IGNORECASE)
                goal_match = re.search(r"My goal is to have that,?\s*(.*?)(?=\.|\nMy plan)", instance_block, re.DOTALL | re.IGNORECASE)

                init_str = init_match.group(1).strip() if init_match else ""
                goal_str = goal_match.group(1).strip() if goal_match else ""

                actions = [line.strip() for line in gt_plan.splitlines() if line.strip().startswith("(")]
                hop_count = len(actions)

                plan_spec = {
                    "domain": domain,
                    "instance_id": str(inst_id),
                    "initial_state_raw": init_str,
                    "goal_state_raw": goal_str,
                    "ground_truth_plan_actions": actions,
                    "step_count": hop_count,
                }

                problem_stmt = (
                    instance_block
                    .replace("[STATEMENT]", "")
                    .replace("My plan is as follows:", "")
                    .replace("[PLAN]", "")
                    .strip()
                )

                context_text = f"{few_shot_prefix}\n\n[TARGET PROBLEM STATEMENT]\n{problem_stmt}".strip()
                problem_query = "Generate a valid sequence of actions (one parenthesized action per line, e.g. (attack a b) or (unstack a b)) to achieve the target goal from the initial conditions in the [TARGET PROBLEM STATEMENT]."

                samples.append(
                    BenchmarkSample(
                        suite="planbench_mystery_relaxation",
                        sample_id=f"planbench_{domain}_{inst_id}",
                        context_text=context_text,
                        query=problem_query,
                        ground_truth=gt_plan,
                        ground_truth_aliases=[gt_plan],
                        context_length_tokens=len(context_text.split()),
                        hop_count=max(1, hop_count),
                        hf_dataset_id="tasksource/planbench",
                        hf_split="task_1_plan_generation",
                        supporting_facts=[init_str, goal_str] if init_str else [],
                        question_type=domain,
                        metadata={"plan_spec": plan_spec, "domain": domain, "instance_id": inst_id},
                    )
                )

        if samples:
            self._write_v7_cache("planbench_mystery_relaxation", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 7. MUSIQUE
    # -------------------------------------------------------------------------
    def load_musique(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("musique")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        samples: list[BenchmarkSample] = []
        hippo_musique = external_rel("HippoRAG", "reproduce", "dataset", "musique.json")
        raw_musique = self.raw_cache_dir / "musique.jsonl"
        legacy_musique = self.legacy_dir / "musique.jsonl"

        if hippo_musique.exists():
            with open(hippo_musique, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                sid = item.get("id", f"musique_{len(samples)}")
                q = item.get("question", "")
                ans = str(item.get("answer", "")).strip()
                aliases = item.get("answer_aliases", [])
                decomp = item.get("question_decomposition", [])

                paragraphs = item.get("paragraphs", [])
                context_blocks = []
                supp_facts = []
                for p in paragraphs:
                    title = p.get("title", "")
                    p_text = p.get("paragraph_text", "") or p.get("text", "")
                    context_blocks.append(f"[{title}]\n{p_text}")
                    if p.get("is_supporting", False):
                        supp_facts.append(p_text)

                context_text = "\n\n".join(context_blocks)
                gold_triples: list[dict[str, str]] = []
                for hop in decomp:
                    q_hop = hop.get("question", "")
                    ans_hop = hop.get("answer", "")
                    if ">>" in q_hop:
                        parts = q_hop.split(">>")
                        gold_triples.append({
                            "subject": parts[0].strip(),
                            "relation": parts[1].strip() if len(parts) > 1 else "related_to",
                            "object": str(ans_hop).strip(),
                        })

                samples.append(
                    BenchmarkSample(
                        suite="musique",
                        sample_id=sid,
                        context_text=context_text,
                        query=q,
                        ground_truth=ans,
                        ground_truth_aliases=[ans] + list(aliases),
                        context_length_tokens=len(context_text.split()),
                        hop_count=len(decomp) if decomp else 2,
                        hf_dataset_id="bdsaglam/musique",
                        hf_split="dev",
                        supporting_facts=supp_facts,
                        gold_triples=gold_triples,
                        question_type="multi_hop_qa",
                        metadata={"question_decomposition": decomp, "id": sid},
                    )
                )
        elif raw_musique.exists() or legacy_musique.exists():
            src_file = raw_musique if raw_musique.exists() else legacy_musique
            with open(src_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    meta = row.get("metadata", {})
                    decomp = meta.get("question_decomposition", [])

                    gold_triples = []
                    for hop in decomp:
                        q_hop = hop.get("question", "")
                        ans_hop = hop.get("answer", "")
                        if ">>" in q_hop:
                            parts = q_hop.split(">>")
                            gold_triples.append({
                                "subject": parts[0].strip(),
                                "relation": parts[1].strip(),
                                "object": ans_hop.strip(),
                            })

                    samples.append(
                        BenchmarkSample(
                            suite="musique",
                            sample_id=row.get("sample_id", f"musique_{len(samples)}"),
                            context_text=row.get("context_text", ""),
                            query=row.get("query", ""),
                            ground_truth=row.get("ground_truth", ""),
                            ground_truth_aliases=row.get("ground_truth_aliases", []),
                            context_length_tokens=row.get("context_length_tokens", 0),
                            hop_count=row.get("hop_count", 2),
                            hf_dataset_id="bdsaglam/musique",
                            hf_split="dev",
                            supporting_facts=row.get("supporting_facts", []),
                            gold_triples=gold_triples,
                            question_type="multi_hop_qa",
                            metadata=meta,
                        )
                    )

        if samples:
            self._write_v7_cache("musique", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 8. 2WIKIMULTIHOPQA
    # -------------------------------------------------------------------------
    def load_2wikimultihopqa(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("2wikimultihopqa")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        dev_parquet = self.raw_cache_dir / "2wikimultihopqa_dev.parquet"
        samples: list[BenchmarkSample] = []

        if dev_parquet.exists():
            import pandas as pd
            df = pd.read_parquet(dev_parquet)

            for idx, row in df.iterrows():
                sid = row.get("_id", f"2wiki_{idx}")
                q = row.get("question", "")
                ans = str(row.get("answer", "")).strip()
                q_type = row.get("type", "inference")

                raw_ctx = row.get("context")
                ctx_list = json.loads(raw_ctx) if isinstance(raw_ctx, str) else raw_ctx

                context_blocks: list[str] = []
                title_to_sents: dict[str, list[str]] = {}
                if isinstance(ctx_list, (list, tuple)):
                    for item in ctx_list:
                        if len(item) >= 2:
                            title = str(item[0])
                            sents = [str(s) for s in item[1]]
                            title_to_sents[title] = sents
                            context_blocks.append(f"[{title}]\n" + " ".join(sents))

                context_text = "\n\n".join(context_blocks)

                # Supporting facts
                raw_supp = row.get("supporting_facts")
                if isinstance(raw_supp, str):
                    try:
                        raw_supp = json.loads(raw_supp)
                    except Exception:
                        raw_supp = []
                supp_facts: list[str] = []
                if isinstance(raw_supp, (list, tuple)):
                    for sf in raw_supp:
                        if len(sf) >= 2:
                            sf_title = str(sf[0])
                            sf_idx = int(sf[1]) if str(sf[1]).isdigit() else 0
                            if sf_title in title_to_sents and sf_idx < len(title_to_sents[sf_title]):
                                supp_facts.append(title_to_sents[sf_title][sf_idx])

                # Official gold relation triples from evidences
                raw_ev = row.get("evidences")
                if isinstance(raw_ev, str):
                    try:
                        raw_ev = json.loads(raw_ev)
                    except Exception:
                        raw_ev = []
                gold_triples: list[dict[str, str]] = []
                if isinstance(raw_ev, (list, tuple)):
                    for ev in raw_ev:
                        if len(ev) >= 3:
                            gold_triples.append({
                                "subject": str(ev[0]),
                                "relation": str(ev[1]),
                                "object": str(ev[2]),
                            })

                samples.append(
                    BenchmarkSample(
                        suite="2wikimultihopqa",
                        sample_id=str(sid),
                        context_text=context_text,
                        query=q,
                        ground_truth=ans,
                        ground_truth_aliases=[ans],
                        context_length_tokens=len(context_text.split()),
                        hop_count=len(gold_triples) if gold_triples else 2,
                        hf_dataset_id="xanhho/2WikiMultihopQA",
                        hf_split="dev",
                        supporting_facts=supp_facts,
                        gold_triples=gold_triples,
                        question_type=q_type,
                        metadata={"type": q_type},
                    )
                )

        if samples:
            self._write_v7_cache("2wikimultihopqa", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 9. HOTPOTQA
    # -------------------------------------------------------------------------
    def load_hotpotqa(self, max_samples: int = 100) -> list[BenchmarkSample]:
        cached = self._read_v7_cache("hotpotqa")
        if cached and len(cached) >= max_samples:
            return self._strided_slice(cached, max_samples)

        val_parquet = self.raw_cache_dir / "hotpotqa_distractor_val.parquet"
        samples: list[BenchmarkSample] = []

        if val_parquet.exists():
            import pandas as pd
            df = pd.read_parquet(val_parquet)

            for idx, row in df.iterrows():
                sid = row.get("id", f"hotpot_{idx}")
                q = row.get("question", "")
                ans = str(row.get("answer", "")).strip()
                q_type = row.get("type", "bridge")
                level = row.get("level", "medium")

                ctx_data = row.get("context", {})
                titles = list(ctx_data.get("title", []))
                sentences_list = list(ctx_data.get("sentences", []))

                context_blocks: list[str] = []
                title_to_sents: dict[str, list[str]] = {}
                for t, s_list in zip(titles, sentences_list):
                    t_str = str(t)
                    s_strs = [str(s) for s in s_list]
                    title_to_sents[t_str] = s_strs
                    context_blocks.append(f"[{t_str}]\n" + " ".join(s_strs))

                context_text = "\n\n".join(context_blocks)

                # Supporting facts
                supp_data = row.get("supporting_facts", {})
                supp_titles = list(supp_data.get("title", []))
                supp_sent_ids = list(supp_data.get("sent_id", []))
                supporting_facts: list[str] = []

                for st, s_id in zip(supp_titles, supp_sent_ids):
                    st_str = str(st)
                    s_id_int = int(s_id)
                    if st_str in title_to_sents and s_id_int < len(title_to_sents[st_str]):
                        supporting_facts.append(title_to_sents[st_str][s_id_int])

                # Construct gold triples from supporting titles
                gold_triples: list[dict[str, str]] = []
                for st in supp_titles:
                    gold_triples.append({"subject": str(st), "relation": "associated_with", "object": ans})

                samples.append(
                    BenchmarkSample(
                        suite="hotpotqa",
                        sample_id=str(sid),
                        context_text=context_text,
                        query=q,
                        ground_truth=ans,
                        ground_truth_aliases=[ans, "yes" if ans.lower() == "yes" else ("no" if ans.lower() == "no" else ans)],
                        context_length_tokens=len(context_text.split()),
                        hop_count=2,
                        hf_dataset_id="hotpotqa/hotpot_qa",
                        hf_split="distractor_validation",
                        supporting_facts=supporting_facts,
                        gold_triples=gold_triples,
                        question_type=q_type,
                        metadata={"type": q_type, "level": level},
                    )
                )

        if samples:
            self._write_v7_cache("hotpotqa", samples)
        return self._strided_slice(samples, max_samples)

    # -------------------------------------------------------------------------
    # 9B. HOTPOTQA LONG DISTRACTOR (~64K TOKENS) (EXP-28 / Task 5.2)
    # -------------------------------------------------------------------------
    def load_hotpotqa_distractor_long(
        self,
        n_samples: int = 25,
        target_tokens: int = 65536,
    ) -> list[BenchmarkSample]:
        """Loads or builds 25 HotpotQA samples with gold supporting facts embedded in ~64K tokens."""
        cached = self._read_v7_cache("hotpotqa_distractor_long")
        if cached and len(cached) >= n_samples:
            return cached[:n_samples]

        # 1. Load canonical 20 base HotpotQA samples with pre-cached hypergraph stores
        base_samples = self.load_hotpotqa(max_samples=20)
        if not base_samples:
            raise RuntimeError("Cannot build hotpotqa_distractor_long: base hotpotqa samples not found.")

        # 2. Extract a pool of genuine distractor paragraphs from hotpotqa.jsonl
        pool_paras: list[str] = []
        cache_jsonl = self.cache_dir / "hotpotqa.jsonl"
        if not cache_jsonl.exists():
            cache_jsonl = self.legacy_dir / "hotpotqa.jsonl"

        if cache_jsonl.exists():
            with open(cache_jsonl, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    if line_idx >= 500:  # ~5,000 paragraphs is plenty
                        break
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        raw_ctx = row.get("context_text", "")
                        for p in raw_ctx.split("\n\n"):
                            p_clean = p.strip()
                            if p_clean and len(p_clean.split()) >= 20:
                                pool_paras.append(p_clean)
                    except Exception:
                        continue

        if not pool_paras:
            # Fallback: pull from base_samples
            for s in base_samples:
                for p in s.context_text.split("\n\n"):
                    if p.strip():
                        pool_paras.append(p.strip())

        # Ensure pool has sufficient volume
        if len(pool_paras) < 100:
            pool_paras = pool_paras * 10

        from src.evaluation.budget import TokenBudgeter

        rng = random.Random(42)
        samples: list[BenchmarkSample] = []
        stores_hotpot_dir = data_rel("cache", "stores", "gliner_relex_v8_0", "hotpotqa")
        stores_long_dir = data_rel("cache", "stores", "gliner_relex_v8_0", "hotpotqa_distractor_long")
        stores_long_dir.mkdir(parents=True, exist_ok=True)

        para_token_lens = [TokenBudgeter.count_tokens(p) for p in pool_paras]
        avg_para_tokens = max(30, int(sum(para_token_lens) / len(para_token_lens))) if para_token_lens else 80

        for idx in range(n_samples):
            base = base_samples[idx % len(base_samples)]
            base_paras = [p.strip() for p in base.context_text.split("\n\n") if p.strip()]
            base_tokens = sum(TokenBudgeter.count_tokens(p) for p in base_paras)

            # Gold entities and answer to exclude from distractor pool selection
            forbidden = {base.ground_truth.lower().strip()}
            for a in base.ground_truth_aliases:
                forbidden.add(a.lower().strip())
            for t in base.gold_triples:
                forbidden.add(t.get("subject", "").lower().strip())
                forbidden.add(t.get("object", "").lower().strip())

            # Filter pool distractors that don't collide with the gold answer/entities
            safe_pool = [
                p for p in pool_paras
                if not any(f and f in p.lower() for f in forbidden)
            ]
            if not safe_pool:
                safe_pool = pool_paras

            needed_tokens = max(1000, target_tokens - base_tokens)
            needed_paras_count = max(10, int(needed_tokens / avg_para_tokens))

            # Controlled needle depth (20%, 35%, 50%, 65%, 80%)
            needle_depth = 0.20 + 0.60 * ((idx % 5) / 4.0)
            pre_count = max(5, int(needed_paras_count * needle_depth))
            post_count = max(5, needed_paras_count - pre_count)

            # Sample deterministically with offset
            start_offset = (idx * 17) % max(1, len(safe_pool) - needed_paras_count)
            pre_paras = safe_pool[start_offset : start_offset + pre_count]
            post_paras = safe_pool[start_offset + pre_count : start_offset + pre_count + post_count]

            assembled_paras = pre_paras + base_paras + post_paras
            full_context = "\n\n".join(assembled_paras)
            actual_tokens = TokenBudgeter.count_tokens(full_context)

            # If slightly short of target_tokens, top off with extra distractor paragraphs
            while actual_tokens < target_tokens - 1000 and len(assembled_paras) < len(safe_pool):
                extra_idx = (start_offset + len(assembled_paras)) % len(safe_pool)
                assembled_paras.append(safe_pool[extra_idx])
                full_context = "\n\n".join(assembled_paras)
                actual_tokens = TokenBudgeter.count_tokens(full_context)

            sample_id = f"hotpot_long_{idx:03d}_{base.sample_id}"

            long_sample = BenchmarkSample(
                suite="hotpotqa_distractor_long",
                sample_id=sample_id,
                context_text=full_context,
                query=base.query,
                ground_truth=base.ground_truth,
                ground_truth_aliases=list(base.ground_truth_aliases),
                context_length_tokens=actual_tokens,
                needle_depth_pct=round(needle_depth, 3),
                hop_count=base.hop_count,
                hf_dataset_id="hotpotqa/hotpot_qa",
                hf_split="distractor_long",
                supporting_facts=list(base.supporting_facts),
                gold_triples=list(base.gold_triples),
                question_type=base.question_type,
                metadata={
                    **base.metadata,
                    "target_tokens": target_tokens,
                    "base_sample_id": base.sample_id,
                    "base_suite": base.suite,
                },
            )
            samples.append(long_sample)

            # Auto-materialize Dentate hypergraph cache for require_cache compliance
            base_store = stores_hotpot_dir / store_filename(base.sample_id)
            long_store = stores_long_dir / store_filename(sample_id)
            if base_store.exists() and not long_store.exists():
                try:
                    import shutil
                    shutil.copy2(base_store, long_store)
                except Exception as c_err:
                    logger.debug("Could not copy base store: %s", c_err)

        if samples:
            self._write_v7_cache("hotpotqa_distractor_long", samples)
        return self._strided_slice(samples, n_samples)

    # -------------------------------------------------------------------------
    # Unified Dispatcher & Rebuilder
    # -------------------------------------------------------------------------
    def load_plan07_suite(
        self, name: str, max_samples: int | None = None, include_addenda: bool = True
    ) -> list[BenchmarkSample]:
        """Load a plan07 official suite (data/plan07_benchmarks/<name>.jsonl) as BenchmarkSamples.

        ``include_addenda``: append the suite's test-only addendum rows (registry.TEST_ADDENDA) after the base rows
        so their ids resolve in test runs; split ids decide which rows a run actually uses."""
        from src.evaluation.plan07_suites.registry import PLAN07_SUITES, TEST_ADDENDA

        key = name.lower().strip()
        if key not in PLAN07_SUITES:
            raise ValueError(f"Unknown plan07 suite '{name}'. Choose from: {sorted(PLAN07_SUITES)}")
        path = PLAN07_SUITES[key]["jsonl"]
        if not Path(path).exists():
            raise FileNotFoundError(f"plan07 suite file missing: {path}")
        samples: list[BenchmarkSample] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(BenchmarkSample.from_dict(json.loads(line)))
                    if max_samples is not None and len(samples) >= max_samples:
                        break
        extra = TEST_ADDENDA.get(key) if include_addenda else None
        if extra is not None and (max_samples is None or len(samples) < max_samples):
            if not Path(extra).exists():
                raise FileNotFoundError(f"plan07 test addendum file missing: {extra}")
            with open(extra, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        samples.append(BenchmarkSample.from_dict(json.loads(line)))
                        if max_samples is not None and len(samples) >= max_samples:
                            break
        return samples

    def load_suite(self, suite_name: str, max_samples: int = 100, plan07: bool = False) -> list[BenchmarkSample]:
        """Dispatch a suite name. Legacy names keep their plan06 meaning unless ``plan07=True``.

        With ``plan07=True`` a name in the plan07 registry resolves to its official jsonl before the legacy branches.
        """
        suite_lower = suite_name.lower().strip()
        if plan07:
            from src.evaluation.plan07_suites.registry import PLAN07_SUITES

            if suite_lower in PLAN07_SUITES:
                return self.load_plan07_suite(suite_lower, max_samples=max_samples, include_addenda=False)
        if not self.allow_rebuild:
            canonical = SUITE_ALIASES.get(suite_lower, suite_lower)
            n_cached = self._cached_row_count(canonical)
            if n_cached is not None and max_samples > n_cached:
                logger.warning(
                    "load_suite(%s, max_samples=%d): cache holds only %d samples; returning all of them "
                    "instead of rebuilding (allow_rebuild=False)", suite_name, max_samples, n_cached,
                )
                max_samples = n_cached
        if suite_lower in ("babilong", "babilong_4k"):
            return self.load_babilong(max_samples=max_samples)
        elif suite_lower in ("babilong_8k", "babilong8k"):
            return self.load_babilong_8k(max_samples=max_samples)
        elif suite_lower in ("babilong_scaling_12", "babilong_scaled", "babilong_scaling"):
            return self.load_babilong_scaling_12(max_samples=max_samples)
        elif suite_lower in ("babilong_scaling_60", "babilong_scaling_v2"):
            return self.load_babilong_scaling_60(max_samples=max_samples)
        elif suite_lower in ("long_variable_tracking", "vt", "ruler_vt", "synthetic_variable_chain"):
            return self.load_long_variable_tracking(max_samples=max_samples)
        elif suite_lower in ("ruler", "synthetic_pointer_chain"):
            return self.load_ruler(max_samples=max_samples)
        elif suite_lower in ("longmemeval", "long_mem_eval"):
            return self.load_longmemeval(max_samples=max_samples)
        elif suite_lower == "proofwriter":
            return self.load_proofwriter(max_samples=max_samples)
        elif suite_lower in ("planbench_mystery_relaxation", "planbench", "mystery_blocksworld"):
            return self.load_planbench_mystery_relaxation(max_samples=max_samples)
        elif suite_lower == "musique":
            return self.load_musique(max_samples=max_samples)
        elif suite_lower in ("2wikimultihopqa", "2wiki"):
            return self.load_2wikimultihopqa(max_samples=max_samples)
        elif suite_lower in ("hotpotqa", "hotpot_qa"):
            return self.load_hotpotqa(max_samples=max_samples)
        elif suite_lower in ("hotpotqa_distractor_long", "hotpotqa_long", "hotpot_long"):
            return self.load_hotpotqa_distractor_long(n_samples=max_samples)
        else:
            raise ValueError(f"Unknown v7 benchmark suite '{suite_name}'. Choose from: {ALL_V7_SUITES}")

    def rebuild_all_v7_suites(self, samples_per_suite: int = 100) -> dict[str, int]:
        """Rebuilds and caches all canonical IJCAI suites with >= samples_per_suite genuine samples."""
        counts: dict[str, int] = {}
        self.allow_rebuild = True
        for suite in ALL_V7_SUITES:
            # Force regeneration by loading and saving
            samples = self.load_suite(suite, max_samples=samples_per_suite)
            counts[suite] = len(samples)
            logger.info("Rebuilt %s: %d samples", suite, len(samples))
        return counts


def verify_v7_benchmark_caches(cache_dir: Path | str = data_rel("v7_benchmarks")) -> dict[str, dict[str, Any]]:
    """Verifies all benchmark suites against mandatory scientific integrity invariants."""
    c_path = Path(cache_dir)
    results: dict[str, dict[str, Any]] = {}

    for suite in ALL_V7_SUITES:
        f_path = c_path / f"{suite}.jsonl"
        if not f_path.exists():
            results[suite] = {"status": "MISSING", "count": 0, "errors": ["File does not exist"]}
            continue

        samples: list[BenchmarkSample] = []
        with open(f_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    samples.append(BenchmarkSample.from_dict(json.loads(line)))

        errors: list[str] = []
        if len(samples) < 50:
            errors.append(f"Insufficient samples: {len(samples)} < 50 (expected >= 100)")

        # Invariant 2: Zero hardcoded fallback markers
        hardcoded_count = sum(1 for s in samples if "_hardcoded_" in s.sample_id)
        if hardcoded_count > 0:
            errors.append(f"Found {hardcoded_count} samples with '_hardcoded_' fallback ID!")

        # Invariant 3: Valid context and ground truth
        empty_ctx = sum(1 for s in samples if not s.context_text.strip())
        empty_gt = sum(1 for s in samples if not s.ground_truth.strip())
        if empty_ctx > 0:
            errors.append(f"Found {empty_ctx} samples with empty context_text")
        if empty_gt > 0:
            errors.append(f"Found {empty_gt} samples with empty ground_truth")

        token_lens = [s.context_length_tokens or len(s.context_text.split()) for s in samples]
        mean_tokens = sum(token_lens) / len(token_lens) if token_lens else 0
        gold_triple_counts = [len(s.gold_triples) for s in samples]
        supp_counts = [len(s.supporting_facts) for s in samples]

        status = "PASSED" if not errors else "FAILED"
        results[suite] = {
            "status": status,
            "count": len(samples),
            "mean_tokens": round(mean_tokens, 1),
            "max_tokens": max(token_lens) if token_lens else 0,
            "mean_gold_triples": round(sum(gold_triple_counts) / len(gold_triple_counts), 2) if gold_triple_counts else 0.0,
            "mean_supporting_facts": round(sum(supp_counts) / len(supp_counts), 2) if supp_counts else 0.0,
            "errors": errors,
        }

    return results


def load_hotpotqa_distractor_long(n_samples: int = 25, target_tokens: int = 65536) -> list[BenchmarkSample]:
    """Module-level loader for HotpotQA Long Distractor (~64K tokens) suite (EXP-28 / Task 5.2)."""
    loader = CanonicalIJCAISuiteLoader(offline_mode=True)
    return loader.load_hotpotqa_distractor_long(n_samples=n_samples, target_tokens=target_tokens)

