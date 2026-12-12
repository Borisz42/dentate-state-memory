"""Persistent run index for Dentate v7.3 benchmark evaluations (Task 2.5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

DEFAULT_RUN_INDEX_PATH = Path("output/benchmark_runs/run_index.json")


@dataclass
class RunRecord:
    run_dir: str
    timestamp: str
    tag: str
    backbone_key: str
    role: str                 # "primary" | "secondary" | "scaling" | "adhoc"
    arms: list[str]
    suites: list[str]
    n_per_suite: int
    ablations: bool
    metric_version: str       # "v7.3"
    suite_arm_scores: dict[str, dict[str, float]]
    ablation_scores: dict[str, dict[str, float]] | None
    length_scaling_scores: dict[str, dict[str, float]] | None = None
    suite_arm_leakage: dict[str, dict[str, float]] | None = None
    significance_markers: dict[str, str] | None = None
    peak_vram_mb: float = 0.0
    truncation_errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(
            run_dir=str(data.get("run_dir", "")),
            timestamp=str(data.get("timestamp", "")),
            tag=str(data.get("tag", "default")),
            backbone_key=str(data.get("backbone_key", "lfm3-1.7b")),
            role=str(data.get("role", "primary")),
            arms=list(data.get("arms", [])),
            suites=list(data.get("suites", [])),
            n_per_suite=int(data.get("n_per_suite", 0)),
            ablations=bool(data.get("ablations", False)),
            metric_version=str(data.get("metric_version", "v7.3")),
            suite_arm_scores=dict(data.get("suite_arm_scores", {})),
            ablation_scores=data.get("ablation_scores"),
            length_scaling_scores=data.get("length_scaling_scores"),
            suite_arm_leakage=data.get("suite_arm_leakage"),
            significance_markers=data.get("significance_markers"),
            peak_vram_mb=float(data.get("peak_vram_mb", 0.0)),
            truncation_errors=int(data.get("truncation_errors", 0)),
        )


def load_run_index(index_path: Path | str = DEFAULT_RUN_INDEX_PATH) -> list[RunRecord]:
    p = Path(index_path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "runs" in raw:
            items = raw["runs"]
        elif isinstance(raw, list):
            items = raw
        else:
            items = []
        return [RunRecord.from_dict(it) for it in items if isinstance(it, dict)]
    except Exception:
        return []


def append_run(record: RunRecord, index_path: Path | str = DEFAULT_RUN_INDEX_PATH) -> None:
    p = Path(index_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    records = load_run_index(p)
    # Replace if same run_dir already exists, otherwise append
    updated = False
    for idx, existing in enumerate(records):
        if existing.run_dir == record.run_dir and record.run_dir:
            records[idx] = record
            updated = True
            break
    if not updated:
        records.append(record)
    payload = {"runs": [r.to_dict() for r in records]}
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def latest(
    role: str,
    *,
    require_arms: list[str] | None = None,
    require_ablations: bool = False,
    metric_version: str = "v7.3",
    index_path: Path | str = DEFAULT_RUN_INDEX_PATH,
) -> RunRecord | None:
    records = load_run_index(index_path)
    for rec in reversed(records):
        if rec.role != role:
            continue
        if metric_version and rec.metric_version != metric_version:
            continue
        if require_ablations and (not rec.ablations or not rec.ablation_scores):
            continue
        if require_arms:
            if not all(a in rec.arms for a in require_arms):
                continue
        return rec
    return None
