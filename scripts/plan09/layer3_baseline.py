"""plan09 step 2.1 (rule E-L3): Layer-3 store harness, v9 baseline over the dev stores. Report-only, CPU only, no model.

Spec: output/v9_runs/EXP-57/layer3/SPEC.md. Stores are opened read-only (``layer3.load_store_readonly``); only dev ids
from ``output/v9_runs/dev_ids.json`` are scored (G16). Writes ``v9_baseline.json``, ``v9_baseline.md`` and ``gates.json``
under ``--out`` (default ``output/v9_runs/EXP-57/layer3``). No timestamps, no absolute paths in the reports (G34/G37).

Sections:
  topology   per suite on the dev stores (Layer-2 V, E, avg degree, clustering; tier1 == tier1_tier2 in v9 stores)
  fsr        T5 false supersession rate from existing judge labels (plan08 pairs + step 1.18 extension), label "judge"
  boxes      Boxes RA3 accuracy from ``plan08_ra3_boxes`` stage_score output (ra3_result.json), pooled over numops
  items      optional ``--items-jsonl``: per-item rows (SPEC section 3.5) aggregated by ``layer3.aggregate``

    python scripts/plan09/layer3_baseline.py [--stores-root DIR] [--limit-stores N] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import plan08_ra3_boxes, plan08_t5  # noqa: E402,F401  (reused, never copied)
from scripts.plan09 import layer3_adapters  # noqa: E402
from src.evaluation import layer3 as L3  # noqa: E402
from src.evaluation.store_naming import store_path  # noqa: E402

DEFAULT_OUT = ROOT / "output" / "v9_runs" / "EXP-57" / "layer3"
DEFAULT_DEV_IDS = ROOT / "output" / "v9_runs" / "dev_ids.json"
DEFAULT_TEST_OUT = ROOT / "output" / "v9_runs" / "EXP-68" / "layer3_test"
DEFAULT_TEST_IDS = ROOT / "data" / "splits" / "plan08_main_ids_lfm3.json"
DEFAULT_PLAN08_T5 = ROOT / "output" / "v8_runs" / "EXP-44" / "s4cpu" / "longmemeval_s"
DEFAULT_T5_EXT = ROOT / "output" / "v9_runs" / "EXP-57" / "judged" / "t5_ext"
DEFAULT_RA3 = ROOT / "output" / "v8_runs" / "EXP-44" / "ra3" / "ra3_result.json"
FIELDS = ("earlier_triple", "earlier_sentence", "later_triple", "later_sentence")
TEST_GROUPS = ("syn", "ctl", "lme")
TEST_CANDIDATE_ARMS = ("dentate", "esr_render_matched", "binary_flag", "supersession_filter", "edgemem_style")
STORE_BEARING_ARMS = frozenset({"dentate", "esr_render_matched", "binary_flag"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split(chr(10)) if line.strip()]


def default_stores_root() -> Path:
    from src.core.paths import data_path

    return Path(data_path("cache", "stores", "gliner_relex_v9_0"))


# --------------------------------------------------------------------------- topology


def dev_ids_by_suite(dev_ids_path: Path) -> dict[str, list[str]]:
    raw = json.loads(dev_ids_path.read_text(encoding="utf-8"))["all_r1_r4_dev_ids"]
    out: dict[str, list[str]] = {}
    for suite, parts in raw.items():
        ids: set[str] = set()
        for v in (parts.values() if isinstance(parts, dict) else [parts]):
            ids.update(v)
        out[suite] = sorted(ids)
    return out


def test_ids_by_suite(ids_path: Path) -> dict[str, list[str]]:
    """Load test split ids from ``plan08_main_ids_lfm3.json`` (``sample_ids``) or ``plan07_dev_test.json`` (``suites``)."""
    raw = json.loads(ids_path.read_text(encoding="utf-8"))
    if "sample_ids" in raw:
        return {suite: sorted(set(ids)) for suite, ids in raw["sample_ids"].items()}
    if "suites" in raw:
        return {suite: sorted(set(v.get("test", []))) for suite, v in raw["suites"].items()}
    raise ValueError(f"unrecognised split ids format in {ids_path}")


def find_test_runs(
    runs_base: Path,
    arm: str,
    run_tag_prefix: str = "t42_",
    groups: Sequence[str] = TEST_GROUPS,
) -> dict[str, Path]:
    """Resolve ``run_*_<run_tag_prefix><group>_<arm>`` directories per group; missing groups are omitted."""
    found: dict[str, Path] = {}
    if not runs_base.is_dir():
        return found
    for group in groups:
        tag = f"{run_tag_prefix}{group}_{arm}"
        cands = sorted(p for p in runs_base.glob(f"run_*_{tag}") if p.is_dir() and p.name.endswith("_" + tag))
        if cands:
            found[group] = cands[-1]
    return found


def four_bucket_for_arm(
    runs_base: Path,
    stores_root: Path,
    arm: str,
    test_ids: Mapping[str, Sequence[str]],
    *,
    run_tag_prefix: str = "t42_",
    suites: Sequence[str] | None = None,
    prov_cache: dict[tuple[str, str], list[str]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Compute V.3d 4-bucket decomposition on test traces of one store-bearing arm, or explain why it was skipped."""
    if arm not in STORE_BEARING_ARMS:
        return None, {"status": "skipped", "reason": "no_v9_store (retrieval-only baseline without persisted SQLite store)"}
    runs = find_test_runs(runs_base, arm, run_tag_prefix=run_tag_prefix)
    if not runs:
        return None, {"status": "skipped", "reason": f"no_test_run_dirs_found (prefix={run_tag_prefix})"}

    allow_suites = set(suites) if suites else None
    id_sets = {s: set(v) for s, v in test_ids.items()}
    cache = prov_cache if prov_cache is not None else {}
    by_group: dict[str, list[str]] = defaultdict(list)
    n_rows = 0
    seen_keys: set[tuple[str, str]] = set()

    for group, d in runs.items():
        trace_path = d / "sample_traces.jsonl"
        if not trace_path.is_file():
            continue
        rows = _read_jsonl(trace_path)
        last_hash: dict[str, Any] = {}
        for r in rows:
            last_hash[r["suite"]] = r.get("cell_hash")
        for r in rows:
            s = r["suite"]
            if (group == "lme") != (s == "longmemeval_s"):
                continue
            if r.get("cell_hash") != last_hash.get(s):
                continue
            if allow_suites and s not in allow_suites:
                continue
            sid = str(r["sample_id"])
            if sid not in id_sets.get(s, set()) or (s, sid) in seen_keys:
                continue
            seen_keys.add((s, sid))
            n_rows += 1
            if (s, sid) not in cache:
                sp = store_path(stores_root, s, sid) if stores_root.is_dir() else None
                if sp is not None and sp.is_file():
                    _edges, _nodes, prov = L3.load_store_with_provenance_readonly(sp)
                    cache[(s, sid)] = [L3.norm(getattr(p, "verbatim_text", "") or "") for p in prov.values()]
                else:
                    cache[(s, sid)] = []
            gold = L3.norm(str(r.get("ground_truth") or ""))
            in_log = bool(gold) and any(gold in t for t in cache[(s, sid)])
            vic = r.get("any_gold") if isinstance(r.get("any_gold"), bool) else None
            reader_ok = float(r.get("score") or 0.0) >= 1.0
            b = L3.bucket(in_log, True, vic, reader_ok)
            grp = L3.row_group(s, r.get("question_type"))
            by_group[grp].append(b)
            by_group["ALL"].append(b)

    if n_rows == 0:
        return None, {"status": "skipped", "reason": "no_matching_test_trace_rows"}

    return {
        "run_dirs": {g: d.name for g, d in runs.items()},
        "n_rows": n_rows,
        "lme_label": "proxy",
        "per_group": {g: L3.bucket_table(v) for g, v in sorted(by_group.items())},
    }, {"status": "included", "run_dirs": {g: d.name for g, d in runs.items()}}


def topology_section(stores_root: Path, dev: dict[str, list[str]], limit: int | None,
                     suites: Sequence[str] | None = None) -> dict[str, Any]:
    per_suite: dict[str, Any] = {}
    skipped = 0
    for suite in sorted(dev):
        if suites and suite not in suites:
            continue
        ids = L3.dev_filter(dev[suite], dev[suite])
        if limit is not None:
            ids = ids[:limit]
        tiers: list[tuple[tuple[bytes, ...], int]] = []
        built = missing = 0
        for sid in ids:
            p = store_path(stores_root, suite, sid)
            if not p.is_file():
                missing += 1
                continue
            edges, _nodes = L3.load_store_readonly(p)
            built += 1
            tiers.extend((tuple(e.all_entity_cids()), 1) for e in edges)  # one tier in v9 stores
        if built or missing:
            per_suite[suite] = {"label": L3.label_for(suite), "stores": built, "missing_stores": missing,
                                **L3.topology_tiers(tiers)}
        skipped += missing
    return {"per_suite": per_suite, "missing_stores": skipped}


# --------------------------------------------------------------------------- FSR


def plan08_records(base: Path) -> list[dict[str, Any]]:
    t5 = base / "t5"
    if not t5.is_dir():
        return []
    items = plan08_t5.load_items(t5)
    keys = plan08_t5.load_keys(t5)
    labels: dict[str, int] = {}
    for sub in ("judge_t5", "judge_t5_i6"):
        for r in _read_jsonl(base / sub / "labels.jsonl"):
            if r.get("score") in (0, 1, 2):
                labels.setdefault(r["id"], r["score"])
    seen: set[tuple[str, ...]] = set()
    pairs, lab = [], []
    for it in sorted(items, key=lambda x: x["id"]):
        iid = it["id"]
        if iid not in labels or iid not in keys:
            continue
        key = tuple(json.dumps(it.get(f), sort_keys=True) for f in FIELDS)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"id": f"p08:{iid}", "kind": keys[iid]["pair_type"]})
        lab.append({"id": f"p08:{iid}", "score": labels[iid]})
    return L3.t5_records(pairs, lab)


def fsr_section(
    plan08_dir: Path,
    ext_dir: Path,
    babi_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    recs = plan08_records(plan08_dir)
    ext = L3.t5_records(_read_jsonl(ext_dir / "pairs.jsonl"), _read_jsonl(ext_dir / "labels.jsonl"))
    babi = L3.fsr(babi_records or [])
    out: dict[str, Any] = {
        "label": "judge",
        "plan08": {"label": "judge", **L3.fsr(recs)},
        "step_1_18_extension": {"label": "judge", **L3.fsr(ext)},
        "pooled": {"label": "judge", **L3.fsr(recs + ext)},
        "babi_babi": {"label": "gold", **babi},
    }
    for k in ("plan08", "step_1_18_extension", "pooled", "babi_babi"):
        reasons: dict[str, str] = {}
        if out[k]["fsr"] is None:
            reasons["fsr"] = "no_pairs"
        if out[k]["closure_precision"] is None:
            reasons["closure_precision"] = "no_closed_pairs"
        if reasons:
            out[k]["undefined_reasons"] = reasons
    return out


# --------------------------------------------------------------------------- Boxes (RA3 result reuse)


def boxes_section(ra3_path: Path) -> dict[str, Any] | None:
    if not ra3_path.is_file():
        return None
    cells = json.loads(ra3_path.read_text(encoding="utf-8"))["cells"]
    acc: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for c in cells:
        a = acc[(c["variant"], c["arm"])]
        a[0] += int(c["correct"])
        a[1] += int(c["n"])
    out: dict[str, Any] = {}
    for (variant, arm), (num, den) in sorted(acc.items()):
        out.setdefault(variant, {})[arm] = L3.rate(num, den)
    return {"label": "gold", "accuracy_per_variant_arm": out}


# --------------------------------------------------------------------------- markdown


def _fmt(x: Any) -> str:
    return "n/a" if x is None else str(x)


def _rate_txt(r: dict[str, Any]) -> str:
    return f"{_fmt(r['value'])} ({r['num']}/{r['den']})"


def _undefined_reasons_for_metrics(m: dict[str, Any], name: str) -> dict[str, str]:
    reasons: dict[str, str] = {}
    for k in ("r_cur", "r_stale", "value_at", "closure_f1", "ledger_em"):
        if m[k]["value"] is None:
            if k == "ledger_em":
                reasons[k] = "no_v9_store_for_structmemeval"
            elif k == "r_cur" and name in ("babilong_qa15", "babilong_qa16", "ruler_vt"):
                reasons[k] = "no_slot_gold_for_suite"
            elif k == "r_stale" and name in ("babilong_qa2", "babilong_qa3", "babilong_qa15", "babilong_qa16", "ruler_vt", "longmemeval_s"):
                reasons[k] = "no_stale_history_gold"
            elif k == "value_at" and name != "babilong_qa1":
                reasons[k] = "no_value_at_probes"
            elif k == "closure_f1" and name != "ruler_vt":
                reasons[k] = "no_closure_gold_for_suite"
            else:
                reasons[k] = "empty_denominator"
    af1 = m["abstention_f1"]
    if af1["f1"] is None:
        reasons["abstention_f1"] = "no_abstention_positives_or_pairs"
    elif af1["precision"] is None or af1["recall"] is None:
        reasons["abstention_f1"] = "zero_tp_and_fp_or_fn"
    return reasons


def _with_undefined_reasons(agg: dict[str, Any]) -> dict[str, Any]:
    for sec in ("per_suite", "per_group"):
        for name, m in agg.get(sec, {}).items():
            reasons = _undefined_reasons_for_metrics(m, name)
            if reasons:
                m["undefined_reasons"] = reasons
    return agg


def render_md(rep: dict[str, Any]) -> str:
    lines = ["# Layer-3 store harness: v9 baseline (E-L3, report-only)", "",
             "No threshold is read and nothing is adopted. LongMemEval numbers are proxy numbers, never store accuracy.", ""]
    topo = rep.get("topology")
    if topo:
        lines += ["## Layer-2 topology (dev stores, tier1 == tier1+tier2)", "",
                  "| suite | label | stores | missing | V | E | avg degree | clustering |", "| :-- | :-- | --: | --: | --: | --: | --: | --: |"]
        for s, t in topo["per_suite"].items():
            lab = "gold" if t["label"] == "gold" else "(proxy)"
            t1 = t["tier1"]
            lines.append(f"| {s} | {lab} | {t['stores']} | {t['missing_stores']} | {t1['V']} | {t1['E']} | "
                         f"{t1['avg_degree']} | {t1['clustering']} |")
        lines.append("")
    f = rep.get("fsr")
    if f:
        lines += ["## T5 & bAbI-bAbI false supersession rate", "", "| set | label | n | closed | genuine | FSR | closure precision |",
                  "| :-- | :-- | --: | --: | --: | --: | --: |"]
        for k in ("plan08", "step_1_18_extension", "pooled", "babi_babi"):
            if k not in f:
                continue
            r = f[k]
            lab = r.get("label", f.get("label", "judge"))
            lines.append(f"| {k} | {lab} | {r['n']} | {r['n_closed']} | {r['n_genuine']} | {_fmt(r['fsr'])} | {_fmt(r['closure_precision'])} |")
        lines.append("")
    b = rep.get("boxes")
    if b:
        lines += ["## Boxes RA3 accuracy (gold, pooled over numops)", "", "| variant | arm | accuracy |", "| :-- | :-- | --: |"]
        for v, arms in b["accuracy_per_variant_arm"].items():
            for a, r in arms.items():
                lines.append(f"| {v} | {a} | {_rate_txt(r)} |")
        lines.append("")
    it = rep.get("items")
    if it:
        lines += ["## Item metrics (per row group, E-P1)", "", "| group | label | n | r_cur | r_stale (lower better) | value_at | closure F1 | ledger EM | abstention F1 |",
                  "| :-- | :-- | --: | :-- | :-- | :-- | :-- | :-- | :-- |"]
        for g, m in it["per_group"].items():
            is_proxy = m["label"] == "proxy"
            lab = f"(proxy, {m['proxy_items']} items)" if is_proxy else "gold"
            sfx = " (proxy)" if is_proxy else ""
            af1 = _fmt(m["abstention_f1"]["f1"]) + (sfx if m["abstention_f1"]["f1"] is not None else "")
            lines.append(f"| {g} | {lab} | {m['n_items']} | {_rate_txt(m['r_cur'])}{sfx} | {_rate_txt(m['r_stale'])}{sfx} | "
                         f"{_rate_txt(m['value_at'])}{sfx} | {_rate_txt(m['closure_f1'])}{sfx} | {_rate_txt(m['ledger_em'])}{sfx} | {af1} |")
        lines.append("")
        lines += ["## Item metrics (per suite)", "", "| suite | label | n | r_cur | r_stale (lower better) | value_at | closure F1 | ledger EM | abstention F1 |",
                  "| :-- | :-- | --: | :-- | :-- | :-- | :-- | :-- | :-- |"]
        for s, m in it["per_suite"].items():
            is_proxy = m["label"] == "proxy"
            lab = "(proxy)" if is_proxy else "gold"
            sfx = " (proxy)" if is_proxy else ""
            af1 = _fmt(m["abstention_f1"]["f1"]) + (sfx if m["abstention_f1"]["f1"] is not None else "")
            lines.append(f"| {s} | {lab} | {m['n_items']} | {_rate_txt(m['r_cur'])}{sfx} | {_rate_txt(m['r_stale'])}{sfx} | "
                         f"{_rate_txt(m['value_at'])}{sfx} | {_rate_txt(m['closure_f1'])}{sfx} | {_rate_txt(m['ledger_em'])}{sfx} | {af1} |")
        lines.append("")
    sm = rep.get("structmemeval")
    if sm:
        lines += ["## StructMemEval", "", f"- status: {sm['status']}", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main


def render_test_md(rep: dict[str, Any]) -> str:
    base_md = render_md(rep)
    header = "# Layer-3 store harness: test split (E-L3, report-only (G16))"
    base_md = base_md.replace("# Layer-3 store harness: v9 baseline (E-L3, report-only)", header, 1)
    base_md = base_md.replace("## Layer-2 topology (dev stores, tier1 == tier1+tier2)",
                              "## Layer-2 topology (test stores, tier1 == tier1+tier2)", 1)
    lines = [base_md.rstrip(), ""]
    skipped = rep.get("skipped_arms") or {}
    if skipped:
        lines += ["## Skipped arms", "", "| arm | reason |", "| :-- | :-- |"]
        for arm, reason in sorted(skipped.items()):
            lines.append(f"| {arm} | {reason} |")
        lines.append("")
    fb = rep.get("per_arm_four_bucket") or {}
    if fb:
        lines += ["## 4-bucket decomposition per arm (test, LongMemEval = proxy)", ""]
        for arm, info in sorted(fb.items()):
            lines += [f"### `{arm}` (n={info['n_rows']}, lme_label={info['lme_label']})", "",
                      f"run_dirs: `{json.dumps(info['run_dirs'], ensure_ascii=False)}`", "",
                      "| group | n | correct | ingestion | policy | retrieval_budget | reader | unattributed |",
                      "| :-- | --: | --: | --: | --: | --: | --: | --: |"]
            for grp, tbl in info["per_group"].items():
                c = tbl["counts"]
                lbl = f"{grp} (proxy)" if grp == "state_natural" else grp
                lines.append(
                    f"| {lbl} | {tbl['n']} | {c['correct']} | {c['ingestion']} | {c['policy']} | "
                    f"{c['retrieval_budget']} | {c['reader']} | {c['unattributed']} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def build_test_report(args: argparse.Namespace) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "rule": "E-L3",
        "split": "test",
        "mode": "report-only (G16)",
        "lme_label": "proxy",
        "run_tag_prefix": getattr(args, "run_tag_prefix", "t42_"),
    }
    stores_root = Path(args.stores_root) if args.stores_root else default_stores_root()
    ids_path = Path(args.ids) if getattr(args, "ids", None) else DEFAULT_TEST_IDS
    test_ids = test_ids_by_suite(ids_path) if ids_path.is_file() else {}
    if not args.skip_topology and stores_root.is_dir() and test_ids:
        rep["topology"] = topology_section(stores_root, test_ids, args.limit_stores, args.suite)
    babi_fsr_recs = None
    if args.items_jsonl:
        rep["items"] = _with_undefined_reasons(L3.aggregate(_read_jsonl(Path(args.items_jsonl))))
    elif not args.skip_items and stores_root.is_dir() and test_ids:
        b_dir = Path(args.benchmarks_dir) if args.benchmarks_dir else None
        e_dir = Path(args.dev_ext_dir) if args.dev_ext_dir else None
        items, babi_fsr_recs, adapter_meta = layer3_adapters.collect_dev_items_and_babi_fsr(
            stores_root,
            test_ids,
            limit=args.limit_stores,
            suites=args.suite,
            benchmarks_dir=b_dir,
            dev_ext_dir=e_dir,
        )
        rep["items"] = _with_undefined_reasons(L3.aggregate(items))
        rep["adapter_meta"] = adapter_meta
    if not args.skip_fsr:
        rep["fsr"] = fsr_section(Path(args.plan08_t5), Path(args.t5_ext), babi_records=babi_fsr_recs)
    boxes = boxes_section(Path(args.ra3_result))
    if boxes:
        rep["boxes"] = boxes
    rep["structmemeval"] = {
        "status": layer3_adapters.STRUCTMEMEVAL_STATUS,
        "label": "gold",
        "reason": layer3_adapters.STRUCTMEMEVAL_STATUS,
    }

    runs_base = Path(args.runs_dir) if getattr(args, "runs_dir", None) else (ROOT / "output" / "benchmark_runs")
    raw_arms = getattr(args, "arms", None)
    arms = [a.strip() for a in str(raw_arms).split(",") if a.strip()] if raw_arms else list(TEST_CANDIDATE_ARMS)
    prov_cache: dict[tuple[str, str], list[str]] = {}
    per_arm_fb: dict[str, Any] = {}
    skipped_arms: dict[str, str] = {}
    included_arms: dict[str, Any] = {}
    for arm in arms:
        fb, status = four_bucket_for_arm(
            runs_base,
            stores_root,
            arm,
            test_ids,
            run_tag_prefix=rep["run_tag_prefix"],
            suites=args.suite,
            prov_cache=prov_cache,
        )
        if fb is not None:
            per_arm_fb[arm] = fb
            included_arms[arm] = status["run_dirs"]
        else:
            skipped_arms[arm] = status["reason"]
    rep["arms_included"] = included_arms
    rep["skipped_arms"] = skipped_arms
    rep["per_arm_four_bucket"] = per_arm_fb
    return rep


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    rep: dict[str, Any] = {"rule": "E-L3", "mode": "report-only"}
    stores_root = Path(args.stores_root) if args.stores_root else default_stores_root()
    dev_path = Path(args.dev_ids)
    dev = dev_ids_by_suite(dev_path) if dev_path.is_file() else {}
    if not args.skip_topology and stores_root.is_dir() and dev:
        rep["topology"] = topology_section(stores_root, dev, args.limit_stores, args.suite)
    babi_fsr_recs = None
    if args.items_jsonl:
        rep["items"] = _with_undefined_reasons(L3.aggregate(_read_jsonl(Path(args.items_jsonl))))
    elif not args.skip_items and stores_root.is_dir() and dev:
        b_dir = Path(args.benchmarks_dir) if args.benchmarks_dir else None
        e_dir = Path(args.dev_ext_dir) if args.dev_ext_dir else None
        items, babi_fsr_recs, adapter_meta = layer3_adapters.collect_dev_items_and_babi_fsr(
            stores_root,
            dev,
            limit=args.limit_stores,
            suites=args.suite,
            benchmarks_dir=b_dir,
            dev_ext_dir=e_dir,
        )
        rep["items"] = _with_undefined_reasons(L3.aggregate(items))
        rep["adapter_meta"] = adapter_meta
    if not args.skip_fsr:
        rep["fsr"] = fsr_section(Path(args.plan08_t5), Path(args.t5_ext), babi_records=babi_fsr_recs)
    boxes = boxes_section(Path(args.ra3_result))
    if boxes:
        rep["boxes"] = boxes
    rep["structmemeval"] = {
        "status": layer3_adapters.STRUCTMEMEVAL_STATUS,
        "label": "gold",
        "reason": layer3_adapters.STRUCTMEMEVAL_STATUS,
    }
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan09 step 2.1 Layer-3 store harness (E-L3, report-only, CPU only).")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--stores-root", default=None, help="stores folder (<root>/<suite>/<id>.sqlite); default v9 stores")
    ap.add_argument("--dev-ids", default=str(DEFAULT_DEV_IDS))
    ap.add_argument("--ids", default=None, help="test split ids json (default data/splits/plan08_main_ids_lfm3.json in --split test)")
    ap.add_argument("--runs-dir", default=None, help="benchmark_runs directory for --split test 4-bucket decomposition")
    ap.add_argument("--run-tag-prefix", default="t42_", help="run tag prefix for --split test (default t42_)")
    ap.add_argument("--arms", default=None, help="comma-separated arms for --split test")
    ap.add_argument("--benchmarks-dir", default=None, help="override data/plan07_benchmarks directory")
    ap.add_argument("--dev-ext-dir", default=None, help="override data/plan08_dev_ext directory")
    ap.add_argument("--plan08-t5", default=str(DEFAULT_PLAN08_T5))
    ap.add_argument("--t5-ext", default=str(DEFAULT_T5_EXT))
    ap.add_argument("--ra3-result", default=str(DEFAULT_RA3))
    ap.add_argument("--items-jsonl", default=None, help="optional per-item rows aggregated by layer3.aggregate")
    ap.add_argument("--suite", action="append", default=None, help="restrict topology and adapters to this suite (repeatable)")
    ap.add_argument("--limit-stores", type=int, default=None, help="first N dev stores per suite (smoke runs)")
    ap.add_argument("--skip-topology", action="store_true")
    ap.add_argument("--skip-fsr", action="store_true")
    ap.add_argument("--skip-items", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.split == "test":
        rep = build_test_report(args)
        out = Path(args.out) if args.out else DEFAULT_TEST_OUT
        out.mkdir(parents=True, exist_ok=True)
        (out / "layer3_test.json").write_text(L3.dumps(rep), encoding="utf-8", newline="\n")
        (out / "layer3_test.md").write_text(render_test_md(rep), encoding="utf-8", newline="\n")
        print(f"wrote {out}")
        return 0

    rep = build_report(args)
    out = Path(args.out) if args.out else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "v9_baseline.json").write_text(L3.dumps(rep), encoding="utf-8", newline="\n")
    (out / "v9_baseline.md").write_text(render_md(rep), encoding="utf-8", newline="\n")
    gates = {"E-L3": {"decision": "report-only", "reader_gpu_h": 0, "sections": sorted(k for k in rep if k not in ("rule", "mode"))}}
    (out / "gates.json").write_text(L3.dumps(gates), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
