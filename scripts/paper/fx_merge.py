"""Paper 1b EXP-74: a merged benchmark-runs folder for the report builders.

    python scripts/paper/fx_merge.py            # (re)build data/exp74_merged_runs

For every original run directory with finished reruns on the fixed-id stores (tag "fx_" + original tag: BABILong
suites; tag "fxl_" + original tag: LongMemEval_S): the merged copy holds the original sample_traces(.jsonl /
_full.jsonl) with every row whose (suite, sample_id, arm_id) a rerun holds replaced by the rerun's row; the other
rows stay as published. run_config.json takes the reruns' cell hashes for the replaced (suite, arm) cells (the report
builders keep only rows with the config's current hash). Every other file, and every run directory without a rerun,
is hard-linked (no copy; deleting the merged folder leaves the originals). The rerun directories themselves are left
out so tag globs see one run per tag. Writes data/exp74_merged_runs/_merge_report.json.
"""
import json
import os
import re
import shutil
from pathlib import Path

MAIN = Path(os.environ.get("DENTATE_MAIN") or Path(__file__).resolve().parents[2])
RUNS = MAIN / "output" / "benchmark_runs"
OUT = MAIN / "data" / "exp74_merged_runs"
FAMILIES = re.compile(r"_(t42|t43|t44|t46|s89|cal|s46|p1b_core|smoke_s46|smoke2_s46|lme)_")
TRACES = ("sample_traces.jsonl", "sample_traces_full.jsonl")
PREFIXES = ("fx_", "fxl_", "gc_")  # gc_: gated controls (review fix A1), override fx_ rows


def tag_of(name: str) -> str:
    """The run's --tag from run_config.json (directory names may carry an extra smoke_ prefix)."""
    p = RUNS / name / "run_config.json"
    if p.exists():
        argv = json.loads(p.read_text(encoding="utf-8")).get("argv") or []
        if "--tag" in argv:
            return argv[argv.index("--tag") + 1]
    return re.sub(r"^run_\d{8}_\d{6}_", "", name)


def key(r: dict) -> tuple:
    return (r.get("suite"), r.get("sample_id"), r.get("arm_id"))


def read(p: Path) -> list[str]:
    # never splitlines(): U+2028, \x1c etc. occur inside JSON strings and would cut a row in two
    return [x for x in p.read_text(encoding="utf-8").split("\n") if x.strip()] if p.exists() else []


def is_rerun(name: str) -> bool:
    return any(f"_{p}" in name for p in PREFIXES)


def main() -> None:
    fx: dict[str, dict[str, Path]] = {}  # original tag -> prefix -> latest rerun dir
    for p in PREFIXES:
        for d in sorted(RUNS.glob(f"run_*_{p}*")):
            t = tag_of(d.name)
            if t.startswith(p) and (d / "sample_traces.jsonl").exists():
                orig = t[len(p):]
                sub = ""
                if p == "gc_" and orig.endswith(("_fx", "_nf")):  # a job split into fixed-store / other suites
                    orig, sub = orig[:-3], orig[-3:]
                fx.setdefault(orig, {})[p + sub] = d  # latest wins (sorted by timestamp)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    report = {}
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or is_rerun(d.name) or not FAMILIES.search(d.name):
            continue
        dst = OUT / d.name
        dst.mkdir()
        srcs = list(fx.get(tag_of(d.name), {}).values())
        for f in d.iterdir():
            if f.is_dir():
                shutil.copytree(f, dst / f.name, copy_function=os.link)
            elif srcs and f.name in TRACES:
                new, gc_keys = {}, set()
                for s in sorted(srcs, key=lambda s: "_gc_" in s.name):  # gc_ last: it overrides fx_ / fxl_
                    gc = "_gc_" in s.name
                    for x in read(s / f.name):
                        k = key(json.loads(x))
                        if (k in gc_keys) or (k in new and not gc):
                            raise SystemExit(f"{d.name}/{f.name}: row {k} in two reruns")
                        if gc:
                            gc_keys.add(k)
                        new[k] = x
                lines, n_rep = [], 0
                for x in read(f):
                    try:
                        k = key(json.loads(x))
                    except json.JSONDecodeError:  # a truncated line in the original: kept as it is
                        print(f"  unparseable line kept: {d.name}/{f.name}")
                        lines.append(x)
                        continue
                    if k in new:
                        lines.append(new.pop(k))
                        n_rep += 1
                    else:
                        lines.append(x)
                if new:  # rerun rows the original does not hold: a mismatch, never silently appended
                    raise SystemExit(f"{d.name}/{f.name}: {len(new)} rerun rows not in the original, e.g. {next(iter(new))}")
                (dst / f.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
                report.setdefault(d.name, {"fx": [s.name for s in srcs]})[f.name] = {"rows": len(lines),
                                                                                       "replaced": n_rep}
            elif srcs and f.name == "run_config.json":
                cfg = json.loads(f.read_text(encoding="utf-8"))
                fx_cells = {}
                for s in sorted(srcs, key=lambda s: "_gc_" in s.name):
                    for c in json.loads((s / f.name).read_text(encoding="utf-8")).get("cells") or []:
                        fx_cells[(c.get("suite"), c.get("arm"))] = c
                n_cells = 0
                for c in cfg.get("cells") or []:
                    new_c = fx_cells.get((c.get("suite"), c.get("arm")))
                    if new_c is not None and new_c.get("cell_hash"):
                        c["cell_hash"] = new_c["cell_hash"]
                        n_cells += 1
                if n_cells != len(fx_cells):
                    raise SystemExit(f"{d.name}: {len(fx_cells)} rerun cells, {n_cells} matched in the original config")
                cfg["_exp74_merge"] = {"fx_runs": [s.name for s in srcs], "cells_replaced": n_cells}
                (dst / f.name).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                report.setdefault(d.name, {"fx": [s.name for s in srcs]})["cells_replaced"] = n_cells
            else:
                os.link(f, dst / f.name)
    used = {n for v in report.values() for n in v["fx"]}
    unused = sorted(d.name for m in fx.values() for d in m.values() if d.name not in used)
    (OUT / "_merge_report.json").write_text(json.dumps({"runs": report, "unused_fx": unused}, indent=1), encoding="utf-8")
    for k, v in report.items():
        print(k, {f: v[f] for f in TRACES if f in v})
    print("unused fx runs:", unused)


if __name__ == "__main__":
    main()
