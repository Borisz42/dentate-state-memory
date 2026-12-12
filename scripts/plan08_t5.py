"""plan08 S4 T5 / RB3: invalidation-quality tooling (E17). CPU / agy / local LM Studio only, loads no model.

    python scripts/plan08_t5.py sample --stores <dir> --label <arm> [--work output/v8_runs/EXP-44/t5] [--n-closed 100 --n-coopen 100 --seed 0]
    python scripts/plan08_t5.py judge  [--work ...] [--model gemini-3.8-flash-medium]      # closure_correctness protocol (agy)
    python scripts/plan08_t5.py llm    --model <lmstudio id> [--work ...]                  # Mem0-style UPDATE / ADD / NONE
    python scripts/plan08_t5.py report [--work ...] [--jv-summary agy_runs/<date>_judge_closure_correctness/summary.json]

``sample`` reads the (aliased, reconsolidated) stores of one arm and writes ``items_<label>.jsonl`` (blind: id and the
two triples with their source sentences, earlier fact first) and ``keys_<label>.json`` (kept apart: arm, store, edge
ids, pair type, order). (a) closed pairs: an edge closed by reconsolidation and the edge that closed it (same subject,
same canonical relation, a different object; the closer starts at the closed edge's ``t_end`` on the document clock, or
at its ``t_valid_end`` on the event clock when the RB1 columns exist); (b) co-open pairs: two active edges with the
same subject and canonical relation and different objects. Stratified across stores, deterministic.

Closure precision = share of (a) pairs the judge scores 2 (B replaces A); missed-closure rate = share of (b) pairs
scored 2. An LLM's closure precision = share of the pairs it answers UPDATE that the judge scores 2 (invalid output
counts as not UPDATE and is reported). E17 gate per arm: precision >= 80 % and not more than 5 pp below each LLM.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.types import EpistemicPolarity, RoleType  # noqa: E402

PROTOCOL = "closure_correctness"
CLOSED, COOPEN = "closed", "coopen"
DEFAULT_WORK = "output/v8_runs/EXP-44/t5"
JUDGE_MODEL = "gemini-4-hydrogen-low"
DECISIONS = ("UPDATE", "ADD", "NONE")
GATE_PRECISION = 0.80
GATE_DELTA = 0.05
EPS = 1e-12
N_BOOT = 2000
MAX_GROUP_PAIRS = 28  # co-open: pairs drawn uniformly at random (seeded) per (subject, relation) group

LLM_SYSTEM = (
    "You maintain a memory of facts about the world. You are given one existing memory fact A and one new fact B, "
    "each with the sentence it came from. Choose exactly one operation: UPDATE if B replaces A (A is no longer true "
    "now that B is known), ADD if both facts hold and B is new information to keep next to A, NONE if B adds nothing "
    "(a repeat or paraphrase of A). Answer with a JSON object only."
)
LLM_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "memory_operation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"decision": {"type": "string", "enum": list(DECISIONS)}},
            "required": ["decision"],
            "additionalProperties": False,
        },
    },
}


# --------------------------------------------------------------------------------------------------------------
# pair discovery
# --------------------------------------------------------------------------------------------------------------


def _subj(e: Any) -> list[bytes]:
    return list(e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT) or [])


def _obj(e: Any) -> list[bytes]:
    return list(
        e.get_role_cids(RoleType.OBJECT)
        or e.get_role_cids(RoleType.TARGET_LOCATION)
        or e.get_role_cids(RoleType.RECIPIENT)
        or e.get_role_cids(RoleType.CONSEQUENT)
        or []
    )


def _closure_class(canon: str) -> str:
    """The class of relations ``MemoryReconsolidationEngine`` closes among (its own predicate sets, not copies)."""
    from src.ingestion import reconsolidate as R

    if canon in R.LOCATION_PREDICATES:
        return "location"
    if canon in R.POSSESSION_PREDICATES or canon in R.DROP_PREDICATES:
        return "possession"
    if canon in R.LEDGER_INIT_PREDICATES or canon in R.LEDGER_ADD_PREDICATES or canon in R.LEDGER_SUB_PREDICATES:
        return "ledger"
    return "other:" + canon


def _can_close(closer_canon: str, closed_canon: str, closer: Any, closed: Any) -> bool:
    """Whether ``closer`` (as the committed edge) closes ``closed`` (as the old edge): the engine's Cases 1-5."""
    from src.ingestion import reconsolidate as R

    cs, os_ = set(_subj(closer)), set(_subj(closed))
    co, oo = set(_obj(closer)), set(_obj(closed))
    kind = _closure_class(closed_canon)
    if kind == "location":
        return closer_canon in R.LOCATION_PREDICATES and bool(cs & os_) and bool(co) and co != oo
    if kind == "possession":
        if closed_canon not in R.POSSESSION_PREDICATES:
            return False  # a drop edge is never closed
        if closer_canon in R.DROP_PREDICATES:
            return bool(cs & os_) and bool(co & oo)
        return closer_canon in R.POSSESSION_PREDICATES and bool(co & oo) and cs != os_
    if kind == "ledger":
        if closer_canon in R.LEDGER_INIT_PREDICATES:
            return bool(cs & os_)
        add_sub = R.LEDGER_ADD_PREDICATES | R.LEDGER_SUB_PREDICATES
        return closer_canon in add_sub and closed_canon in add_sub and bool(cs & os_)
    return closer_canon == closed_canon and bool(cs & os_) and bool(co) and co != oo


def find_pairs(edges: Sequence[Any], seed: int = 0) -> tuple[list[tuple[int, int]], list[tuple[int, int]], dict[str, Any]]:
    """``(closed, coopen, stats)``: edge-id pairs (closed fact first, then its closer; co-open earlier first).

    The closer is searched in the engine's closure class (location, possession / drop, ledger, or the same relation).
    Document clock: the closer starts at the closed edge's ``t_end``. Event clock (``t_valid_end`` set): the closer's
    ``t_valid_start`` equals it, looking at later documents (forward) and earlier ones (flashback: the NEW edge was
    the one closed). ``stats``: closed edges total / with a closer / without (by class), ``ambiguous_closer``,
    ``flashback`` (pairs found that way) and ``coopen_same_turn_excluded``.
    """
    import itertools

    from src.core.types import ACTIVE_INFINITY
    from src.ingestion.event_time import edge_valid_end, edge_valid_start
    from src.ingestion.ontology import normalize_predicate

    canon = {e.edge_id: normalize_predicate(e.predicate)[0] for e in edges}
    by_cid: dict[bytes, list[Any]] = defaultdict(list)
    for e in sorted(edges, key=lambda x: (x.t_start, x.edge_id)):
        for c in dict.fromkeys(_subj(e) + _obj(e)):
            by_cid[c].append(e)

    closed: list[tuple[int, int]] = []
    stats: dict[str, Any] = {"closed_total": 0, "closed_with_closer": 0, "closed_without_closer": 0,
                             "by_class": {}, "ambiguous_closer": 0, "flashback": [], "coopen_same_turn_excluded": 0}

    def bump(cls: str, key: str) -> None:
        stats["by_class"].setdefault(cls, {"total": 0, "with_closer": 0, "without_closer": 0})[key] += 1

    for e in sorted(edges, key=lambda x: x.edge_id):
        if e.t_end == ACTIVE_INFINITY or e.t_end <= e.t_start:
            continue  # open, or closed by an edit / dedup clock rather than by reconsolidation
        cls = _closure_class(canon[e.edge_id])
        stats["closed_total"] += 1
        bump(cls, "total")
        cands: dict[int, Any] = {}
        for cid in dict.fromkeys(_subj(e) + _obj(e)):
            for c in by_cid.get(cid, ()):
                if c.edge_id != e.edge_id and c.polarity == EpistemicPolarity.TRUE:
                    cands[c.edge_id] = c
        ve = edge_valid_end(e)
        fwd = [c for c in cands.values() if c.t_start > e.t_start and _can_close(canon[c.edge_id], canon[e.edge_id], c, e)]
        fwd.sort(key=lambda x: (x.t_start, x.edge_id))
        pick, flash = [], False
        if ve is not None:
            pick = [c for c in fwd if edge_valid_start(c) == ve]
            if not pick:  # flashback: e is the NEW edge; the closer is the older fact it reports about
                back = [c for c in cands.values() if c.t_start < e.t_start and edge_valid_start(c) == ve
                        and _can_close(canon[e.edge_id], canon[c.edge_id], e, c)]
                back.sort(key=lambda x: (x.t_start, x.edge_id))
                pick, flash = back, bool(back)
        if not pick:
            pick = [c for c in fwd if c.t_start == e.t_end]
        if pick:
            if len(pick) > 1:
                stats["ambiguous_closer"] += 1
            closed.append((e.edge_id, pick[0].edge_id))
            if flash:
                stats["flashback"].append([e.edge_id, pick[0].edge_id])
            stats["closed_with_closer"] += 1
            bump(cls, "with_closer")
        else:
            stats["closed_without_closer"] += 1
            bump(cls, "without_closer")

    groups: dict[tuple[bytes, str], list[Any]] = defaultdict(list)
    for e in sorted(edges, key=lambda x: (x.t_start, x.edge_id)):
        if e.t_end == ACTIVE_INFINITY and e.polarity == EpistemicPolarity.TRUE:
            for s in _subj(e):
                groups[(s, canon[e.edge_id])].append(e)
    seen: set[tuple[int, int]] = set()
    coopen: list[tuple[int, int]] = []
    for key, act in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rng = random.Random(f"{seed}:coopen:{key[1]}:{key[0].hex() if isinstance(key[0], bytes) else key[0]}")
        k = len(act)
        if k * (k - 1) // 2 <= 200:
            pairs = list(itertools.combinations(range(k), 2))
        else:
            pairs = list({tuple(sorted(rng.sample(range(k), 2))) for _ in range(200)})
        pairs = sorted(pairs)
        if len(pairs) > MAX_GROUP_PAIRS:
            pairs = sorted(rng.sample(pairs, MAX_GROUP_PAIRS))
        for i, j in pairs:
            a, b = act[i], act[j]
            if set(_obj(a)) == set(_obj(b)) or (a.edge_id, b.edge_id) in seen:
                continue
            if a.t_start == b.t_start:
                stats["coopen_same_turn_excluded"] += 1
                continue
            seen.add((a.edge_id, b.edge_id))
            coopen.append((a.edge_id, b.edge_id))
    return closed, coopen, stats


def allocate(avail: dict[str, int], n: int) -> dict[str, int]:
    """Water-filling quota across stores: an even share each, a short store's remainder goes to the others."""
    quota = {k: 0 for k in avail}
    left = n
    active = sorted(k for k, v in avail.items() if v > 0)
    while left > 0 and active:
        share, rem = divmod(left, len(active))
        for i, k in enumerate(active):
            take = min(share + (1 if i < rem else 0), avail[k] - quota[k])
            quota[k] += take
            left -= take
        active = [k for k in active if quota[k] < avail[k]]
    return quota


def _open_store(path: Path):
    from src.core.graph_store import SQLiteHyperGraphStore

    return SQLiteHyperGraphStore(path, delta_cache_path=":memory:")


def _store_id(root: Path, p: Path) -> str:
    return p.relative_to(root).with_suffix("").as_posix()


def _render(st_edges: dict[int, Any], nodes: dict, prov: dict, a_id: int, b_id: int) -> dict | None:
    from scripts.judge.build_jv_items import edge_triple

    ta = edge_triple(st_edges[a_id], nodes, prov)
    tb = edge_triple(st_edges[b_id], nodes, prov)
    if ta is None or tb is None or ta["triple"] == tb["triple"]:
        return None
    return {
        "earlier_triple": ta["triple"],
        "earlier_sentence": ta["sentence"],
        "later_triple": tb["triple"],
        "later_sentence": tb["sentence"],
    }


def sample_pairs(
    stores_dir: str | Path,
    label: str,
    n_closed: int = 100,
    n_coopen: int = 100,
    seed: int = 0,
) -> tuple[list[dict], dict[str, dict], dict[str, Any]]:
    """``(items, keys, counts)``: blind items (id + the four text fields), the key per id, pool / shortfall counts."""
    root = Path(stores_dir)
    paths = sorted(p for p in root.rglob("*.sqlite"))
    pools: dict[str, dict[str, list[tuple[int, int]]]] = {}
    spath: dict[str, Path] = {}
    closer_stats: dict[str, dict] = {}
    for p in paths:
        sid = _store_id(root, p)
        st = _open_store(p)
        try:
            closed, coopen, fstats = find_pairs(st.get_all_edges(), seed=seed)
        finally:
            st.close()
        spath[sid] = p
        closer_stats[sid] = fstats
        for kind, pairs in ((CLOSED, closed), (COOPEN, coopen)):
            random.Random(f"{seed}:{label}:{kind}:{sid}").shuffle(pairs)
        pools[sid] = {CLOSED: closed, COOPEN: coopen}

    picked: dict[str, list[tuple[str, tuple[int, int], dict]]] = {CLOSED: [], COOPEN: []}
    pos = {(sid, k): 0 for sid in pools for k in (CLOSED, COOPEN)}
    seen_text: set[str] = set()
    for kind, n in ((CLOSED, n_closed), (COOPEN, n_coopen)):
        need = n
        while need > 0:
            avail = {sid: len(pools[sid][kind]) - pos[(sid, kind)] for sid in pools}
            quota = allocate(avail, need)
            if not any(quota.values()):
                break
            for sid in sorted(pools):
                if quota[sid] <= 0:
                    continue
                st = _open_store(spath[sid])
                try:
                    edges = {e.edge_id: e for e in st.get_all_edges()}
                    nodes, prov = st.get_all_nodes(), st.get_all_provenance()
                finally:
                    st.close()
                got = 0
                lst = pools[sid][kind]
                while got < quota[sid] and pos[(sid, kind)] < len(lst):
                    pair = lst[pos[(sid, kind)]]
                    pos[(sid, kind)] += 1
                    item = _render(edges, nodes, prov, *pair)
                    if item is None:
                        continue
                    text = json.dumps(item, sort_keys=True)
                    if text in seen_text:
                        continue
                    seen_text.add(text)
                    picked[kind].append((sid, pair, item))
                    got += 1
                need -= got
    flash_pairs = {sid: st['flashback'] for sid, st in closer_stats.items()}
    rows = [(kind, sid, pair, item) for kind in (CLOSED, COOPEN) for sid, pair, item in picked[kind]]
    random.Random(f"{seed}:{label}:ids").shuffle(rows)
    items: list[dict] = []
    keys: dict[str, dict] = {}
    for i, (kind, sid, pair, item) in enumerate(rows):
        iid = f"{label}:{i:04d}"
        items.append({"id": iid, **item})
        keys[iid] = {"arm": label, "store": sid, "pair_type": kind, "earlier_edge": pair[0], "later_edge": pair[1],
                     "order": "earlier,later", "flashback": [pair[0], pair[1]] in flash_pairs.get(sid, [])}
    counts = {
        "label": label,
        "seed": seed,
        "closer_stats": closer_stats,
        "closer_totals": _closer_totals(closer_stats),
        "pool": {sid: {k: len(v) for k, v in d.items()} for sid, d in sorted(pools.items())},
        "sampled": {k: len(picked[k]) for k in picked},
        "requested": {CLOSED: n_closed, COOPEN: n_coopen},
        "sampled_per_store": {
            k: dict(sorted(_count(sid for sid, _, _ in picked[k]).items())) for k in picked
        },
    }
    return items, keys, counts


def _closer_totals(per_store: dict[str, dict]) -> dict[str, Any]:
    tot: dict[str, Any] = {"closed_total": 0, "closed_with_closer": 0, "closed_without_closer": 0, "ambiguous_closer": 0,
                           "coopen_same_turn_excluded": 0, "flashback": 0, "by_class": {}}
    for st in per_store.values():
        for k in ("closed_total", "closed_with_closer", "closed_without_closer", "ambiguous_closer",
                  "coopen_same_turn_excluded"):
            tot[k] += st[k]
        tot["flashback"] += len(st["flashback"])
        for cls, d in st["by_class"].items():
            t = tot["by_class"].setdefault(cls, {"total": 0, "with_closer": 0, "without_closer": 0})
            for k in t:
                t[k] += d[k]
    return tot


def _count(it: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in it:
        out[x] += 1
    return out


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_items(work: Path) -> list[dict]:
    items: list[dict] = []
    for p in sorted(work.glob("items_*.jsonl")):
        items += _read_jsonl(p)
    return items


def load_keys(work: Path) -> dict[str, dict]:
    keys: dict[str, dict] = {}
    for p in sorted(work.glob("keys_*.json")):
        keys.update(json.loads(p.read_text(encoding="utf-8")))
    return keys


# --------------------------------------------------------------------------------------------------------------
# LLM stage (Mem0-style pairwise decision)
# --------------------------------------------------------------------------------------------------------------


def llm_prompt(item: dict) -> str:
    return (
        f"Existing memory A: {json.dumps(item['earlier_triple'], ensure_ascii=False)}\n"
        f"Sentence of A: {item['earlier_sentence']}\n\n"
        f"New fact B: {json.dumps(item['later_triple'], ensure_ascii=False)}\n"
        f"Sentence of B: {item['later_sentence']}\n\n"
        'Answer with {"decision": "UPDATE"|"ADD"|"NONE"}.'
    )


def parse_decision(text: str) -> str | None:
    """The schema-valid decision of a model reply, else ``None`` (any other output is invalid)."""
    try:
        obj = json.loads(text.strip())
    except (ValueError, AttributeError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"decision"}:
        return None
    d = obj["decision"]
    return d if isinstance(d, str) and d in DECISIONS else None


async def run_llm(items: Sequence[dict], client: Any, model: str, concurrency: int = 4) -> list[dict]:
    """One decision per item (temperature 0, JSON schema). Invalid output / a failed call is kept as ``valid: False``."""
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict) -> dict:
        async with sem:
            try:
                res = await client.complete_chat(
                    prompt=llm_prompt(item),
                    system_prompt=LLM_SYSTEM,
                    model=model,
                    temperature=0.0,
                    max_tokens=64,
                    response_format=LLM_SCHEMA,
                )
                raw = getattr(res, "content", "") or ""
                err = None
            except Exception as exc:  # noqa: BLE001
                raw, err = "", f"{type(exc).__name__}: {exc}"
        dec = parse_decision(raw)
        row = {"id": item["id"], "model": model, "decision": dec, "valid": dec is not None, "raw": raw}
        if err:
            row["error"] = err
        return row

    return list(await asyncio.gather(*(one(it) for it in items)))


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


# --------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------


def bootstrap_ci(stat: Callable[[list[Any]], float | None], rows: Sequence[Any], seed: int = 0,
                 n_boot: int = N_BOOT, strata: Callable[[Any], Any] | None = None) -> tuple[float | None, float | None]:
    """95 % percentile bootstrap CI of ``stat`` over resampled rows (resamples with an undefined statistic are skipped).

    With ``strata`` each stratum (here: closed and co-open pairs) is resampled separately, keeping its size."""
    rng = random.Random(seed)
    if strata is None:
        parts = [list(rows)]
    else:
        by: dict[Any, list[Any]] = defaultdict(list)
        for r in rows:
            by[strata(r)].append(r)
        parts = [by[k] for k in sorted(by, key=str)]
    vals: list[float] = []
    for _ in range(n_boot if rows else 0):
        sample: list[Any] = []
        for part in parts:
            n = len(part)
            sample += [part[rng.randrange(n)] for _ in range(n)]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(round(0.975 * (len(vals) - 1)))]
    return lo, hi


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _arm_precision(rows: list[dict]) -> float | None:
    a = [r for r in rows if r["type"] == CLOSED]
    return _rate(sum(r["score"] == 2 for r in a), len(a))


def _missed_rate(rows: list[dict]) -> float | None:
    b = [r for r in rows if r["type"] == COOPEN]
    return _rate(sum(r["score"] == 2 for r in b), len(b))


def _llm_precision(rows: list[dict]) -> float | None:
    u = [r for r in rows if r["llm"] == "UPDATE"]
    return _rate(sum(r["score"] == 2 for r in u), len(u))


def _arm_recall(rows: list[dict]) -> float | None:
    """Share of the judge-2 pairs (B replaces A) that the arm closed (= the closed-type ones)."""
    j2 = [r for r in rows if r["score"] == 2]
    return _rate(sum(r["type"] == CLOSED for r in j2), len(j2))


def _llm_recall(rows: list[dict]) -> float | None:
    j2 = [r for r in rows if r["score"] == 2]
    return _rate(sum(r["llm"] == "UPDATE" for r in j2), len(j2))


def _delta(rows: list[dict]) -> float | None:
    a, p = _arm_precision(rows), _llm_precision(rows)
    return None if a is None or p is None else p - a  # LLM minus system


def _ci_dict(stat, rows, seed):
    lo, hi = bootstrap_ci(stat, rows, seed, strata=lambda r: r["type"])
    return {"value": stat(rows), "ci95": [lo, hi]}


def build_report(
    keys: dict[str, dict],
    judge: dict[str, int],
    llm: dict[str, dict[str, str | None]],
    jv: dict | None = None,
    seed: int = 0,
    closer_stats: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """``judge``: id -> score 0|1|2; ``llm``: model -> {id: decision or None (invalid)}; ``closer_stats``: arm -> the
    sampler's ``closer_totals`` (closed edges with / without a closer by class, ambiguous closers)."""
    arms = sorted({k["arm"] for k in keys.values()})
    out: dict[str, Any] = {"protocol": PROTOCOL, "gate": {"precision_min": GATE_PRECISION, "max_pp_below_llm": GATE_DELTA * 100},
                           "arms": {}, "warnings": []}
    out["judge_agreement"] = None
    if jv:
        r1 = (jv.get("agreement_flash_vs_hydrogen") or {}).get("pearson_r")
        r2 = (jv.get("self_agreement_flash") or {}).get("pearson_r")
        out["judge_agreement"] = {"r_flash_vs_hydrogen": r1, "r_flash_repeat": r2, "gate_r_ge_0_80": bool(jv.get("gate_r_ge_0_80"))}
    judge_ok = bool(jv and jv.get("gate_r_ge_0_80"))
    out["judge_reliable"] = judge_ok
    if not judge_ok:
        out["judge_note"] = (
            "judge agreement r >= 0.80 not shown (J-V missing or below the gate): the gate uses a 30-pair Opus spot "
            "check instead (E17); the numbers below are the Flash judge's and are provisional"
        )
    all_pass = True
    any_incomplete = False
    for arm in arms:
        arm_ids = sorted(i for i, k in keys.items() if k["arm"] == arm)
        ids = [i for i in arm_ids if i in judge]
        rows_base = [{"id": i, "type": keys[i]["pair_type"], "score": judge[i]} for i in ids]
        a_rows = [r for r in rows_base if r["type"] == CLOSED]
        b_rows = [r for r in rows_base if r["type"] == COOPEN]
        prec = _ci_dict(_arm_precision, rows_base, seed)
        entry: dict[str, Any] = {
            "n_closed": len(a_rows),
            "n_coopen": len(b_rows),
            "label_coverage": {"items": len(arm_ids), "labeled": len(ids), "missing": len(arm_ids) - len(ids)},
            "closer_search": (closer_stats or {}).get(arm),
            "closure_precision": {**prec, "n": len(a_rows)},
            "closure_recall_of_judge_2": _ci_dict(_arm_recall, rows_base, seed + 4),
            "missed_closure_rate": {**_ci_dict(_missed_rate, rows_base, seed + 1), "n": len(b_rows)},
            "unclear_share_closed": _rate(sum(r["score"] == 1 for r in a_rows), len(a_rows)),
            "llm": {},
        }
        if entry["label_coverage"]["missing"]:
            out["warnings"].append(f"{arm}: {entry['label_coverage']['missing']} of {len(arm_ids)} items have no judge label")
        gate_ok = prec["value"] is not None and prec["value"] + EPS >= GATE_PRECISION
        reasons = [] if gate_ok else [f"precision {prec['value']} < {GATE_PRECISION}"]
        incomplete = False
        for model, dec in sorted(llm.items()):
            rows = [{**r, "llm": dec.get(r["id"])} for r in rows_base if r["id"] in dec]
            n_missing_dec = sum(1 for r in rows_base if r["id"] not in dec)
            if n_missing_dec:
                out["warnings"].append(f"{arm} / {model}: {n_missing_dec} judged items have no LLM decision")
            n_invalid = sum(1 for r in rows if r["llm"] is None)
            closed_rows = [r for r in rows if r["type"] == CLOSED]
            coopen_rows = [r for r in rows if r["type"] == COOPEN]
            lp = _ci_dict(_llm_precision, rows, seed + 2)
            d = _ci_dict(_delta, rows, seed + 3)
            lo = d["ci95"][0]
            e = {
                "n": len(rows),
                "n_invalid": n_invalid,
                "n_without_decision": n_missing_dec,
                "n_update": sum(r["llm"] == "UPDATE" for r in rows),
                "closure_precision": {**lp, "n": sum(r["llm"] == "UPDATE" for r in rows)},
                "recall_of_judge_2": _ci_dict(_llm_recall, rows, seed + 5),
                "update_rate_on_closed": _rate(sum(r["llm"] == "UPDATE" for r in closed_rows), len(closed_rows)),
                "update_rate_on_coopen": _rate(sum(r["llm"] == "UPDATE" for r in coopen_rows), len(coopen_rows)),
                "agreement_with_judge": _rate(sum((r["llm"] == "UPDATE") == (r["score"] == 2) for r in rows), len(rows)),
                "delta_llm_minus_arm": d,
                "llm_clearly_better": bool(lo is not None and lo > 0),
            }
            if d["value"] is None:
                e["comparison"] = "no comparison"  # the LLM never answers UPDATE (or the arm has no closed pair)
                e["within_5pp"] = None
                incomplete = True
                reasons.append(f"{model}: no comparison (no UPDATE answers or no closed pairs)")
            else:
                ok = d["value"] <= GATE_DELTA + EPS
                e["comparison"] = "ok"
                e["within_5pp"] = bool(ok)
                if not ok:
                    gate_ok = False
                    reasons.append(f"{model}: LLM precision exceeds the arm's by more than 5 pp")
            entry["llm"][model] = e
        entry["gate_pass"] = bool(gate_ok) and not incomplete
        entry["gate_failures"] = reasons
        entry["gate_incomplete"] = incomplete
        base_verdict = "NO COMPARISON" if incomplete and gate_ok else ("PASS" if entry["gate_pass"] else "FAIL")
        entry["verdict"] = base_verdict if judge_ok else "PROVISIONAL (Opus 30-pair spot check required)"
        entry["verdict_if_judge_reliable"] = base_verdict
        any_incomplete |= incomplete
        all_pass &= entry["gate_pass"]
        out["arms"][arm] = entry
    out["gate_pass_all_arms"] = bool(all_pass) and bool(arms)
    out["verdict"] = (("PASS" if out["gate_pass_all_arms"] else ("NO COMPARISON" if any_incomplete else "FAIL"))
                      if judge_ok else "PROVISIONAL (Opus 30-pair spot check required)")
    out["if_gate_fails"] = "drop RB1 and re-check; if it still fails, drop I6 (induced relations -> APPEND_STATIC)"
    clearly = sorted({(a, m) for a, ent in out["arms"].items() for m, e in ent["llm"].items() if e["llm_clearly_better"]})
    out["llm_clearly_better"] = [list(x) for x in clearly]
    return out


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _fmt_ci(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{_fmt(d['value'])} [{_fmt(lo)}, {_fmt(hi)}]"


def render_md(rep: dict[str, Any]) -> str:
    L = ["# T5 / RB3 invalidation quality (E17)", ""]
    ja = rep.get("judge_agreement")
    if ja:
        L.append(f"Judge agreement (J-V closure_correctness): r(flash, hydrogen) = {ja['r_flash_vs_hydrogen']}, "
                 f"r(flash, repeat) = {ja['r_flash_repeat']}, gate r >= 0.80: {ja['gate_r_ge_0_80']}.")
    else:
        L.append("Judge agreement (J-V closure_correctness): not available.")
    if rep.get("judge_note"):
        L += ["", f"NOTE: {rep['judge_note']}."]
    for w in rep.get("warnings", []):
        L += ["", f"WARNING: {w}."]
    L += ["", f"Verdict: {rep['verdict']}", "",
          "Closure precision = share of closed pairs the judge scores 2 (B replaces A); missed-closure rate = share of "
          "co-open pairs scored 2; recall = share of all judge-2 pairs that side closes; 95 % bootstrap CI (closed and "
          "co-open pairs resampled separately). LLM precision = share of the pairs the LLM answers UPDATE that the "
          "judge scores 2 (invalid output counts as not UPDATE).", ""]
    L += ["| arm | n closed | closure precision | recall of judge-2 | n co-open | missed-closure rate | labeled / items | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, e in rep["arms"].items():
        cov = e["label_coverage"]
        L.append(f"| {arm} | {e['n_closed']} | {_fmt_ci(e['closure_precision'])} | {_fmt_ci(e['closure_recall_of_judge_2'])} | "
                 f"{e['n_coopen']} | {_fmt_ci(e['missed_closure_rate'])} | {cov['labeled']} / {cov['items']} | {e['verdict']} |")
    L += ["", "## Closer search (closed edges in the sampled stores)", ""]
    for arm, e in rep["arms"].items():
        cs = e.get("closer_search")
        if not cs:
            continue
        L.append(f"- {arm}: closed {cs['closed_total']}, with closer {cs['closed_with_closer']}, without "
                 f"{cs['closed_without_closer']}, ambiguous closer {cs['ambiguous_closer']}, flashback {cs['flashback']}, "
                 f"co-open same-turn excluded {cs['coopen_same_turn_excluded']}; by class: "
                 + ", ".join(f"{c} {d['with_closer']}/{d['total']}" for c, d in sorted(cs["by_class"].items())))
    L += ["", "## Local LLMs on the same pairs", "",
          "| arm | LLM | UPDATE (of n) | invalid | LLM precision | recall of judge-2 | LLM minus arm (pp) | within 5 pp | "
          "clearly better | UPDATE rate closed / co-open |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, e in rep["arms"].items():
        for m, x in e["llm"].items():
            dv = x["delta_llm_minus_arm"]
            lo, hi = dv["ci95"]
            dtxt = "no comparison" if dv["value"] is None else f"{100 * dv['value']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            within = "no comparison" if x["within_5pp"] is None else x["within_5pp"]
            L.append(f"| {arm} | {m} | {x['n_update']} of {x['n']} | {x['n_invalid']} | {_fmt_ci(x['closure_precision'])} | "
                     f"{_fmt_ci(x['recall_of_judge_2'])} | {dtxt} | {within} | {x['llm_clearly_better']} | "
                     f"{_fmt(x['update_rate_on_closed'])} / {_fmt(x['update_rate_on_coopen'])} |")
    L += ["", "Gate (precision >= 80 % and the arm at most 5 pp below each LLM): "
          + ", ".join(f"{a} {e['verdict_if_judge_reliable']}" for a, e in rep["arms"].items()) + "."]
    for arm, e in rep["arms"].items():
        if e["gate_failures"]:
            L.append(f"- {arm}: " + "; ".join(e["gate_failures"]))
    if not rep["gate_pass_all_arms"]:
        L.append(f"If the gate fails: {rep['if_gate_fails']}.")
    if rep["llm_clearly_better"]:
        L += ["", "A local LLM is clearly better (CI of LLM minus arm above 0) for: "
              + ", ".join(f"{a} / {m}" for a, m in rep["llm_clearly_better"]) + "; the paper says so."]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------


def _cmd_sample(a: argparse.Namespace) -> int:
    work = Path(a.work)
    items, keys, counts = sample_pairs(a.stores, a.label, a.n_closed, a.n_coopen, a.seed)
    _write_jsonl(work / f"items_{a.label}.jsonl", items)
    (work / f"keys_{a.label}.json").write_text(json.dumps(keys, indent=1), encoding="utf-8")
    (work / f"sample_{a.label}.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps({"label": a.label, "sampled": counts["sampled"], "requested": counts["requested"]}))
    return 0


def _cmd_judge(a: argparse.Namespace) -> int:
    from scripts.judge import harness as H

    work = Path(a.work)
    items = load_items(work)
    if not items:
        raise SystemExit(f"no items_*.jsonl in {work}; run `sample` first")
    out = Path(a.out) if a.out else work / "judge"
    if not (out / "meta.json").exists():
        H.prepare(items, PROTOCOL, out, per_call=a.per_call, seed=a.seed)
    if not list(out.glob("**/result*.json")) and not list(out.glob("**/raw*.json")):
        H.run(out, model=a.model, parallel=4)
    labels = H.parse(out)
    _write_jsonl(work / "judge_labels.jsonl", [{"id": r["id"], "score": r["score"]} for r in labels if "score" in r])
    print(f"{len(labels)} judge labels")
    return 0


def _cmd_llm(a: argparse.Namespace) -> int:
    from src.core.lmstudio_client import AsyncLMStudioClient

    work = Path(a.work)
    items = load_items(work)
    if not items:
        raise SystemExit(f"no items_*.jsonl in {work}; run `sample` first")

    async def go() -> list[dict]:
        client = AsyncLMStudioClient()
        try:
            if not await client.check_health():
                raise SystemExit("LM Studio is not reachable; load the model first (this script loads nothing)")
            wire = await client.resolve_loaded_identifier(a.model)
            rows = await run_llm(items, client, wire, concurrency=a.concurrency)
            for r in rows:
                r["model"] = a.model
            return rows
        finally:
            await client.aclose()

    rows = asyncio.run(go())
    _write_jsonl(work / f"llm_{_slug(a.model)}.jsonl", rows)
    print(json.dumps({"model": a.model, "n": len(rows), "invalid": sum(not r["valid"] for r in rows)}))
    return 0


def _cmd_report(a: argparse.Namespace) -> int:
    work = Path(a.work)
    keys = load_keys(work)
    jp = Path(a.judge_labels) if a.judge_labels else work / "judge_labels.jsonl"
    judge = {r["id"]: int(r["score"]) for r in _read_jsonl(jp)} if jp.exists() else {}
    llm: dict[str, dict] = {}
    for p in sorted(work.glob("llm_*.jsonl")):
        rows = _read_jsonl(p)
        if rows:
            llm[rows[0].get("model", p.stem[4:])] = {r["id"]: r["decision"] for r in rows}
    cstats: dict[str, dict] = {}
    for sp in sorted(work.glob("sample_*.json")):
        sj = json.loads(sp.read_text(encoding="utf-8"))
        cstats[sj["label"]] = sj.get("closer_totals")
    jv = json.loads(Path(a.jv_summary).read_text(encoding="utf-8")) if a.jv_summary else None
    rep = build_report(keys, judge, llm, jv, seed=a.seed, closer_stats=cstats)
    Path(a.out_json or work / "t5_invalidation.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = Path(a.out_md or work / "t5_invalidation.md")
    md.write_text(render_md(rep), encoding="utf-8")
    print(f"wrote {md}; gate_pass_all_arms={rep['gate_pass_all_arms']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "judge", "llm", "report"):
        p = sub.add_parser(name)
        p.add_argument("--work", default=DEFAULT_WORK)
        p.add_argument("--seed", type=int, default=0)
        if name == "sample":
            p.add_argument("--stores", required=True)
            p.add_argument("--label", default="arm")
            p.add_argument("--n-closed", type=int, default=100)
            p.add_argument("--n-coopen", type=int, default=100)
            p.set_defaults(fn=_cmd_sample)
        elif name == "judge":
            p.add_argument("--model", default=JUDGE_MODEL)
            p.add_argument("--out", default=None)
            p.add_argument("--per-call", type=int, default=8)
            p.set_defaults(fn=_cmd_judge)
        elif name == "llm":
            p.add_argument("--model", required=True, help="LM Studio model id (already loaded)")
            p.add_argument("--concurrency", type=int, default=4)
            p.set_defaults(fn=_cmd_llm)
        else:
            p.add_argument("--judge-labels", default=None)
            p.add_argument("--jv-summary", default=None)
            p.add_argument("--out-json", default=None)
            p.add_argument("--out-md", default=None)
            p.set_defaults(fn=_cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
