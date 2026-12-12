"""Official PlanBench task 1 (plan generation) suites scored with VAL (plan07 EXP-35).

Data: external/LLMs-Planning/plan-bench/prompts/<domain>/task_1_plan_generation.json
(one-shot official prompts). Metric: VAL plan validity, using the repo's own
text->plan parser (utils/text_to_pddl.py::text_to_plan_blocksworld) and the
Windows validate.exe shipped in planner_tools/VAL/bin/validate/.

The repo's ``utils`` package cannot be imported (needs openai key + tarski), so
text_to_pddl.py is loaded by file path (unmodified; it only needs numpy).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.core.paths import external_path, resolve_repo_rel
from src.evaluation.benchmarks import BenchmarkSample
from src.verification.strips_domain import split_plan_actions

REPO_ROOT = Path(__file__).resolve().parents[3]
LLMP = external_path("LLMs-Planning")
PB = LLMP / "plan-bench"
VAL_EXE = LLMP / "planner_tools" / "VAL" / "bin" / "validate" / "validate.exe"

DOMAINS = {
    "blocksworld": {
        "suite": "planbench_blocksworld_t1",
        "config": "blocksworld.yaml",
        "domain_pddl": "instances/blocksworld/generated_domain.pddl",
        "problem_tmpl": "instances/blocksworld/generated_basic/instance-{}.pddl",
    },
    "mystery_blocksworld": {
        "suite": "planbench_mystery_blocksworld_t1",
        "config": "mystery_blocksworld.yaml",
        "domain_pddl": "instances/blocksworld/mystery/generated_domain.pddl",
        "problem_tmpl": "instances/blocksworld/mystery/generated_basic/instance-{}.pddl",
    },
}

QUERY = (
    "Write the plan for the last [STATEMENT] above: the actions separated by a semicolon and a space, worded "
    "exactly like the example plan, ending where the example ends."
)


def llmp_commit() -> str:
    r = subprocess.run(["git", "-C", str(LLMP), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


@lru_cache(maxsize=None)
def _config(domain: str) -> dict[str, Any]:
    with open(PB / "configs" / DOMAINS[domain]["config"], encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _official_parser():
    spec = importlib.util.spec_from_file_location("llmp_text_to_pddl", PB / "utils" / "text_to_pddl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.text_to_plan_blocksworld


class _Vars:
    def __init__(self, n: int) -> None:
        self._n = n

    def vars(self) -> list[int]:
        return list(range(self._n))


class _Action:
    def __init__(self, n: int) -> None:
        self.parameters = _Vars(n)


@lru_cache(maxsize=None)
def _action_set(domain: str) -> dict[str, _Action]:
    """Action name -> stub exposing parameters.vars() (arity), from the domain PDDL."""
    text = (PB / DOMAINS[domain]["domain_pddl"]).read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"\(:action\s+(\S+)\s+:parameters\s*\(([^)]*)\)", text):
        out[m.group(1)] = _Action(len(m.group(2).split()))
    return out


def plan_to_text(domain: str, pddl_plan: str) -> str:
    """Render a repo plan like '(unstack yellow orange)' in the official prompt wording."""
    cfg = _config(domain)
    names = cfg["encoded_objects"]
    lines = []
    for ln in pddl_plan.strip().splitlines():
        parts = ln.strip().strip("()").split()
        act, args = parts[0], parts[1:]
        # blocksworld repo GT uses colour words ("yellow"); mystery GT uses letters.
        objs = [names.get(a, f"{a} block" if domain == "blocksworld" else f"object {a}") for a in args]
        lines.append(cfg["actions"][act].format(*objs))
    return "\n".join(lines)


def build_samples(domain: str, n: int = 125) -> list[BenchmarkSample]:
    spec = DOMAINS[domain]
    data = json.loads((PB / "prompts" / domain / "task_1_plan_generation.json").read_text(encoding="utf-8"))
    insts = sorted(data["instances"], key=lambda x: int(x["instance_id"]))[:n]
    commit = llmp_commit()
    out = []
    for inst in insts:
        iid = int(inst["instance_id"])
        out.append(
            BenchmarkSample(
                suite=spec["suite"],
                sample_id=f"{spec['suite']}_{iid}",
                context_text=inst["query"],
                query=QUERY,
                ground_truth=plan_to_text(domain, inst["ground_truth_plan"]),
                hop_count=len(inst["ground_truth_plan"].strip().splitlines()),
                hf_dataset_id="external/LLMs-Planning",
                hf_split="task_1_plan_generation",
                question_type="plan_generation",
                metadata={
                    "domain": domain,
                    "instance_id": iid,
                    "example_instance_ids": inst.get("example_instance_ids", []),
                    "pddl_problem_path": "external/LLMs-Planning/plan-bench/" + spec["problem_tmpl"].format(iid),
                    "pddl_domain_path": "external/LLMs-Planning/plan-bench/" + spec["domain_pddl"],
                    "ground_truth_plan_raw": inst["ground_truth_plan"],
                    "commit": commit,
                    "official_metric": "VAL plan validity",
                    "prompt_split": "full official one-shot prompt in context_text; query is a fixed instruction",
                },
            )
        )
    return out


def val_available() -> bool:
    return os.name == "nt" and VAL_EXE.exists()


def _run_val(domain_pddl: Path, problem_pddl: Path, plan_pddl: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "plan.txt"
        pf.write_text(plan_pddl, encoding="utf-8")
        r = subprocess.run(
            [str(VAL_EXE), str(domain_pddl), str(problem_pddl), str(pf)], capture_output=True, text=True, timeout=60
        )
    out = r.stdout
    if "Problem in domain" in out:
        raise RuntimeError("VAL: Problem in domain")
    return "Plan valid" in out  # same criterion as utils.validate_plan


def score_planbench(prediction_text: str, sample: BenchmarkSample) -> bool:
    """True iff VAL accepts the plan parsed from prediction_text (official metric)."""
    md = sample.metadata
    domain = md["domain"]
    # answer format: actions separated by "; " (newlines accepted too) -> one action per line for the official parser
    prediction_text = "\n".join(split_plan_actions(prediction_text))
    with tempfile.TemporaryDirectory() as td:
        try:
            plan, _ = _official_parser()(
                prediction_text, _action_set(domain), str(Path(td) / "llm_plan"), _config(domain)
            )
        except Exception:
            return False  # extraction failure counts as incorrect, as in response_evaluation.py
    if not plan.strip():
        return False
    return _run_val(resolve_repo_rel(md["pddl_domain_path"]), resolve_repo_rel(md["pddl_problem_path"]), plan)
