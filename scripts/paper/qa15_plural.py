"""Review fix B2 (2026-12-09): BABILong qa15 test accuracy per arm under the official metric and under a lenient
variant that also accepts the plural of the gold animal ("wolves" for "wolf"). Writes raw.p1b_diag_qa15_plural
into output/v9_runs/paper_claims.json (run after paper1b_diagnostics, which rewrites raw.p1b_diag).

    python -m scripts.paper.qa15_plural
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper.paper1b_diagnostics import CLAIMS, TEST_SYN, _load_traces  # noqa: E402

PLURAL = {"wolf": "wolves", "mouse": "mice", "sheep": "sheep", "cat": "cats"}


def main() -> None:
    out = {}
    for arm, run in TEST_SYN.items():
        rows = [r for r in _load_traces(run) if r["suite"] == "babilong_qa15"]
        off = sum(1 for r in rows if (r.get("score") or 0) >= 0.5)
        len_ = 0
        for r in rows:
            gt = str(r["ground_truth"][0] if isinstance(r["ground_truth"], list) else r["ground_truth"]).lower()
            pred = str(r.get("prediction") or "").lower().split(".")[0]
            ok = (r.get("score") or 0) >= 0.5 or re.search(r"\b" + re.escape(PLURAL.get(gt, gt + "s")) + r"\b", pred)
            len_ += bool(ok)
        out[arm] = {"n": len(rows), "official_k": off, "lenient_k": len_}
        print(arm, out[arm])
    data = json.loads(CLAIMS.read_text(encoding="utf-8"))
    data["raw"]["p1b_diag_qa15_plural"] = out
    CLAIMS.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
