"""Check that output/v9_runs/paper_claims.json is rebuilt exactly from the run records in this repository.

    python scripts/paper/check_claims_export.py

``scripts/plan09/export_paper_claims.py`` rebuilds every block of the claims file from the report JSONs under
``output/`` (raw, pct, facts, derived, _meta with a sha256 per source). The Paper 1b post-hoc analyses then add
``raw.p1b_*`` blocks (decomp_2x2.py, store_reader_split.py, paper1b_diagnostics.py, qa15_plural.py, judge_kappa.py),
which need the per-item traces and are therefore not rebuilt here. This script rebuilds the export into a temporary
file and compares it with the file on disk, ignoring only those ``raw.p1b_*`` blocks. Exit 0 when equal.

(Added for the public code release; not part of the original pipeline.)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLAIMS = ROOT / "output" / "v9_runs" / "paper_claims.json"


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "paper_claims_rebuilt.json"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "plan09" / "export_paper_claims.py"),
                            "--repo", str(ROOT), "--out", str(out)], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            return 1
        rebuilt = json.loads(out.read_text(encoding="utf-8"))
    disk = json.loads(CLAIMS.read_text(encoding="utf-8"))
    p1b = sorted(k for k in disk.get("raw", {}) if k.startswith("p1b_"))
    for k in p1b:
        disk["raw"].pop(k)
    if disk != rebuilt:
        diffs = [f"{top}.{k}" for top in sorted(set(disk) | set(rebuilt)) if isinstance(disk.get(top), dict)
                 for k in sorted(set(disk.get(top, {})) | set(rebuilt.get(top, {})))
                 if disk.get(top, {}).get(k) != rebuilt.get(top, {}).get(k)]
        print("check_claims_export: DIFFERS in", ", ".join(diffs) or "top-level keys")
        return 1
    print(f"check_claims_export: OK (rebuilt from run records; {len(p1b)} post-hoc raw.p1b_* blocks not rebuilt: "
          + ", ".join(p1b) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
