from __future__ import annotations

import json
import sys
from pathlib import Path


THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parents[3]))
sys.path.insert(0, str(THIS.parents[2]))

from TransGTR_adapted.tools.phase2_minimal_smoke import run_static_checks  # noqa: E402


if __name__ == "__main__":
    report = run_static_checks()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 2)

