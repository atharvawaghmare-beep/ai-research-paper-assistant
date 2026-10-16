"""The 18 original chat cases under the owner's rule of 2026-10-16 (option A):
the 8B model's answers vary between runs, so the suite runs 3 times and a case
counts as passing when it passes in at least 2 of the 3 runs. The suite passes
when every case does. Each run is the unchanged eval/run_eval.py (fresh
answers); its reports are kept.

    python eval/regression_majority.py --label "classifier v2" [--runs 3] [--base-url ...]

Writes eval/results/<date>_regression_<label>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api/v1")
    args = parser.parse_args()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    reports = []
    for n in range(1, args.runs + 1):
        report_path = EVAL / "report.json"
        before = report_path.stat().st_mtime if report_path.exists() else None
        proc = subprocess.run([sys.executable, str(EVAL / "run_eval.py"), "--base-url", args.base_url], cwd=EVAL.parent, capture_output=True, text=True, env=env)
        if not report_path.exists() or report_path.stat().st_mtime == before:
            print(f"run {n}: no report written\n{(proc.stderr or proc.stdout)[-800:]}", file=sys.stderr)
            return 2
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reports.append(report)
        print(f"run {n}: {report['passed']}/{report['total_cases']}" + "".join(f"  FAIL {c['id']}" for c in report["cases"] if not c["passed"]), flush=True)

    ids = [c["id"] for c in reports[0]["cases"]]
    need = args.runs // 2 + 1
    cases = []
    for case_id in ids:
        outcomes = [next(c for c in r["cases"] if c["id"] == case_id)["passed"] for r in reports]
        cases.append({"id": case_id, "passes": sum(outcomes), "runs": args.runs, "passed": sum(outcomes) >= need})
    result = {
        "label": args.label,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "rule": f"a case passes when it passes in at least {need} of {args.runs} runs (owner's option A, 2026-10-16)",
        "runs": [{"passed": r["passed"], "total": r["total_cases"], "failed": [c["id"] for c in r["cases"] if not c["passed"]]} for r in reports],
        "cases": cases,
        "passed_cases": sum(c["passed"] for c in cases),
        "total_cases": len(cases),
        "suite_passed": all(c["passed"] for c in cases),
    }
    RESULTS.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.label.lower()).strip("-")
    out = RESULTS / f"{time.strftime('%Y-%m-%d')}_regression_{slug}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['passed_cases']}/{result['total_cases']} cases pass ({result['rule']}); suite passed: {result['suite_passed']} -> {out.name}")
    return 0 if result["suite_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
