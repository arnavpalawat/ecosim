#!/usr/bin/env python3
"""Write the rung-0 go/no-go report (micro-phase 4.5). Spec: docs/report.md. No model calls.

    python3 ecosim_report.py                       # reads the default result paths, writes results/rung0-report.md
    python3 ecosim_report.py --test1 results/test1/report.json --test2 results/test2/report.json \\
        --checker results/test2/checker-steps.json --out results/rung0-report.md

Any result set may be missing: the overall line is then INCOMPLETE. Inconsistent inputs are refused (exit 2, nothing
written). Exit 0 whenever a report was written, whatever its verdict.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ecosim.evaluation import report as R
from ecosim.infrastructure.spend import default_ledger_path

ROOT = Path(__file__).resolve().parent


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--test1", default=str(ROOT / "results" / "test1" / "report.json"),
                   help="Test 1's score file (ecosim_replay.py score --out results/test1/report.md writes it)")
    p.add_argument("--test1-sidecars", default=None,
                   help="directory with Test 1's local run sidecars <model>-full.meta.json (default: next to --test1)")
    p.add_argument("--test2", default=str(ROOT / "results" / "test2" / "report.json"), help="Test 2's report.json")
    p.add_argument("--checker", nargs="*", default=None,
                   help="checker report(s); default: every results/test2/checker-*.json")
    p.add_argument("--ledger", default=None, help="the spend ledger (default: the main checkout's)")
    p.add_argument("--prereg", default=str(ROOT / "docs" / "PREREGISTRATION.md"))
    p.add_argument("--frozen-prompt", default=str(ROOT / "docs" / "frozen_prompt.json"),
                   help="the prompt freeze record, checked against both tests' prompt commit when it exists")
    p.add_argument("--out", default=str(ROOT / "results" / "rung0-report.md"))
    a = p.parse_args(argv)
    checker = a.checker if a.checker is not None else sorted(
        str(x) for x in (ROOT / "results" / "test2").glob("checker-*.json"))
    try:
        rep = R.build_report(test1_path=a.test1, test2_path=a.test2, checker_paths=checker,
                             ledger_path=a.ledger or default_ledger_path(), prereg_path=a.prereg,
                             frozen_prompt_path=a.frozen_prompt, test1_sidecar_dir=a.test1_sidecars)
    except R.ReportRefused as e:
        print(f"REFUSED, nothing written: {e}", file=sys.stderr)
        return 2
    md, js = R.write_report(rep, a.out)
    print(f"Overall: {rep['overall']} (decision-table row {rep['next']['row']})")
    for x in rep["incomplete_reasons"]:
        print(f"  incomplete: {x}")
    print(f"wrote {md}\n      {js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
