#!/usr/bin/env python3
"""Compare a store page with one or more edited versions of it on a simulated crowd. Guide: docs/compare.md.

    ECOSIM_LLM_BASE_URL=... ECOSIM_LLM_MODEL=... ECOSIM_LLM_API_KEY=... \\
    python3 ecosim_compare.py --store stores/tamsin-hollow --edit my.edit.js --out results/compare/my-edit/ \\
        --max-usd 4.00 --noise-check

One run checks everything before spending, runs the baseline crowd, then each edit on the same simulated shoppers,
then (with --noise-check) the unedited page again, and writes report.md and report.json into --out. Running the same
command again continues where it stopped; a finished stage is never run again. The result is about SIMULATED shoppers
on a local store copy: a hypothesis to test with real traffic, not a prediction.

The command never deploys or stops the model server. It checks that the endpoint answers and prints the stop command
at the end and on any failure; --print-serve-commands prints the deploy, warm-up and stop commands and exits.
The API key is read from the environment by the model client and is never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from ecosim.evaluation import compare


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--store", help="a local store directory, e.g. stores/tamsin-hollow (never a URL)")
    p.add_argument("--edit", action="append", default=[], metavar="FILE", help="an edit file (*.edit.js); repeatable")
    p.add_argument("--out", help="output directory, e.g. results/compare/<name>/ (also what a re-run continues)")
    p.add_argument("--max-usd", type=float, help="the most GPU dollars this output directory may spend, in total")
    p.add_argument("--pairs", type=int, default=300, help="simulated shoppers in the baseline crowd (default 300)")
    p.add_argument("--seed", type=int, default=0, help="persona sample and session seed (default 0)")
    p.add_argument("--entry", default="/index.html", help="the page every shopper starts on")
    p.add_argument("--noise-check", action="store_true",
                   help="also run the unedited page again with other seeds (recommended: it measures the crowd's noise)")
    p.add_argument("--noise-pairs", type=int, default=100, help="shoppers in the noise check (default 100)")
    p.add_argument("--allocation", default=compare.ADHOC,
                   help=f"spend-ledger allocation to charge (default {compare.ADHOC!r}: outside the pre-registered "
                        "budget, capped by --max-usd)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--model", default=None, help="must equal ECOSIM_LLM_MODEL (default: that variable)")
    p.add_argument("--dev", action="store_true",
                   help="allow a run with no docs/frozen_prompt.json (labelled DEV in the log and the report)")
    p.add_argument("--print-serve-commands", action="store_true",
                   help="print the deploy, warm-up and stop commands for the model (docs/serving.md) and exit")
    a = p.parse_args(argv)
    model = a.model or os.environ.get("ECOSIM_LLM_MODEL")
    if a.print_serve_commands:
        print(compare.serve_commands(model or sorted(compare.SERVING)[0]))
        return 0
    missing = [f for f, v in (("--store", a.store), ("--edit", a.edit), ("--out", a.out), ("--max-usd", a.max_usd))
               if not v]
    if missing:
        p.error("required: " + ", ".join(missing))
    if a.concurrency < 16:
        print(f"WARNING: --concurrency {a.concurrency} is below 16. GPU cost per step rises several-fold below 16 "
              "calls in flight; the run will cost more than its plan.", file=sys.stderr)
    cfg = compare.CompareConfig(store=a.store, edits=tuple(a.edit), out_dir=a.out, max_usd=a.max_usd, pairs=a.pairs,
                                seed=a.seed, entry=a.entry, noise_check=a.noise_check, noise_pairs=a.noise_pairs,
                                allocation=a.allocation, concurrency=a.concurrency, model=a.model or "unset",
                                dev=a.dev)
    stop = ("\nThe model server is NOT stopped by this command. If you are done, stop it and confirm:\n"
            + compare.stop_command(model))
    try:
        meter = compare.run_meter(cfg)
    except compare.CompareError as e:
        print(f"refusing to run: {e}", file=sys.stderr)
        return 2
    try:
        out = asyncio.run(compare.run_compare(cfg, compare.LiveBackend(cfg, meter=meter), meter=meter))
    except BaseException as e:
        print(f"\nFAILED: {type(e).__name__}: {str(e)[:300]}\nRun the same command again to continue.{stop}",
              file=sys.stderr)
        raise
    if out.status == "refused":
        print(f"refusing to run: {out.message}{stop}", file=sys.stderr)
        return 2
    print(f"\nstatus: {out.status}\n{out.message}\nreport: {out.report_md}\n        {out.report_json}{stop}")
    return 0 if out.status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
