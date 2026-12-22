#!/usr/bin/env python3
"""Run the pre-registered Test 2 on the mock store (micro-phases 4.2-4.4). Runbook: docs/test2.md.

    python ecosim_test2.py plan                      # stages, worst-case pairs, calls and dollars; no model calls
    ECOSIM_LLM_BASE_URL=... ECOSIM_LLM_MODEL=... ECOSIM_LLM_API_KEY=... \\
    python ecosim_test2.py run --model <model> --prompt-commit <hash>

``run`` refuses to start unless ``tools/freeze_prompt.py verify`` passes against ``docs/frozen_prompt.json``. With no
freeze record it runs only with ``--dev``: a development run, labelled in the run log and the report, whose report
never says the go criteria pass. ``--dev`` does not excuse a drifted prompt when the record exists.
Resumable: a re-run continues where it stopped and never re-runs a finished stage. ``--stages`` runs a subset of
baseline,4a,4b,4c,report (earlier stages must already be finished); every invocation writes the report.
The sizes (``--n-baseline`` and the pair counts) default to the pre-registered ones; ``run`` refuses anything smaller
unless ``--dev``, where the minimums scale with the sizes given and the report says so. The API key is read from the environment by the
model client and is never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from ecosim.evaluation import test2


def _cfg(a, model: str = "unset", prompt_commit: str = "unset") -> test2.Test2Config:
    return test2.Test2Config(model=model, prompt_commit=prompt_commit, out_dir=a.out_dir, concurrency=getattr(a, "concurrency", 32),
                             steps_per_session=a.steps, usd_per_step=a.usd_per_step, dev=getattr(a, "dev", False),
                             **{k: getattr(a, k) for k in test2.REGISTERED_SIZES})


def cmd_plan(a) -> int:
    remaining = a.remaining
    if remaining is None:
        try:
            from ecosim.infrastructure.spend import Meter, default_ledger_path
            if default_ledger_path().exists():
                remaining = Meter().totals()[test2.ALLOCATION]["remaining"]
        except Exception:
            remaining = None
    print(test2.plan_test2(_cfg(a), remaining=remaining).render())
    return 0


def cmd_run(a) -> int:
    from ecosim.infrastructure.llm_client import Client, Config
    from ecosim.infrastructure.spend import Meter
    from ecosim.world.store import load_store

    if a.concurrency < 16:
        print(f"WARNING: --concurrency {a.concurrency} is below 16. Cost per step rises several-fold below 16 calls "
              "in flight (pre-registration A2); the run will exceed its projection.", file=sys.stderr)
    llm_cfg = Config.from_env()                # raises without printing the key
    if a.model and a.model != llm_cfg.model:
        print(f"refusing to run: --model {a.model!r} differs from ECOSIM_LLM_MODEL {llm_cfg.model!r}; the report "
              "would record the wrong model", file=sys.stderr)
        return 2
    cfg = _cfg(a, llm_cfg.model, a.prompt_commit)
    meter = Meter()
    store = load_store(test2.STORE_SLUG)
    backend = test2.LiveBackend(store, Client(llm_cfg), model=cfg.model, prompt_commit=cfg.prompt_commit, meter=meter,
                                concurrency=a.concurrency)
    only = [s.strip() for s in a.stages.split(",")] if a.stages else None
    try:
        out = asyncio.run(test2.run_test2(cfg, backend, meter=meter, only=only))
    except test2.Test2Error as e:
        print(f"refusing to run: {e}", file=sys.stderr)
        return 2
    print(f"\nstatus: {out.status}\n{out.message}")
    if out.report_md:
        print(f"report: {out.report_md}\n        {out.report_json}")
    return 0 if out.status in ("complete", "partial") else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", default="results/test2")
        sp.add_argument("--steps", type=int, default=test2.DEFAULT_STEPS,
                        help="steps per session for the projection (replace with the measured figure)")
        sp.add_argument("--usd-per-step", type=float, default=test2.PLANNING_USD_PER_STEP)
        for k, v in test2.REGISTERED_SIZES.items():
            sp.add_argument("--" + k.replace("_", "-"), type=int, default=v,
                            help=f"pre-registered: {v}" + ("; run refuses less unless --dev" if name == "run" else ""))
        if name == "plan":
            sp.add_argument("--remaining", type=float, default=None, help="dollars left in the test2 allocation")
            sp.set_defaults(fn=cmd_plan)
        else:
            sp.add_argument("--model", default=None, help="must equal ECOSIM_LLM_MODEL; recorded in the report")
            sp.add_argument("--prompt-commit", required=True, help="the frozen prompt's commit hash")
            sp.add_argument("--concurrency", type=int, default=32)
            sp.add_argument("--stages", default=None, help="comma list from baseline,4a,4b,4c,report")
            sp.add_argument("--dev", action="store_true",
                            help="allow a run with no docs/frozen_prompt.json (labelled dev; its report is never a GO)")
            sp.set_defaults(fn=cmd_run)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
