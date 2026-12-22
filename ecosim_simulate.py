#!/usr/bin/env python3
"""Run simulated shoppers on a store and write one session record per line (micro-phase 2.5).

    ECOSIM_LLM_BASE_URL=... ECOSIM_LLM_MODEL=... ECOSIM_LLM_API_KEY=... \\
    python ecosim_simulate.py --store tamsin-hollow --n 10 --seed 0 --out results/smoke.jsonl --allocation reserve

With ``--edit FILE`` the sessions run on the edited page (version "B", baseline ids computed against the unedited
store); without it they run on the baseline (version "A"). Uses ``run_session`` directly with a semaphore; the crowd
runner (3.1) is a separate module. The API key is never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from ecosim.infrastructure.llm_client import Client, Config, LLMError
from ecosim.infrastructure.spend import BudgetExceeded, Meter, Prices
from ecosim.policy.llm_policy import SessionConfig, run_session
from ecosim.profile.profile_sampler import sample
from ecosim.simulation import orchestrator as orch
from ecosim.simulation.episode_logger import append_jsonl, read_jsonl
from ecosim.world import variants
from ecosim.world.browser import Browser
from ecosim.world.store import load_goals, load_store


def _git_short() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _load_goals(store, override: str | None):
    """The goals for the sampler: ``--goals FILE`` if given, else the store's goals.json, else None (the sampler's
    default, said out loud)."""
    if override:
        with tempfile.TemporaryDirectory() as d:   # validate with the store's own loader (it reads <root>/goals.json)
            shutil.copy(override, Path(d) / "goals.json")
            goals = load_goals(SimpleNamespace(root=Path(d)))
        print(f"goals: {len(goals)} from {override}")
        return goals
    if not (store.root / "goals.json").exists():
        print(f"no goals.json for store {store.slug!r}: using the sampler's default goals")
        return None
    goals = load_goals(store)
    print(f"goals: {len(goals)} from {store.root / 'goals.json'}")
    return goals


def summarize(records: list[dict], seconds: float) -> str:
    n = len(records)
    ends = Counter(r["outcome"]["end"] for r in records)
    steps = sum(len(r["steps"]) for r in records)
    first = sum(1 for r in records if r["outcome"]["first_step"])
    atc = sum(1 for r in records if r["outcome"]["add_to_cart"])
    pt = sum(r["usage"]["prompt_tokens"] for r in records)
    ct = sum(r["usage"]["cached_tokens"] for r in records)
    co = sum(r["usage"]["completion_tokens"] for r in records)
    pr = Prices.from_env()
    usd = (max(pt - ct, 0) * pr.prompt_per_m + ct * pr.cached_per_m + co * pr.completion_per_m) / 1e6
    return "\n".join([
        f"sessions: {n}   steps: {steps}   steps/session: {steps / n:.1f}" if n else "sessions: 0",
        "endings: " + ", ".join(f"{k}={v}" for k, v in sorted(ends.items())),
        f"first purchase-intent step: {first}/{n}   add to cart: {atc}/{n}",
        f"tokens: prompt {pt}  completion {co}  cached share {ct / pt:.1%}" if pt else "tokens: 0",
        f"dollars (token prices): ${usd:.4f}   per step: ${usd / steps:.5f}   per session: ${usd / n:.4f}"
        if steps else "dollars: $0",
        f"seconds: {seconds:.1f}",
    ])


async def main_async(a) -> int:
    cfg_llm = Config.from_env()  # raises LLMConfigError without printing the key
    llm = Client(cfg_llm)
    meter = Meter()
    store = load_store(a.store)
    edit = variants.load_edit(a.edit) if a.edit else None
    version = "B" if edit else "A"
    crowd_id = f"crowd-{Path(a.out).stem}"
    goals = _load_goals(store, a.goals)
    personas = sample(a.n, a.seed, goals=goals)
    prompt_commit = _git_short()
    out = Path(a.out)
    print("SMOKE TEST: not a pre-registered run (no baseline reuse, no circuit breaker); see the module docstring.")
    orch.check_prompt_commit(prompt_commit, allow_dirty=a.allow_dirty)
    existing = {}
    if out.exists() and out.stat().st_size:
        if not a.resume:
            print(f"refusing to append to existing {out}; pass --resume to continue it, or choose a new --out")
            return 2
        existing = {r["session_id"]: r for r in read_jsonl(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    failures: list[str] = []
    t0 = time.monotonic()
    srv_a = variants.apply(store, None)
    srv_b = variants.apply(store, edit) if edit else None
    executor = orch.llm_executor(a.concurrency)
    stack = ExitStack()
    clock = stack.enter_context(meter.gpu_clock(a.allocation, a.gpu_usd_per_second))
    try:
        async with Browser() as browser:
            changed = await orch.compute_changed_ids(store, edit, srv_a, srv_b, browser) if edit else None
            sem = asyncio.Semaphore(a.concurrency)
            stop = asyncio.Event()

            async def one(i, persona):
                async with sem:
                    if stop.is_set():
                        return
                    cfg = SessionConfig(store=store, crowd_id=crowd_id, page_version=version, edit=edit,
                                        changed=changed, seed=orch.pair_seed(store.slug, i, a.seed),
                                        model=cfg_llm.model, prompt_commit=prompt_commit, allocation=a.allocation)
                    sid = orch.session_id(crowd_id, persona.persona_id, version)
                    if sid in existing:
                        orch.check_resume({sid: existing[sid]}, {sid: {
                            "edit": edit.name if edit else None, "model": cfg.model,
                            "prompt_commit": prompt_commit, "seed": cfg.seed, "variant": cfg.variant}}, out)
                        return
                    try:
                        rec = await run_session(browser, llm, persona, cfg, base_url=(srv_b or srv_a).url, meter=meter,
                                                executor=executor)
                    except BudgetExceeded as e:
                        stop.set()
                        failures.append(f"budget: {e}")
                        return
                    except (LLMError, Exception) as e:  # one bad session must not sink the run
                        failures.append(f"session {i}: {type(e).__name__}: {str(e)[:200]}")
                        return
                    append_jsonl(out, rec)
                    records.append(rec)

            await asyncio.gather(*(one(i, p) for i, p in enumerate(personas)))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        srv_a.close()
        if srv_b:
            srv_b.close()
        stack.close()
    print(summarize(records, time.monotonic() - t0))
    print(f"charged to {a.allocation} (GPU time): ${clock.usd:.4f} for {clock.seconds:.1f} s")
    for f in failures:
        print("FAILED " + f)
    print(f"wrote {len(records)} records to {out}")
    return 1 if failures else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--store", required=True)
    p.add_argument("--edit", default=None, help="edit file; omit for the baseline")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--allocation", default="test2")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--goals", default=None, help="goals file (same format as the store's goals.json)")
    p.add_argument("--resume", action="store_true", help="append to an existing --out, skipping finished sessions")
    p.add_argument("--allow-dirty", action="store_true", help="skip the prompt_commit / clean prompt files check")
    p.add_argument("--gpu-usd-per-second", type=float, default=None)
    a = p.parse_args(argv)
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
