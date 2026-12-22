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
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from ecosim.infrastructure.llm_client import Client, Config, LLMError
from ecosim.infrastructure.spend import BudgetExceeded, Meter, Prices
from ecosim.policy.llm_policy import SessionConfig, run_session
from ecosim.profile.profile_sampler import sample
from ecosim.simulation.episode_logger import append_jsonl
from ecosim.world import variants
from ecosim.world.browser import Browser
from ecosim.world.page_reader import read
from ecosim.world.store import load_store


def _git_short() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


async def compute_changed(browser, store, edit, srv_a, srv_b):
    """Union of ``changed_ids`` over every store page the edit applies to."""
    els, secs, anchors = set(), set(), set()
    pages = [p for p in variants._store_pages(store) if variants.edit_applies(edit, p)]
    for path in pages:
        obs = []
        for srv in (srv_a, srv_b):
            page = await browser.open_page(srv.page_url(path))
            try:
                obs.append(await read(page))
            finally:
                await page.close()
        ch = variants.changed_ids(*obs)
        els |= ch.elements
        secs |= ch.sections
        anchors |= ch.anchors
    return variants.ChangedIds(frozenset(els), frozenset(secs), frozenset(anchors))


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
    personas = sample(a.n, a.seed)
    prompt_commit = _git_short()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    failures: list[str] = []
    t0 = time.monotonic()
    srv_a = variants.apply(store, None)
    srv_b = variants.apply(store, edit) if edit else None
    try:
        async with Browser() as browser:
            changed = await compute_changed(browser, store, edit, srv_a, srv_b) if edit else None
            sem = asyncio.Semaphore(a.concurrency)
            stop = asyncio.Event()

            async def one(i, persona):
                async with sem:
                    if stop.is_set():
                        return
                    cfg = SessionConfig(store=store, crowd_id=crowd_id, page_version=version, edit=edit,
                                        changed=changed, seed=a.seed + i, model=cfg_llm.model,
                                        prompt_commit=prompt_commit, allocation=a.allocation)
                    try:
                        rec = await run_session(browser, llm, persona, cfg, base_url=(srv_b or srv_a).url, meter=meter)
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
        srv_a.close()
        if srv_b:
            srv_b.close()
    print(summarize(records, time.monotonic() - t0))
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
    a = p.parse_args(argv)
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
