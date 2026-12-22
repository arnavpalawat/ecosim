"""The session loop (micro-phase 2.5): one simulated shopper shops the store from entry to an ending.
Contract: docs/session.md section 1.

    stable_hash(*parts) -> int                                  process-independent hash, used for per-step seeds
    SessionConfig                                               everything one session needs besides browser/LLM/persona
    await run_session(browser, llm, persona, cfg, *, base_url, meter=None, resume_from=None, executor=None) -> dict

One step: read the page, build the messages, ask the model (in a worker thread: the client is synchronous), parse,
execute, log. A session ends when the shopper leaves, reaches the store's checkout page, takes ``max_steps`` actions,
or the model/executor fails twice in a row on one step (``end="error"``). ``BudgetExceeded`` is never caught.
``executor`` (a ``ThreadPoolExecutor``) is where the blocking model calls run; ``None`` is the loop's default pool,
which is too small for 16+ calls in flight, so the crowd runners pass their own.

The checkout page is ``store.facts["pages"]["checkout"]`` (the facts schema marks it explicitly). The check is made
on the page the shopper is on, before each step and after each action, so a session that starts or is resumed on
the checkout page ends at once.

``run_session`` never writes files; it returns the finished record (``docs/logs.md``) and always closes the page.
"""

from __future__ import annotations

import asyncio
import functools
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from ecosim.cognition.mental_state import MentalState, StepOutputError
from ecosim.cognition.prompts import HistoryItem, SeenTracker, build_messages, parse_step, step_schema
from ecosim.config.action_config import IllegalAction, StaleObservation
from ecosim.infrastructure.llm_client import LLMDeadlineError, LLMOutputError, Usage, stable_hash
from ecosim.infrastructure.spend import Prices
from ecosim.simulation.episode_logger import SessionLog
from ecosim.world import variants
from ecosim.world.page_reader import read
from ecosim.world.store import Store
from ecosim.world.transitions import can_go_back, execute

__all__ = ["SessionConfig", "run_session", "guard_schema", "stable_hash"]

# Failures of one step that are retried once with a fresh read of the page.
_RETRYABLE = (StepOutputError, LLMOutputError, LLMDeadlineError, IllegalAction, StaleObservation)
_ATTEMPTS = 2


@dataclass(frozen=True)
class SessionConfig:
    store: Store                 # ecosim.world.store.Store
    crowd_id: str
    page_version: str            # "A" or "B"
    edit: "variants.Edit | None"  # ecosim.world.variants edit, None for the baseline
    changed: "variants.ChangedIds | None"  # from variants.changed_ids(A, B); None on version A
    seed: int
    model: str
    prompt_commit: str
    entry_path: str = "/index.html"
    variant: str = "full"        # or "no_persona"
    max_steps: int = 20
    max_tokens: int = 700
    temperature: float = 0.7
    allocation: str = "test2"    # budget-meter allocation to charge


def _key(path_or_url: str) -> str:
    """A page's identity: its path, with a trailing slash meaning ``index.html``."""
    p = urlsplit(path_or_url).path or "/"
    return p + "index.html" if p.endswith("/") else p


def _usage_dict(u) -> dict:
    return {"prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
            "completion_tokens": u.completion_tokens}


def _add_usage(a: dict, u) -> dict:
    return {k: a[k] + v for k, v in _usage_dict(u).items()}


def guard_schema(schema: dict, obs, seen, history) -> dict:
    """Loop guard on the step schema (dev run 2, results/dev/shopper-memory.md). Returns a narrowed copy.

    A "view-only run" is the unbroken tail of ``history`` made of ``scroll_to`` and ``read`` steps that did not
    navigate. The guard removes, from what the model may choose:
    - ``scroll_to`` to a section with nothing to act on that the shopper has already looked at (``seen``);
    - ``scroll_to`` to any section already scrolled to in the current view-only run;
    - ``read`` straight after ``read``.
    Everything else (click, select, quantity, search, back, leave) is untouched, and so is every first look.
    """
    run = []
    for h in reversed(list(history or [])):
        if h.navigated or h.action.type not in ("scroll_to", "read"):
            break
        run.append(h.action)
    blocked = {a.target for a in run if a.type == "scroll_to"}
    looked = seen.seen_ids(obs.url) if seen is not None else frozenset()
    blocked |= {s.id for s in obs.sections if s.id in looked and not s.element_ids}
    just_read = bool(run) and run[0].type == "read"
    branches = []
    for b in schema["properties"]["action"]["oneOf"]:
        kind = b["properties"]["type"]["const"]
        if kind == "read" and just_read:
            continue
        if kind == "scroll_to":
            left = [t for t in b["properties"]["target"]["enum"] if t not in blocked]
            if not left:
                continue
            b = {**b, "properties": {**b["properties"], "target": {"type": "string", "enum": left}}}
        branches.append(b)
    return {**schema, "properties": {**schema["properties"], "action": {"oneOf": branches}}}


async def run_session(browser, llm, persona, cfg: SessionConfig, *, base_url: str, meter=None, resume_from=None,
                      executor=None) -> dict:
    checkout = _key(cfg.store.facts["pages"]["checkout"])
    prices = meter.prices if meter is not None else Prices.from_env()
    spent = Usage()  # this session's own model usage, for the dollar figure
    persona_dict = persona.to_dict() if persona is not None else None
    loop = asyncio.get_running_loop()

    if resume_from is None:
        page = await browser.open_page(base_url.rstrip("/") + "/" + cfg.entry_path.lstrip("/"))
        forked, copied, history, state = None, None, [], None
        seen = SeenTracker()
    else:
        page = resume_from["replay"].page  # ours to close from here on
        copied = resume_from["steps"]
        forked = {"session_id": resume_from["session_id"], "step": len(copied)}
        history, state = list(resume_from["history"]), resume_from["state"]
        # What the shopper had in view in the replayed prefix (filled by the forker); none known -> a fresh tracker.
        seen = resume_from.get("seen") or SeenTracker()

    try:
        log = SessionLog.start(
            crowd_id=cfg.crowd_id, store=cfg.store.slug, page_version=cfg.page_version,
            edit=cfg.edit.name if cfg.edit is not None else None, entry_path=cfg.entry_path, seed=cfg.seed,
            model=cfg.model, prompt_commit=cfg.prompt_commit, variant=cfg.variant, persona=persona_dict,
            forked_from=forked, steps=copied)

        def finish(end: str) -> dict:
            return log.finish(end, usd=round(prices.cost(spent), 8))

        while True:
            if _key(page.raw.url) == checkout:
                return finish("checkout")
            if len(log) >= cfg.max_steps:
                return finish("step_cap")
            step_index = len(log)
            usage = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
            http_calls = 0   # what the step's ``attempts`` means: HTTP calls that were billed (or attempted)
            latency_ms = 0.0
            failure = None
            for attempt in range(1, _ATTEMPTS + 1):
                step_seed = stable_hash(cfg.seed, step_index, attempt)  # a retry is not a repeat of the same request
                obs = await read(page)  # fresh read on every attempt
                back = await can_go_back(page)
                seen.observe(obs)  # idempotent: a retry's fresh read adds nothing new
                messages = build_messages(obs, persona, history, state, variant=cfg.variant, seen=seen)
                schema = guard_schema(step_schema(obs, can_go_back=back), obs, seen, history)
                t0 = time.monotonic()
                try:
                    http_calls += 1
                    out, u = await loop.run_in_executor(executor, functools.partial(
                        llm.complete, messages, schema, max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                        seed=step_seed, meter=meter, allocation=cfg.allocation))
                    http_calls += max(u.attempts, 1) - 1
                    usage = _add_usage(usage, u)
                    spent = spent + u
                    new_state, action = parse_step(out)
                    result = await execute(page, action, obs, store=cfg.store)
                    failure = None
                    break
                except _RETRYABLE as e:
                    failure = f"{type(e).__name__}: {e}"
                    eu = getattr(e, "usage", None)  # a failed call was still billed
                    if eu is not None:
                        usage = _add_usage(usage, eu)
                        spent = spent + eu
                        http_calls += max(eu.attempts, 1) - 1
                finally:
                    latency_ms += (time.monotonic() - t0) * 1000
            path = urlsplit(obs.url).path
            page_hash = variants.page_hash(cfg.store, cfg.edit, path)
            if failure is not None:
                log.add_failed_step(obs=obs, page_hash=page_hash, error=failure, usage=usage,
                                    latency_ms=round(latency_ms), attempts=http_calls,
                                    exposed=cfg.changed is not None and variants.exposed(obs, cfg.changed))
                return finish("error")
            exposed = cfg.changed is not None and variants.exposed(obs, cfg.changed)
            info = result.info
            log.add_step(obs=obs, state=new_state, action=action, info=info, page_hash=page_hash, exposed=exposed,
                         usage=usage, latency_ms=round(latency_ms), attempts=http_calls)
            history.append(HistoryItem(action, info.target_role, info.target_name, info.navigated,
                                       result.obs.title if info.navigated else None))
            state = new_state
            if result.done:
                return finish("leave")
    finally:
        await page.close()
