"""Baseline reuse (micro-phase 3.2; spec: docs/session.md section 3, docs/PREREGISTRATION.md section 4 and A3).

    await record_baseline(store, personas, llm=..., crowd_id=..., out_path=..., model=..., prompt_commit=...)
    await compare_edit(store, edit, baseline_path, llm=..., out_path=..., model=..., prompt_commit=...)

One crowd runs the UNEDITED page once (``record_baseline``); every edit then re-runs shoppers only from the step at
which the edit first reaches their eyes (``compare_edit``). A shopper who never sees the change keeps the baseline
record (relabelled as version B, no model calls). Each B record's first steps are therefore the baseline's own steps,
which is exactly what a from-scratch B session with the same seed does, as long as the model is a function of
(messages, seed). The equivalence test checks that with a deterministic scripted model.

Cache identity (``<baseline>.meta.json``, written by ``record_baseline``): store slug + a fingerprint of every page
of the store + the entry page's ``page_hash`` + model + prompt commit + seed + the session settings. ``compare_edit``
raises ``BaselineMismatch`` when any of them differs from what it is asked to run now. It never reuses silently.
``record_baseline(extra_meta={...})`` adds the caller's own fields to that file (Test 2: the goals file's hash and the
persona seed). They are part of what a RESUME of the recording must match; ``compare_edit`` does not read them.

First exposure on B is found by REPLAYING the baseline's actions on version B (browser only, no model) and reading
the page before each action. Per baseline session, replay stops at the first step where either
  * ``variants.exposed(obs_B, changed)`` is true (a changed element or section is in view), or
  * the reader text differs from the baseline's (``obs_hash``) although nothing changed is flagged in view; the
    model would be given different input, so the baseline step cannot be reused. This is counted separately
    (``changed_unflagged``) and should be 0 for an edit whose ``changed_ids`` is complete.
If the baseline's action at that step is not legal on B's page, the step is counted as ``diverged`` (the edit removed
or renamed what the shopper used); otherwise ``exposed``. Either way the shopper is forked there: the replay page,
already standing at step k, is handed to ``run_session(resume_from=...)`` with the first k baseline steps copied.
If an action fails while being replayed (the page refused it after it started), the page is rebuilt with
``fork.resume`` for the clean prefix, and the failing step is the fork point.

Baseline error steps, and baseline sessions that ended in an error (ONE rule; pre-registration A4 and A6):
  * A baseline session that ENDED in an error (``outcome.end == "error"``) is excluded from every edit's pairs. It
    is never replayed, forked or re-run, it has no B record (``baseline_errors``), and it counts toward A4's 5%
    cutoff of every comparison that would have used it (A6).
  * A baseline session that only logged an error on a STEP (the executor refused an action, e.g. a blocked click,
    and the shopper went on) is an ordinary session and stays in the pairs. Its error step is REPLAYED like any
    other step: when B's page refuses the action too, and the page the shopper sees next is the baseline's (the
    usual ``obs_hash`` check at the next step), the step matched and nothing is re-run. So an edit that changes
    nothing a shopper sees (a relabel-only edit) makes ZERO model calls, error steps or not. Only when the error
    does not reproduce (B's page accepted the action, or the next page differs with nothing changed in view) is
    the shopper forked at that step and re-run from there, counted as ``baseline_error_steps``: a re-run the edit
    did not cause. A re-run after a difference the edit DID cause is ``exposed`` or ``diverged`` as usual.

"Never exposed" is verified at the END too: after the last action is replayed, B's final page must agree with the
baseline's (the checkout page iff the baseline ended at checkout, and the last action navigated iff it did in the
baseline). If not, the shopper is forked at the last step (``diverged``), not relabelled.

``compare_edit(n_pairs=n)`` takes the first n baseline personas in their SAMPLED order (the ``persona_ids`` list in
the identity file; persona-id order for an older file), never file order: the file is written in completion order,
so its first n records are the n fastest finishers, which over-represents early leavers.

Budget, failures, resume and run checks are those of ``orchestrator.run_crowd`` (GPU clock, circuit breaker,
dedicated model-call pool, ``ResumeMismatch``, model / prompt_commit checks).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ecosim.cognition.mental_state import MentalState
from ecosim.cognition.prompts import HistoryItem, SeenTracker
from ecosim.config.action_config import LEAVE, Action, IllegalAction, StaleObservation, validate
from ecosim.infrastructure.spend import BudgetExceeded, Prices
from ecosim.profile.profile_sampler import Persona
from ecosim.simulation import orchestrator as _orch
from ecosim.world import variants as _variants
from ecosim.world.fork import ReplayDiverged, ReplayResult, resume
from ecosim.world.page_reader import read
from ecosim.world.transitions import can_go_back, execute

__all__ = ["BaselineMismatch", "record_baseline", "compare_edit", "identity", "meta_path", "CompareSummary"]

META_SUFFIX = ".meta.json"
SESSION_KEYS = ("entry_path", "max_steps", "max_tokens", "temperature")
_DEFAULT_SESSION = {"entry_path": "/index.html", "max_steps": 20, "max_tokens": 700, "temperature": 0.7}
OWN_META_KEYS = ("store", "store_fingerprint", "entry_page_hash", "model", "prompt_commit", "seed", "variant",
                 "session", "crowd_id", "persona_ids")   # what record_baseline itself writes: identity() + two


class BaselineMismatch(RuntimeError):
    """The baseline was recorded under a different store version, model, prompt, seed or settings."""


def meta_path(baseline_path) -> Path:
    p = Path(baseline_path)
    return p.with_name(p.name + META_SUFFIX)


def _fingerprint(store) -> str:
    h = hashlib.sha256()
    for path in _variants._store_pages(store):
        h.update(path.encode() + b"\0" + _variants.page_hash(store, None, path).encode() + b"\0")
    return "sha256:" + h.hexdigest()


def identity(store, *, model: str, prompt_commit: str, seed: int, variant: str = "full",
             session_kwargs: dict | None = None) -> dict:
    """What a baseline is valid for. Two baselines are interchangeable iff their identities are equal."""
    sk = {**_DEFAULT_SESSION, **(session_kwargs or {})}
    unknown = set(sk) - set(SESSION_KEYS)
    if unknown:
        raise ValueError(f"session settings not part of a baseline's identity: {sorted(unknown)}")
    return {"store": store.slug, "store_fingerprint": _fingerprint(store),
            "entry_page_hash": _variants.page_hash(store, None, sk["entry_path"]),
            "model": model, "prompt_commit": prompt_commit, "seed": seed, "variant": variant,
            "session": {k: sk[k] for k in SESSION_KEYS}}


def _read_meta(path) -> dict:
    mp = meta_path(path)
    try:
        return json.loads(mp.read_text())
    except FileNotFoundError:
        raise BaselineMismatch(f"{path} has no {mp.name}: it was not written by record_baseline") from None


def _check(want: dict, have: dict, what: str) -> None:
    diffs = [f"{k}: baseline has {have.get(k)!r}, now {want[k]!r}" for k in want if have.get(k) != want[k]]
    if diffs:
        raise BaselineMismatch(f"{what} cannot be reused: " + "; ".join(diffs))


# ---------------------------------------------------------------- recording

async def record_baseline(store, personas, *, llm, crowd_id: str, out_path, model: str, prompt_commit: str,
                          seed: int = 0, variant: str = "full", session_kwargs: dict | None = None,
                          extra_meta: dict | None = None, **crowd_kwargs):
    """Run every persona on the unedited page (version "A" only) and keep the records plus the identity file.

    Re-running with the same arguments resumes (``run_crowd`` skips finished sessions). Re-running with a different
    identity on the same file raises ``BaselineMismatch``. Returns the ``CrowdResult``.

    ``extra_meta``: the caller's own JSON fields, written into the identity file next to the identity. A key that
    ``record_baseline`` writes itself (``OWN_META_KEYS``) is a ``ValueError``. On resume the file's extra fields
    must equal ``extra_meta`` exactly (a changed, added or dropped field raises ``BaselineMismatch``).
    """
    extra = json.loads(json.dumps(extra_meta or {}))        # as it will read back from the file (and JSON-only)
    clash = sorted(set(extra) & set(OWN_META_KEYS))
    if clash:
        raise ValueError(f"extra_meta may not set the baseline's own fields: {clash}")
    _orch.check_run_args(llm, model, prompt_commit, crowd_kwargs.get("allow_dirty", False))
    ident = identity(store, model=model, prompt_commit=prompt_commit, seed=seed, variant=variant,
                     session_kwargs=session_kwargs)
    persona_ids = [p.persona_id for p in personas]
    mp = meta_path(out_path)
    if mp.exists():
        old = json.loads(mp.read_text())
        _check(ident, old, f"baseline {out_path}")
        if old.get("crowd_id") != crowd_id:
            raise BaselineMismatch(f"baseline {out_path} is crowd {old.get('crowd_id')!r}, asked for {crowd_id!r}")
        if old.get("persona_ids") is not None and old["persona_ids"] != persona_ids:
            raise BaselineMismatch(f"baseline {out_path} was recorded for a different persona list or order")
        old_extra = {k: v for k, v in old.items() if k not in OWN_META_KEYS}
        diffs = [f"{k}: baseline has {old_extra.get(k, '<missing>')!r}, now {extra.get(k, '<missing>')!r}"
                 for k in sorted(set(old_extra) | set(extra)) if k not in old_extra or k not in extra
                 or old_extra[k] != extra[k]]
        if diffs:
            raise BaselineMismatch(f"baseline {out_path} cannot be resumed, its extra identity fields differ: "
                                   + "; ".join(diffs))
    else:
        if Path(out_path).exists() and Path(out_path).stat().st_size:
            raise BaselineMismatch(f"{out_path} already has records but no identity file")
        mp.write_text(json.dumps({**ident, "crowd_id": crowd_id, "persona_ids": persona_ids, **extra},
                                 indent=2, sort_keys=True) + "\n")
    return await _orch.run_crowd(store, {"A": None}, personas, llm=llm, crowd_id=crowd_id, out_path=out_path,
                                 model=model, prompt_commit=prompt_commit, seed=seed, variant=variant,
                                 session_kwargs=dict(ident["session"]), **crowd_kwargs)


# ---------------------------------------------------------------- comparing

@dataclass
class CompareSummary:
    edit: str
    baseline_sessions: int = 0
    never_exposed: int = 0           # baseline record relabelled, no model call
    exposed: int = 0                 # forked at first exposure
    diverged: int = 0                # forked where the shopper's action no longer exists on B
    changed_unflagged: int = 0       # forked where the reader text differs but nothing changed was flagged in view
    baseline_error_steps: int = 0    # forked at a baseline error step that did not reproduce on B (see module doc)
    baseline_errors: list = field(default_factory=list)   # session ids excluded: the baseline ENDED in error (A6)
    skipped: list = field(default_factory=list)           # B session ids already in out_path
    failed: list = field(default_factory=list)
    failed_by_version: dict = field(default_factory=dict)  # {"B": n}: failed sessions incl. records that ended error
    stopped: str | None = None                            # None | "budget" | "failures"
    dropped_usd: float = 0.0         # token-priced usage of attempts that raised (included in usd_spent)
    gpu_seconds: float = 0.0         # GPU clock seconds charged to the allocation
    gpu_usd: float = 0.0
    calls_made: int = 0              # model calls this run made (forked sessions only)
    calls_full_rerun: int = 0        # calls the baseline sessions made = what re-running B from scratch costs
    usd_spent: float = 0.0
    usd_full_rerun: float = 0.0
    wall_seconds: float = 0.0
    fork_steps: list = field(default_factory=list)        # the fork step of every forked session

    @property
    def forked(self) -> int:
        return self.exposed + self.diverged + self.changed_unflagged + self.baseline_error_steps

    @property
    def calls_saved(self) -> int:
        return self.calls_full_rerun - self.calls_made

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d.update(forked=self.forked, calls_saved=self.calls_saved)
        return d


@dataclass
class _Fork:
    step: int
    kind: str                        # "exposed" | "diverged" | "changed_unflagged" | "baseline_error_steps"
    replay: ReplayResult
    history: list
    seen: SeenTracker | None = None


def _ckey(path_or_url: str) -> str:
    """A page's identity for the checkout test: its path, a trailing slash meaning ``index.html``."""
    p = urlsplit(path_or_url).path or "/"
    return p + "index.html" if p.endswith("/") else p


def _path(url: str) -> str:
    return urlsplit(url).path or "/"


def _history_item(action: Action, info, result) -> HistoryItem:
    return HistoryItem(action, info.target_role, info.target_name, info.navigated,
                       result.obs.title if info.navigated else None)


async def find_fork(browser, base_url: str, store, edit, changed, rec: dict, entry_path: str) -> _Fork | None:
    """Replay ``rec``'s actions on version B. ``None``: the shopper never sees a difference (matched to the end)."""
    steps = rec["steps"]
    start = base_url.rstrip("/") + "/" + entry_path.lstrip("/")
    page = await browser.open_page(start)
    try:
        infos, history, hashes, viewed = [], [], [], []
        seen = SeenTracker()   # what the shopper had in view on the matched prefix (not the fork-point page)

        async def rebuilt(i: int, kind: str) -> _Fork:
            """A clean page standing at step i (the current one refused or half-did an action), forked there. The
            clean replay cannot pass a step whose error it would have to reproduce (``fork.resume`` refuses any
            error), so if the prefix holds a replayed baseline error step the fork moves back to that step."""
            nonlocal page, seen
            await page.close()
            page = None
            j = next((n for n, x in enumerate(steps[:i]) if x.get("error")), None)
            if j is not None:
                i, kind, seen = j, "baseline_error_steps", SeenTracker()
                for o in viewed[:j]:
                    seen.observe(o)
            r = await resume(browser, start, [Action.from_dict(x["action"]) for x in steps[:i]], store=store)
            return _Fork(i, kind, r, history[:i], seen)

        after_error = False    # the previous step was a baseline error step, replayed
        for i, s in enumerate(steps):
            obs = await read(page)
            flagged = _variants.exposed(obs, changed)
            if flagged or obs.obs_hash != s["obs_hash"]:
                if after_error and not flagged:
                    # the error step did not leave B's page as it left the baseline's, and nothing the edit changed
                    # is in view: the error was not reproducible. Re-run from that step, not counted against the edit
                    return await rebuilt(i - 1, "baseline_error_steps")
                act = Action.from_dict(s["action"])
                try:
                    validate(act, obs, can_go_back=await can_go_back(page))
                    legal = True
                except (IllegalAction, StaleObservation):
                    legal = False
                kind = "diverged" if not legal else "exposed" if flagged else "changed_unflagged"
                hashes.append(obs.obs_hash)
                return _Fork(i, kind, ReplayResult(page=page, obs=obs, steps=infos, hashes=hashes), history, seen)
            hashes.append(obs.obs_hash)
            seen.observe(obs)                               # this page matched the baseline: the shopper saw it
            viewed.append(obs)
            act = Action.from_dict(s["action"])
            if act.type == LEAVE:
                break                                       # the last step: the shopper leaves, nothing to execute
            was_error = bool(s.get("error"))
            try:
                res = await execute(page, act, obs, store=store)
                if bool(res.info.error) != was_error:
                    raise ReplayDiverged(i, act, res.info.error or "the action worked; the baseline logged an error")
            except (IllegalAction, StaleObservation, ReplayDiverged):
                # the page refused (or half-did) the action, or did not repeat the baseline's own error: rebuild a
                # clean page at step i and fork there. An error step that does not reproduce is not the edit's doing
                return await rebuilt(i, "baseline_error_steps" if was_error else "diverged")
            after_error = was_error                         # the baseline's own executor error, reproduced on B
            infos.append(res.info)
            history.append(_history_item(act, res.info, res))
        # "never exposed" must hold at the end too: the page after the last action must be where the baseline ended
        if steps and Action.from_dict(steps[-1]["action"]).type != LEAVE:
            at_checkout = _ckey(page.raw.url) == _ckey(store.facts["pages"]["checkout"])
            if at_checkout != (rec["outcome"]["end"] == "checkout") or bool(infos[-1].navigated) != bool(
                    steps[-1]["navigated"]):
                return await rebuilt(len(steps) - 1, "diverged")
        await page.close()
        return None
    except BaseException:
        if page is not None:
            await page.close()
        raise


def _b_steps(store, edit, steps: list[dict], cache: dict) -> list[dict]:
    """The baseline's steps as version B took them: same content, ``page_hash`` of the B page."""
    out = []
    for s in steps:
        s = copy.deepcopy(s)
        p = _path(s["url"])
        if p not in cache:
            cache[p] = _variants.page_hash(store, edit, p)
        s["page_hash"] = cache[p]
        out.append(s)
    return out


def _relabel(store, edit, rec: dict, crowd_id: str, steps: list[dict]) -> dict:
    """A never-exposed shopper's B record: the baseline's steps, forked at the end (no step of its own)."""
    from ecosim.simulation.episode_logger import SessionLog
    log = SessionLog.start(crowd_id=crowd_id, store=rec["store"], page_version="B", edit=edit.name,
                           entry_path=rec["entry_path"], seed=rec["seed"], model=rec["model"],
                           prompt_commit=rec["prompt_commit"], variant=rec["variant"], persona=rec["persona"],
                           forked_from={"session_id": rec["session_id"], "step": len(steps)}, steps=steps)
    return log.finish(rec["outcome"]["end"], usd=0.0)


def _sampled_order(meta: dict, recs: list[dict]) -> list[dict]:
    """The baseline records in the personas' sampled order (never file order, which is completion order)."""
    ids = meta.get("persona_ids")
    if ids is None:                              # an older identity file: persona ids sort in sampled order
        return sorted(recs, key=lambda r: r["persona"]["persona_id"])
    pos = {pid: i for i, pid in enumerate(ids)}
    unknown = [r["session_id"] for r in recs if r["persona"]["persona_id"] not in pos]
    if unknown:
        raise BaselineMismatch(f"records of personas not in the baseline's persona list: {unknown[:3]}")
    return sorted(recs, key=lambda r: pos[r["persona"]["persona_id"]])


async def compare_edit(store, edit, baseline_path, *, llm, out_path, model: str, prompt_commit: str,
                       n_pairs: int | None = None, crowd_id: str | None = None, concurrency: int = 32, meter=None,
                       allocation: str = "test2", apply_fn=None, changed_fn=None, browser_factory=None,
                       run_session=None, gpu_usd_per_second: float | None = None, allow_dirty: bool = False,
                       max_failed: int | None = 10) -> CompareSummary:
    """B records for ``edit`` from a recorded baseline: never-exposed shoppers keep their baseline outcome, the rest
    are re-run from first exposure. ``n_pairs`` takes the first n baseline personas in sampled order (see the module
    docstring). Records are appended to ``out_path`` as they finish; sessions already there are skipped (resume),
    and refused (``ResumeMismatch``) if made under other settings."""
    log = _orch._logger()
    _orch.check_run_args(llm, model, prompt_commit, allow_dirty)
    meta = _read_meta(baseline_path)
    _check(identity(store, model=model, prompt_commit=prompt_commit, seed=meta.get("seed"),
                    variant=meta.get("variant", "full"), session_kwargs=meta.get("session")),
           meta, f"baseline {baseline_path}")
    entry_path = meta["session"]["entry_path"]
    recs = [r for r in log.read_jsonl(baseline_path) if r["page_version"] == "A"]
    for r in recs:
        if (r["store"], r["model"], r["prompt_commit"], r["crowd_id"]) != (
                meta["store"], meta["model"], meta["prompt_commit"], meta["crowd_id"]):
            raise BaselineMismatch(f"record {r['session_id']} was not made under the baseline's identity")
    _orch.by_session_id(recs, baseline_path)                 # two baseline sessions with one id: refused
    recs = _sampled_order(meta, recs)
    if n_pairs is not None:
        recs = recs[:n_pairs]
    crowd_id = crowd_id or meta["crowd_id"]
    summ = CompareSummary(edit=edit.name, baseline_sessions=len(recs))
    run_session = run_session or _orch._default_run_session()
    apply_fn = apply_fn or _variants.apply
    changed_fn = changed_fn or _orch.compute_changed_ids
    browser_factory = browser_factory or _orch._default_browser_factory
    prices = meter.prices if meter is not None else Prices.from_env()
    breaker = _orch.FailureBreaker(max_failed)
    t0 = time.monotonic()

    existing = {}
    try:
        existing = _orch.by_session_id(log.read_jsonl(out_path), out_path)
    except FileNotFoundError:
        pass
    _orch.check_resume(existing, {
        f"{crowd_id}/{r['persona']['persona_id']}/B": {
            "edit": edit.name, "model": r["model"], "prompt_commit": r["prompt_commit"], "seed": r["seed"],
            "variant": r["variant"]} for r in recs}, out_path)
    done = set(existing)
    todo = deque()
    for r in recs:
        sid = f"{crowd_id}/{r['persona']['persona_id']}/B"
        if r["outcome"]["end"] == "error":
            summ.baseline_errors.append(r["session_id"])     # not forked, not counted in the full re-run
        elif sid in done:
            summ.skipped.append(sid)
        else:
            todo.append((r, sid))
            summ.calls_full_rerun += r["usage"]["calls"]
            summ.usd_full_rerun += r["usage"]["usd"]
    if not todo:
        summ.wall_seconds = time.monotonic() - t0
        return summ

    SessionConfig = _orch._session_config_cls()
    cache: dict = {}
    stop = asyncio.Event()
    servers = {}
    executor = _orch.llm_executor(concurrency)
    stack = ExitStack()
    clock = stack.enter_context(_orch.gpu_clock(meter, allocation, gpu_usd_per_second))

    def halt(reason: str) -> None:
        stop.set()
        summ.stopped = summ.stopped or reason

    def fail() -> None:
        breaker.fail("B")
        summ.failed_by_version = dict(breaker.by_version)
        if breaker.tripped:
            halt("failures")

    try:
        async with browser_factory() as browser:
            servers["B"] = await asyncio.to_thread(apply_fn, store, edit)
            servers["A"] = await asyncio.to_thread(apply_fn, store, None)
            changed = await changed_fn(store, edit, servers["A"], servers["B"], browser)
            url = servers["B"].url

            async def one(rec, sid, probe):
                persona = Persona.from_dict(rec["persona"])
                fork = await find_fork(browser, url, store, edit, changed, rec, entry_path)
                if fork is None:
                    steps = _b_steps(store, edit, rec["steps"], cache)
                    out = _relabel(store, edit, rec, crowd_id, steps)
                    kind = "never"
                else:
                    try:
                        k = fork.step
                        steps = _b_steps(store, edit, rec["steps"][:k], cache)
                        state = MentalState.from_dict(rec["steps"][k - 1]["state"]) if k else None
                        cfg = SessionConfig(store=store, crowd_id=crowd_id, page_version="B", edit=edit,
                                            changed=changed, seed=rec["seed"], model=model,
                                            prompt_commit=prompt_commit, allocation=allocation,
                                            variant=rec["variant"], **meta["session"])
                        resume_from = {"replay": fork.replay, "steps": steps, "session_id": rec["session_id"],
                                       "history": fork.history, "state": state, "seen": fork.seen}
                    except BaseException:
                        await fork.replay.page.close()   # run_session would have closed it; it never started
                        raise
                    out = await run_session(browser, probe, persona, cfg, base_url=url, meter=meter,
                                            resume_from=resume_from, executor=executor)
                    kind = fork.kind
                log.append_jsonl(out_path, out)
                return kind, (fork.step if fork else None), out

            async def worker():
                while todo and not stop.is_set():
                    rec, sid = todo.popleft()
                    breaker.start()
                    last = None
                    for attempt in (1, 2):
                        probe = _orch.SessionLLM(llm)
                        try:
                            kind, k, out = await one(rec, sid, probe)
                        except BudgetExceeded:
                            summ.dropped_usd += prices.cost(probe.usage)
                            halt("budget")
                            break
                        except _orch._PROGRAMMING_ERRORS as e:
                            summ.dropped_usd += prices.cost(probe.usage)
                            summ.failed.append({"session_id": sid, "error": f"{type(e).__name__}: {e}",
                                                "attempts": attempt})
                            fail()
                            break
                        except Exception as e:
                            summ.dropped_usd += prices.cost(probe.usage)
                            last = e
                            continue
                        if kind == "never":
                            summ.never_exposed += 1
                        else:
                            setattr(summ, kind, getattr(summ, kind) + 1)
                            summ.fork_steps.append(k)
                            summ.calls_made += out["usage"]["calls"]
                            summ.usd_spent += out["usage"]["usd"]
                        if out["outcome"]["end"] == "error":
                            fail()
                        break
                    else:
                        summ.failed.append({"session_id": sid, "error": f"{type(last).__name__}: {last}",
                                            "attempts": 2})
                        fail()

            workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(todo)))]
            try:
                await asyncio.gather(*workers)
            except BaseException:
                for w in workers:
                    w.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        for srv in servers.values():
            try:
                await asyncio.to_thread(srv.close)
            except Exception:
                pass
        stack.close()
    summ.usd_spent += summ.dropped_usd
    if clock is not None:
        summ.gpu_seconds, summ.gpu_usd = clock.seconds, clock.usd
    summ.wall_seconds = time.monotonic() - t0
    return summ
