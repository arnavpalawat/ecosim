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
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ecosim.cognition.mental_state import MentalState
from ecosim.cognition.prompts import HistoryItem
from ecosim.config.action_config import LEAVE, Action, IllegalAction, StaleObservation, validate
from ecosim.infrastructure.spend import BudgetExceeded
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
                          seed: int = 0, variant: str = "full", session_kwargs: dict | None = None, **crowd_kwargs):
    """Run every persona on the unedited page (version "A" only) and keep the records plus the identity file.

    Re-running with the same arguments resumes (``run_crowd`` skips finished sessions). Re-running with a different
    identity on the same file raises ``BaselineMismatch``. Returns the ``CrowdResult``.
    """
    ident = identity(store, model=model, prompt_commit=prompt_commit, seed=seed, variant=variant,
                     session_kwargs=session_kwargs)
    mp = meta_path(out_path)
    if mp.exists():
        old = json.loads(mp.read_text())
        _check(ident, old, f"baseline {out_path}")
        if old.get("crowd_id") != crowd_id:
            raise BaselineMismatch(f"baseline {out_path} is crowd {old.get('crowd_id')!r}, asked for {crowd_id!r}")
    else:
        if Path(out_path).exists() and Path(out_path).stat().st_size:
            raise BaselineMismatch(f"{out_path} already has records but no identity file")
        mp.write_text(json.dumps({**ident, "crowd_id": crowd_id}, indent=2, sort_keys=True) + "\n")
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
    baseline_errors: list = field(default_factory=list)   # session ids not forked (the baseline ended in error)
    skipped: list = field(default_factory=list)           # B session ids already in out_path
    failed: list = field(default_factory=list)
    stopped: str | None = None
    calls_made: int = 0              # model calls this run made (forked sessions only)
    calls_full_rerun: int = 0        # calls the baseline sessions made = what re-running B from scratch costs
    usd_spent: float = 0.0
    usd_full_rerun: float = 0.0
    wall_seconds: float = 0.0
    fork_steps: list = field(default_factory=list)        # the fork step of every forked session

    @property
    def forked(self) -> int:
        return self.exposed + self.diverged + self.changed_unflagged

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
    kind: str                        # "exposed" | "diverged" | "changed_unflagged"
    replay: ReplayResult
    history: list


def _path(url: str) -> str:
    return urlsplit(url).path or "/"


def _history_item(action: Action, info, result) -> HistoryItem:
    return HistoryItem(action, info.target_role, info.target_name, info.navigated,
                       result.obs.title if info.navigated else None)


async def find_fork(browser, base_url: str, store, edit, changed, rec: dict, entry_path: str) -> _Fork | None:
    """Replay ``rec``'s actions on version B. ``None``: the shopper never sees a difference (matched to the end)."""
    steps = rec["steps"]
    page = await browser.open_page(base_url.rstrip("/") + "/" + entry_path.lstrip("/"))
    try:
        infos, history, hashes = [], [], []
        for i, s in enumerate(steps):
            obs = await read(page)
            flagged = _variants.exposed(obs, changed)
            if flagged or obs.obs_hash != s["obs_hash"]:
                act = Action.from_dict(s["action"])
                try:
                    validate(act, obs, can_go_back=await can_go_back(page))
                    legal = True
                except (IllegalAction, StaleObservation):
                    legal = False
                kind = "diverged" if not legal else "exposed" if flagged else "changed_unflagged"
                hashes.append(obs.obs_hash)
                return _Fork(i, kind, ReplayResult(page=page, obs=obs, steps=infos, hashes=hashes), history)
            hashes.append(obs.obs_hash)
            act = Action.from_dict(s["action"])
            if act.type == LEAVE:
                break                                       # the last step: the shopper leaves, nothing to execute
            try:
                res = await execute(page, act, obs, store=store)
                if res.info.error:
                    raise ReplayDiverged(i, act, res.info.error)
            except (IllegalAction, StaleObservation, ReplayDiverged):
                # the page refused (or half-did) the action: rebuild a clean page at step i and fork there
                await page.close()
                page = None
                r = await resume(browser, base_url.rstrip("/") + "/" + entry_path.lstrip("/"),
                                 [Action.from_dict(x["action"]) for x in steps[:i]], store=store)
                return _Fork(i, "diverged", r, history)
            infos.append(res.info)
            history.append(_history_item(act, res.info, res))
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


async def compare_edit(store, edit, baseline_path, *, llm, out_path, model: str, prompt_commit: str,
                       n_pairs: int | None = None, crowd_id: str | None = None, concurrency: int = 32, meter=None,
                       allocation: str = "test2", apply_fn=None, changed_fn=None, browser_factory=None,
                       run_session=None) -> CompareSummary:
    """B records for ``edit`` from a recorded baseline: never-exposed shoppers keep their baseline outcome, the rest
    are re-run from first exposure. ``n_pairs`` takes the first n baseline sessions (file order). Records are
    appended to ``out_path`` as they finish; sessions already there are skipped (resume)."""
    log = _orch._logger()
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
    if n_pairs is not None:
        recs = recs[:n_pairs]
    crowd_id = crowd_id or meta["crowd_id"]
    summ = CompareSummary(edit=edit.name, baseline_sessions=len(recs))
    run_session = run_session or _orch._default_run_session()
    apply_fn = apply_fn or _variants.apply
    changed_fn = changed_fn or _orch.compute_changed_ids
    browser_factory = browser_factory or _orch._default_browser_factory
    t0 = time.monotonic()

    done = set()
    try:
        done = {r["session_id"] for r in log.read_jsonl(out_path)}
    except FileNotFoundError:
        pass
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
    try:
        async with browser_factory() as browser:
            servers["B"] = await asyncio.to_thread(apply_fn, store, edit)
            servers["A"] = await asyncio.to_thread(apply_fn, store, None)
            changed = await changed_fn(store, edit, servers["A"], servers["B"], browser)
            url = servers["B"].url

            async def one(rec, sid):
                persona = Persona.from_dict(rec["persona"])
                fork = await find_fork(browser, url, store, edit, changed, rec, entry_path)
                if fork is None:
                    steps = _b_steps(store, edit, rec["steps"], cache)
                    out = _relabel(store, edit, rec, crowd_id, steps)
                    kind = "never"
                else:
                    k = fork.step
                    steps = _b_steps(store, edit, rec["steps"][:k], cache)
                    state = MentalState.from_dict(rec["steps"][k - 1]["state"]) if k else None
                    cfg = SessionConfig(store=store, crowd_id=crowd_id, page_version="B", edit=edit, changed=changed,
                                        seed=rec["seed"], model=model, prompt_commit=prompt_commit,
                                        allocation=allocation, variant=rec["variant"], **meta["session"])
                    out = await run_session(
                        browser, llm, persona, cfg, base_url=url, meter=meter,
                        resume_from={"replay": fork.replay, "steps": steps, "session_id": rec["session_id"],
                                     "history": fork.history, "state": state})
                    kind = fork.kind
                log.append_jsonl(out_path, out)
                return kind, (fork.step if fork else None), out

            async def worker():
                while todo and not stop.is_set():
                    rec, sid = todo.popleft()
                    last = None
                    for attempt in (1, 2):
                        try:
                            kind, k, out = await one(rec, sid)
                        except BudgetExceeded:
                            stop.set()
                            summ.stopped = "budget"
                            break
                        except _orch._PROGRAMMING_ERRORS as e:
                            summ.failed.append({"session_id": sid, "error": f"{type(e).__name__}: {e}",
                                                "attempts": attempt})
                            break
                        except Exception as e:
                            last = e
                            continue
                        if kind == "never":
                            summ.never_exposed += 1
                        else:
                            setattr(summ, kind, getattr(summ, kind) + 1)
                            summ.fork_steps.append(k)
                            summ.calls_made += out["usage"]["calls"]
                            summ.usd_spent += out["usage"]["usd"]
                        break
                    else:
                        summ.failed.append({"session_id": sid, "error": f"{type(last).__name__}: {last}",
                                            "attempts": 2})

            workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(todo)))]
            try:
                await asyncio.gather(*workers)
            except BaseException:
                for w in workers:
                    w.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
    finally:
        for srv in servers.values():
            try:
                await asyncio.to_thread(srv.close)
            except Exception:
                pass
    summ.wall_seconds = time.monotonic() - t0
    return summ
