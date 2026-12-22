"""The crowd runner (micro-phase 3.1; spec: docs/session.md section 2).

Runs every persona on every page version, in parallel, one browser context per session, and appends each finished
session record to a JSONL file as it completes.

Design notes (the invariants the tests pin down):

* **Versions are served once.** Each edit is applied once (``variants.apply``, whose guard is slow) and the server
  stays up for the whole run. ``changed_ids`` is computed once per affected page against the baseline, and unioned.
* **Pairing and seeds.** Persona ``i`` gets the same seed on every version: ``pair_seed(store_slug, i, seed)``, the
  first 4 bytes of ``sha256("<slug>\\0<i>\\0<seed>")`` masked to 31 bits. It is process-independent (unlike
  ``hash()``), and does not depend on the version label, so A and B differ only by the page.
* **Scheduling order.** The work list is persona-major, version-minor: ``(p0,A) (p0,B) (p1,A) (p1,B) ...``, and the
  pool takes it in that order. A persona's versions therefore start together, and a budget stop leaves complete
  pairs plus at most ``concurrency - 1`` half-pairs that were in flight. ``CrowdResult.complete_pairs`` counts the
  personas that have a record on every version in ``out_path`` (earlier runs included).
* **Failures.** ``BudgetExceeded`` stops new sessions from starting; sessions already running finish (or hit the
  budget themselves and are dropped). Any other ``Exception`` is retried once, except programming errors
  (TypeError, AttributeError, ...), which are reported without a retry. A second failure goes to ``failed``.
* **in-flight.** ``mean_in_flight`` is time-weighted over the part of the run where at least
  ``min(MIN_IN_FLIGHT, concurrency)`` sessions were unfinished (so the tail, where fewer remain, doesn't count).
  If it is below ``MIN_IN_FLIGHT`` (pre-registration A2; this includes ``concurrency < 16``) a ``RuntimeWarning``
  is raised.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import warnings
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from ecosim.infrastructure.spend import BudgetExceeded
from ecosim.world import variants as _variants

MIN_IN_FLIGHT = 16
_PROGRAMMING_ERRORS = (TypeError, AttributeError, NameError, AssertionError, ImportError, KeyError, IndexError)


# ---------------------------------------------------------------- seams (lazy: 2.4 and 2.5 are built in parallel)

def _logger():
    from ecosim.simulation import episode_logger
    return episode_logger


def _session_config_cls():
    from ecosim.policy.llm_policy import SessionConfig
    return SessionConfig


def _default_run_session():
    from ecosim.policy.llm_policy import run_session
    return run_session


def _default_browser_factory():
    from ecosim.world.browser import Browser
    return Browser()


# ---------------------------------------------------------------- pure helpers

def pair_seed(store_slug: str, persona_index: int, seed: int) -> int:
    """The session seed for a persona, identical on every page version. Stable across processes and platforms."""
    digest = hashlib.sha256(f"{store_slug}\0{persona_index}\0{seed}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def session_id(crowd_id: str, persona_id: str, version: str) -> str:
    return f"{crowd_id}/{persona_id}/{version}"


async def compute_changed_ids(store, edit, base_server, var_server, browser):
    """Union of ``changed_ids(baseline, edited)`` over every store page the edit applies to."""
    from ecosim.world.page_reader import read

    elements: set[str] = set()
    sections: set[str] = set()
    anchors: set[str] = set()
    for path in _variants._store_pages(store):
        if not _variants.edit_applies(edit, path):
            continue
        obs = []
        for srv in (base_server, var_server):
            page = await browser.open_page(srv.page_url(path))
            try:
                obs.append(await read(page, cap_tokens=10**9))
            finally:
                await page.close()
        ch = _variants.changed_ids(obs[0], obs[1])
        elements |= ch.elements
        sections |= ch.sections
        anchors |= ch.anchors
    return _variants.ChangedIds(frozenset(elements), frozenset(sections), frozenset(anchors - sections))


@dataclass
class CrowdResult:
    completed: list[str] = field(default_factory=list)   # session ids finished in this run
    skipped: list[str] = field(default_factory=list)     # session ids already in out_path
    failed: list[dict] = field(default_factory=list)     # {"session_id", "error", "attempts"}
    stopped: str | None = None                           # None | "budget"
    usd: float = 0.0                                     # summed from this run's records
    calls: int = 0
    wall_seconds: float = 0.0
    mean_in_flight: float = 0.0
    complete_pairs: int = 0                              # personas with a record on every version in out_path
    not_started: int = 0                                 # sessions never started (budget stop)


class _InFlight:
    """Time-weighted in-flight tracker. Integrates only while ``unfinished >= floor`` (full saturation possible)."""

    def __init__(self, floor: int, unfinished: int):
        self.floor, self.unfinished = floor, unfinished
        self.running = 0
        self.max = 0
        self._t = time.monotonic()
        self._area = 0.0
        self._span = 0.0

    def _tick(self) -> None:
        now = time.monotonic()
        if self.unfinished >= self.floor:
            self._area += self.running * (now - self._t)
            self._span += now - self._t
        self._t = now

    def start(self) -> None:
        self._tick()
        self.running += 1
        self.max = max(self.max, self.running)

    def end(self, *, finished: bool = True) -> None:
        self._tick()
        self.running -= 1
        if finished:
            self.unfinished -= 1

    def drop(self, n: int) -> None:
        """``n`` sessions will never start."""
        self._tick()
        self.unfinished -= n

    @property
    def mean(self) -> float:
        self._tick()
        return self._area / self._span if self._span > 0 else 0.0

    @property
    def span(self) -> float:
        return self._span


# ---------------------------------------------------------------- the runner

async def run_crowd(store, versions, personas, *, llm, crowd_id, out_path, model, prompt_commit,
                    seed=0, concurrency=32, meter=None, allocation="test2", variant="full",
                    run_session=None, session_kwargs=None,
                    apply_fn: Callable | None = None, changed_fn: Callable | None = None,
                    browser_factory: Callable[[], Any] | None = None) -> CrowdResult:
    """Run every persona on every version. See the module docstring and docs/session.md section 2.

    ``apply_fn(store, edit) -> server`` (default ``variants.apply``), ``changed_fn(store, edit, base, var, browser)``
    (default ``compute_changed_ids``) and ``browser_factory() -> async context manager`` (default ``Browser()``)
    are test seams. The browser is entered once, handed to ``run_session`` and closed at the end.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    labels = list(versions)
    if not labels or any("/" in str(v) for v in labels):
        raise ValueError("versions must be a non-empty mapping with labels that contain no '/'")
    pids = [p.persona_id for p in personas]
    if len(set(pids)) != len(pids) or any("/" in pid for pid in pids):
        raise ValueError("persona ids must be unique and contain no '/'")
    run_session = run_session or _default_run_session()
    apply_fn = apply_fn or _variants.apply
    changed_fn = changed_fn or compute_changed_ids
    browser_factory = browser_factory or _default_browser_factory
    session_kwargs = dict(session_kwargs or {})
    log = _logger()
    t0 = time.monotonic()
    result = CrowdResult()

    # resume: session ids already on disk
    done_ids: set[str] = set()
    try:
        done_ids = {r["session_id"] for r in log.read_jsonl(out_path)}
    except FileNotFoundError:
        pass

    # persona-major, version-minor (see module docstring)
    work = [(i, p, v) for i, p in enumerate(personas) for v in labels]
    todo: deque = deque()
    for i, p, v in work:
        sid = session_id(crowd_id, p.persona_id, v)
        if sid in done_ids:
            result.skipped.append(sid)
        else:
            todo.append((i, p, v, sid))

    servers: dict[str, Any] = {}
    changed: dict[str, Any] = {}
    stop = asyncio.Event()
    tracker = _InFlight(floor=min(MIN_IN_FLIGHT, concurrency), unfinished=len(todo))

    try:
        if todo:
            async with browser_factory() as browser:
                edits = {v: versions[v] for v in labels}
                # serve every version once (guard runs once per edit; it is slow and blocking, so off-loop)
                for v in labels:
                    servers[v] = await asyncio.to_thread(apply_fn, store, edits[v])
                base_label = next((v for v in labels if edits[v] is None), None)
                base_server = servers[base_label] if base_label is not None else None
                owns_base = False
                if base_server is None and any(e is not None for e in edits.values()):
                    base_server = await asyncio.to_thread(apply_fn, store, None)
                    owns_base = True
                try:
                    for v in labels:
                        changed[v] = (None if edits[v] is None
                                      else await changed_fn(store, edits[v], base_server, servers[v], browser))
                finally:
                    if owns_base:
                        await asyncio.to_thread(base_server.close)
                SessionConfig = _session_config_cls()

                async def one(i, persona, v, sid):
                    cfg = SessionConfig(store=store, crowd_id=crowd_id, page_version=v, edit=edits[v],
                                        changed=changed[v], seed=pair_seed(store.slug, i, seed), model=model,
                                        prompt_commit=prompt_commit, allocation=allocation, variant=variant,
                                        **session_kwargs)
                    last: BaseException | None = None
                    for attempt in (1, 2):
                        try:
                            rec = await run_session(browser, llm, persona, cfg, base_url=servers[v].url, meter=meter)
                        except BudgetExceeded:
                            stop.set()
                            result.stopped = "budget"
                            return
                        except _PROGRAMMING_ERRORS as e:
                            result.failed.append({"session_id": sid, "error": f"{type(e).__name__}: {e}",
                                                  "attempts": attempt})
                            return
                        except Exception as e:  # transient LLM / browser error: one retry
                            last = e
                            continue
                        log.append_jsonl(out_path, rec)
                        result.completed.append(sid)
                        u = rec.get("usage") or {}
                        result.usd += float(u.get("usd", 0.0))
                        result.calls += int(u.get("calls", 0))
                        return
                    result.failed.append({"session_id": sid, "error": f"{type(last).__name__}: {last}",
                                          "attempts": 2})

                async def worker():
                    while not stop.is_set() and todo:
                        i, persona, v, sid = todo.popleft()
                        tracker.start()
                        try:
                            await one(i, persona, v, sid)
                        finally:
                            tracker.end()

                workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(todo)))]
                try:
                    await asyncio.gather(*workers)
                except BaseException:
                    for w in workers:
                        w.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
                    raise
                result.not_started = len(todo)
    finally:
        for srv in servers.values():
            try:
                await asyncio.to_thread(srv.close)
            except Exception:
                pass

    result.wall_seconds = time.monotonic() - t0
    result.mean_in_flight = tracker.mean
    if tracker.span > 0 and result.mean_in_flight < MIN_IN_FLIGHT:
        warnings.warn(f"crowd {crowd_id}: mean in-flight {result.mean_in_flight:.1f} < {MIN_IN_FLIGHT} while work "
                      f"remained; cost per step is several times higher below {MIN_IN_FLIGHT} (pre-reg A2)",
                      RuntimeWarning, stacklevel=2)
    try:
        have: dict[str, set[str]] = {}
        for r in log.read_jsonl(out_path):
            have.setdefault((r.get("persona") or {}).get("persona_id") or r["session_id"].split("/")[1],
                            set()).add(r["page_version"])
        result.complete_pairs = sum(1 for p in pids if have.get(p, set()) >= set(labels))
    except FileNotFoundError:
        pass
    return result
