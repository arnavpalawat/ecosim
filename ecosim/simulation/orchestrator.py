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
  **Circuit breaker:** a failed session (in ``failed``, or a record that ended ``error``) is counted per version
  (``CrowdResult.failed_by_version``); after ``max_failed`` (10) of them, or more than 5% of the started sessions once
  40 have started, the run stops (``stopped="failures"``). The tokens of sessions that raised (dropped sessions,
  including retried attempts) are priced and included in ``CrowdResult.usd`` (``dropped_usd`` shows the part).
* **in-flight.** ``mean_in_flight`` counts **model calls in flight** (not sessions), time-weighted over the part of
  the run where at least ``min(MIN_IN_FLIGHT, concurrency)`` sessions were unfinished (so the tail, where fewer
  remain, doesn't count). If it is below ``MIN_IN_FLIGHT`` (pre-registration A2; this includes ``concurrency < 16``)
  a ``RuntimeWarning`` is raised. Model calls run on a dedicated ``ThreadPoolExecutor(concurrency + 4)`` handed to
  ``run_session``: the loop's default pool (min(32, cpus + 4)) would silently cap concurrency.
* **Budget.** With a ``meter`` the run holds a GPU clock on ``allocation`` (``gpu_usd_per_second``; default
  ``ECOSIM_GPU_USD_PER_SECOND`` or the per-hour price / 3600): the cap is enforced on wall-clock GPU seconds, tokens
  are recorded at zero dollars (``infrastructure/spend.py``). ``CrowdResult.gpu_seconds`` / ``gpu_usd`` report it.
* **Resume safety.** An existing record for a session this run would skip must have the same ``edit``, ``model``,
  ``prompt_commit``, ``seed`` and ``variant`` as this run; otherwise ``ResumeMismatch`` is raised and nothing runs.
* **Run checks.** ``model`` must equal the client's configured model (when the client has one) and ``prompt_commit``
  must be ``git rev-parse --short HEAD`` with the prompt files (``cognition/prompts.py``, ``mental_state.py``) clean,
  unless ``allow_dirty=True`` (tests).
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import BudgetExceeded, Prices
from ecosim.world import variants as _variants

MIN_IN_FLIGHT = 16
EXECUTOR_HEADROOM = 4
PROMPT_FILES = ("ecosim/cognition/prompts.py", "ecosim/cognition/mental_state.py")
_ROOT = Path(__file__).resolve().parents[2]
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


class ResumeMismatch(RuntimeError):
    """An existing record in the output file was made under different settings than the run that would skip it."""


class DuplicateSessionIds(RuntimeError):
    """Two sessions of one crowd file share a session id. Pairing, resume and scoring all key on it, so a file like
    that is refused, never read with one record silently standing in for the other."""


def by_session_id(records, out_path) -> dict[str, dict]:
    """``{session_id: record}`` for a crowd file's records; ``DuplicateSessionIds`` if two share an id.

    A session id is ``<crowd>/<persona_id>/<version>``. The crowd runner always has a persona per session (also
    with ``variant="no_persona"``, which only leaves the persona block out of the prompt: the record keeps the
    sampled persona, so the id stays unique). An id of ``<crowd>/none/<version>`` comes only from a session run
    with ``persona=None``, one at a time; several of those in one file would collide here."""
    out: dict[str, dict] = {}
    dup: list[str] = []
    for r in records:
        sid = r["session_id"]
        if sid in out and sid not in dup:
            dup.append(sid)
        out[sid] = r
    if dup:
        raise DuplicateSessionIds(f"{out_path} holds more than one session with the same id ({len(dup)} id(s), e.g. "
                                  f"{dup[0]!r}); refusing to pair, resume or score it")
    return out


def check_model(llm, model: str) -> None:
    """``model`` goes into every record, so it must be the model the client really calls (when it says which)."""
    configured = getattr(getattr(llm, "config", None), "model", None)
    if configured is not None and configured != model:
        raise ValueError(f"model {model!r} is not the client's configured model {configured!r}")


def check_prompt_commit(prompt_commit: str, allow_dirty: bool = False) -> None:
    """``prompt_commit`` must name the code that built the prompts: ``git rev-parse --short HEAD`` with the prompt
    files unmodified. ``allow_dirty=True`` skips the check (tests and ad-hoc scripts)."""
    if allow_dirty:
        return
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        head, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", *PROMPT_FILES)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise ValueError(f"cannot verify prompt_commit {prompt_commit!r}: git failed ({e}); pass allow_dirty=True "
                         f"to skip the check") from None
    if dirty:
        raise ValueError(f"the prompt files have uncommitted changes ({dirty.splitlines()[0]!r}); commit them or pass "
                         f"allow_dirty=True")
    if not prompt_commit or not (head.startswith(prompt_commit) or prompt_commit.startswith(head)):
        raise ValueError(f"prompt_commit {prompt_commit!r} is not the current commit {head!r}")


def check_run_args(llm, model: str, prompt_commit: str, allow_dirty: bool = False) -> None:
    check_model(llm, model)
    check_prompt_commit(prompt_commit, allow_dirty)


RESUME_KEYS = ("edit", "model", "prompt_commit", "seed", "variant")


def check_resume(existing: dict[str, dict], expected: dict[str, dict], out_path) -> None:
    """Raise ``ResumeMismatch`` if any record already on disk (``existing``: session id -> record) differs from what
    this run would have produced (``expected``: session id -> the ``RESUME_KEYS`` values), for sessions in both."""
    bad = []
    for sid, want in expected.items():
        rec = existing.get(sid)
        if rec is None:
            continue
        diffs = [f"{k}: file has {rec.get(k, '<missing>')!r}, this run {want[k]!r}" for k in RESUME_KEYS
                 if k not in rec or rec[k] != want[k]]
        if diffs:
            bad.append(f"{sid} ({'; '.join(diffs)})")
    if bad:
        raise ResumeMismatch(f"{out_path} has records made under different settings, refusing to resume: "
                             + "; ".join(bad[:3]) + (f" and {len(bad) - 3} more" if len(bad) > 3 else ""))


def gpu_clock(meter, allocation: str, usd_per_second: float | None):
    """The GPU clock the runners hold on ``allocation`` (a no-op without a meter)."""
    return nullcontext(None) if meter is None else meter.gpu_clock(allocation, usd_per_second)


class FailureBreaker:
    """Stops a run that is failing: ``max_failed`` failed sessions, or more than ``max_fraction`` of the started
    sessions once ``min_started`` have started. ``max_failed=None`` disables it."""

    def __init__(self, max_failed: int | None = 10, max_fraction: float = 0.05, min_started: int = 40):
        self.max_failed, self.max_fraction, self.min_started = max_failed, max_fraction, min_started
        self.started = self.failed = 0
        self.by_version: dict[str, int] = {}

    def start(self) -> None:
        self.started += 1

    def fail(self, version: str) -> None:
        self.failed += 1
        self.by_version[version] = self.by_version.get(version, 0) + 1

    @property
    def tripped(self) -> bool:
        if self.max_failed is None:
            return False
        return self.failed >= self.max_failed or (
            self.started >= self.min_started and self.failed > self.max_fraction * self.started)


class SessionLLM:
    """What one session attempt sees as ``llm``: forwards ``complete``, counts model calls in flight on the runner's
    tracker, and adds up the usage of every call including failed ones, so a session that raises can still be
    priced (``usage``)."""

    def __init__(self, llm, tracker: "_InFlight | None" = None):
        self._llm, self._tracker = llm, tracker
        self.usage = Usage(attempts=0)
        self._mu = threading.Lock()

    def _add(self, u) -> None:
        with self._mu:
            self.usage = self.usage + u

    def complete(self, *args, **kwargs):
        if self._tracker is not None:
            self._tracker.call_start()
        try:
            out, u = self._llm.complete(*args, **kwargs)
        except BaseException as e:
            if getattr(e, "usage", None) is not None:
                self._add(e.usage)
            raise
        finally:
            if self._tracker is not None:
                self._tracker.call_end()
        self._add(u)
        return out, u


@dataclass
class CrowdResult:
    completed: list[str] = field(default_factory=list)   # session ids finished in this run
    skipped: list[str] = field(default_factory=list)     # session ids already in out_path
    failed: list[dict] = field(default_factory=list)     # {"session_id", "error", "attempts"}
    failed_by_version: dict = field(default_factory=dict)  # version -> failed sessions (failed list + error endings)
    stopped: str | None = None                           # None | "budget" | "failures"
    usd: float = 0.0                                     # token-priced: this run's records + dropped_usd
    dropped_usd: float = 0.0                             # token-priced usage of attempts that raised
    gpu_seconds: float = 0.0                             # GPU clock seconds charged to the allocation
    gpu_usd: float = 0.0                                 # what the clock charged (the figure the cap bounds)
    calls: int = 0
    wall_seconds: float = 0.0
    mean_in_flight: float = 0.0                          # model calls in flight, time-weighted
    complete_pairs: int = 0                              # personas with a record on every version in out_path
    not_started: int = 0                                 # sessions never started (budget or failure stop)


class _InFlight:
    """Time-weighted tracker of model calls in flight (thread-safe). Integrates only while at least ``floor``
    sessions are unfinished (full saturation possible)."""

    def __init__(self, floor: int, unfinished: int):
        self.floor, self.unfinished = floor, unfinished
        self.running = 0       # model calls in flight
        self.max = 0           # most calls in flight at once
        self.sessions = 0      # sessions started and not ended
        self._mu = threading.Lock()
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
        with self._mu:
            self._tick()
            self.sessions += 1

    def end(self, *, finished: bool = True) -> None:
        with self._mu:
            self._tick()
            self.sessions -= 1
            if finished:
                self.unfinished -= 1

    def call_start(self) -> None:
        with self._mu:
            self._tick()
            self.running += 1
            self.max = max(self.max, self.running)

    def call_end(self) -> None:
        with self._mu:
            self._tick()
            self.running -= 1

    def drop(self, n: int) -> None:
        """``n`` sessions will never start."""
        with self._mu:
            self._tick()
            self.unfinished -= n

    @property
    def mean(self) -> float:
        with self._mu:
            self._tick()
            return self._area / self._span if self._span > 0 else 0.0

    @property
    def span(self) -> float:
        return self._span


def llm_executor(concurrency: int) -> ThreadPoolExecutor:
    """The pool model calls run on: ``concurrency + 4`` threads, so the loop's default pool never caps them."""
    return ThreadPoolExecutor(max_workers=concurrency + EXECUTOR_HEADROOM, thread_name_prefix="ecosim-llm")


# ---------------------------------------------------------------- the runner

async def run_crowd(store, versions, personas, *, llm, crowd_id, out_path, model, prompt_commit,
                    seed=0, concurrency=32, meter=None, allocation="test2", variant="full",
                    run_session=None, session_kwargs=None,
                    apply_fn: Callable | None = None, changed_fn: Callable | None = None,
                    browser_factory: Callable[[], Any] | None = None,
                    gpu_usd_per_second: float | None = None, allow_dirty: bool = False,
                    max_failed: int | None = 10) -> CrowdResult:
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
    check_run_args(llm, model, prompt_commit, allow_dirty)
    run_session = run_session or _default_run_session()
    apply_fn = apply_fn or _variants.apply
    changed_fn = changed_fn or compute_changed_ids
    browser_factory = browser_factory or _default_browser_factory
    session_kwargs = dict(session_kwargs or {})
    log = _logger()
    t0 = time.monotonic()
    result = CrowdResult()
    prices = meter.prices if meter is not None else Prices.from_env()
    breaker = FailureBreaker(max_failed)

    # persona-major, version-minor (see module docstring)
    work = [(i, p, v) for i, p in enumerate(personas) for v in labels]
    expected = {session_id(crowd_id, p.persona_id, v): {
        "edit": getattr(versions[v], "name", None) if versions[v] is not None else None, "model": model,
        "prompt_commit": prompt_commit, "seed": pair_seed(store.slug, i, seed), "variant": variant}
        for i, p, v in work}

    # resume: session ids already on disk, which must have been made under this run's settings
    if len(expected) != len(work):       # cannot happen while persona ids and labels are unique (checked above)
        raise DuplicateSessionIds(f"crowd {crowd_id!r} would produce {len(work) - len(expected)} duplicate session ids")
    existing: dict[str, dict] = {}
    try:
        existing = by_session_id(log.read_jsonl(out_path), out_path)
    except FileNotFoundError:
        pass
    check_resume(existing, expected, out_path)
    done_ids = set(existing)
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
    executor = llm_executor(concurrency)
    stack = ExitStack()
    clock = stack.enter_context(gpu_clock(meter, allocation, gpu_usd_per_second)) if todo else None

    def halt(reason: str) -> None:
        stop.set()
        result.stopped = result.stopped or reason

    def fail(v: str) -> None:
        breaker.fail(v)
        if breaker.tripped:
            halt("failures")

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
                        probe = SessionLLM(llm, tracker)
                        try:
                            rec = await run_session(browser, probe, persona, cfg, base_url=servers[v].url,
                                                    meter=meter, executor=executor)
                        except BudgetExceeded:
                            result.dropped_usd += prices.cost(probe.usage)
                            halt("budget")
                            return
                        except _PROGRAMMING_ERRORS as e:
                            result.dropped_usd += prices.cost(probe.usage)
                            result.failed.append({"session_id": sid, "error": f"{type(e).__name__}: {e}",
                                                  "attempts": attempt})
                            fail(v)
                            return
                        except Exception as e:  # transient LLM / browser error: one retry
                            result.dropped_usd += prices.cost(probe.usage)
                            last = e
                            continue
                        if rec.get("session_id") != sid:     # e.g. a session run with persona=None: ".../none/..."
                            raise DuplicateSessionIds(
                                f"session {sid!r} came back as {rec.get('session_id')!r}: every session of a crowd "
                                "must keep its own persona's id (variant 'no_persona' drops the persona from the "
                                "prompt, not from the record); not written")
                        log.append_jsonl(out_path, rec)
                        result.completed.append(sid)
                        u = rec.get("usage") or {}
                        result.usd += float(u.get("usd", 0.0))
                        result.calls += int(u.get("calls", 0))
                        if (rec.get("outcome") or {}).get("end") == "error":
                            fail(v)
                        return
                    result.failed.append({"session_id": sid, "error": f"{type(last).__name__}: {last}",
                                          "attempts": 2})
                    fail(v)

                async def worker():
                    while not stop.is_set() and todo:
                        i, persona, v, sid = todo.popleft()
                        tracker.start()
                        breaker.start()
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
        executor.shutdown(wait=False, cancel_futures=True)
        for srv in servers.values():
            try:
                await asyncio.to_thread(srv.close)
            except Exception:
                pass
        stack.close()  # the final GPU accrual is charged even when the run raised

    result.usd += result.dropped_usd
    result.failed_by_version = dict(breaker.by_version)
    if clock is not None:
        result.gpu_seconds, result.gpu_usd = clock.seconds, clock.usd
    result.wall_seconds = time.monotonic() - t0
    result.mean_in_flight = tracker.mean
    if tracker.span > 0 and result.mean_in_flight < MIN_IN_FLIGHT:
        warnings.warn(f"crowd {crowd_id}: mean in-flight {result.mean_in_flight:.1f} < {MIN_IN_FLIGHT} model calls "
                      f"while work remained; cost per step is several times higher below {MIN_IN_FLIGHT} (pre-reg A2)",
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
