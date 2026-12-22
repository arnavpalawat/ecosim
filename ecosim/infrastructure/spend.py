"""Hard budget meter for model inference (micro-phase 2.1). Standard library only.

Why: PREREGISTRATION section 0 caps all Phase 4-5 inference at $20, enforced in code. A run that would cross its
allocation raises ``BudgetExceeded`` and is reported incomplete; it is never extended.

Ledger: append-only JSONL, one file shared by every worktree and process. Default path is
``<main checkout>/data/spend/ledger.jsonl`` (found via ``git rev-parse --path-format=absolute --git-common-dir``,
as tools/ctx.py does); override with ``ECOSIM_SPEND_LEDGER``. Every read-check-append runs under an exclusive
``fcntl.flock`` on a sidecar ``.lock`` file, so parallel shoppers cannot jointly overshoot.

Row kinds: ``reserve`` (hold worst-case dollars before a call), ``charge`` (real cost; closes its reservation if
``id`` matches), ``release`` (cancel a reservation). Spent = sum of charges; committed = spent + open reservations.
A check refuses when committed + new amount > cap. Cap guarantee: with reserve-then-settle, committed never exceeds
the cap unless a call's real cost exceeds its reservation, which is bounded by ``max_tokens`` x completion rate
(``estimate_usd`` is a true worst case when ``est_prompt_tokens`` is not an underestimate; real prompt tokens above
the estimate can overshoot by their price only).

Accounting (one truthful rule): **the budget is enforced on GPU time.** The server is self-hosted and billed by the
GPU-second, so the dollars that count against an allocation are wall-clock seconds x ``gpu_usd_per_second`` for as
long as a runner holds a ``gpu_clock`` on that allocation (``run_crowd``, ``compare_edit``, ``record_baseline`` and
``ecosim_simulate.py`` do). The clock accrues as ``charge`` rows (``gpu_seconds`` set) whenever a call reserves, when
totals are read, and when the clock closes, so ``spent(allocation)`` after a run equals GPU seconds x rate, cold
starts and idle time included. While a clock is held, each call's token usage is still recorded (so tokens are
auditable) but as a **zero-dollar** row (``usd: 0``, ``token_usd`` holds the token-price figure for information),
so nothing is counted twice. The reservation made before each call is then a conservative estimate of the GPU
dollars that call causes: ``2 x rate x elapsed / calls_so_far`` once at least ``MIN_CALLS_FOR_ESTIMATE`` calls have
finished, the token worst case before that. ``BudgetExceeded`` therefore fires at the first reservation after the
accrued time plus the estimate would cross the cap; the overshoot is bounded by the calls already in flight.
Without a clock (no runner, e.g. ad-hoc scripts and tests of single calls) the old per-token rates apply: they were
calibrated from the 2.1 smoke test (results/2.1-smoke.md) at >= 16 calls in flight, and they UNDERSTATE the bill
(smoke test: $0.00024 per step by tokens, $0.00064 by GPU time with 10 calls in flight, $0.00135 with the cold start),
which is why the runners use the clock. Per-token rates: $0.10 / $0.01 / $0.40 per M uncached / cached / completion
tokens (old planning rates divided by 3).
Env overrides: ``ECOSIM_PRICE_PROMPT``, ``ECOSIM_PRICE_CACHED``, ``ECOSIM_PRICE_COMPLETION`` ($ per 1M tokens),
``ECOSIM_GPU_USD_PER_HOUR``, ``ECOSIM_GPU_USD_PER_SECOND`` (wins over the per-hour figure for the clock),
``ECOSIM_GPU_TICK_SECONDS`` (how often a held clock writes its accrued charge; default 5).

Speed (why the meter keeps a book): a crowd run makes tens of thousands of calls, so re-reading the ledger on every
call is quadratic. Each ``Meter`` keeps running totals in memory (``_Book``: spent per allocation, open holds, the
allocation of every reservation id, and the byte offset it has read to). Every operation still takes the file lock,
and under it reads **only the bytes appended since its last read**, because other processes append to the same file.
The file is the truth: if it was replaced (different inode), truncated (shorter than the offset) or rewritten (the
bytes just before the offset changed), the book is thrown away and the whole file is read again. The on-disk format
is unchanged (same three row kinds, same fields, one row per event); the only additions are optional fields that old
readers ignore.

Dead owners: a ``reserve`` row carries ``owner`` (``"<pid>:<process start time>"``). A process killed between
reserve and settle leaves its holds open, and they would count against the allocation forever. On its first
operation, and again before it refuses a reservation, a meter writes ``release`` rows for holds whose owner process
no longer exists (pid gone, or the pid now belongs to a process with a different start time) and logs how many and
how much. A hold is kept whenever liveness cannot be proven dead: a live owner, an owner whose start time cannot be
read, and every hold without an ``owner`` field (rows from before this change).

Durable clock: while a clock is held, a daemon thread accrues it every ``tick_seconds``, so a killed run has charged
what it used up to the last tick. Accrual is incremental (each row covers the time since the previous one), so a
clean exit charges only the remainder: nothing is counted twice.

Stage spend for callers: ``balance(allocation)`` is a cheap snapshot (``spent``, ``reserved``, ``remaining``, ``cap``
and ``t``, the wall time it was taken at); ``spent_between(allocation, t0, t1)`` sums the charges written in
``(t0, t1]`` from the ledger's own row times, so a runner that durably notes ``balance()["t"]`` when a stage starts
can recover that stage's spend after a kill, without bookkeeping of its own.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from array import array
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# PREREGISTRATION section 0. Sum = $20.00.
ALLOCATIONS: dict[str, float] = {
    "test1-dev": 1.00,
    "test1-runs": 5.00,
    "test2": 11.50,
    "reserve": 2.50,
}


log = logging.getLogger("ecosim.spend")

DEFAULT_TICK_SECONDS = 5.0   # how often a held GPU clock writes its accrued charge (ECOSIM_GPU_TICK_SECONDS)
REAP_MIN_INTERVAL = 5.0      # seconds between dead-owner checks made because a reservation was about to be refused

MIN_CALLS_FOR_ESTIMATE = 8   # finished calls before the GPU-based reservation estimate replaces the token estimate
ESTIMATE_SAFETY = 2.0        # factor on the observed GPU dollars per call


class BudgetExceeded(Exception):
    def __init__(self, allocation: str, cap: float, committed: float, requested: float):
        self.allocation, self.cap, self.committed, self.requested = allocation, cap, committed, requested
        super().__init__(f"allocation {allocation!r}: ${committed:.4f} committed + ${requested:.4f} requested "
                         f"would exceed cap ${cap:.2f}")


@dataclass(frozen=True)
class Prices:
    prompt_per_m: float = 0.10      # $ per 1M uncached prompt tokens (calibrated, see module doc)
    cached_per_m: float = 0.01      # $ per 1M cached prompt tokens
    completion_per_m: float = 0.40  # $ per 1M completion tokens
    gpu_usd_per_hour: float = 4.29  # H100 SXM5 list price: 0.001192 $/s x 3600

    @classmethod
    def from_env(cls) -> "Prices":
        d = cls()
        g = lambda k, v: float(os.environ.get(k, v))
        return cls(g("ECOSIM_PRICE_PROMPT", d.prompt_per_m), g("ECOSIM_PRICE_CACHED", d.cached_per_m),
                   g("ECOSIM_PRICE_COMPLETION", d.completion_per_m), g("ECOSIM_GPU_USD_PER_HOUR", d.gpu_usd_per_hour))

    def gpu_usd_per_second(self) -> float:
        """The GPU rate runners charge: ``ECOSIM_GPU_USD_PER_SECOND`` if set, else the per-hour figure / 3600."""
        env = os.environ.get("ECOSIM_GPU_USD_PER_SECOND")
        return float(env) if env else self.gpu_usd_per_hour / 3600.0

    def cost(self, usage) -> float:
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        return ((usage.prompt_tokens - cached) * self.prompt_per_m + cached * self.cached_per_m
                + usage.completion_tokens * self.completion_per_m) / 1e6


def default_ledger_path() -> Path:
    env = os.environ.get("ECOSIM_SPEND_LEDGER")
    if env:
        return Path(env)
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        p = Path(common)
        if p.name == ".git":
            return p.parent / "data" / "spend" / "ledger.jsonl"
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return Path("data/spend/ledger.jsonl")


# -- process identity (who owns a reservation) --------------------------------------------------------

def _proc_start(pid: int) -> str | None:
    """A token for when process ``pid`` started, or None if it cannot be read (no such process, not permitted, or an
    unsupported platform). Two processes that reuse one pid have different tokens."""
    try:
        if sys.platform == "darwin":
            import ctypes
            import ctypes.util
            import struct
            lib = ctypes.CDLL(ctypes.util.find_library("proc") or "libproc.dylib", use_errno=True)
            buf = ctypes.create_string_buffer(136)                       # struct proc_bsdinfo
            if lib.proc_pidinfo(int(pid), 3, ctypes.c_uint64(0), buf, 136) != 136:   # 3 = PROC_PIDTBSDINFO
                return None
            sec, usec = struct.unpack_from("QQ", buf.raw, 120)           # pbi_start_tvsec, pbi_start_tvusec
            return f"{sec}.{usec:06d}"
        with open(f"/proc/{int(pid)}/stat", "rb") as f:                   # Linux: field 22, after the "(comm)" field
            return f.read().rsplit(b")", 1)[1].split()[19].decode()
    except Exception:
        return None


_OWNER: tuple[int, str] | None = None   # (pid, token), recomputed after a fork


def owner_token() -> str:
    """This process as a reservation owner: ``"<pid>:<start token>"`` (the start part is empty if unreadable)."""
    global _OWNER
    pid = os.getpid()
    if _OWNER is None or _OWNER[0] != pid:
        _OWNER = (pid, f"{pid}:{_proc_start(pid) or ''}")
    return _OWNER[1]


def owner_is_dead(owner: str) -> bool:
    """True only when the owning process provably no longer exists. Anything unclear counts as alive."""
    if owner == owner_token():
        return False
    try:
        pid_s, start = owner.split(":", 1)
        pid = int(pid_s)
    except (ValueError, AttributeError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass                                  # exists but belongs to someone else
    now = _proc_start(pid)
    return bool(start) and now is not None and now != start      # the pid was reused by a later process


# -- the in-memory book -------------------------------------------------------------------------------

class _Book:
    """Totals of the ledger rows applied so far. One rule for every reader: ``Meter._totals`` (whole file) and the
    incremental reader both go through ``apply``, in file order, so they give identical floats."""

    FP = 32   # bytes just before ``offset`` kept to detect a rewritten file

    def __init__(self):
        self.ident: tuple[int, int] | None = None    # (st_dev, st_ino) of the file the book was read from
        self.offset = 0                               # bytes of the file applied
        self.fp = b""                                 # the last FP bytes before ``offset``
        self.needs_nl = False                         # the file ends in an unterminated line (a torn write)
        self.rows = 0
        self.bad = 0                                  # lines that were not a ledger row (skipped)
        self.spent: dict[str, float] = {}
        self.open: dict[str, dict[str, float]] = {}   # allocation -> {reservation id: usd held}, in file order
        self.open_alloc: dict[str, str] = {}          # open reservation id -> the allocation holding it
        self.owner: dict[str, str] = {}               # open reservation id -> owner token (rows that carry one)
        self.alloc_of: dict[str, str] = {}            # every reservation id ever made -> its allocation
        self.when: dict[str, array] = {}              # allocation -> row time of each charge
        self.cum: dict[str, array] = {}               # allocation -> spent after each charge
        self.in_order = True                          # row times never went backwards (lets spent_between bisect)

    def _close(self, rid) -> None:
        a = self.open_alloc.pop(rid, None)
        if a is not None:
            self.open[a].pop(rid, None)
            self.owner.pop(rid, None)

    def apply(self, r) -> None:
        try:
            k, a = r["kind"], r["alloc"]
            if k == "reserve":
                rid, usd = r["id"], r["usd"]
                if self.open_alloc.get(rid, a) != a:
                    self._close(rid)
                self.open.setdefault(a, {})[rid] = usd
                self.open_alloc[rid] = a
                self.alloc_of.setdefault(rid, a)
                if r.get("owner"):
                    self.owner[rid] = r["owner"]
            elif k == "charge":
                s = self.spent[a] = self.spent.get(a, 0.0) + r["usd"]
                self._close(r.get("id", ""))
                t = float(r.get("t") or 0.0)
                w = self.when.get(a)
                if w is None:
                    w, self.cum[a] = self.when.setdefault(a, array("d")), array("d")
                if w and t < w[-1]:
                    self.in_order = False
                w.append(t)
                self.cum[a].append(s)
            elif k == "release":
                self._close(r["id"])
            self.rows += 1
        except (KeyError, TypeError, ValueError):
            self.bad += 1

    def feed(self, data: bytes) -> None:
        """Apply the bytes that follow ``offset``. A last line with no newline is applied too (under the lock nobody
        is mid-write, so it is either a complete row or a torn one that fails to parse) and remembered, so the next
        append starts on a fresh line instead of gluing its row onto the torn one."""
        for line in data.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                self.bad += 1
                continue
            self.apply(r)
        self.offset += len(data)
        self.fp = (self.fp + data)[-self.FP:]
        self.needs_nl = not data.endswith(b"\n")

    def reserved(self, allocation: str) -> float:
        tot = 0.0
        for usd in self.open.get(allocation, {}).values():   # a plain loop: the same float as the old full re-read
            tot += usd
        return tot

    def totals(self) -> dict[str, dict[str, float]]:
        out = {a: {"spent": s, "reserved": 0.0} for a, s in self.spent.items()}
        for a, held in self.open.items():
            if held:
                out.setdefault(a, {"spent": 0.0, "reserved": 0.0})["reserved"] = self.reserved(a)
        return out

    def spent_between(self, allocation: str, t0: float, t1: float) -> float:
        w, cum = self.when.get(allocation), self.cum.get(allocation)
        if not w:
            return 0.0
        if self.in_order:
            i, j = bisect_right(w, t0), bisect_right(w, t1)
            return 0.0 if j <= i else cum[j - 1] - (cum[i - 1] if i else 0.0)
        tot, prev = 0.0, 0.0
        for t, c in zip(w, cum):
            if t0 < t <= t1:
                tot += c - prev
            prev = c
        return tot


class GpuClock:
    """Wall time held against one allocation. ``seconds`` and ``usd`` are what this clock has charged so far."""

    def __init__(self, rate: float, now: float):
        self.rate, self.t_start, self.t_last = rate, now, now
        self.users = 0
        self.calls = 0       # finished calls (settled or released after a billed attempt)
        self.seconds = 0.0
        self.usd = 0.0


class Meter:
    def __init__(self, ledger: str | Path | None = None, prices: Prices | None = None,
                 allocations: dict[str, float] | None = None, clock=time.monotonic,
                 tick_seconds: float | None = None):
        self.path = Path(ledger) if ledger else default_ledger_path()
        self.prices = prices or Prices.from_env()
        self.allocations = dict(allocations or ALLOCATIONS)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._now = clock
        self._gpu: dict[str, GpuClock] = {}
        self._gpu_mu = threading.Lock()  # always taken after the file lock, never before
        if tick_seconds is None:
            tick_seconds = float(os.environ.get("ECOSIM_GPU_TICK_SECONDS", DEFAULT_TICK_SECONDS))
        self.tick_seconds = tick_seconds          # 0 or less: no background accrual
        self._tick_stop: threading.Event | None = None
        self._book = _Book()                      # read and written only while the file lock is held
        self._started = False                     # the dead-owner check of the first operation has run
        self._last_reap = float("-inf")

    # -- locked primitives -------------------------------------------------------------------------
    @contextmanager
    def _locked(self):
        """The exclusive file lock (it also excludes this process's other threads: each entry opens its own
        descriptor), with the book brought up to the end of the file."""
        f = open(self._lock_path, "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
            self._sync()
            if not self._started:
                self._started = True
                self._reap()
            yield
        finally:
            f.close()   # closing the descriptor drops the lock

    def _sync(self) -> None:
        """Advance the book over whatever was appended since it last read (by this or any other process). A file that
        was replaced, truncated or rewritten is read again from the start. Caller holds the file lock."""
        b = self._book
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            if b.ident is not None:
                self._book = _Book()
            return
        try:
            st = os.fstat(fd)
            ident = (st.st_dev, st.st_ino)
            if (ident != b.ident or st.st_size < b.offset
                    or (b.fp and os.pread(fd, len(b.fp), b.offset - len(b.fp)) != b.fp)):
                if b.ident is not None:
                    log.warning("spend ledger %s was replaced, truncated or rewritten; reading it again in full",
                                self.path)
                b = self._book = _Book()
                b.ident = ident
            while b.offset < st.st_size:
                data = os.pread(fd, st.st_size - b.offset, b.offset)
                if not data:
                    break
                b.feed(data)
        finally:
            os.close(fd)

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # torn final line from a crashed writer; appends are single write() calls
        return rows

    def _append(self, row: dict) -> None:
        """Write one row (a single ``write``, then fsync) and apply it to the book. Caller holds the file lock."""
        row["t"] = time.time()
        b = self._book
        data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        if b.needs_nl:
            data = b"\n" + data          # the file ends in a torn line: start a fresh one
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, data)
            os.fsync(fd)
            st = os.fstat(fd)
        finally:
            os.close(fd)
        if (st.st_dev, st.st_ino) == b.ident and st.st_size == b.offset + len(data):
            b.feed(data)                 # the usual case: the file is exactly the book plus this row
        else:
            self._sync()                 # a new file, or anything unexpected: let the file decide

    @staticmethod
    def _totals(rows: list[dict]) -> dict[str, dict[str, float]]:
        """{allocation: {spent, reserved}} of a list of rows (read-only readers such as the report use this)."""
        b = _Book()
        for r in rows:
            b.apply(r)
        return b.totals()

    def _cap(self, allocation: str) -> float:
        if allocation not in self.allocations:
            raise KeyError(f"unknown allocation {allocation!r}; known: {sorted(self.allocations)}")
        return self.allocations[allocation]

    def _committed(self, allocation: str) -> float:
        return self._book.spent.get(allocation, 0.0) + self._book.reserved(allocation)

    def _admit(self, allocation: str, usd: float) -> None:
        """Raise BudgetExceeded unless ``usd`` more fits. Caller holds the file lock (the book is current)."""
        cap = self._cap(allocation)
        committed = self._committed(allocation)
        if committed + usd > cap + 1e-12:
            # Before refusing, drop holds left by processes that died since this meter started.
            if time.monotonic() - self._last_reap >= REAP_MIN_INTERVAL and self._reap()[0]:
                committed = self._committed(allocation)
            if committed + usd > cap + 1e-12:
                raise BudgetExceeded(allocation, cap, committed, usd)

    def _reap(self) -> tuple[int, float]:
        """Release every open reservation whose owner process no longer exists. Caller holds the file lock."""
        self._last_reap = time.monotonic()
        b = self._book
        if not b.owner:
            return 0, 0.0
        verdict: dict[str, bool] = {}
        dead = []
        for rid, owner in b.owner.items():
            if owner not in verdict:
                verdict[owner] = owner_is_dead(owner)
            if verdict[owner]:
                a = b.open_alloc[rid]
                dead.append((rid, a, b.open[a][rid], owner))
        for rid, a, _, owner in dead:
            self._append({"kind": "release", "alloc": a, "id": rid, "note": f"dead owner {owner}"})
        usd = sum(d[2] for d in dead)
        if dead:
            log.warning("spend ledger: released %d reservation(s) worth $%.6f held by %d process(es) that no longer "
                        "exist (%s)", len(dead), usd, len({d[3] for d in dead}),
                        ", ".join(sorted({d[1] for d in dead})))
        return len(dead), usd

    def release_dead(self) -> tuple[int, float]:
        """Release reservations held by processes that no longer exist: (how many, dollars). A meter does this by
        itself on its first operation and before refusing a reservation; this is for doing it on demand."""
        with self._locked():
            return self._reap()

    # -- public ------------------------------------------------------------------------------------
    def estimate_usd(self, prompt_tokens: int, max_tokens: int, allocation: str | None = None) -> float:
        """Dollars to hold before one call. With a GPU clock on ``allocation`` and enough finished calls: the observed
        GPU dollars per call x ``ESTIMATE_SAFETY``. Otherwise the token worst case (all prompt tokens uncached, all
        ``max_tokens`` generated)."""
        with self._gpu_mu:
            c = self._gpu.get(allocation) if allocation else None
            if c is not None and c.calls >= MIN_CALLS_FOR_ESTIMATE:
                return ESTIMATE_SAFETY * c.rate * (self._now() - c.t_start) / c.calls
        return (prompt_tokens * self.prices.prompt_per_m + max_tokens * self.prices.completion_per_m) / 1e6

    @contextmanager
    def gpu_clock(self, allocation: str, usd_per_second: float | None = None):
        """Charge wall-clock GPU time to ``allocation`` for as long as the block runs (see the module doc). Nested or
        concurrent holders of the same allocation share one clock, so time is never counted twice. Yields the
        ``GpuClock`` (``seconds`` and ``usd`` charged so far). The final accrual is always recorded, even past the cap."""
        self._cap(allocation)
        rate = self.prices.gpu_usd_per_second() if usd_per_second is None else float(usd_per_second)
        with self._gpu_mu:
            c = self._gpu.get(allocation)
            if c is None:
                if not self._gpu and self.tick_seconds > 0:
                    self._tick_stop = threading.Event()
                    threading.Thread(target=self._tick, args=(self._tick_stop,), daemon=True,
                                     name="ecosim-gpu-clock").start()
                c = self._gpu[allocation] = GpuClock(rate, self._now())
            elif c.rate != rate:
                raise ValueError(f"allocation {allocation!r} already has a GPU clock at {c.rate} $/s, asked for {rate}")
            c.users += 1
        try:
            yield c
        finally:
            with self._locked():
                self._accrue(allocation)
                with self._gpu_mu:
                    c.users -= 1
                    if c.users == 0:
                        del self._gpu[allocation]
                        if not self._gpu and self._tick_stop is not None:
                            self._tick_stop.set()
                            self._tick_stop = None

    def _tick(self, stop: threading.Event) -> None:
        """Write every held clock's accrued charge each ``tick_seconds``, so a killed process has charged what it used
        up to the last tick. Each accrual covers only the time since the previous one."""
        while not stop.wait(self.tick_seconds):
            try:
                with self._locked():
                    if stop.is_set():
                        return
                    for a in list(self._gpu):
                        self._accrue(a)
            except Exception:  # the next reserve, totals() or the clock's close accrues instead
                log.exception("spend ledger: the GPU clock tick failed")

    def _accrue(self, allocation: str) -> None:
        """Record the GPU time since the last accrual as one charge row. Caller holds the file lock."""
        with self._gpu_mu:
            c = self._gpu.get(allocation)
            if c is None:
                return
            now = self._now()
            dt, c.t_last = now - c.t_last, now
            if dt <= 0:
                return
            usd = dt * c.rate
            c.seconds += dt
            c.usd += usd
        self._append({"kind": "charge", "alloc": allocation, "usd": usd, "gpu_seconds": dt, "note": "gpu clock"})

    def _token_usd(self, allocation: str, usage) -> float:
        """Dollars a token-usage row charges: zero while a GPU clock covers the allocation (tokens only)."""
        real = self.prices.cost(usage)
        with self._gpu_mu:
            c = self._gpu.get(allocation)
            if c is None:
                return real
            c.calls += 1
        return 0.0

    def reserve(self, allocation: str, usd: float) -> str:
        """Hold ``usd`` against the allocation before a call. Raises BudgetExceeded (nothing recorded) if it won't fit.
        Accrued GPU time is recorded first: it has been spent whether or not this call is admitted."""
        with self._locked():
            self._accrue(allocation)
            self._admit(allocation, usd)
            rid = uuid.uuid4().hex
            self._append({"kind": "reserve", "alloc": allocation, "id": rid, "usd": usd, "owner": owner_token()})
            return rid

    def settle(self, reservation: str, usage) -> float:
        """Record the real usage of a reserved call (always recorded, even if it exceeded the hold). Returns the
        dollars charged: token-priced, or 0 while a GPU clock covers the allocation (the tokens are still recorded)."""
        with self._locked():
            alloc = self._book.alloc_of.get(reservation)
            if alloc is None:
                raise KeyError(f"unknown reservation {reservation!r}")
            usd = self._token_usd(alloc, usage)
            self._append({"kind": "charge", "alloc": alloc, "id": reservation, "usd": usd,
                          "token_usd": self.prices.cost(usage),
                          "prompt": usage.prompt_tokens, "cached": usage.cached_tokens,
                          "completion": usage.completion_tokens, "latency_s": round(usage.latency_s, 3)})
        return usd

    def release(self, reservation: str) -> None:
        with self._locked():
            alloc = self._book.alloc_of.get(reservation)
            if alloc is not None:
                self._append({"kind": "release", "alloc": alloc, "id": reservation})

    def charge(self, allocation: str, usage) -> float:
        """Atomically check and record a call whose usage is already known. Raises BudgetExceeded *without recording*
        if it would cross the allocation. Returns dollars charged (0 while a GPU clock covers the allocation)."""
        usd = self._token_usd(allocation, usage)
        return self._charge_usd(allocation, usd, {"token_usd": self.prices.cost(usage), "prompt": usage.prompt_tokens,
                                                   "cached": usage.cached_tokens,
                                                   "completion": usage.completion_tokens,
                                                   "latency_s": round(usage.latency_s, 3)})

    def charge_gpu_seconds(self, allocation: str, seconds: float, note: str = "") -> float:
        """Charge a stated number of GPU seconds at ``gpu_usd_per_hour``. Runners use ``gpu_clock`` instead; this is
        for one-off attribution (do not combine the two for the same seconds)."""
        return self._charge_usd(allocation, seconds * self.prices.gpu_usd_per_hour / 3600.0,
                                {"gpu_seconds": seconds, "note": note})

    def _charge_usd(self, allocation: str, usd: float, extra: dict) -> float:
        with self._locked():
            self._accrue(allocation)
            self._admit(allocation, usd)
            self._append({"kind": "charge", "alloc": allocation, "usd": usd, **extra})
        return usd

    def totals(self) -> dict[str, dict[str, float]]:
        """{allocation: {cap, spent, reserved, remaining}} for every allocation."""
        with self._locked():
            for a in list(self._gpu):
                self._accrue(a)
            t = self._book.totals()
        out = {}
        for a, cap in self.allocations.items():
            s = t.get(a, {"spent": 0.0, "reserved": 0.0})
            out[a] = {"cap": cap, "spent": s["spent"], "reserved": s["reserved"],
                      "remaining": cap - s["spent"] - s["reserved"]}
        return out

    def spent(self, allocation: str | None = None) -> float:
        t = self.totals()
        return t[allocation]["spent"] if allocation else sum(v["spent"] for v in t.values())

    def balance(self, allocation: str) -> dict[str, float]:
        """A cheap snapshot of one allocation: {cap, spent, reserved, remaining, t}. Held clocks are accrued first, so
        ``spent`` is current, and ``t`` is the wall time (``time.time()``) of the snapshot: every charge already
        written has a row time <= ``t``, so ``t`` is a clean ``t0`` / ``t1`` for ``spent_between``."""
        cap = self._cap(allocation)
        with self._locked():
            self._accrue(allocation)
            spent, reserved = self._book.spent.get(allocation, 0.0), self._book.reserved(allocation)
            t = time.time()
        return {"cap": cap, "spent": spent, "reserved": reserved, "remaining": cap - spent - reserved, "t": t}

    def spent_between(self, allocation: str, t0: float, t1: float | None = None) -> float:
        """Dollars charged to ``allocation`` by rows written in ``(t0, t1]`` (wall times as ``time.time()``; ``t1``
        None means now), by any process. It reads the ledger's own row times, so it also covers a process that was
        killed: a runner notes ``balance()["t"]`` durably when a stage starts and asks for the stage's spend later.
        A GPU charge is stamped when it is written and covers the time since the previous accrual (at most
        ``tick_seconds`` earlier), so take ``t0`` / ``t1`` from ``balance()``, which accrues first."""
        self._cap(allocation)
        with self._locked():
            self._accrue(allocation)
            return self._book.spent_between(allocation, t0, time.time() if t1 is None else t1)
