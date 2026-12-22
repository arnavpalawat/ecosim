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
``ECOSIM_GPU_USD_PER_HOUR``, ``ECOSIM_GPU_USD_PER_SECOND`` (wins over the per-hour figure for the clock).
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import threading
import time
import uuid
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
                 allocations: dict[str, float] | None = None, clock=time.monotonic):
        self.path = Path(ledger) if ledger else default_ledger_path()
        self.prices = prices or Prices.from_env()
        self.allocations = dict(allocations or ALLOCATIONS)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._now = clock
        self._gpu: dict[str, GpuClock] = {}
        self._gpu_mu = threading.Lock()  # always taken after the file lock, never before

    # -- locked primitives -------------------------------------------------------------------------
    def _locked(self):
        class _L:
            def __enter__(s):
                s.f = open(self._lock_path, "a")
                fcntl.flock(s.f, fcntl.LOCK_EX)
            def __exit__(s, *a):
                fcntl.flock(s.f, fcntl.LOCK_UN)
                s.f.close()
        return _L()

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
        row["t"] = time.time()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(row, separators=(",", ":")) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _totals(rows: list[dict]) -> dict[str, dict[str, float]]:
        spent: dict[str, float] = {}
        held: dict[str, tuple[str, float]] = {}
        for r in rows:
            k, a = r["kind"], r["alloc"]
            if k == "reserve":
                held[r["id"]] = (a, r["usd"])
            elif k == "charge":
                spent[a] = spent.get(a, 0.0) + r["usd"]
                held.pop(r.get("id", ""), None)
            elif k == "release":
                held.pop(r["id"], None)
        out = {a: {"spent": s, "reserved": 0.0} for a, s in spent.items()}
        for a, usd in held.values():
            out.setdefault(a, {"spent": 0.0, "reserved": 0.0})["reserved"] += usd
        return out

    def _cap(self, allocation: str) -> float:
        if allocation not in self.allocations:
            raise KeyError(f"unknown allocation {allocation!r}; known: {sorted(self.allocations)}")
        return self.allocations[allocation]

    def _admit(self, rows: list[dict], allocation: str, usd: float) -> None:
        cap = self._cap(allocation)
        t = self._totals(rows).get(allocation, {"spent": 0.0, "reserved": 0.0})
        committed = t["spent"] + t["reserved"]
        if committed + usd > cap + 1e-12:
            raise BudgetExceeded(allocation, cap, committed, usd)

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
            self._admit(self._rows(), allocation, usd)
            rid = uuid.uuid4().hex
            self._append({"kind": "reserve", "alloc": allocation, "id": rid, "usd": usd})
            return rid

    def settle(self, reservation: str, usage) -> float:
        """Record the real usage of a reserved call (always recorded, even if it exceeded the hold). Returns the
        dollars charged: token-priced, or 0 while a GPU clock covers the allocation (the tokens are still recorded)."""
        with self._locked():
            alloc = next((r["alloc"] for r in self._rows() if r["kind"] == "reserve" and r["id"] == reservation), None)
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
            alloc = next((r["alloc"] for r in self._rows() if r["kind"] == "reserve" and r["id"] == reservation), None)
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
            self._admit(self._rows(), allocation, usd)
            self._append({"kind": "charge", "alloc": allocation, "usd": usd, **extra})
        return usd

    def totals(self) -> dict[str, dict[str, float]]:
        """{allocation: {cap, spent, reserved, remaining}} for every allocation."""
        with self._locked():
            for a in list(self._gpu):
                self._accrue(a)
            t = self._totals(self._rows())
        out = {}
        for a, cap in self.allocations.items():
            s = t.get(a, {"spent": 0.0, "reserved": 0.0})
            out[a] = {"cap": cap, "spent": s["spent"], "reserved": s["reserved"],
                      "remaining": cap - s["spent"] - s["reserved"]}
        return out

    def spent(self, allocation: str | None = None) -> float:
        t = self.totals()
        return t[allocation]["spent"] if allocation else sum(v["spent"] for v in t.values())
