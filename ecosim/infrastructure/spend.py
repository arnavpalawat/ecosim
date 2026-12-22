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

Price model (default: per-token rates; why): the server is self-hosted and billed by GPU-second, but a per-call
GPU-second share is not measurable under 50-way batching (concurrent calls overlap), so per-call wall time x
$/GPU-hour would overcount ~50x or need a guessed divisor. Per-token rates are attributable per call, deterministic,
and let cached prompt tokens cost less. The rates are *calibrated* from $/GPU-hour / measured tokens-per-hour
(2.5 replaces the planning figure) and the true bill is covered separately: the crowd runner calls
``charge_gpu_seconds`` for run wall time (cold starts, idle) against the reserve allocation. Defaults below are
calibrated to the 2.1 smoke measurements (results/2.1-smoke.md): the planning figure is ~$0.0003 per step (A2), measured
$0.00020-0.00027 per step at concurrency 16-48 (but $0.00186 at concurrency 1). Derivation for a typical step of 4,000
prompt tokens (60% cached = 2,400 cached + 1,600 uncached) and 300 output tokens: the old placeholder rates
($0.30/$0.03/$1.20 per M) priced it at 1600*0.30 + 2400*0.03 + 300*1.20 = $0.00091, about 3x the measured cost, so
every rate is divided by 3 ($0.10/$0.01/$0.40 per M): 1600*0.10 + 2400*0.01 + 300*0.40 = $0.000304. Per-token rates
therefore assume the runner keeps >= 16 calls in flight; cold starts and idle time are charged separately via
``charge_gpu_seconds``.
Env overrides: ``ECOSIM_PRICE_PROMPT``, ``ECOSIM_PRICE_CACHED``, ``ECOSIM_PRICE_COMPLETION`` ($ per 1M tokens),
``ECOSIM_GPU_USD_PER_HOUR``.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

# PREREGISTRATION section 0. Sum = $20.00.
ALLOCATIONS: dict[str, float] = {
    "test1-dev": 1.00,
    "test1-runs": 5.00,
    "test2": 11.50,
    "reserve": 2.50,
}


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


class Meter:
    def __init__(self, ledger: str | Path | None = None, prices: Prices | None = None,
                 allocations: dict[str, float] | None = None):
        self.path = Path(ledger) if ledger else default_ledger_path()
        self.prices = prices or Prices.from_env()
        self.allocations = dict(allocations or ALLOCATIONS)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(self.path.name + ".lock")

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
    def estimate_usd(self, prompt_tokens: int, max_tokens: int) -> float:
        """Worst case for one call: all prompt tokens uncached, all max_tokens generated."""
        return (prompt_tokens * self.prices.prompt_per_m + max_tokens * self.prices.completion_per_m) / 1e6

    def reserve(self, allocation: str, usd: float) -> str:
        """Hold ``usd`` against the allocation before a call. Raises BudgetExceeded (nothing recorded) if it won't fit."""
        with self._locked():
            self._admit(self._rows(), allocation, usd)
            rid = uuid.uuid4().hex
            self._append({"kind": "reserve", "alloc": allocation, "id": rid, "usd": usd})
            return rid

    def settle(self, reservation: str, usage) -> float:
        """Record the real cost of a reserved call (always recorded, even if it exceeded the hold). Returns dollars."""
        usd = self.prices.cost(usage)
        with self._locked():
            alloc = next((r["alloc"] for r in self._rows() if r["kind"] == "reserve" and r["id"] == reservation), None)
            if alloc is None:
                raise KeyError(f"unknown reservation {reservation!r}")
            self._append({"kind": "charge", "alloc": alloc, "id": reservation, "usd": usd,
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
        if it would cross the allocation. Returns dollars charged."""
        usd = self.prices.cost(usage)
        return self._charge_usd(allocation, usd, {"prompt": usage.prompt_tokens, "cached": usage.cached_tokens,
                                                   "completion": usage.completion_tokens,
                                                   "latency_s": round(usage.latency_s, 3)})

    def charge_gpu_seconds(self, allocation: str, seconds: float, note: str = "") -> float:
        """Charge wall-clock GPU time (cold starts, idle, whole-run attribution) at ``gpu_usd_per_hour``."""
        return self._charge_usd(allocation, seconds * self.prices.gpu_usd_per_hour / 3600.0,
                                {"gpu_seconds": seconds, "note": note})

    def _charge_usd(self, allocation: str, usd: float, extra: dict) -> float:
        with self._locked():
            self._admit(self._rows(), allocation, usd)
            self._append({"kind": "charge", "alloc": allocation, "usd": usd, **extra})
        return usd

    def totals(self) -> dict[str, dict[str, float]]:
        """{allocation: {cap, spent, reserved, remaining}} for every allocation."""
        with self._locked():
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
