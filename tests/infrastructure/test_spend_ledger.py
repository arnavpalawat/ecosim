"""The spend ledger at crowd-run scale (2.1): flat cost per call, several processes on one file, reservations left by
dead processes, a GPU clock that survives a kill, old-format ledgers, and replaced or truncated files.

Every test writes to a ledger under ``tmp_path``. Nothing here touches the real ledger."""
import json
import logging
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from ecosim.infrastructure import spend
from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import BudgetExceeded, Meter, Prices

ROOT = Path(__file__).resolve().parents[2]
P = Prices(prompt_per_m=1.0, cached_per_m=0.1, completion_per_m=2.0, gpu_usd_per_hour=3.6)
STEP = Usage(prompt_tokens=4000, cached_tokens=2400, completion_tokens=300, latency_s=1.2)


def old_totals(rows):
    """The rule the meter used before it kept a book (a full re-read on every call), copied here as the reference."""
    spent, held = {}, {}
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


def old_format_rows(calls, alloc="a", t0=1_000_000.0):
    """``calls`` finished calls as the meter wrote them before this change: clock accrual, reserve, zero-dollar charge."""
    rows = []
    for i in range(calls):
        rid, t = uuid.uuid4().hex, t0 + i * 0.1
        rows.append({"kind": "charge", "alloc": alloc, "usd": 1.1e-7 * (1 + i % 7), "gpu_seconds": 0.1,
                     "note": "gpu clock", "t": t})
        rows.append({"kind": "reserve", "alloc": alloc, "id": rid, "usd": 0.0004, "t": t})
        rows.append({"kind": "charge", "alloc": alloc, "id": rid, "usd": 0.0, "token_usd": 0.0003, "prompt": 4000,
                     "cached": 2400, "completion": 300, "latency_s": 1.234, "t": t})
    return rows


def write_rows(path, rows, tail=""):
    Path(path).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows) + tail)


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def child(code, *args):
    """A separate Python process running ``code`` with the repo importable. It prints ``ready`` when set up."""
    p = subprocess.Popen([sys.executable, "-c", code, *map(str, args)], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    line = p.stdout.readline().strip()
    assert line.startswith("ready"), line
    return p, line


def kill9(p):
    p.send_signal(signal.SIGKILL)
    p.wait()
    p.stdout.close()


# ------------------------------------------------------------------------------------ speed

def _pair_seconds(path, batches=5, pairs=40):
    """Best-of-``batches`` time for one reserve+settle pair under a GPU clock (three rows, as in a crowd run)."""
    m = Meter(path, P, {"a": 1e9}, tick_seconds=0)
    best = float("inf")
    with m.gpu_clock("a", 1e-9):
        m.settle(m.reserve("a", 0.0004), STEP)      # the first operation reads the whole file once
        for _ in range(batches):
            t0 = time.perf_counter()
            for _ in range(pairs):
                m.settle(m.reserve("a", 0.0004), STEP)
            best = min(best, (time.perf_counter() - t0) / pairs)
    return best


@pytest.mark.slow
def test_cost_per_call_is_flat_in_the_number_of_rows(tmp_path):
    small, big, huge = tmp_path / "s.jsonl", tmp_path / "b.jsonl", tmp_path / "h.jsonl"
    write_rows(small, old_format_rows(667))        # about 2,000 rows
    write_rows(big, old_format_rows(13_334))       # about 40,000 rows
    write_rows(huge, old_format_rows(50_000))      # 150,000 rows: 50,000 prior calls
    t_small, t_big, t_huge = _pair_seconds(small), _pair_seconds(big), _pair_seconds(huge)
    assert t_big <= 3 * t_small, (t_small, t_big)
    # Target: under 2 ms per pair on a quiet machine (measured about 0.35 ms). The bound is generous for busy ones;
    # the old full re-read took about 700 ms here.
    assert t_huge < 0.02, t_huge


def test_only_the_appended_bytes_are_parsed(tmp_path, monkeypatch):
    path = tmp_path / "l.jsonl"
    write_rows(path, old_format_rows(300))
    m = Meter(path, P, {"a": 1e9})
    m.totals()
    fed = []
    real = spend._Book.feed
    monkeypatch.setattr(spend._Book, "feed", lambda self, data: (fed.append(len(data)), real(self, data))[1])
    other = Meter(path, P, {"a": 1e9})
    monkeypatch.setattr(spend._Book, "feed", real)
    rid = other.reserve("a", 0.25)                   # another meter (as another process would) appends a row
    monkeypatch.setattr(spend._Book, "feed", lambda self, data: (fed.append(len(data)), real(self, data))[1])
    assert m.totals()["a"]["reserved"] == 0.25
    assert fed == [len(Path(path).read_text().splitlines()[-1]) + 1]     # one row's bytes, not the file
    m.settle(rid, STEP)                              # and a reservation made elsewhere is known here
    assert other.totals()["a"]["reserved"] == 0


# ------------------------------------------------------------------------------------ several processes

CHARGE = Usage(prompt_tokens=15_625)     # $0.015625 = 2**-6 at P: sums of it are exact in floating point


def _calls_worker(args):
    path, n = args
    m = Meter(path, P, {"a": 1e9})
    for _ in range(n):
        m.settle(m.reserve("a", 0.03125), CHARGE)
    return m.balance("a")["spent"]


@pytest.mark.slow
def test_eight_processes_share_one_ledger_without_lost_or_torn_rows(tmp_path):
    path, procs, n = tmp_path / "l.jsonl", 8, 2000
    with mp.get_context("fork").Pool(procs) as pool:
        seen = pool.map(_calls_worker, [(str(path), n)] * procs)
    lines = Path(path).read_bytes().split(b"\n")
    assert lines[-1] == b"" and len(lines) - 1 == procs * n * 2      # every row whole, none missing
    rows = [json.loads(x) for x in lines[:-1]]                        # every line parses
    reserves = [r["id"] for r in rows if r["kind"] == "reserve"]
    charges = [r["id"] for r in rows if r["kind"] == "charge"]
    assert len(set(reserves)) == procs * n and sorted(reserves) == sorted(charges)
    assert len({r["owner"] for r in rows if r["kind"] == "reserve"}) == procs
    exact = procs * n * 0.015625
    t = Meter(path, P, {"a": 1e9}).totals()["a"]
    assert t["spent"] == exact and t["reserved"] == 0.0               # exact, not approximately
    assert Meter._totals(rows) == old_totals(rows) == {"a": {"spent": exact, "reserved": 0.0}}
    assert max(seen) == exact and all(0 < s <= exact for s in seen)   # each process's book kept up with the others


def _cap_worker(path):
    m = Meter(path, P, {"a": 1.0})
    done = 0
    while True:
        try:
            rid = m.reserve("a", 0.01)
        except BudgetExceeded:
            return done
        m.settle(rid, Usage(prompt_tokens=7812))      # $0.007812, below the $0.01 held
        done += 1


def test_the_cap_holds_at_every_row_with_eight_processes(tmp_path):
    path = tmp_path / "l.jsonl"
    with mp.get_context("fork").Pool(8) as pool:
        done = pool.map(_cap_worker, [str(path)] * 8)
    rows = read_rows(path)
    for i in range(1, len(rows) + 1):                 # replay: committed never passes the cap, at any point
        t = old_totals(rows[:i]).get("a", {"spent": 0.0, "reserved": 0.0})
        assert t["spent"] + t["reserved"] <= 1.0 + 1e-9, i
    t = Meter(path, P, {"a": 1.0}).totals()["a"]
    assert t["reserved"] == 0 and 0.9 < t["spent"] <= 1.0
    assert t["spent"] == pytest.approx(sum(done) * 0.007812)


# ------------------------------------------------------------------------------------ dead owners

HOLD = """
import sys, time
from ecosim.infrastructure.spend import Meter
m = Meter(sys.argv[1], allocations={"a": 1.0})
print("ready", m.reserve("a", 0.6), flush=True)
time.sleep(120)
"""


def test_a_killed_process_has_its_reservations_released_and_a_live_one_keeps_them(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(spend, "REAP_MIN_INTERVAL", 0.0)
    path = tmp_path / "l.jsonl"
    p, line = child(HOLD, path)
    try:
        rid = line.split()[1]
        m = Meter(path, P, {"a": 1.0})
        with caplog.at_level(logging.WARNING, logger="ecosim.spend"):
            with pytest.raises(BudgetExceeded):
                m.reserve("a", 0.6)                       # the owner is alive: its hold stands
            assert m.release_dead() == (0, 0.0)
        assert m.totals()["a"]["reserved"] == 0.6 and not caplog.records
        assert not [r for r in read_rows(path) if r["kind"] == "release"]
    finally:
        kill9(p)
    with caplog.at_level(logging.WARNING, logger="ecosim.spend"):
        mine = m.reserve("a", 0.6)                        # the same long-lived meter: it checks before refusing
    assert m.totals()["a"]["reserved"] == 0.6
    released = [r for r in read_rows(path) if r["kind"] == "release"]
    assert [r["id"] for r in released] == [rid] and released[0]["note"].startswith("dead owner ")
    assert len(caplog.records) == 1
    assert "released 1 reservation(s) worth $0.600000" in caplog.records[0].getMessage()
    assert Meter(path, P, {"a": 1.0}).release_dead() == (0, 0.0)     # this process is alive: ``mine`` is kept
    m.release(mine)


def test_a_new_meter_releases_dead_holds_on_its_first_operation(tmp_path, caplog):
    path = tmp_path / "l.jsonl"
    p, _ = child(HOLD, path)
    kill9(p)
    before = len(read_rows(path))
    with caplog.at_level(logging.WARNING, logger="ecosim.spend"):
        t = Meter(path, P, {"a": 1.0}).totals()["a"]      # even a read: the start of any meter
    assert t["reserved"] == 0 and t["remaining"] == 1.0
    assert len(read_rows(path)) == before + 1 and len(caplog.records) == 1
    assert old_totals(read_rows(path)) == {}              # old readers see the release too
    Meter(path, P, {"a": 1.0}).totals()
    assert len(read_rows(path)) == before + 1             # released once, not again


def test_only_provably_dead_owners_are_released(tmp_path):
    path = tmp_path / "l.jsonl"
    me = os.getpid()
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    holds = {"no-owner": None,                                  # a row from before owners existed
             "self": spend.owner_token(),
             "live-start-unknown": f"{me}:",                    # nothing to compare the start time with
             "garbled": "not-an-owner",
             "pid-reused": f"{me}:1.000000",                    # this pid, but a process that started long ago
             "pid-gone": f"{gone.pid}:123.000000"}
    rows = [{"kind": "reserve", "alloc": "a", "id": k, "usd": 0.1, "t": 1.0, **({"owner": o} if o else {})}
            for k, o in holds.items()]
    write_rows(path, rows)
    m = Meter(path, P, {"a": 1.0})
    assert m.totals()["a"]["reserved"] == pytest.approx(0.4)
    assert {r["id"] for r in read_rows(path) if r["kind"] == "release"} == {"pid-reused", "pid-gone"}
    assert spend.owner_token() == f"{me}:{spend._proc_start(me)}" and spend._proc_start(me)


# ------------------------------------------------------------------------------------ the durable GPU clock

CLOCK = """
import sys, time
from ecosim.infrastructure.spend import Meter
m = Meter(sys.argv[1], allocations={"a": 1e6}, tick_seconds=0.05)
with m.gpu_clock("a", 1.0):
    print("ready", flush=True)
    time.sleep(120)
"""


def test_kill_9_during_a_gpu_clock_leaves_the_accrued_charge(tmp_path):
    path = tmp_path / "l.jsonl"
    m = Meter(path, P, {"a": 1e6})
    start = m.balance("a")
    t0 = time.monotonic()
    p, _ = child(CLOCK, path)                        # $1 per second, written every 0.05 s
    t_ready = time.monotonic()
    time.sleep(0.8)
    kill9(p)
    t1 = time.monotonic()
    spent = m.spent("a")
    assert t1 - t_ready - 0.5 <= spent <= t1 - t0    # all but the last ticks; never more than the process lived
    gpu = [r for r in read_rows(path) if "gpu_seconds" in r]
    assert len(gpu) >= 5 and sum(r["usd"] for r in gpu) == pytest.approx(spent)
    time.sleep(0.2)
    assert m.spent("a") == spent                      # nothing keeps charging for a dead process
    # A caller that noted the snapshot time before the stage gets the stage's spend from the ledger alone.
    assert m.spent_between("a", start["t"]) == pytest.approx(spent)
    assert m.spent_between("a", start["t"], m.balance("a")["t"]) == pytest.approx(spent)


def test_ticks_and_a_clean_exit_never_charge_the_same_time_twice(tmp_path):
    path = tmp_path / "l.jsonl"
    m = Meter(path, P, {"a": 1e6}, tick_seconds=0.02)
    t0 = time.monotonic()
    with m.gpu_clock("a", 1.0) as c:
        time.sleep(0.3)
    wall = time.monotonic() - t0
    gpu = [r for r in read_rows(path) if "gpu_seconds" in r]
    assert len(gpu) >= 4                                               # ticked while held
    assert sum(r["gpu_seconds"] for r in gpu) == pytest.approx(c.seconds)
    assert 0.3 <= c.seconds <= wall and m.spent("a") == pytest.approx(c.usd)
    assert m._tick_stop is None
    time.sleep(0.1)
    assert len([r for r in read_rows(path) if "gpu_seconds" in r]) == len(gpu)   # the ticker stopped with the clock


def test_no_ticker_without_a_clock_and_it_can_be_turned_off(tmp_path, monkeypatch):
    m = Meter(tmp_path / "l.jsonl", P, {"a": 1.0}, tick_seconds=0)
    with m.gpu_clock("a", 0.001):
        assert m._tick_stop is None
    monkeypatch.setenv("ECOSIM_GPU_TICK_SECONDS", "7.5")
    assert Meter(tmp_path / "l.jsonl", P).tick_seconds == 7.5
    monkeypatch.delenv("ECOSIM_GPU_TICK_SECONDS")
    assert Meter(tmp_path / "l.jsonl", P).tick_seconds == spend.DEFAULT_TICK_SECONDS


# ------------------------------------------------------------------------------------ stage spend

def test_balance_and_spent_between(tmp_path):
    m = Meter(tmp_path / "l.jsonl", P, {"a": 10.0, "b": 10.0})
    b0 = m.balance("a")
    assert b0 == {"cap": 10.0, "spent": 0.0, "reserved": 0.0, "remaining": 10.0, "t": b0["t"]}
    m.charge("a", Usage(prompt_tokens=250_000))
    m.charge("b", Usage(prompt_tokens=1_000_000))
    b1 = m.balance("a")
    rid = m.reserve("a", 1.0)
    m.charge("a", Usage(prompt_tokens=500_000))
    b2 = m.balance("a")
    assert (b1["spent"], b2["spent"], b2["reserved"], b2["remaining"]) == (0.25, 0.75, 1.0, 8.25)
    assert b0["t"] < b1["t"] < b2["t"]
    assert m.spent_between("a", b0["t"], b1["t"]) == 0.25
    assert m.spent_between("a", b1["t"], b2["t"]) == 0.5
    assert m.spent_between("a", b0["t"]) == 0.75 == b2["spent"] - b0["spent"]
    assert m.spent_between("b", b0["t"]) == 1.0 and m.spent_between("a", b2["t"]) == 0.0
    assert m.spent_between("a", 0.0, b0["t"]) == 0.0
    assert Meter(m.path, P, {"a": 10.0}).spent_between("a", b1["t"], b2["t"]) == 0.5    # from the file alone
    with pytest.raises(KeyError):
        m.balance("nope")
    m.release(rid)


def test_spent_between_accrues_a_held_clock_and_copes_with_row_times_out_of_order(tmp_path):
    t = [100.0]
    m = Meter(tmp_path / "g.jsonl", P, {"a": 10.0}, clock=lambda: t[0], tick_seconds=0)
    with m.gpu_clock("a", 0.001):
        b0 = m.balance("a")
        t[0] += 40
        assert m.spent_between("a", b0["t"]) == pytest.approx(0.04)       # time held so far, not yet written
    path = tmp_path / "o.jsonl"
    write_rows(path, [{"kind": "charge", "alloc": "a", "usd": u, "t": when}
                      for u, when in [(1.0, 50.0), (2.0, 30.0), (4.0, 40.0), (8.0, 60.0)]])   # a clock stepped back
    m = Meter(path, P, {"a": 100.0})
    assert m.spent_between("a", 30.0, 50.0) == 5.0 and m.spent_between("a", 0.0, 30.0) == 2.0
    assert m.spent_between("a", 0.0) == 15.0 == m.spent("a")


# ------------------------------------------------------------------------------------ old ledgers, damaged files

def test_an_old_format_ledger_loads_with_identical_totals_and_is_not_rewritten(tmp_path):
    path = tmp_path / "l.jsonl"
    rows = old_format_rows(400, "a") + old_format_rows(50, "b")
    rows.append({"kind": "reserve", "alloc": "a", "id": "open-1", "usd": 0.1, "t": 5.0})      # never settled
    rows.append({"kind": "reserve", "alloc": "b", "id": "open-2", "usd": 0.3, "t": 5.0})
    rows.append({"kind": "reserve", "alloc": "b", "id": "let-go", "usd": 0.7, "t": 5.0})
    rows.append({"kind": "release", "alloc": "b", "id": "let-go", "t": 6.0})
    rows.append({"kind": "charge", "alloc": "c", "usd": 0.0421, "gpu_seconds": 35.3, "note": "cold start", "t": 7.0})
    write_rows(path, rows, tail='{"kind":"charge","alloc":"a","usd":9')                       # a torn last line
    raw = path.read_bytes()
    want = old_totals(rows)
    assert want["a"]["reserved"] == 0.1 and want["b"]["reserved"] == 0.3
    m = Meter(path, P, {"a": 10.0, "b": 10.0, "c": 10.0})
    got = m.totals()
    assert {a: {"spent": v["spent"], "reserved": v["reserved"]} for a, v in got.items()} == want   # bit for bit
    assert Meter._totals(m._rows()) == want
    assert path.read_bytes() == raw                    # reading changed nothing (unowned holds are never released)
    m.settle("open-1", Usage(prompt_tokens=1_000_000))                   # an old reservation can still be settled
    lines = path.read_text().splitlines()              # ...and the new row was not glued onto the torn line
    assert len(lines) == len(rows) + 2
    assert json.loads(lines[-1])["id"] == "open-1" and lines[-2] == '{"kind":"charge","alloc":"a","usd":9'
    assert m.totals()["a"]["spent"] == want["a"]["spent"] + 1.0 and m.totals()["a"]["reserved"] == 0
    assert Meter(path, P, {"a": 10.0}).totals()["a"]["spent"] == want["a"]["spent"] + 1.0


def test_a_truncated_replaced_or_rewritten_ledger_is_read_again(tmp_path, caplog):
    path = tmp_path / "l.jsonl"
    m = Meter(path, P, {"a": 100.0})
    for _ in range(4):
        m.charge("a", Usage(prompt_tokens=1_000_000))
    assert m.spent("a") == 4.0
    lines = path.read_text().splitlines(keepends=True)
    with caplog.at_level(logging.WARNING, logger="ecosim.spend"):
        with open(path, "r+") as f:                     # truncated in place: same file, shorter
            f.truncate(len(lines[0]) + len(lines[1]))
        assert m.spent("a") == 2.0
        m.charge("a", Usage(prompt_tokens=1_000_000))
        assert m.spent("a") == 3.0 == Meter(path, P, {"a": 100.0}).spent("a")

        longer = tmp_path / "new.jsonl"                 # replaced by another file (a restore, an editor's save)
        write_rows(longer, [{"kind": "charge", "alloc": "a", "usd": 0.5, "t": 1.0}] * 9)
        os.replace(longer, path)
        assert m.spent("a") == 4.5

        size = path.stat().st_size                      # rewritten in place, and not shorter than before
        row = json.dumps({"kind": "charge", "alloc": "a", "usd": 0.25, "t": 2.0}, separators=(",", ":")) + "\n"
        with open(path, "r+") as f:
            f.write(row * (size // len(row) + 1))
        assert path.stat().st_size >= size
        assert m.spent("a") == 0.25 * (size // len(row) + 1)

        path.unlink()                                   # gone: an empty ledger
        assert m.spent("a") == 0.0
        m.charge("a", Usage(prompt_tokens=1_000_000))
        assert m.spent("a") == 1.0
    assert sum("reading it again in full" in r.getMessage() for r in caplog.records) == 3
