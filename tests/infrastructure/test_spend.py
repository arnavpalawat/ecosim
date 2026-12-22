import json
import multiprocessing as mp
import subprocess
from pathlib import Path

import pytest

from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import ALLOCATIONS, BudgetExceeded, Meter, Prices, default_ledger_path

P = Prices(prompt_per_m=1.0, cached_per_m=0.1, completion_per_m=2.0, gpu_usd_per_hour=3.6)


def test_allocations_match_preregistration():
    assert ALLOCATIONS == {"test1-dev": 1.00, "test1-runs": 5.00, "test2": 11.50, "reserve": 2.50}
    assert sum(ALLOCATIONS.values()) == pytest.approx(20.0)


def test_cost_and_totals(tmp_path):
    m = Meter(tmp_path / "l.jsonl", P)
    u = Usage(prompt_tokens=1_000_000, cached_tokens=500_000, completion_tokens=100_000)
    assert m.charge("test2", u) == pytest.approx(0.5 + 0.05 + 0.2)
    m.charge_gpu_seconds("reserve", 100)  # 3.6 $/h = 0.001 $/s
    t = m.totals()
    assert t["test2"]["spent"] == pytest.approx(0.75) and t["test2"]["remaining"] == pytest.approx(11.5 - 0.75)
    assert t["reserve"]["spent"] == pytest.approx(0.1)
    assert m.spent() == pytest.approx(0.85)


def test_exceeds_raises_without_recording(tmp_path):
    m = Meter(tmp_path / "l.jsonl", P, {"a": 1.0})
    m.charge("a", Usage(prompt_tokens=900_000))
    with pytest.raises(BudgetExceeded):
        m.charge("a", Usage(prompt_tokens=200_000))
    assert m.spent("a") == pytest.approx(0.9)
    m.charge("a", Usage(prompt_tokens=100_000))  # exactly hits the cap: allowed
    with pytest.raises(BudgetExceeded):
        m.charge("a", Usage(prompt_tokens=1))
    with pytest.raises(KeyError):
        m.charge("nope", Usage())


def test_reserve_settle_release(tmp_path):
    m = Meter(tmp_path / "l.jsonl", P, {"a": 1.0})
    r1 = m.reserve("a", 0.6)
    with pytest.raises(BudgetExceeded):
        m.reserve("a", 0.6)  # open reservation counts
    m.settle(r1, Usage(prompt_tokens=100_000))
    assert m.totals()["a"]["spent"] == pytest.approx(0.1) and m.totals()["a"]["reserved"] == 0
    r2 = m.reserve("a", 0.9)
    m.release(r2)
    assert m.totals()["a"]["remaining"] == pytest.approx(0.9)


def _worker(args):
    path, n = args
    m = Meter(path, P, {"a": 1.0})
    ok = 0
    for _ in range(n):
        try:
            m.charge("a", Usage(prompt_tokens=10_000))  # $0.01
            ok += 1
        except BudgetExceeded:
            pass
    return ok


def test_concurrent_processes_never_exceed(tmp_path):
    path = str(tmp_path / "l.jsonl")
    with mp.get_context("fork").Pool(8) as pool:
        oks = pool.map(_worker, [(path, 30)] * 8)  # 240 attempts of $0.01 against $1.00
    assert sum(oks) == 100
    m = Meter(path, P, {"a": 1.0})
    assert m.spent("a") == pytest.approx(1.0)
    assert len(Path(path).read_text().splitlines()) == 100


def test_ledger_env_and_git_default(tmp_path, monkeypatch):
    monkeypatch.setenv("ECOSIM_SPEND_LEDGER", str(tmp_path / "x.jsonl"))
    assert default_ledger_path() == tmp_path / "x.jsonl"
    monkeypatch.delenv("ECOSIM_SPEND_LEDGER")
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    assert default_ledger_path() == Path(common).parent / "data" / "spend" / "ledger.jsonl"


def test_default_prices_typical_step_matches_a2_planning_figure():
    # 4,000 prompt tokens (60% cached), 300 output tokens; A2 plans ~$0.0003 per step (results/2.1-smoke.md).
    usage = Usage(prompt_tokens=4000, completion_tokens=300, cached_tokens=2400, latency_s=1.0)
    assert Prices().cost(usage) == pytest.approx(0.0003, rel=0.2)


# ---------------------------------------------------------------- GPU-time accounting

class FakeTime:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _gpu_meter(tmp_path, cap=1.0):
    t = FakeTime()
    return t, Meter(tmp_path / "g.jsonl", P, {"a": cap, "b": cap}, clock=t)


def test_spent_equals_gpu_seconds_times_rate_with_tokens_recorded_at_zero_dollars(tmp_path):
    t, m = _gpu_meter(tmp_path)
    with m.gpu_clock("a", 0.001) as c:
        t.t += 30                                   # cold start: charged though no call ran
        r = m.reserve("a", 0.0001)
        t.t += 10
        m.settle(r, Usage(prompt_tokens=1_000_000, completion_tokens=500_000))  # tokens worth $2 at P
        t.t += 5
    assert m.spent("a") == pytest.approx(45 * 0.001)    # GPU seconds x rate, nothing from tokens
    assert (c.seconds, c.usd) == (pytest.approx(45), pytest.approx(0.045))
    rows = [json.loads(x) for x in open(m.path)]
    tok = [r for r in rows if r.get("prompt")]
    assert len(tok) == 1 and tok[0]["usd"] == 0.0 and tok[0]["prompt"] == 1_000_000 and tok[0]["token_usd"] > 1.0
    assert sum(r["gpu_seconds"] for r in rows if "gpu_seconds" in r) == pytest.approx(45)


def test_without_a_clock_tokens_are_priced_as_before(tmp_path):
    t, m = _gpu_meter(tmp_path)
    r = m.reserve("a", 0.5)
    t.t += 50
    assert m.settle(r, Usage(prompt_tokens=1_000_000)) == pytest.approx(1.0)
    assert m.spent("a") == pytest.approx(1.0)


def test_concurrent_holders_share_one_clock(tmp_path):
    t, m = _gpu_meter(tmp_path)
    with m.gpu_clock("a", 0.001):
        t.t += 10
        with m.gpu_clock("a", 0.001):
            t.t += 10
        t.t += 10
    assert m.spent("a") == pytest.approx(0.03)
    with m.gpu_clock("a", 0.001):
        with pytest.raises(ValueError):
            with m.gpu_clock("a", 0.002):
                pass
    with m.gpu_clock("b", 0.001):
        pass
    assert m.spent("b") == 0


def test_budget_exceeded_fires_before_the_cap_is_crossed_by_more_than_one_batch(tmp_path):
    t, m = _gpu_meter(tmp_path, cap=1.0)
    rate, batch, call_secs = 0.01, 16, 20.0   # 16 calls in flight, each taking 20 s: one batch = 20 s = $0.20
    stopped_at = None
    with m.gpu_clock("a", rate):
        for rnd in range(100):
            try:
                held = [m.reserve("a", m.estimate_usd(1000, 700, "a")) for _ in range(batch)]
            except BudgetExceeded:
                stopped_at = rnd
                break
            t.t += call_secs
            for r in held:
                m.settle(r, Usage(prompt_tokens=1000, completion_tokens=300))
    assert stopped_at is not None
    assert m.spent("a") <= 1.0 + rate * call_secs      # crossed by at most one in-flight batch's wall time
    assert m.totals()["a"]["reserved"] <= 1.0           # the failed reserve left no hold behind past the cap


def test_estimate_falls_back_to_tokens_then_uses_observed_gpu_dollars_per_call(tmp_path):
    t, m = _gpu_meter(tmp_path)
    tok = m.estimate_usd(1000, 700, "a")
    with m.gpu_clock("a", 0.01):
        assert m.estimate_usd(1000, 700, "a") == tok            # no data yet
        for _ in range(8):
            r = m.reserve("a", 0.001)
            t.t += 1.0
            m.settle(r, Usage(prompt_tokens=10))
        # 8 s elapsed, 8 calls: $0.01 per call, held at twice that
        assert m.estimate_usd(1000, 700, "a") == pytest.approx(0.02)
    assert m.estimate_usd(1000, 700, "a") == tok               # clock closed


def test_gpu_rate_from_env(monkeypatch):
    monkeypatch.delenv("ECOSIM_GPU_USD_PER_SECOND", raising=False)
    assert Prices(gpu_usd_per_hour=3.6).gpu_usd_per_second() == pytest.approx(0.001)
    monkeypatch.setenv("ECOSIM_GPU_USD_PER_SECOND", "0.5")
    assert Prices().gpu_usd_per_second() == 0.5
