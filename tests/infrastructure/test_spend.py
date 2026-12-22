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
