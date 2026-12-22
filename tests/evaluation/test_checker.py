"""Checker tier tests (micro-phase 3.5). Quick: sampling and agreement maths. Slow: the real browser, a scripted fake
LLM on the mock store, no model calls."""
from __future__ import annotations

import asyncio
import copy
import json
import subprocess
from pathlib import Path

import pytest

from ecosim.evaluation import checker as C
from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import BudgetExceeded


# run_crowd checks that the prompt commit is the current commit (orchestrator.check_prompt_commit)
PC = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                    cwd=Path(__file__).resolve().parent).stdout.strip()


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- sampling (quick)

def rec(i, version="A", end="checkout", first=True):
    return {"session_id": f"c/p{i}/{version}", "page_version": version,
            "outcome": {"end": end, "first_step": first}}


def population():
    recs = [rec(i, "A") for i in range(60)] + [rec(100 + i, "B") for i in range(60)]
    recs += [rec(200 + i, "A", "leave", False) for i in range(20)]
    recs += [rec(300, "B", "error", False), rec(301, "B", "step_cap", False)]       # rare endings
    return recs


def test_sample_is_deterministic_and_order_free():
    recs = population()
    a = C.choose_sample(recs, 0.10, seed=1)
    b = C.choose_sample(list(reversed(recs)), 0.10, seed=1)
    assert {r["session_id"] for r in a} == {r["session_id"] for r in b}
    assert a == C.choose_sample(recs, 0.10, seed=1)
    assert {r["session_id"] for r in a} != {r["session_id"] for r in C.choose_sample(recs, 0.10, seed=2)}


def test_sample_is_stratified_and_sized():
    recs = population()
    s = C.choose_sample(recs, 0.10, seed=0)
    keys = {(r["page_version"], r["outcome"]["end"], r["outcome"]["first_step"]) for r in s}
    assert keys == {(r["page_version"], r["outcome"]["end"], r["outcome"]["first_step"]) for r in recs}  # none absent
    assert round(0.10 * len(recs)) <= len(s) <= round(0.10 * len(recs)) + 5
    assert len({r["session_id"] for r in s}) == len(s)
    by = {v: sum(r["page_version"] == v for r in s) for v in "AB"}
    assert by["A"] >= 5 and by["B"] >= 5


def test_sample_rejects_bad_input():
    with pytest.raises(ValueError):
        C.choose_sample(population(), 0)
    with pytest.raises(ValueError):
        C.choose_sample([rec(1), rec(1)], 0.5)


# ---------------------------------------------------------------- agreement maths (quick)

def test_kappa_hand_cases():
    assert C.cohens_kappa("aabb", "aabb") == pytest.approx(1.0)
    # po = 0.5, pe = 0.5 -> 0
    assert C.cohens_kappa("aabb", "abab") == pytest.approx(0.0)
    # classic 2x2: 20 aa, 5 ab, 10 ba, 15 bb: po=.7, pe=(25*30+25*20)/2500=.5 -> .4
    a = ["a"] * 25 + ["b"] * 25
    b = ["a"] * 20 + ["b"] * 5 + ["a"] * 10 + ["b"] * 15
    assert C.cohens_kappa(a, b) == pytest.approx(0.4)
    assert C.cohens_kappa("aaaa", "aaaa") is None and C.cohens_kappa([], []) is None
    with pytest.raises(ValueError):
        C.cohens_kappa("ab", "a")


def step(ct, kt, exact):
    return {"crowd_type": ct, "checker_type": kt, "type_match": ct == kt, "exact_match": exact}


def test_report_maths_by_version():
    s1 = C.SessionStepCheck("s1", "A", steps=[step("click_other", "click_other", True),
                                              step("read", "click_other", False),
                                              step("leave", "leave", True)])
    s2 = C.SessionStepCheck("s2", "B", steps=[step("click_other", "invalid", False)], excluded=1,
                            mismatch={"step": 1, "reason": "obs_hash differs on replay", "expected": "x", "got": "y"})
    sc = C.StepCheck(sessions=[s1, s2], usd=0.01, usage=Usage(10, 0, 5, 0, 4))
    oc = C.OutcomeCheck(rows=[
        {"session_id": "s1", "page_version": "A", "crowd": {"end": "leave", "first_step": True, "add_to_cart": True},
         "checker": {"end": "leave", "first_step": True, "add_to_cart": False}},
        {"session_id": "s2", "page_version": "B", "crowd": {"end": "leave", "first_step": False, "add_to_cart": False},
         "checker": {"end": "checkout", "first_step": False, "add_to_cart": False}}], usd=0.02, calls=6, steps=6)
    rep = C.agreement_report(sc, oc, checker_model="m", crowd_model="c")
    a, b, al = rep["steps"]["A"], rep["steps"]["B"], rep["steps"]["all"]
    assert (a["type_agreement"]["k"], a["type_agreement"]["n"]) == (2, 3)
    assert (a["exact_agreement"]["k"], a["exact_agreement"]["n"]) == (2, 3)
    assert b["checker_invalid"] == 1 and b["excluded_crowd_failed_steps"] == 1
    assert b["replay_mismatches"] == [{"session_id": "s2", **s2.mismatch}]
    assert (al["type_agreement"]["k"], al["type_agreement"]["n"]) == (2, 4)
    assert al["by_crowd_type"]["click_other"] == {"n": 2, "type_match": 1, "exact_match": 1,
                                                  "checker": {"click_other": 1, "invalid": 1}}
    assert al["by_crowd_type"]["read"]["checker"] == {"click_other": 1} and list(al["by_crowd_type"]) == sorted(al["by_crowd_type"])
    assert sum(b["n"] for b in al["by_crowd_type"].values()) == al["steps"]
    assert "| click_other | 2 | 50.0% | 1 | 1 | click_other 1, invalid 1 |" in C.render_markdown(rep)
    assert rep["outcomes"]["all"]["end"]["k"] == 1 and rep["outcomes"]["all"]["add_to_cart"]["k"] == 1
    assert rep["outcomes"]["all"]["all_three"]["k"] == 0 and rep["outcomes"]["A"]["first_step"]["k"] == 1
    lo, hi = rep["outcomes"]["all"]["end"]["ci95"]
    assert lo < 0.5 < hi
    assert rep["cost"]["usd"] == pytest.approx(0.03) and rep["cost"]["checked_steps"] == 4
    assert "Descriptive only" in rep["label"] and "can't override" not in rep["label"]
    assert "Descriptive only" in C.render_markdown(rep)
    json.dumps(rep)


# ---------------------------------------------------------------- review fixes (quick)

def b_rec(i, steps=3, forked_at=None, end="checkout", first=True):
    r = rec(i, "B", end, first)
    r["steps"] = [{"step": k} for k in range(steps)]
    r["forked_from"] = None if forked_at is None else {"session_id": f"c/p{i}/A", "step": forked_at}
    return r


class _NullBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def test_relabelled_never_exposed_copies_are_detected_and_left_out_of_the_sample(monkeypatch):
    never, exposed, plain = b_rec(1, 3, forked_at=3), b_rec(2, 6, forked_at=3), b_rec(3, 3)
    assert C.is_relabelled_copy(never) and not C.is_relabelled_copy(exposed) and not C.is_relabelled_copy(plain)
    assert not C.is_relabelled_copy(rec(4, "A"))
    seen = {}

    async def fake_steps(store, records, **kw):
        seen["ids"] = [r["session_id"] for r in records]
        return C.StepCheck()
    monkeypatch.setattr(C, "check_steps", fake_steps)
    pop = [b_rec(i, 3, forked_at=3) for i in range(40)] + [b_rec(100 + i, 6, forked_at=3) for i in range(20)] \
        + [rec(200 + i, "A") for i in range(20)]
    rep = run(C.check(None, pop, llm=None, frac=0.5, mode="steps", checker_model="m", seed=7, pool="edits (2 files)"))
    assert rep["sample"]["excluded_relabelled"] == 40 and rep["sample"]["population"] == 40
    assert not any(i.startswith("c/p") and int(i.split("/p")[1].split("/")[0]) < 40 for i in seen["ids"])
    assert rep["sample"]["seed"] == 7 and rep["sample"]["frac"] == 0.5 and rep["sample"]["mode"] == "steps"
    assert rep["sample"]["pool"] == "edits (2 files)"
    assert "excluded_relabelled: 40" in C.render_markdown(rep) and "seed: 7" in C.render_markdown(rep)


def test_a_browser_exception_in_one_session_does_not_lose_the_others(monkeypatch):
    async def fake_session(env, rec, llm, **kw):
        if rec["session_id"].endswith("p1/A"):
            raise RuntimeError("page crashed")
        return C.SessionStepCheck(rec["session_id"], rec["page_version"],
                                  steps=[{"step": 0, "crowd_type": "click_other", "checker_type": "click_other",
                                          "type_match": True, "exact_match": True}])
    monkeypatch.setattr(C, "_check_session", fake_session)
    recs = [rec(i, "A") for i in range(4)]
    sc = run(C.check_steps(None, recs, llm=None, concurrency=2, browser_factory=_NullBrowser, apply_fn=lambda *a: None))
    assert len(sc.sessions) == 3 and [f["session_id"] for f in sc.failed] == ["c/p1/A"]
    assert "RuntimeError: page crashed" in sc.failed[0]["error"]
    rep = C.agreement_report(sc, checker_model="m")
    assert rep["steps"]["all"]["sessions"] == 3 and rep["failed"][0]["session_id"] == "c/p1/A"
    assert "Sessions that raised (1" in C.render_markdown(rep)


def test_outcome_mode_also_collects_a_sessions_exception(monkeypatch):
    calls = []

    async def fake_run_session(browser, llm, persona, cfg, **kw):
        calls.append(cfg.seed)
        if cfg.seed == 1:
            raise RuntimeError("boom")
        return {"outcome": {"end": "leave", "first_step": False, "add_to_cart": False},
                "usage": {"calls": 1, "usd": 0.0}, "steps": [{}]}
    recs = []
    for i in range(3):
        r = rec(i, "A")
        r.update(seed=i, persona=None, edit=None, entry_path="/index.html", variant="full")
        r["outcome"].update(add_to_cart=False)
        recs.append(r)

    async def no_changed(*a):
        return None
    monkeypatch.setattr("ecosim.simulation.orchestrator.compute_changed_ids", no_changed)
    store = type("S", (), {"slug": "x"})()
    oc = run(C.check_outcomes(store, recs, llm=None, model="m", prompt_commit="p", concurrency=1,
                              browser_factory=_NullBrowser, apply_fn=lambda *a: type("V", (), {"url": "http://x",
                              "close": lambda self: None})(), run_session=fake_run_session))
    assert len(oc.rows) == 2 and len(oc.failed) == 1 and oc.failed[0]["session_id"] == "c/p1/A"


def test_the_cli_takes_seed_fraction_mode_and_pool_and_refuses_unfinished_stages(tmp_path, capsys, monkeypatch):
    def plain(path):
        return [json.loads(x) for x in open(path) if x.strip()]
    monkeypatch.setattr("ecosim.simulation.episode_logger.read_jsonl", plain)
    base = [rec(i, "A") for i in range(30)]
    edit = [b_rec(100 + i, 3, forked_at=3) for i in range(10)] + [b_rec(200 + i, 6, forked_at=3) for i in range(10)]
    (tmp_path / "baseline.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    (tmp_path / "baseline.done.json").write_text("{}")
    (tmp_path / "edit-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in edit))
    with pytest.raises(SystemExit, match="edit-x.done.json"):
        C.load_pool(tmp_path, "baseline,edits")                                  # an unfinished stage is not sampled
    (tmp_path / "edit-x.done.json").write_text("{}")
    recs, used = C.load_pool(tmp_path, "baseline,edits")
    assert len(recs) == 50 and len(used) == 2
    args = ["--dir", str(tmp_path), "--pool", "baseline,edits", "--checker-model", "m", "--dry-run",
            "--sample-seed", "3", "--fraction", "0.5", "--mode", "both"]
    assert C.main(args + ["--allocation", "reserve"]) == 0
    out = capsys.readouterr().out
    assert "10 relabelled never-exposed copies excluded" in out and "seed 3, fraction 0.5, mode both" in out
    with pytest.raises(SystemExit):                                              # no default allocation, not even test2
        C.main(args)
    assert "--allocation" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        C.main(args + ["--allocation", "not-an-allocation"])


def test_checker_client_sends_thinking_off_through_the_real_complete_path(monkeypatch):
    """A real HTTP round trip to a local server: ``complete`` passes ``_post`` a deadline, and the override must take
    it (it once did not, so every checker call would have raised TypeError)."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            out = json.dumps({"choices": [{"message": {"content": '{"a": "x"}'}}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for k, v in {"ECOSIM_LLM_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "ECOSIM_LLM_MODEL": "m",
                     "ECOSIM_LLM_API_KEY": "k"}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv("ECOSIM_LLM_EXTRA_BODY", raising=False)
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}}
        out, u = C.checker_client_from_env().complete([{"role": "user", "content": "hi"}], schema, max_tokens=7)
        assert out == {"a": "x"} and u.completion_tokens == 5
        auth, body = seen[0]
        assert auth == "Bearer k" and body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 7 and body["response_format"]["type"] == "json_schema"
        C.checker_client_from_env(thinking=True).complete([{"role": "user", "content": "hi"}], schema, max_tokens=7)
        assert "chat_template_kwargs" not in seen[1][1]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- spend: allocation and the GPU clock (quick)

RATE = 0.001192


class _Time:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _metered(tmp_path, monkeypatch, seconds_per_session=10.0):
    """A meter on a temp ledger with a fake clock, and a fake session that makes one metered call and takes time."""
    from dataclasses import replace
    from ecosim.infrastructure.spend import Meter, Prices
    now = _Time()
    meter = Meter(tmp_path / "ledger.jsonl", prices=replace(Prices(), gpu_usd_per_hour=RATE * 3600.0), clock=now)

    async def fake_session(env, rec, llm, *, meter, allocation, **kw):
        now.t += seconds_per_session
        u = Usage(4000, 2400, 300, 2.0)
        meter.charge(allocation, u)
        return C.SessionStepCheck(rec["session_id"], rec["page_version"], usage=u,
                                  steps=[{"step": 0, "crowd_type": "click_other", "checker_type": "click_other",
                                          "type_match": True, "exact_match": True}])
    monkeypatch.setattr(C, "_check_session", fake_session)
    return meter, now


def _ledger(meter):
    return [json.loads(x) for x in open(meter.path) if x.strip()]


def test_gpu_clock_makes_the_ledger_equal_gpu_seconds_times_rate(tmp_path, monkeypatch):
    meter, now = _metered(tmp_path, monkeypatch)
    recs = [rec(i, "A") for i in range(3)]
    rep = run(C.check(None, recs, llm=None, frac=1.0, checker_model="m", meter=meter, allocation="reserve",
                      gpu_clock=True, gpu_usd_per_second=RATE, cold_start_seconds=200.0, concurrency=1,
                      browser_factory=_NullBrowser, apply_fn=lambda *a: None))
    rows = _ledger(meter)
    assert {r["alloc"] for r in rows} == {"reserve"}                             # nothing lands on test2
    calls = [r for r in rows if "prompt" in r]
    assert len(calls) == 3 and all(r["usd"] == 0 and r["token_usd"] > 0 for r in calls)   # tokens kept, at $0
    c = rep["cost"]
    assert c["gpu"]["seconds"] == pytest.approx(30.0) and c["gpu"]["usd_per_second"] == RATE
    assert c["cold_start"] == {"seconds": 200.0, "usd": pytest.approx(200.0 * RATE)}
    assert c["usd"] == pytest.approx(230.0 * RATE) and c["usd_per_step"] == pytest.approx(230.0 * RATE / 3)
    assert meter.spent("reserve") == pytest.approx(230.0 * RATE) and meter.spent("test2") == 0
    assert sum(r.get("gpu_seconds", 0) for r in rows) == pytest.approx(230.0)    # every charged dollar is a GPU second
    assert c["allocation"] == "reserve" and c["token_usd"] == pytest.approx(3 * calls[0]["token_usd"])
    assert c["checker_calls"] == 3                                               # one per call, no phantom calls
    md = C.render_markdown(rep)
    assert "GPU clock: 30.0 s" in md and "allocation `reserve`" in md and "not charged" in md


def test_without_the_clock_the_report_says_token_prices(tmp_path, monkeypatch):
    meter, now = _metered(tmp_path, monkeypatch)
    rep = run(C.check(None, [rec(0, "A")], llm=None, frac=1.0, checker_model="m", meter=meter, allocation="reserve",
                      concurrency=1, browser_factory=_NullBrowser, apply_fn=lambda *a: None))
    assert rep["cost"]["basis"].startswith("token prices") and "gpu" not in rep["cost"]
    assert meter.spent("reserve") == pytest.approx(rep["cost"]["usd"]) and rep["cost"]["usd"] > 0
    with pytest.raises(ValueError, match="needs a meter"):
        run(C.check(None, [rec(0, "A")], llm=None, frac=1.0, checker_model="m", gpu_clock=True))


def test_cold_start_is_charged_once_in_both_mode_and_a_full_budget_stops_before_any_call(tmp_path, monkeypatch):
    meter, now = _metered(tmp_path, monkeypatch)
    seen = []

    async def steps(store, sample, **kw):
        seen.append(("steps", kw.get("cold_start_seconds", 0.0)))
        return C.StepCheck()

    async def outcomes(store, sample, **kw):
        seen.append(("outcomes", kw.get("cold_start_seconds", 0.0)))
        return C.OutcomeCheck()
    monkeypatch.setattr(C, "check_steps", steps)
    monkeypatch.setattr(C, "check_outcomes", outcomes)
    rep = run(C.check(None, [rec(0, "A")], llm=None, frac=1.0, mode="both", checker_model="m", meter=meter,
                      allocation="reserve", gpu_clock=True, gpu_usd_per_second=RATE, cold_start_seconds=100.0))
    assert seen == [("steps", 0.0), ("outcomes", 0.0)]
    assert [r["gpu_seconds"] for r in _ledger(meter) if r.get("note") == "checker cold start"] == [100.0]
    assert meter.spent("reserve") == pytest.approx(100.0 * RATE) and rep["stopped"] is None
    seen.clear()
    rep = run(C.check(None, [rec(0, "A")], llm=None, frac=1.0, mode="both", checker_model="m", meter=meter,
                      allocation="reserve", gpu_clock=True, gpu_usd_per_second=RATE, cold_start_seconds=5000.0))
    assert rep["stopped"] == "budget" and seen == [] and rep["cost"]["cold_start"]["usd"] == 0.0
    assert meter.spent("reserve") == pytest.approx(100.0 * RATE)                 # the refused charge was not recorded


def test_the_cli_charges_the_named_allocation_by_gpu_time_and_refuses_to_guess_the_rate(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("ecosim.simulation.episode_logger.read_jsonl",
                        lambda path: [json.loads(x) for x in open(path) if x.strip()])
    pool = tmp_path / "smoke.jsonl"
    pool.write_text("".join(json.dumps(rec(i, "A")) + "\n" for i in range(3)))
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("ECOSIM_SPEND_LEDGER", str(ledger))
    monkeypatch.delenv("ECOSIM_GPU_USD_PER_SECOND", raising=False)
    monkeypatch.delenv("ECOSIM_GPU_USD_PER_HOUR", raising=False)
    args = ["--dir", str(tmp_path / "out"), "--pool", str(pool), "--checker-model", "m", "--fraction", "1.0",
            "--allocation", "reserve", "--out", str(tmp_path / "rep")]
    with pytest.raises(SystemExit, match="no GPU price"):
        C.main(args)
    assert not ledger.exists()                                                   # refused before anything was charged

    got = {}

    async def fake_check(store, recs, **kw):
        got.update(kw)
        with kw["meter"].gpu_clock(kw["allocation"], kw["gpu_usd_per_second"]) as clock:
            kw["meter"].charge(kw["allocation"], Usage(4000, 2400, 300, 2.0))
            usd_cold = kw["meter"].charge_gpu_seconds(kw["allocation"], kw["cold_start_seconds"], "checker cold start")
        return {"stopped": None, "cost": {"usd": clock.usd + usd_cold, "gpu": {"seconds": clock.seconds},
                                          "cold_start": {"seconds": kw["cold_start_seconds"], "usd": usd_cold}}}
    monkeypatch.setattr(C, "check", fake_check)
    monkeypatch.setattr(C, "render_markdown", lambda rep: "md")
    monkeypatch.setattr(C, "checker_client_from_env", lambda: None)
    monkeypatch.setattr("ecosim.world.store.load_store", lambda slug: None)
    monkeypatch.setenv("ECOSIM_GPU_USD_PER_SECOND", "0.000553")                  # the flag wins over the environment
    assert C.main(args + ["--gpu-usd-per-second", str(RATE), "--cold-start-seconds", "100"]) == 0
    assert got["allocation"] == "reserve" and got["gpu_clock"] is True and got["gpu_usd_per_second"] == RATE
    rows = [json.loads(x) for x in open(ledger) if x.strip()]
    assert {r["alloc"] for r in rows} == {"reserve"}
    cold = [r for r in rows if r.get("note") == "checker cold start"]
    assert len(cold) == 1 and cold[0]["usd"] == pytest.approx(100 * RATE)        # the same rate as the clock's
    assert sum(r["usd"] for r in rows) == pytest.approx(sum(r.get("gpu_seconds", 0) for r in rows) * RATE)
    assert "charged to reserve" in capsys.readouterr().out
    monkeypatch.setenv("ECOSIM_GPU_USD_PER_SECOND", "0.000553")                  # without the flag, the environment
    assert C.main(args) == 0 and got["gpu_usd_per_second"] == 0.000553


# ---------------------------------------------------------------- the real browser (slow)

slow = pytest.mark.slow


@pytest.fixture(scope="module")
def crowd(tmp_path_factory):
    pytest.importorskip("playwright")
    from ecosim.profile.profile_sampler import sample
    from ecosim.simulation import orchestrator as O
    from ecosim.simulation.episode_logger import read_jsonl
    from ecosim.world.store import load_store
    from tests.policy.test_llm_policy import FakeLLM, shopper
    store = load_store("tamsin-hollow")
    out = tmp_path_factory.mktemp("crowd") / "crowd.jsonl"
    run(O.run_crowd(store, {"A": None}, sample(3, 0), llm=FakeLLM(lambda pg, n: shopper(pg)), crowd_id="chk",
                    out_path=out, model="fake", prompt_commit=PC, seed=3, concurrency=3))
    recs = list(read_jsonl(out))
    assert len(recs) == 3 and all(r["outcome"]["end"] == "checkout" for r in recs)
    return store, recs


def checker_llm(disagree_on="/cart.html", budget_after=None):
    from tests.policy.test_llm_policy import FakeLLM, act, shopper

    def script(pg, n):
        if budget_after is not None and n >= budget_after:
            return BudgetExceeded("test2", 1.0, 1.0, 0.1)
        return act(type="read") if pg.path == disagree_on else shopper(pg)
    return FakeLLM(script)


@slow
def test_teacher_forced_on_real_sessions(crowd):
    store, recs = crowd
    llm = checker_llm()
    sc = run(C.check_steps(store, recs, llm=llm, concurrency=3))
    assert sc.stopped is None and sc.failed == [] and len(sc.sessions) == 3
    for s in sc.sessions:
        assert s.mismatch is None and len(s.steps) == 7
        assert [x["type_match"] for x in s.steps] == [True] * 6 + [False]
        assert s.steps[-1]["checker_type"] == "read" and s.steps[-1]["crowd_type"] == "click_purchase"
        assert s.steps[2]["crowd_type"] == "select_option" and s.steps[2]["exact_match"]
        assert s.steps[4]["crowd_type"] == "click_purchase" and s.steps[4]["checker_type"] == "click_purchase"
    assert len(llm.calls) == 21
    # the prompt is the one the crowd model saw: same system text and persona block as a fresh build
    assert llm.calls[0]["messages"][0]["role"] == "system" and "Previous state: (none: just arrived)" in \
        llm.calls[0]["messages"][2]["content"]
    rep = C.agreement_report(sc, checker_model="fake")
    assert rep["steps"]["all"]["type_agreement"]["k"] == 18 and rep["steps"]["all"]["type_agreement"]["n"] == 21
    assert rep["steps"]["all"]["kappa_metric_type"]["value"] is not None


@slow
def test_prompt_equals_the_crowds_prompt(crowd):
    """Same history and previous state at step 4 as the crowd's own call (the fake crowd ran with seed 3)."""
    store, recs = crowd
    from tests.policy.test_llm_policy import FakeLLM, shopper
    sc_llm = FakeLLM(lambda pg, n: shopper(pg))
    run(C.check_steps(store, recs[:1], llm=sc_llm, concurrency=1))
    last = sc_llm.calls[4]["messages"][2]["content"]
    assert "So far:" in last and "1. click" in last and "4. select_option" in last
    assert json.dumps(recs[0]["steps"][3]["state"], separators=(",", ":")) in last


@slow
def test_obs_hash_mismatch_is_reported(crowd):
    store, recs = crowd
    bad = copy.deepcopy(recs[:1])
    bad[0]["steps"][3]["obs_hash"] = "sha256:" + "0" * 64
    llm = checker_llm()
    sc = run(C.check_steps(store, bad, llm=llm, concurrency=1))
    s = sc.sessions[0]
    assert s.mismatch and s.mismatch["step"] == 3 and s.mismatch["expected"].endswith("0" * 64)
    assert len(s.steps) == 3 and len(llm.calls) == 3
    rep = C.agreement_report(sc, checker_model="fake")
    assert rep["steps"]["all"]["replay_mismatches"][0]["step"] == 3
    assert "1" in C.render_markdown(rep)


@slow
def test_forked_prefix_is_replayed_not_asked(crowd):
    store, recs = crowd
    r = copy.deepcopy(recs[:1])
    r[0]["forked_from"] = {"session_id": "x", "step": 3}
    llm = checker_llm()
    sc = run(C.check_steps(store, r, llm=llm, concurrency=1))
    s = sc.sessions[0]
    assert s.copied_skipped == 3 and [x["step"] for x in s.steps] == [3, 4, 5, 6] and len(llm.calls) == 4


@slow
def test_budget_stop_is_clean(crowd):
    store, recs = crowd
    llm = checker_llm(budget_after=5)
    sc = run(C.check_steps(store, recs, llm=llm, concurrency=1))
    assert sc.stopped == "budget" and sum(s.stopped for s in sc.sessions) == 1
    assert len(sc.sessions) == 1 and len(sc.sessions[0].steps) == 5          # nothing hung, later sessions not started
    rep = C.agreement_report(sc, checker_model="fake")
    assert rep["stopped"] == "budget" and "Incomplete" in C.render_markdown(rep)


@slow
def test_free_running_outcomes(crowd):
    store, recs = crowd
    from tests.policy.test_llm_policy import FakeLLM, shopper
    oc = run(C.check_outcomes(store, recs, llm=FakeLLM(lambda pg, n: shopper(pg)), model="fake-checker",
                              prompt_commit=PC, concurrency=3))
    assert len(oc.rows) == 3 and oc.stopped is None and oc.steps == 21
    rep = C.agreement_report(None, oc, checker_model="fake-checker")
    assert rep["outcomes"]["all"]["all_three"]["k"] == 3 and rep["outcomes"]["A"]["end"]["rate"] == 1.0
    # a checker that leaves at once disagrees on everything that matters
    oc2 = run(C.check_outcomes(store, recs, llm=FakeLLM(lambda pg, n: {"state": {"stage": "explore", "beliefs": [],
              "doubts": [], "intention": "x"}, "action": {"type": "leave"}}), model="fake-checker",
              prompt_commit=PC, concurrency=3))
    assert C.agreement_report(None, oc2, checker_model="m")["outcomes"]["all"]["end"]["k"] == 0


@slow
def test_check_contract_end_to_end(crowd):
    store, recs = crowd
    rep = run(C.check(store, recs, llm=checker_llm(), frac=0.5, mode="steps", checker_model="fake", concurrency=2))
    assert rep["sample"]["population"] == 3 and rep["sample"]["sampled"] >= 1 and rep["steps"]["all"]["steps"] >= 7


# ---------------------------------------------------------------- shopper memory (the seen block)

def _stub_replay(monkeypatch, observations):
    """``_check_session`` on canned observations: no browser. Every step is a ``read``, the last a ``leave``."""
    from types import SimpleNamespace as NS
    from ecosim.config.action_config import Action
    from ecosim_fakes import STATE, FakeLLM, act
    # ``_check_session`` imports this lazily; import it now, before the patches below, or a first import inside the
    # patched window would bind the stubs into ``llm_policy`` (``from ... import read``) for the rest of the process
    import ecosim.policy.llm_policy  # noqa: F401
    queue = list(observations)

    async def read(page):
        return queue.pop(0)

    async def can_go_back(page):
        return False

    async def execute(page, action, obs, store=None):
        return NS(info=NS(error=None, target_role=None, target_name=None, navigated=False), obs=obs)

    async def closed():
        return None

    async def server(rec):
        return NS(url="http://shop.test")

    async def open_page(url):
        return NS(close=closed)
    monkeypatch.setattr("ecosim.world.page_reader.read", read)
    monkeypatch.setattr("ecosim.world.transitions.can_go_back", can_go_back)
    monkeypatch.setattr("ecosim.world.transitions.execute", execute)
    n = len(observations)
    steps = [{"obs_hash": o.obs_hash, "state": STATE, "metric_type": "leave" if k == n - 1 else "read",
              "action": Action(type="leave" if k == n - 1 else "read").to_dict()} for k, o in enumerate(observations)]
    rec = {"session_id": "c/p0/A", "page_version": "A", "persona": None, "seed": 5, "variant": "full",
           "entry_path": "/index.html", "edit": None, "forked_from": None, "steps": steps}
    env = NS(store=None, server=server, browser=NS(open_page=open_page))
    llm = FakeLLM(lambda pg, k: act(type="read"))

    def go(**over):
        del llm.calls[:]
        queue[:] = list(observations)
        sc = run(C._check_session(env, {**rec, **over}, llm, meter=None, allocation="test2", max_tokens=700,
                                  temperature=0.0, skip_copied=True, stop=asyncio.Event()))
        assert sc.mismatch is None
        return [c["messages"] for c in llm.calls]
    return go


def _index_obs():
    from ecosim.world.page_reader import read_html
    root = Path(__file__).resolve().parents[2] / "stores" / "tamsin-hollow"
    obs = read_html((root / "index.html").read_text(encoding="utf-8"), url="http://shop.test/index.html")
    heads = [s.heading for s in obs.sections if s.heading]
    assert len(heads) >= 3 and len(set(heads)) == len(heads)
    return obs, heads


def _in_view(obs, *headings):
    """``obs`` as a layout-mode observation with exactly the sections under ``headings`` in view."""
    from dataclasses import replace
    return replace(obs, mode="layout", sections=[replace(s, in_view=s.heading in headings) for s in obs.sections])


def test_check_session_feeds_the_shopper_memory_tracker(monkeypatch):
    """The replay observes each page read before that step's prompt, as ``run_session`` does: the checker's prompt
    remembers what was in view at earlier steps, and equals ``build_messages`` with a tracker fed in that order."""
    from ecosim.cognition.mental_state import MentalState
    from ecosim.cognition.prompts import HistoryItem, SeenTracker, build_messages
    from ecosim.config.action_config import Action
    from ecosim_fakes import STATE
    obs, heads = _index_obs()
    first, mid, last = heads[0], heads[1], heads[-1]
    seq = [_in_view(obs, first), _in_view(obs, last), _in_view(obs, mid)]
    go = _stub_replay(monkeypatch, seq)
    got = go()
    assert len(got) == 3
    blocks = [m[2]["content"] for m in got]
    assert f"On this page you have already looked at: {first}." in blocks[0]
    # step 1: the first heading has scrolled out of view, and is remembered
    assert f"On this page you have already looked at: {first}; {last}." in blocks[1]
    assert "Not yet looked at: " in blocks[1] and mid in blocks[1].split("Not yet looked at: ")[1].split("\n")[0]
    assert all("Pages visited: this page." in b for b in blocks)
    # the same thing, said as the contract: a tracker fed read-by-read, this step's read included
    seen, history, state = SeenTracker(), [], None
    for k, o in enumerate(seq):
        seen.observe(o)
        assert got[k] == build_messages(o, None, history, state, variant="full", seen=seen)
        history.append(HistoryItem(Action(type="read"), None, None, False, None))
        state = MentalState.from_dict(STATE)
    # a forked session's copied steps are not asked, but what they showed is still remembered
    forked = go(forked_from={"session_id": "c/p0/A", "step": 2})
    assert len(forked) == 1 and forked[0] == got[2]
    assert all(h in forked[0][2]["content"].split("already looked at: ")[1].split("\n")[0] for h in (first, mid, last))


def test_static_mode_replay_has_no_seen_block(monkeypatch):
    obs, _ = _index_obs()
    assert obs.mode == "static"
    got = _stub_replay(monkeypatch, [obs, obs])()
    assert len(got) == 2
    assert not any("Pages visited" in m[2]["content"] or "looked at" in m[2]["content"] for m in got)


def _scrolling_shopper(pg, n):
    """The scripted shopper, as a pure function of the page: scrolls the home page once (so what was in view changes
    within a page), reads the vague-CTA edit's 'Continue' as 'Add to cart', and leaves if the product link is gone."""
    import re
    from ecosim_fakes import act, shopper
    if pg.path == "/index.html":
        m = re.search(r"^--- \[(s-[0-9a-f]+)\] Shop by category \[below\]$", pg.text, re.M)
        if m:
            return act(type="scroll_to", target=m.group(1))
    if pg.path == "/collections/wall-art.html" and pg.find("link", href="/products/dune-gradient-print.html")[0] is None:
        return act(type="leave")
    pg.els = [(i, r, "Add to cart" if (r, n_) == ("button", "Continue") else n_, v, h) for i, r, n_, v, h in pg.els]
    return shopper(pg)


@slow
@pytest.mark.parametrize("edit_name", ["vague-cta", "drop-link"])
def test_rebuilt_prompt_is_byte_identical_to_the_session_loops(tmp_path, edit_name):
    """Sessions recorded by the real session loop (A from scratch, B forked from A by ``compare_edit``): at every
    step the checker asks, its messages and schema are exactly the ones the loop sent the crowd model."""
    pytest.importorskip("playwright")
    from ecosim.policy.llm_policy import stable_hash
    from ecosim.profile.profile_sampler import sample
    from ecosim.simulation import baseline as BL
    from ecosim.simulation.episode_logger import read_jsonl
    from ecosim.world import variants as V
    from ecosim.world.store import load_store
    from ecosim_fakes import FakeLLM
    store = load_store("tamsin-hollow")
    if edit_name == "vague-cta":
        edit = V.load_edit(store.root / "edits" / "vague-cta.edit.js")
    else:
        edit = V.parse_edit(
            '/* ecosim-edit\n{"name": "drop-link", "kind": "defect", "expected": "worse", "pages": '
            '["/collections/*.html"], "description": "test: removes the product link the scripted shopper uses"}\n*/\n'
            'var a = document.querySelector(\'a[href="/products/dune-gradient-print.html"]\'); if (a) a.remove();\n')

    def unsafe(s, e):
        return V.apply(s, e, allow_unsafe=True)
    kw = dict(model="fake", prompt_commit=PC, allow_dirty=True)
    a_path, b_path = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a_llm, b_llm = FakeLLM(_scrolling_shopper), FakeLLM(_scrolling_shopper)
    res = run(BL.record_baseline(store, sample(2, 0), llm=a_llm, crowd_id="mem", out_path=a_path, seed=3,
                                 concurrency=2, **kw))
    assert res.failed == []
    summ = run(BL.compare_edit(store, edit, a_path, llm=b_llm, out_path=b_path, concurrency=2, apply_fn=unsafe, **kw))
    assert summ.failed == [] and summ.forked == 2
    a_recs, b_recs = list(read_jsonl(a_path)), list(read_jsonl(b_path))
    assert len(a_recs) == len(b_recs) == 2 and len({r["seed"] for r in a_recs}) == 2

    def sent(llm):                       # the loop's calls by seed: (session seed, step, attempt 1); no retries here
        return {c["seed"]: c for c in llm.calls}

    compared = 0
    for recs, loop_llm, edits in ((a_recs, a_llm, None), (b_recs, b_llm, {edit.name: edit})):
        chk = FakeLLM(_scrolling_shopper)
        sc = run(C.check_steps(store, recs, llm=chk, edits=edits, concurrency=2, apply_fn=unsafe))
        assert sc.failed == [] and [(s.session_id, s.mismatch, s.excluded) for s in sc.sessions
                                    if s.mismatch or s.excluded] == []
        loop, mine = sent(loop_llm), sent(chk)
        assert len(mine) == len(chk.calls) == len(loop) == len(loop_llm.calls)   # every loop call is checked, once
        for r in recs:
            k = r["forked_from"]["step"] if r.get("forked_from") else 0
            assert (k > 0) == (recs is b_recs) and k < len(r["steps"])
            for i in range(k, len(r["steps"])):
                crowd, checker = loop[stable_hash(r["seed"], i, 1)], mine[stable_hash(r["seed"], i)]
                assert checker["messages"] == crowd["messages"], (r["session_id"], i)
                assert [m["content"].encode() for m in checker["messages"]] == \
                    [m["content"].encode() for m in crowd["messages"]]
                assert checker["schema"] == crowd["schema"]
                compared += 1
            last = loop[stable_hash(r["seed"], len(r["steps"]) - 1, 1)]["messages"][2]["content"]
            if recs is b_recs:           # the forked session's own prompts carry the replayed prefix's memory
                assert "Pages visited: Tamsin Hollow | Home decor; " in last
    assert compared == len(a_llm.calls) + len(b_llm.calls) > 0
    # the home page was scrolled, so its second prompt remembers a section that the scroll moved out of view or kept
    home2 = sent(a_llm)[stable_hash(a_recs[0]["seed"], 1, 1)]["messages"][2]["content"]
    assert "Shop by category" in home2.split("already looked at: ")[1].split("\n")[0]
