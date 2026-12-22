"""Checker tier tests (micro-phase 3.5). Quick: sampling and agreement maths. Slow: the real browser, a scripted fake
LLM on the mock store, no model calls."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from ecosim.evaluation import checker as C
from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import BudgetExceeded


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
    assert rep["outcomes"]["all"]["end"]["k"] == 1 and rep["outcomes"]["all"]["add_to_cart"]["k"] == 1
    assert rep["outcomes"]["all"]["all_three"]["k"] == 0 and rep["outcomes"]["A"]["first_step"]["k"] == 1
    lo, hi = rep["outcomes"]["all"]["end"]["ci95"]
    assert lo < 0.5 < hi
    assert rep["cost"]["usd"] == pytest.approx(0.03) and rep["cost"]["checked_steps"] == 4
    assert "Descriptive only" in rep["label"] and "can't override" not in rep["label"]
    assert "Descriptive only" in C.render_markdown(rep)
    json.dumps(rep)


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
                    out_path=out, model="fake", prompt_commit="abc1234", seed=3, concurrency=3))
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
                              prompt_commit="abc1234", concurrency=3))
    assert len(oc.rows) == 3 and oc.stopped is None and oc.steps == 21
    rep = C.agreement_report(None, oc, checker_model="fake-checker")
    assert rep["outcomes"]["all"]["all_three"]["k"] == 3 and rep["outcomes"]["A"]["end"]["rate"] == 1.0
    # a checker that leaves at once disagrees on everything that matters
    oc2 = run(C.check_outcomes(store, recs, llm=FakeLLM(lambda pg, n: {"state": {"stage": "explore", "beliefs": [],
              "doubts": [], "intention": "x"}, "action": {"type": "leave"}}), model="fake-checker",
              prompt_commit="abc1234", concurrency=3))
    assert C.agreement_report(None, oc2, checker_model="m")["outcomes"]["all"]["end"]["k"] == 0


@slow
def test_check_contract_end_to_end(crowd):
    store, recs = crowd
    rep = run(C.check(store, recs, llm=checker_llm(), frac=0.5, mode="steps", checker_model="fake", concurrency=2))
    assert rep["sample"]["population"] == 3 and rep["sample"]["sampled"] >= 1 and rep["steps"]["all"]["steps"] >= 7
