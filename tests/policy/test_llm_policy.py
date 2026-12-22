"""Session loop tests (micro-phase 2.5): the real browser on the mock store, a scripted fake LLM, no model calls.

The fake finds elements by role and name in the observation text it is given; it never knows an ``e-...`` id.
"""
from __future__ import annotations

import asyncio
import copy
import re
import threading

import pytest

pytestmark = pytest.mark.slow  # drives a real browser; the quick suite skips it

pytest.importorskip("playwright")
from ecosim.infrastructure.llm_client import LLMDeadlineError, LLMOutputError, Usage, validate  # noqa: E402
from ecosim.infrastructure.spend import BudgetExceeded  # noqa: E402
from ecosim.policy.llm_policy import SessionConfig, run_session  # noqa: E402
from ecosim.profile.profile_sampler import sample  # noqa: E402
from ecosim.simulation.episode_logger import validate_record  # noqa: E402
from ecosim.world import variants as V  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.fork import resume  # noqa: E402
from ecosim.world.page_reader import read  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402
from ecosim_fakes import LINE, STATE, FakeLLM, Page, act, shopper  # noqa: E402,F401
from ecosim.cognition.mental_state import MentalState  # noqa: E402
from ecosim.cognition.prompts import HistoryItem, SeenTracker  # noqa: E402
from ecosim.config.action_config import Action  # noqa: E402

STORE = load_store("tamsin-hollow")
PERSONAS = sample(3, 0)
def run(coro):
    return asyncio.run(coro)


def cfg(**kw):
    d = dict(store=STORE, crowd_id="crowd-test", page_version="A", edit=None, changed=None, seed=7, model="fake",
             prompt_commit="abc1234")
    d.update(kw)
    return SessionConfig(**d)


async def session(llm, persona=PERSONAS[0], *, edit=None, **kw):
    with V.apply(STORE, edit, allow_unsafe=True) as srv:
        async with Browser() as b:
            try:
                return await run_session(b, llm, persona, cfg(edit=edit, **kw), base_url=srv.url)
            finally:
                assert not b._handles, "a page leaked"


def test_full_journey_ends_at_checkout():
    llm = FakeLLM(lambda pg, n: shopper(pg))
    rec = run(session(llm))
    assert validate_record(rec) == []
    o = rec["outcome"]
    assert o["end"] == "checkout" and o["reached_checkout"] and len(rec["steps"]) == 7
    assert rec["steps"][-1]["url"] == "/cart.html" and rec["steps"][-1]["navigated"]
    # the first purchase-intent step is the first option select, add-to-cart is its own later step
    assert o["first_step"] and o["first_step_at"] == 2
    assert o["add_to_cart"] and o["add_to_cart_at"] == 4
    assert rec["steps"][4]["target"]["text"] == "Add to cart" and rec["steps"][4]["purchase_kind"] == "add_to_cart"
    assert [s["purchase_kind"] for s in rec["steps"][2:5]] == ["option", "option", "add_to_cart"]
    # every call was seeded per step from the config seed, at the configured settings
    assert [c["seed"] for c in llm.calls] == [__import__("ecosim.policy.llm_policy", fromlist=["x"]).stable_hash(7, i, 1)
                                              for i in range(7)]
    assert all(c["temperature"] == 0.7 and c["max_tokens"] == 700 and c["allocation"] == "test2" for c in llm.calls)
    assert rec["usage"]["calls"] == 7 and rec["usage"]["prompt_tokens"] == 7000


def test_leave_on_step_zero():
    rec = run(session(FakeLLM(lambda pg, n: act(type="leave"))))
    assert validate_record(rec) == []
    assert rec["outcome"]["end"] == "leave" and len(rec["steps"]) == 1 and rec["steps"][0]["action"] == {"type": "leave"}
    assert not rec["outcome"]["first_step"]


def test_step_cap():
    llm = FakeLLM(lambda pg, n: act(type="read"))
    rec = run(session(llm, max_steps=3))
    assert validate_record(rec) == []
    assert rec["outcome"]["end"] == "step_cap" and len(rec["steps"]) == 3 and len(llm.calls) == 3


def test_invalid_output_once_then_valid_continues():
    # a parse failure (reaches parse_step), then a valid answer
    bad = {"state": STATE, "action": {"type": "no_such_action"}}
    rec = run(session(FakeLLM(lambda pg, n: bad if n == 0 else act(type="leave"))))
    assert validate_record(rec) == []
    assert rec["outcome"]["end"] == "leave" and len(rec["steps"]) == 1 and rec["steps"][0]["attempts"] == 2
    # a client-level LLMOutputError, then a valid answer, and the session carries on
    rec = run(session(FakeLLM(lambda pg, n: LLMOutputError("garbled") if n == 0 else shopper(pg)), max_steps=2))
    assert [s["attempts"] for s in rec["steps"]] == [2, 1] and rec["outcome"]["end"] == "step_cap"


def test_invalid_output_twice_is_an_error_end():
    llm = FakeLLM(lambda pg, n: LLMOutputError("garbled"))
    rec = run(session(llm))
    assert validate_record(rec) == []
    assert rec["outcome"]["end"] == "error" and len(llm.calls) == 2
    s = rec["steps"][0]
    assert s["action"] is None and s["attempts"] == 2 and "garbled" in s["error"]


def test_illegal_quantity_is_retried_once():
    # the schema allows 1..99 but this page's input says max 10: the executor refuses, the loop asks again
    def script(pg, n):
        if pg.path == "/products/dune-gradient-print.html" and not hasattr(script, "tried"):
            script.tried = True
            return act(type="set_quantity", target=pg.find("number", "Quantity")[0], value=50)
        return shopper(pg)
    llm = FakeLLM(script)
    rec = run(session(llm, max_steps=5))
    assert validate_record(rec) == []
    assert [s["attempts"] for s in rec["steps"]] == [1, 1, 2, 1, 1] and rec["outcome"]["end"] == "step_cap"
    assert rec["steps"][2]["action"]["type"] == "select_option"

    always = FakeLLM(lambda pg, n: act(type="set_quantity", target=pg.find("number", "Quantity")[0], value=50)
                     if pg.find("number", "Quantity")[0] else shopper(pg))
    rec = run(session(always))
    assert rec["outcome"]["end"] == "error" and rec["steps"][-1]["attempts"] == 2 and rec["steps"][-1]["action"] is None


def test_budget_exceeded_propagates_and_closes_the_page():
    def script(pg, n):
        if n == 2:
            return BudgetExceeded("test2", 1.0, 1.0, 0.1)
        return shopper(pg)

    async def go():
        with V.apply(STORE, None) as srv:
            async with Browser() as b:
                with pytest.raises(BudgetExceeded):
                    await run_session(b, FakeLLM(script), PERSONAS[0], cfg(), base_url=srv.url)
                assert not b._handles
    run(go())


def test_other_exceptions_close_the_page_and_propagate():
    async def go():
        with V.apply(STORE, None) as srv:
            async with Browser() as b:
                with pytest.raises(RuntimeError):
                    await run_session(b, FakeLLM(lambda pg, n: RuntimeError("boom")), PERSONAS[0], cfg(),
                                      base_url=srv.url)
                assert not b._handles
    run(go())


def test_exposure_on_version_b():
    edit = V.load_edit(STORE.root / "edits" / "vague-cta.edit.js")  # product pages only

    async def go():
        with V.apply(STORE, None) as sa, V.apply(STORE, edit, allow_unsafe=True) as sb:
            async with Browser() as b:
                pa = await b.open_page(sa.page_url("/products/dune-gradient-print.html"))
                pb = await b.open_page(sb.page_url("/products/dune-gradient-print.html"))
                changed = V.changed_ids(await read(pa), await read(pb))
                await pa.close(), await pb.close()
        assert changed
        rec_b = await session(FakeLLM(lambda pg, n: shopper(pg)), edit=edit, page_version="B", changed=changed)
        rec_a = await session(FakeLLM(lambda pg, n: shopper(pg)))
        return rec_a, rec_b
    rec_a, rec_b = run(go())
    assert validate_record(rec_b) == [] and rec_b["edit"] == "vague-cta" and rec_b["page_version"] == "B"
    flags = [(s["url"].startswith("/products/"), s["exposed"]) for s in rec_b["steps"]]
    assert not any(e for on_product, e in flags if not on_product)     # home and collection: nothing changed
    assert any(e for on_product, e in flags if on_product)             # the product page shows the vague CTA
    first = next(i for i, s in enumerate(rec_b["steps"]) if s["exposed"])
    assert rec_b["first_exposure_step"] == first == 2
    assert rec_a["first_exposure_step"] is None and not any(s["exposed"] for s in rec_a["steps"])


def _comparable(rec):
    rec = copy.deepcopy(rec)
    rec.pop("started_at"), rec.pop("wall_seconds")
    for s in rec["steps"]:
        s.pop("latency_ms")
    return rec


def test_same_script_and_seed_give_identical_records():
    a = run(session(FakeLLM(lambda pg, n: shopper(pg))))
    b = run(session(FakeLLM(lambda pg, n: shopper(pg))))
    assert _comparable(a) == _comparable(b)
    c = run(session(FakeLLM(lambda pg, n: shopper(pg)), seed=8))
    assert [s["action"] for s in c["steps"]] == [s["action"] for s in a["steps"]] and c["seed"] == 8


def test_two_personas_on_one_page_share_the_message_prefix():
    l1, l2 = FakeLLM(lambda pg, n: act(type="leave")), FakeLLM(lambda pg, n: act(type="leave"))
    run(session(l1, PERSONAS[0]))
    run(session(l2, PERSONAS[1]))
    m1, m2 = l1.calls[0]["messages"], l2.calls[0]["messages"]
    assert m1[:2] == m2[:2] and m1[2] != m2[2]


def test_no_persona_variant_sends_no_persona_block():
    llm = FakeLLM(lambda pg, n: act(type="leave"))
    rec = run(session(llm, variant="no_persona"))
    assert rec["variant"] == "no_persona" and "Persona:" not in llm.calls[0]["messages"][2]["content"]


def test_history_and_state_are_carried_forward():
    llm = FakeLLM(lambda pg, n: shopper(pg))
    run(session(llm, max_steps=3))
    third = llm.calls[2]["messages"][2]["content"]
    assert "1. click link" in third and "2. click link" in third and "Previous state: {" in third
    assert "just arrived" in llm.calls[0]["messages"][2]["content"]


def test_resume_from_a_replayed_prefix():
    full = run(session(FakeLLM(lambda pg, n: shopper(pg))))
    k = 3

    async def go():
        with V.apply(STORE, None) as srv:
            async with Browser() as b:
                actions = [Action.from_dict(s["action"]) for s in full["steps"][:k]]
                r = await resume(b, srv.url + "/index.html", actions, store=STORE)
                hist = [HistoryItem(a, i.target_role, i.target_name, i.navigated, None)
                        for a, i in zip(actions, r.steps)]
                rf = {"replay": r, "steps": full["steps"][:k], "session_id": full["session_id"], "history": hist,
                      "state": MentalState.from_dict(full["steps"][k - 1]["state"])}
                rec = await run_session(b, FakeLLM(lambda pg, n: shopper(pg)), PERSONAS[0], cfg(),
                                        base_url=srv.url, resume_from=rf)
                assert not b._handles
                return rec
    rec = run(go())
    assert validate_record(rec) == []
    assert rec["forked_from"] == {"session_id": full["session_id"], "step": k}
    assert rec["steps"][:k] == full["steps"][:k]
    assert [s["action"] for s in rec["steps"]] == [s["action"] for s in full["steps"]]
    assert rec["outcome"]["end"] == "checkout" and rec["usage"]["calls"] == len(full["steps"]) - k


def test_a_retried_step_asks_with_a_different_seed():
    bad = {"state": STATE, "action": {"type": "no_such_action"}}
    llm = FakeLLM(lambda pg, n: bad if n == 0 else act(type="leave"))
    run(session(llm))
    from ecosim.policy.llm_policy import stable_hash
    assert [c["seed"] for c in llm.calls] == [stable_hash(7, 0, 1), stable_hash(7, 0, 2)]
    assert llm.calls[0]["seed"] != llm.calls[1]["seed"]


def _failing(tokens):
    def script(pg, n):
        e = LLMOutputError("garbled")
        e.usage = Usage(tokens, 0, 9, 0.1, 2)  # the client made two HTTP calls before giving up
        return e
    return script


def test_the_usage_of_failed_calls_is_kept_and_calls_mean_http_calls():
    rec = run(session(FakeLLM(_failing(100))))
    s = rec["steps"][0]
    assert rec["outcome"]["end"] == "error" and s["action"] is None
    assert s["usage"] == {"prompt_tokens": 200, "cached_tokens": 0, "completion_tokens": 18}  # 2 session attempts
    assert s["attempts"] == 4 and rec["usage"]["calls"] == 4
    assert rec["usage"]["prompt_tokens"] == 200 and rec["usage"]["usd"] > 0
    assert validate_record(rec) == []


def test_a_deadline_error_is_retried_like_an_invalid_output():
    llm = FakeLLM(lambda pg, n: LLMDeadlineError("slow") if n == 0 else act(type="leave"))
    rec = run(session(llm))
    assert rec["outcome"]["end"] == "leave" and rec["steps"][0]["attempts"] == 2


def test_model_calls_run_on_the_given_executor():
    from concurrent.futures import ThreadPoolExecutor
    names = []

    def script(pg, n):
        names.append(threading.current_thread().name)
        return act(type="leave")

    async def go():
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="ecosim-llm") as ex:
            with V.apply(STORE, None, allow_unsafe=True) as srv:
                async with Browser() as b:
                    return await run_session(b, FakeLLM(script), PERSONAS[0], cfg(), base_url=srv.url, executor=ex)
    rec = run(go())
    assert rec["outcome"]["end"] == "leave" and names and names[0].startswith("ecosim-llm")


def test_the_seen_block_reaches_every_prompt_and_grows():
    llm = FakeLLM(lambda pg, n: shopper(pg))
    rec = run(session(llm))
    blocks = [c["messages"][2]["content"] for c in llm.calls]
    assert all("Pages visited:" in b for b in blocks)
    assert "Pages visited: this page." in blocks[0]
    assert blocks[0].index("So far:") < blocks[0].index("Pages visited:") < blocks[0].index("Previous state:")
    # after the first navigation the earlier page is named, and the page just left is in the list
    assert "Pages visited: " in blocks[2] and not blocks[2].count("Pages visited: this page.")
    assert len(llm.calls) == len(rec["steps"])


def test_a_fork_carries_the_tracker_from_the_replayed_prefix():
    full = run(session(FakeLLM(lambda pg, n: shopper(pg))))
    k = 3

    async def go(with_seen):
        with V.apply(STORE, None) as srv:
            async with Browser() as b:
                actions = [Action.from_dict(s["action"]) for s in full["steps"][:k]]
                r = await resume(b, srv.url + "/index.html", actions, store=STORE)
                hist = [HistoryItem(a, i.target_role, i.target_name, i.navigated, None)
                        for a, i in zip(actions, r.steps)]
                rf = {"replay": r, "steps": full["steps"][:k], "session_id": full["session_id"], "history": hist,
                      "state": MentalState.from_dict(full["steps"][k - 1]["state"])}
                if with_seen:
                    seen = SeenTracker()
                    p2 = await b.open_page(srv.url + "/index.html")
                    seen.observe(await read(p2))
                    await p2.close()
                    rf["seen"] = seen
                llm = FakeLLM(lambda pg, n: shopper(pg))
                await run_session(b, llm, PERSONAS[0], cfg(), base_url=srv.url, resume_from=rf)
                return llm.calls[0]["messages"][2]["content"]
    carried, fresh = run(go(True)), run(go(False))
    assert "Pages visited: this page." in fresh
    assert "Pages visited: this page." not in carried and "Pages visited:" in carried


def test_a_forked_prompt_is_byte_identical_to_the_baseline_prompt_at_the_fork_step():
    """Every path that rebuilds a prompt from a replay must feed the tracker the replayed pages (find_fork does)."""
    import copy as _copy
    from ecosim.simulation import baseline as BL
    base_llm = FakeLLM(lambda pg, n: shopper(pg))
    full = run(session(base_llm))
    rec = _copy.deepcopy(full)
    rec["outcome"]["end"] = "step_cap"          # makes find_fork stop one step before the end: a real fork
    k = len(rec["steps"]) - 1
    none = V.ChangedIds(frozenset(), frozenset(), frozenset())

    async def go():
        with V.apply(STORE, None) as srv:
            async with Browser() as b:
                fork = await BL.find_fork(b, srv.url, STORE, None, none, rec, "/index.html")
                assert fork is not None and fork.step == k and fork.seen is not None
                rf = {"replay": fork.replay, "steps": rec["steps"][:k], "session_id": rec["session_id"],
                      "history": fork.history, "state": MentalState.from_dict(rec["steps"][k - 1]["state"]),
                      "seen": fork.seen}
                llm = FakeLLM(lambda pg, n: shopper(pg))
                await run_session(b, llm, PERSONAS[0], cfg(), base_url=srv.url, resume_from=rf)
                return llm.calls[0]["messages"]
    forked = run(go())
    assert forked == base_llm.calls[k]["messages"]
    assert "already looked at" in forked[2]["content"] or "Not yet looked at" in forked[2]["content"]
