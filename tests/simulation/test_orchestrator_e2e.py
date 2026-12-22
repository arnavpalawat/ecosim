"""3.1 end to end: the real browser, the real ``run_session``, the real logger, a scripted fake LLM. No model calls.

6 personas x A/B with a real edit (``vague-cta``). The fake finds elements by role and name, never by id.
"""
from __future__ import annotations

import asyncio
import warnings

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore:crowd .*in-flight:RuntimeWarning")]

pytest.importorskip("playwright")
from ecosim.profile.profile_sampler import sample  # noqa: E402
from ecosim.simulation import orchestrator as O  # noqa: E402
from ecosim.simulation.episode_logger import read_jsonl, validate_record  # noqa: E402
from ecosim.world import variants as V  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402
from ecosim_fakes import FakeLLM, shopper  # noqa: E402

STORE = load_store("tamsin-hollow")
EDIT = V.load_edit(STORE.root / "edits" / "vague-cta.edit.js")


def script(pg, n):
    """The scripted shopper, who recognises the add-to-cart button under its new label on B."""
    pg.els = [(i, r, "Add to cart" if (r, nm) == ("button", "Continue") else nm, v, h) for i, r, nm, v, h in pg.els]
    return shopper(pg)


def test_six_personas_on_a_and_b(tmp_path):
    personas = sample(6, 0)
    out = tmp_path / "crowd.jsonl"
    llm = FakeLLM(script)
    res = asyncio.run(O.run_crowd(STORE, {"A": None, "B": EDIT}, personas, llm=llm, crowd_id="e2e", out_path=out,
                                  model="fake", prompt_commit="abc1234", seed=3, concurrency=4, allow_dirty=True))
    assert res.failed == [] and res.stopped is None and len(res.completed) == 12 and res.complete_pairs == 6
    recs = list(read_jsonl(out))
    assert len(recs) == 12 and all(validate_record(r) == [] for r in recs)
    assert len({r["session_id"] for r in recs}) == 12
    by = {}
    for r in recs:
        by.setdefault(r["persona"]["persona_id"], {})[r["page_version"]] = r
    assert len(by) == 6
    for pid, d in by.items():
        a, b = d["A"], d["B"]
        assert a["seed"] == b["seed"] == O.pair_seed(STORE.slug, [p.persona_id for p in personas].index(pid), 3)
        assert a["edit"] is None and b["edit"] == "vague-cta"
        assert not any(s["exposed"] for s in a["steps"]) and a["first_exposure_step"] is None
        assert b["first_exposure_step"] == 2 and any(s["exposed"] for s in b["steps"])
        assert all(not s["exposed"] for s in b["steps"] if not s["url"].startswith("/products/"))
        assert a["outcome"]["end"] == b["outcome"]["end"] == "checkout"
    assert res.calls == sum(r["usage"]["calls"] for r in recs) == len(llm.calls)

    # a second run on the same file finds everything done and adds nothing
    res2 = asyncio.run(O.run_crowd(STORE, {"A": None, "B": EDIT}, personas, llm=llm, crowd_id="e2e", out_path=out,
                                   model="fake", prompt_commit="abc1234", seed=3, concurrency=4, allow_dirty=True))
    assert len(res2.skipped) == 12 and res2.completed == [] and len(list(read_jsonl(out))) == 12


def test_a_no_persona_crowd_keeps_one_unique_stable_id_per_shopper_and_resumes(tmp_path):
    """``variant="no_persona"`` leaves the persona block out of the prompt, not the persona out of the record: N
    shoppers have N session ids (never ``<crowd>/none/<version>``), the pairs match, and a second run skips them."""
    personas = sample(4, 0)
    out = tmp_path / "np.jsonl"
    llm = FakeLLM(script)
    kw = dict(llm=llm, crowd_id="np", out_path=out, model="fake", prompt_commit="abc1234", seed=3, concurrency=4,
              allow_dirty=True, variant="no_persona")
    res = asyncio.run(O.run_crowd(STORE, {"A": None, "B": EDIT}, personas, **kw))
    assert res.failed == [] and res.stopped is None and len(res.completed) == 8 and res.complete_pairs == 4
    recs = list(read_jsonl(out))
    assert all(validate_record(r) == [] and r["variant"] == "no_persona" for r in recs)
    ids = [r["session_id"] for r in recs]
    assert sorted(ids) == sorted(f"np/{p.persona_id}/{v}" for p in personas for v in "AB") and "none" not in "".join(ids)
    assert O.by_session_id(recs, out).keys() == set(ids)
    assert {r["persona"]["persona_id"] for r in recs} == {p.persona_id for p in personas}
    assert all("Persona:" not in c["messages"][2]["content"] for c in llm.calls) and llm.calls
    n = len(llm.calls)
    res2 = asyncio.run(O.run_crowd(STORE, {"A": None, "B": EDIT}, personas, **kw))
    assert len(res2.skipped) == 8 and res2.completed == [] and len(llm.calls) == n
