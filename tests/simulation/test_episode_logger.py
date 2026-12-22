"""Session logger (2.4): spec docs/logs.md section 3. Pure Python, quick."""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
from types import SimpleNamespace

import pytest

from ecosim.config.action_config import Action
from ecosim.simulation import episode_logger as L
from ecosim.simulation.episode_logger import (
    SchemaVersionError, SessionLog, append_jsonl, read_jsonl, section_in_focus, validate_record)
from ecosim.world.page_reader import Element, Observation, Section, Viewport

STATE = {"stage": "explore", "beliefs": [], "doubts": [], "intention": "look"}
PERSONA = {"persona_id": "p001", "goal": "find a print"}


def obs(url="http://h/index.html", sections=None, scroll=0, n=0, static=False):
    secs = sections if sections is not None else [
        Section("s-hero", "Hero", 1, "", ["e-a"], 64, 648, True, "in_view")]
    els = [Element("e-a", "s-hero", "button", "Add to cart", None, None, None, False)]
    vp = None if static else Viewport(1280, 800, scroll, 1600, 0)
    return Observation(url, "t", "static" if static else "layout", secs, els, vp, "text", 10, False, 0, f"sha256:{n:04x}")


def info(action, intent=False, kind=None, navigated=False, error=None):
    return SimpleNamespace(action=action, purchase_intent=intent, purchase_kind=kind, navigated=navigated,
                           target_role=None, target_name=None, error=error)


def new(version="A", **kw):
    args = dict(crowd_id="crowd-1", store="tamsin-hollow", page_version=version, edit=None, entry_path="/index.html",
                seed=1, model="m", prompt_commit="abc123", variant="full", persona=PERSONA,
                started_at="2026-12-22T18:00:00Z")
    args.update(kw)
    return SessionLog.start(**args)


def step(log, action, intent=False, kind=None, exposed=False, usage=None, attempts=1):
    return log.add_step(obs=obs(n=len(log)), state=STATE, action=action, info=info(action, intent, kind), page_hash="pv-1",
                        exposed=exposed, usage=usage or {"prompt_tokens": 10, "cached_tokens": 4, "completion_tokens": 2},
                        latency_ms=5, attempts=attempts)


def funnel(end="checkout", version="A"):
    log = new(version)
    step(log, Action("scroll_to", "s-hero"))
    step(log, Action("click", "e-a"), intent=True, kind="option")
    step(log, Action("click", "e-a"), intent=True, kind="add_to_cart", exposed=version == "B")
    step(log, Action("leave") if end == "leave" else Action("click", "e-a"), intent=end != "leave", kind=None if end == "leave" else "checkout")
    return log, log.finish(end, usd=0.01)


def test_round_trip():
    log, rec = funnel()
    again = json.loads(json.dumps(rec))
    assert again == rec
    assert validate_record(rec) == []
    back = SessionLog.from_record(again)
    assert back.to_record() == rec
    assert back.finish("checkout") == rec


def test_step_fields_and_target():
    log = new()
    s = step(log, Action("click", "e-a"), intent=True, kind="add_to_cart")
    assert s["url"] == "/index.html" and s["target"] == {"id": "e-a", "role": "button", "text": "Add to cart"}
    assert s["metric_type"] == "click_purchase" and s["section"] == "s-hero" and s["obs_hash"] == "sha256:0000"
    s = step(log, Action("scroll_to", "s-hero"))
    assert s["target"] == {"id": "s-hero", "role": "section", "text": "Hero"}
    assert step(log, Action("read"))["target"] is None


def mutated(rec, fn):
    r = copy.deepcopy(rec)
    fn(r)
    return validate_record(r)


def test_validate_catches_each_problem():
    _, rec = funnel()
    assert any("seed is missing" in p for p in mutated(rec, lambda r: r.pop("seed")))
    assert any("steps[0].latency_ms" in p for p in mutated(rec, lambda r: r["steps"][0].update(latency_ms="x")))
    assert any("seed must be an int" in p for p in mutated(rec, lambda r: r.update(seed="1")))
    assert any("outcome.end" in p for p in mutated(rec, lambda r: r["outcome"].update(end="quit")))
    assert any("first_step_at" in p for p in mutated(rec, lambda r: r["outcome"].update(first_step_at=0)))
    assert any("metric_type must be one of" in p for p in mutated(rec, lambda r: r["steps"][1].update(metric_type="tap")))
    assert any("contiguous" in p for p in mutated(rec, lambda r: r["steps"][2].update(step=5)))
    assert any("exposed is true" in p for p in mutated(rec, lambda r: r["steps"][1].update(exposed=True)))
    assert any("schema_version" in p for p in mutated(rec, lambda r: r.update(schema_version="2.0")))
    assert any("not a known field" in p for p in mutated(rec, lambda r: r.update(extra=1)))
    assert any("first_exposure_step" in p for p in mutated(rec, lambda r: r.update(first_exposure_step=1)))
    assert any("usage.calls" in p for p in mutated(rec, lambda r: r["usage"].update(calls=99)))
    assert any("purchase_intent must be true exactly" in p for p in mutated(rec, lambda r: r["steps"][1].update(purchase_kind=None)))
    assert validate_record("x") == ["record must be an object"]


def test_outcome_each_end():
    _, r = funnel("checkout")
    assert r["outcome"] == {"end": "checkout", "step": 3, "section": "s-hero", "first_step": True, "first_step_at": 1,
                            "add_to_cart": True, "add_to_cart_at": 2, "reached_checkout": True}
    _, r = funnel("leave")
    assert r["outcome"]["end"] == "leave" and r["outcome"]["reached_checkout"] is False
    log = new()
    step(log, Action("read"))
    r = log.finish("step_cap")
    assert r["outcome"] == {"end": "step_cap", "step": 0, "section": "s-hero", "first_step": False, "first_step_at": None,
                            "add_to_cart": False, "add_to_cart_at": None, "reached_checkout": False}
    log = new()
    step(log, Action("read"))
    log.add_failed_step(obs=obs(n=1), page_hash="pv-1", error="bad json", usage={"prompt_tokens": 3}, attempts=2)
    r = log.finish("error")
    assert r["steps"][1]["action"] is None and r["steps"][1]["error"] == "bad json" and r["steps"][1]["metric_type"] is None
    assert r["steps"][1]["state"] == r["steps"][0]["state"] and r["usage"]["calls"] == 3
    with pytest.raises(ValueError):
        log.add_step(obs=obs(), state=STATE, action=Action("read"), info=info(None), page_hash="p", exposed=False)


def test_finish_rejects_inconsistent_ends():
    log = new()
    step(log, Action("read"))
    with pytest.raises(ValueError, match="leave"):
        log.finish("leave")
    with pytest.raises(ValueError, match="at least one step"):
        new().finish("step_cap")
    with pytest.raises(ValueError, match="error"):
        log.finish("error")  # last step did not fail
    with pytest.raises(ValueError):
        log.finish("quit")


def test_first_exposure_step_and_version_a():
    _, r = funnel(version="B")
    assert r["first_exposure_step"] == 2 and validate_record(r) == []
    log = new("A")
    step(log, Action("read"), exposed=True)
    with pytest.raises(ValueError, match="exposed"):
        log.finish("step_cap")
    log = new("B")
    step(log, Action("read"))
    assert log.finish("step_cap")["first_exposure_step"] is None


def test_fork_usage_counts_only_new_steps():
    base, brec = funnel(version="A")
    log = new("B", forked_from={"session_id": brec["session_id"], "step": 2}, steps=brec["steps"][:2])
    step(log, Action("read"), exposed=True, usage={"prompt_tokens": 7, "cached_tokens": 0, "completion_tokens": 1})
    r = log.finish("step_cap")
    assert r["usage"]["prompt_tokens"] == 7 and r["usage"]["calls"] == 1 and r["steps"][2]["step"] == 2


def test_static_mode_none_and_no_secrets():
    assert section_in_focus(obs(static=True)) is None
    _, r = funnel()
    assert "text" not in r["steps"][0]  # observations are stored by hash only
    assert "sha256:" in r["steps"][0]["obs_hash"]


def S(i, heading, a, b, tag=""):
    return Section(i, heading, 1 if heading else 0, "", [], a, b, True, "in_view", tag)


def test_section_in_focus_rules():
    # header/nav/footer (by tag) ignored; hero wins at scroll 0
    secs = [S("h", "", 0, 64, "header"), S("n", "", 19, 44, "nav"), S("hero", "Hero", 64, 648, "section"),
            S("f", "Feat", 648, 1094, "section")]
    assert section_in_focus(obs(sections=secs)) == "hero"
    # nothing else in view -> the chrome fallback
    assert section_in_focus(obs(sections=[S("h", "", 0, 64, "header"), S("x", "Far", 2000, 2100, "section")])) == "h"
    # a footer WITH a heading is still ignored while real content is in view
    assert section_in_focus(obs(sections=[S("a", "Body", 0, 300, "section"), S("f", "About the shop", 300, 800, "footer")])) == "a"
    # a headingless content section now counts (it is not chrome)
    assert section_in_focus(obs(sections=[S("h", "", 0, 64, "header"), S("u", "", 64, 700, "section")])) == "u"
    assert section_in_focus(obs(sections=[S("h", "", 0, 64, "header"), S("l", "", 64, 700, "")])) == "l"
    # nested: the child fills the view and wins; a tiny child leaves the parent
    nest = [S("p", "Parent", 0, 800), S("c", "Child", 100, 700)]
    assert section_in_focus(obs(sections=nest)) == "c"
    nest = [S("p", "Parent", 0, 800), S("c", "Child", 100, 150)]
    assert section_in_focus(obs(sections=nest)) == "p"
    # tie -> document order
    assert section_in_focus(obs(sections=[S("a", "A", 0, 400), S("b", "B", 400, 800)])) == "a"
    # scrolled
    assert section_in_focus(obs(sections=[S("a", "A", 0, 400), S("b", "B", 400, 1600)], scroll=500)) == "b"
    assert section_in_focus(obs(sections=[S("a", "A", 0, 400)], scroll=900)) is None


# ---- jsonl

def test_jsonl_round_trip_and_refusals(tmp_path):
    _, r = funnel()
    p = tmp_path / "sub" / "s.jsonl"
    append_jsonl(p, r)
    append_jsonl(p, r)
    assert list(read_jsonl(p)) == [r, r]
    assert p.read_text().count("\n") == 2
    bad = copy.deepcopy(r)
    bad["wall_seconds"] = float("nan")
    with pytest.raises(ValueError):
        append_jsonl(p, bad)
    with pytest.raises(ValueError):
        append_jsonl(p, {"x": 1})
    assert len(p.read_text().splitlines()) == 2


def test_read_jsonl_never_guesses(tmp_path):
    _, r = funnel()
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({**r, "schema_version": "9.9"}) + "\n")
    with pytest.raises(SchemaVersionError):
        list(read_jsonl(p))
    p.write_text(json.dumps(r)[:-5] + "\n")
    with pytest.raises(ValueError, match=":1:"):
        list(read_jsonl(p))
    p.write_text(json.dumps(r) + "\n\n")
    with pytest.raises(ValueError, match="blank"):
        list(read_jsonl(p))


def _writer(args):
    path, n, k = args
    _, r = funnel()
    for i in range(k):
        rec = copy.deepcopy(r)
        rec["seed"] = n * 1000 + i
        append_jsonl(path, rec)


def test_concurrent_appends(tmp_path):
    p = str(tmp_path / "c.jsonl")
    with mp.get_context("spawn").Pool(8) as pool:
        pool.map(_writer, [(p, n, 200) for n in range(8)])
    recs = list(read_jsonl(p))
    assert len(recs) == 1600 and len({r["seed"] for r in recs}) == 1600


# ---- viewer compatibility (docs/viz-handoff.md; differences are reported, not bent) ----------------------------

def to_viewer(rec):
    """The field map the viewer needs today. Every line is a difference between docs/logs.md and the viewer's validator."""
    m = copy.deepcopy(rec)
    m["page_hash"] = m["steps"][0]["page_hash"]                          # viewer wants it per session
    m["outcome"]["type"] = m["outcome"].pop("end")                       # end -> type
    for s in m["steps"]:
        a = s["action"]
        if a is None:
            continue
        tgt = s["target"]
        if a["type"] == "scroll_to":
            a["section"] = a.pop("target")
        elif "target" in a:
            a["id"] = a.pop("target")
        if a["type"] == "set_quantity":
            a["n"] = a.pop("value")
        if tgt is not None:
            a["target"] = tgt                                            # viewer: action.target is an object
    return m


def test_viewer_validator_accepts_a_mapped_record():
    from ecosim.visualization.schema import check_session
    for end in ("checkout", "leave"):
        _, rec = funnel(end)
        assert check_session(to_viewer(rec)) == []
    log = new()
    step(log, Action("set_quantity", "e-a", value=2))
    step(log, Action("select_option", "e-a", value="Canvas"))
    step(log, Action("search", "e-a", text="rug"))
    assert check_session(to_viewer(log.finish("step_cap"))) == []
