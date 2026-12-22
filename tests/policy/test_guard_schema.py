"""The loop guard on the step schema (llm_policy.guard_schema). No browser, no model."""
from types import SimpleNamespace

from ecosim.cognition.prompts import HistoryItem, SeenTracker
from ecosim.config.action_config import Action
from ecosim.policy.llm_policy import guard_schema


def _branch(kind, targets=None):
    p = {"type": {"const": kind}}
    if targets is not None:
        p["target"] = {"type": "string", "enum": list(targets)}
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def _schema(scroll):
    acts = [_branch("read"), _branch("leave"), _branch("click", ["e-1"])]
    if scroll:
        acts.append(_branch("scroll_to", scroll))
    return {"type": "object", "properties": {"state": {"type": "object"}, "action": {"oneOf": acts}},
            "required": ["state", "action"], "additionalProperties": False}


def _obs(secs):
    """secs = [(id, heading, in_view, element_ids)]"""
    return SimpleNamespace(mode="layout", url="/p.html", title="P", text="",
                           sections=[SimpleNamespace(id=i, heading=h, in_view=v, element_ids=e) for i, h, v, e in secs])


def _kinds(schema):
    return {b["properties"]["type"]["const"]: b["properties"].get("target", {}).get("enum")
            for b in schema["properties"]["action"]["oneOf"]}


def _scroll(t):
    return HistoryItem(Action("scroll_to", target=t), "section", t)


CLICK_NAV = HistoryItem(Action("click", target="e-9"), "link", "Print", True, "Print")
SELECT = HistoryItem(Action("select_option", target="e-2", value="Large"), "select", "Size")
READ = HistoryItem(Action("read"))


def test_first_looks_are_untouched_and_the_input_is_not_mutated():
    obs = _obs([("s-buy", "Print", True, ["e-1"]), ("s-desc", "Description", False, []), ("s-rev", "Reviews", False, [])])
    seen = SeenTracker()
    seen.observe(obs)
    schema = _schema(["s-desc", "s-rev"])
    out = guard_schema(schema, obs, seen, [CLICK_NAV])
    assert _kinds(out) == _kinds(schema) and out is not schema
    assert schema["properties"]["action"]["oneOf"][3]["properties"]["target"]["enum"] == ["s-desc", "s-rev"]


def test_a_text_only_section_already_looked_at_is_not_offered_again():
    seen = SeenTracker()
    seen.observe(_obs([("s-buy", "Print", True, ["e-1"]), ("s-desc", "Description", True, []), ("s-rev", "Reviews", False, [])]))
    now = _obs([("s-buy", "Print", False, ["e-1"]), ("s-desc", "Description", False, []), ("s-rev", "Reviews", True, [])])
    seen.observe(now)
    k = _kinds(guard_schema(_schema(["s-buy", "s-desc"]), now, seen, [CLICK_NAV, _scroll("s-rev")]))
    assert k["scroll_to"] == ["s-buy"]          # the section with the button stays reachable


def test_no_section_is_scrolled_to_twice_in_one_view_only_run_and_a_real_action_resets_it():
    obs = _obs([("s-buy", "Print", False, ["e-1"]), ("s-nav", "", False, ["e-5"])])
    seen = SeenTracker()
    k = _kinds(guard_schema(_schema(["s-buy", "s-nav"]), obs, seen, [CLICK_NAV, _scroll("s-buy"), _scroll("s-nav")]))
    assert "scroll_to" not in k and set(k) == {"read", "leave", "click"}
    k = _kinds(guard_schema(_schema(["s-buy", "s-nav"]), obs, seen, [_scroll("s-buy"), _scroll("s-nav"), SELECT]))
    assert k["scroll_to"] == ["s-buy", "s-nav"]


def test_read_is_not_offered_straight_after_read():
    obs = _obs([("s-buy", "Print", True, ["e-1"])])
    assert "read" not in _kinds(guard_schema(_schema([]), obs, SeenTracker(), [CLICK_NAV, READ]))
    assert "read" in _kinds(guard_schema(_schema([]), obs, SeenTracker(), [READ, SELECT]))
    assert "read" in _kinds(guard_schema(_schema([]), obs, None, []))
