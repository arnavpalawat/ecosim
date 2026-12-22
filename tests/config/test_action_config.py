"""Black-box tests for ecosim.config.action_config (micro-phase 1.4), written from docs/actions.md alone.

No browser: observations come from ``read_html`` on the mock store's HTML and on a fixture page, which is also how
static-mode legality (spec section 2) is exercised. Layout-mode legality and the executor are in
tests/world/test_transitions.py.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ecosim.config.action_config import (
    Action,
    IllegalAction,
    action_schema,
    legal_actions,
    metric_type,
    validate,
)
from ecosim.world.page_reader import read_html
from ecosim.world.store import load_store
from schema_check import accepts, check_supported, schema_vs_validate_problems

STORE_ROOT = load_store("tamsin-hollow").root
PLAY = Path(__file__).resolve().parents[1] / "world" / "fixtures" / "transitions" / "fx" / "play.html"


def A(type_, target=None, value=None, text=None):  # noqa: N802
    return Action(type=type_, target=target, value=value, text=text)


def store_obs(path):
    return read_html((STORE_ROOT / path.lstrip("/")).read_text(encoding="utf-8"), url=path)


def play_obs():
    return read_html(PLAY.read_text(encoding="utf-8"), url="/fx/play.html")


def el(obs, role, name):
    hits = [e for e in obs.elements if e.role == role and e.name == name]
    assert hits, f"no {role} named {name!r}: {[(e.role, e.name) for e in obs.elements]}"
    return hits[0]


def link_to(obs, href):
    hits = [e for e in obs.elements if e.role == "link" and e.href == href]
    assert hits, f"no link to {href}"
    return hits[0]


@pytest.fixture(scope="module")
def product():
    return store_obs("/products/dune-gradient-print.html")


@pytest.fixture(scope="module")
def play():
    return play_obs()


def flatten_strings(x, _seen=None):
    """Every string reachable in a LegalActions-like value (its exact shape is not specified, only its content)."""
    out = set()
    _seen = _seen or set()
    if id(x) in _seen:
        return out
    _seen.add(id(x))
    if isinstance(x, str):
        out.add(x)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            out |= flatten_strings(getattr(x, f.name), _seen)
    elif isinstance(x, dict):
        for k, v in x.items():
            out |= flatten_strings(k, _seen) | flatten_strings(v, _seen)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            out |= flatten_strings(v, _seen)
    elif hasattr(x, "__dict__"):
        out |= flatten_strings(vars(x), _seen)
    return out


# ------------------------------------------------------------------ 1. Action


ROUND_TRIP = [
    A("click", "e-11111111"),
    A("select_option", "e-55b69a48", value="12 x 16 in"),
    A("set_quantity", "e-3a9d3363", value=3),
    A("search", "e-feb203c2", text="linen pillow"),
    A("scroll_to", "s-22222222"),
    A("back"),
    A("read"),
    A("leave"),
]


@pytest.mark.parametrize("a", ROUND_TRIP, ids=lambda a: a.type)
def test_action_round_trip_exact(a):
    d = a.to_dict()
    assert Action.from_dict(d) == a
    assert Action.from_dict(json.loads(json.dumps(d))) == a
    assert Action.from_dict(d).to_dict() == d


def test_action_serialised_form_matches_spec_example():
    a = A("select_option", "e-55b69a48", value="12 x 16 in")
    assert a.to_dict() == {"type": "select_option", "target": "e-55b69a48", "value": "12 x 16 in"}


@pytest.mark.parametrize("a", ROUND_TRIP, ids=lambda a: a.type)
def test_to_dict_omits_fields_that_do_not_apply(a):
    d = a.to_dict()
    assert d["type"] == a.type
    assert set(d) <= {"type", "target", "value", "text"}
    assert all(v is not None for v in d.values())
    expected_keys = {
        "click": {"type", "target"},
        "select_option": {"type", "target", "value"},
        "set_quantity": {"type", "target", "value"},
        "search": {"type", "target", "text"},
        "scroll_to": {"type", "target"},
        "back": {"type"},
        "read": {"type"},
        "leave": {"type"},
    }[a.type]
    assert set(d) == expected_keys


def test_action_is_a_frozen_dataclass():
    a = A("click", "e-11111111")
    assert dataclasses.is_dataclass(a)
    assert type(a).__dataclass_params__.frozen
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.target = "e-other"  # type: ignore[misc]
    assert [f.name for f in dataclasses.fields(Action)] == ["type", "target", "value", "text"]


def test_equal_actions_compare_equal():
    assert A("click", "e-1") == A("click", "e-1")
    assert A("click", "e-1") != A("click", "e-2")


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "click", "target": "e-1", "extra": 1},          # unknown key
        {"type": "teleport", "target": "e-1"},                    # unknown type
        {"target": "e-1"},                                        # missing type
        {"type": "click"},                                        # click needs a target
        {"type": "click", "target": "e-1", "value": "x"},         # click has no value
        {"type": "click", "target": "e-1", "text": "x"},          # click has no text
        {"type": "select_option", "target": "e-1"},               # needs value
        {"type": "select_option", "value": "A"},                  # needs target
        {"type": "select_option", "target": "e-1", "value": "A", "text": "x"},
        {"type": "set_quantity", "target": "e-1"},                # needs value
        {"type": "set_quantity", "target": "e-1", "text": "3"},   # wrong field
        {"type": "search", "target": "e-1"},                      # needs text
        {"type": "search", "target": "e-1", "text": "x", "value": "y"},
        {"type": "scroll_to"},                                    # needs target
        {"type": "scroll_to", "target": "s-1", "value": 1},
        {"type": "back", "target": "e-1"},                        # takes nothing
        {"type": "read", "text": "x"},
        {"type": "leave", "value": 1},
    ],
    ids=lambda d: json.dumps(d, sort_keys=True),
)
def test_from_dict_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        Action.from_dict(bad)


# ------------------------------------------------------------------ 2. metric types (pre-registration section 2)


ALL_METRIC_TYPES = {"click_purchase", "click_other", "select_option", "set_quantity", "search", "scroll_to", "back",
                    "read", "leave"}


def test_metric_type_covers_all_nine_types():
    seen = set()
    for a in ROUND_TRIP:
        for pi in (False, True):
            seen.add(metric_type(a, pi))
    assert seen == ALL_METRIC_TYPES


def test_click_metric_depends_on_purchase_intent():
    c = A("click", "e-1")
    assert metric_type(c, True) == "click_purchase"
    assert metric_type(c, False) == "click_other"


@pytest.mark.parametrize("a", [a for a in ROUND_TRIP if a.type != "click"], ids=lambda a: a.type)
@pytest.mark.parametrize("pi", [False, True])
def test_non_click_metric_is_own_type_whatever_purchase_intent(a, pi):
    # select_option / set_quantity on purchase-intent controls keep their own metric type
    assert metric_type(a, pi) == a.type


# ------------------------------------------------------------------ 3. validate / legal_actions (static mode)


@pytest.mark.parametrize("back", [False, True])
def test_read_and_leave_are_always_legal(product, back):
    validate(A("read"), product, can_go_back=back)
    validate(A("leave"), product, can_go_back=back)


def test_back_legal_only_with_history(product):
    validate(A("back"), product, can_go_back=True)
    with pytest.raises(IllegalAction):
        validate(A("back"), product, can_go_back=False)


def test_static_mode_every_element_counts_as_in_view(product):
    assert product.mode == "static"
    footer_link = link_to(product, "/shipping.html")   # last section of the page
    validate(A("click", footer_link.id), product, can_go_back=False)
    cart = link_to(product, "/cart.html")
    validate(A("click", cart.id), product, can_go_back=False)


def test_static_mode_scroll_to_is_legal_for_every_section(product, play):
    # no viewport in static mode: scroll_to means "move on to that part of the page" (decision 0018)
    for obs in (product, play):
        assert obs.mode == "static" and obs.sections
        for s in obs.sections:
            validate(A("scroll_to", s.id), obs, can_go_back=False)
            validate(A("scroll_to", s.id), obs, can_go_back=True)
        assert legal_actions(obs, can_go_back=False).scroll_to == tuple(s.id for s in obs.sections)


def test_static_mode_scroll_to_rejects_unknown_ids(product):
    for bad in ("s-deadbeef", "", link_to(product, "/cart.html").id):
        with pytest.raises(IllegalAction):
            validate(A("scroll_to", bad), product, can_go_back=True)


def test_static_mode_back_follows_can_go_back(product):
    validate(A("back"), product, can_go_back=True)
    with pytest.raises(IllegalAction):
        validate(A("back"), product, can_go_back=False)
    assert legal_actions(product, can_go_back=True).back and not legal_actions(product, can_go_back=False).back


def test_click_legal_on_link_button_checkbox_radio(play):
    for role, name in [("link", "Local link"), ("button", "Enabled action"), ("checkbox", "Gift wrap"),
                       ("radio", "Pick me")]:
        validate(A("click", el(play, role, name).id), play, can_go_back=False)


@pytest.mark.parametrize("role,name", [("select", "Colour"), ("number", "Amount"), ("textbox", "Search the store")])
def test_click_illegal_on_other_roles(play, role, name):
    with pytest.raises(IllegalAction):
        validate(A("click", el(play, role, name).id), play, can_go_back=False)


def test_click_illegal_on_disabled_button(play):
    with pytest.raises(IllegalAction):
        validate(A("click", el(play, "button", "Disabled action").id), play, can_go_back=False)


def test_click_illegal_on_off_origin_link(play):
    away = el(play, "link", "Away link")
    assert away.href.startswith("http://example.com")
    with pytest.raises(IllegalAction):
        validate(A("click", away.id), play, can_go_back=False)


def test_click_legal_on_own_origin_link(play):
    validate(A("click", el(play, "link", "Local link").id), play, can_go_back=False)


def test_click_unknown_id_is_illegal(product):
    with pytest.raises(IllegalAction):
        validate(A("click", "e-deadbeef"), product, can_go_back=False)


def test_click_on_a_section_id_is_illegal(product):
    with pytest.raises(IllegalAction):
        validate(A("click", product.sections[0].id), product, can_go_back=False)


def test_scroll_to_with_an_element_id_is_illegal(play):
    with pytest.raises(IllegalAction):
        validate(A("scroll_to", el(play, "button", "Enabled action").id), play, can_go_back=False)


def test_select_option_legality(product):
    size = el(product, "select", "Size")
    assert size.value == "8 x 10 in" and len(size.options) == 3
    validate(A("select_option", size.id, value="12 x 16 in"), product, can_go_back=False)
    validate(A("select_option", size.id, value="18 x 24 in"), product, can_go_back=False)
    for bad in ("8 x 10 in",            # the current value
                "24 x 36 in",           # not offered
                "12 x 16",              # near miss
                "Canvas"):              # offered by a different select
        with pytest.raises(IllegalAction):
            validate(A("select_option", size.id, value=bad), product, can_go_back=False)


def test_select_option_wrong_role_or_disabled_or_unknown_is_illegal(play):
    with pytest.raises(IllegalAction):
        validate(A("select_option", el(play, "button", "Enabled action").id, value="Red"), play, can_go_back=False)
    with pytest.raises(IllegalAction):
        validate(A("select_option", el(play, "select", "Locked colour").id, value="Green"), play, can_go_back=False)
    with pytest.raises(IllegalAction):
        validate(A("select_option", "e-deadbeef", value="Green"), play, can_go_back=False)
    validate(A("select_option", el(play, "select", "Colour").id, value="Blue"), play, can_go_back=False)


def test_set_quantity_legality_from_the_observation(product):
    q = el(product, "number", "Quantity")
    assert q.value == "1"
    for v in (2, 10, 99):  # 11..99 is fine for validate(): the page's own max is checked by the executor
        validate(A("set_quantity", q.id, value=v), product, can_go_back=False)
    for v in (0, -3, 100, 1000, 1):  # 1 is the current value
        with pytest.raises(IllegalAction):
            validate(A("set_quantity", q.id, value=v), product, can_go_back=False)


def test_set_quantity_wrong_role_is_illegal(product, play):
    with pytest.raises(IllegalAction):
        validate(A("set_quantity", el(product, "select", "Size").id, value=2), product, can_go_back=False)
    with pytest.raises(IllegalAction):
        validate(A("set_quantity", el(play, "textbox", "Search the store").id, value=2), play, can_go_back=False)
    with pytest.raises(IllegalAction):
        validate(A("set_quantity", "e-deadbeef", value=2), play, can_go_back=False)


def test_search_legality(play):
    box = el(play, "textbox", "Search the store")
    validate(A("search", box.id, text="a"), play, can_go_back=False)
    validate(A("search", box.id, text="x" * 100), play, can_go_back=False)
    for bad in ("", "x" * 101):
        with pytest.raises(IllegalAction):
            validate(A("search", box.id, text=bad), play, can_go_back=False)


def test_search_on_non_textbox_or_unknown_is_illegal(play):
    for role, name in [("number", "Amount"), ("select", "Colour"), ("button", "Enabled action")]:
        with pytest.raises(IllegalAction):
            validate(A("search", el(play, role, name).id, text="lamp"), play, can_go_back=False)
    with pytest.raises(IllegalAction):
        validate(A("search", "e-deadbeef", text="lamp"), play, can_go_back=False)


def test_illegal_action_carries_a_reason():
    obs = play_obs()
    with pytest.raises(IllegalAction) as ei:
        validate(A("click", "e-deadbeef"), obs, can_go_back=False)
    assert str(ei.value).strip()


def test_legal_actions_content_matches_validate(product):
    la = legal_actions(product, can_go_back=False)
    strings = flatten_strings(la)
    legal_ids = {e.id for e in product.elements if e.role in ("link", "button")}
    # every clickable target is listed; section ids appear only as scroll_to targets (all of them, in static mode)
    assert legal_ids <= strings
    assert not ({s.id for s in product.sections} & flatten_strings(dataclasses.replace(la, scroll_to=())))
    assert set(la.scroll_to) == {s.id for s in product.sections}
    # select options per element are listed
    assert {"12 x 16 in", "18 x 24 in"} <= strings
    assert "No such option" not in strings


def test_legal_actions_excludes_illegal_targets(play):
    strings = flatten_strings(legal_actions(play, can_go_back=False))
    assert el(play, "button", "Enabled action").id in strings
    assert el(play, "button", "Disabled action").id not in strings
    assert el(play, "link", "Away link").id not in strings
    assert el(play, "select", "Locked colour").id not in strings


def test_legal_actions_is_deterministic(product):
    a = flatten_strings(legal_actions(product, can_go_back=True))
    b = flatten_strings(legal_actions(product, can_go_back=True))
    assert a == b


# ------------------------------------------------------------------ 4. action_schema


def test_schema_checker_itself_rejects_unsupported_keywords():
    with pytest.raises(AssertionError, match="unsupported keyword"):
        accepts({"type": "x"}, {"type": "object", "pattern": "^a"})
    with pytest.raises(AssertionError, match="unsupported keyword"):
        check_supported({"oneOf": [{"type": "object", "anyOf": []}]})


def test_schema_checker_semantics():
    s = {"oneOf": [{"type": "object", "properties": {"t": {"const": "a"}, "n": {"type": "integer", "minimum": 1, "maximum": 3}},
                    "required": ["t"], "additionalProperties": False},
                   {"type": "object", "properties": {"t": {"enum": ["b", "c"]}, "s": {"type": "string", "minLength": 1, "maxLength": 2}},
                    "required": ["t", "s"]}]}
    assert accepts({"t": "a"}, s) and accepts({"t": "a", "n": 3}, s)
    assert not accepts({"t": "a", "n": 4}, s) and not accepts({"t": "a", "n": True}, s)
    assert not accepts({"t": "a", "z": 1}, s)
    assert accepts({"t": "b", "s": "x", "z": 1}, s) and not accepts({"t": "b", "s": ""}, s)
    assert not accepts({"t": "c"}, s) and not accepts({"t": "d", "s": "x"}, s)


def test_schema_is_json_serialisable_one_of_over_types(product):
    sch = action_schema(product, can_go_back=True)
    json.dumps(sch)
    check_supported(sch)
    assert isinstance(sch["oneOf"], list) and sch["oneOf"]


def test_schema_accepts_legal_and_rejects_illegal_examples(product):
    sch = action_schema(product, can_go_back=False)
    size = el(product, "select", "Size")
    cart = link_to(product, "/cart.html")
    qty = el(product, "number", "Quantity")
    for ok in (A("read"), A("leave"), A("click", cart.id), A("select_option", size.id, value="12 x 16 in"),
               A("set_quantity", qty.id, value=3)):
        assert accepts(ok.to_dict(), sch), ok
    for bad in (A("click", "e-deadbeef"), A("select_option", size.id, value="24 x 36 in"),
                A("select_option", size.id, value="8 x 10 in"), A("set_quantity", qty.id, value=0),
                A("set_quantity", qty.id, value=1000), A("back"), A("click", size.id)):
        assert not accepts(bad.to_dict(), sch), bad


def test_schema_select_values_are_per_target(play):
    sch = action_schema(play, can_go_back=False)
    colour = el(play, "select", "Colour")
    far = el(play, "select", "Far select")
    assert accepts(A("select_option", colour.id, value="Blue").to_dict(), sch)
    assert accepts(A("select_option", far.id, value="B").to_dict(), sch)
    assert not accepts(A("select_option", colour.id, value="B").to_dict(), sch)   # another select's option
    assert not accepts(A("select_option", far.id, value="Blue").to_dict(), sch)


def test_schema_search_text_length_bounds(play):
    sch = action_schema(play, can_go_back=False)
    box = el(play, "textbox", "Search the store")
    assert accepts(A("search", box.id, text="a").to_dict(), sch)
    assert accepts(A("search", box.id, text="x" * 100).to_dict(), sch)
    assert not accepts({"type": "search", "target": box.id, "text": ""}, sch)
    assert not accepts({"type": "search", "target": box.id, "text": "x" * 101}, sch)
    assert not accepts({"type": "search", "target": box.id}, sch)
    assert not accepts({"type": "search", "target": box.id, "text": 5}, sch)


def test_schema_rejects_wrong_value_types_and_unknown_types(play):
    sch = action_schema(play, can_go_back=True)
    amt = el(play, "number", "Amount")
    assert not accepts({"type": "set_quantity", "target": amt.id, "value": "3"}, sch)
    assert not accepts({"type": "set_quantity", "target": amt.id, "value": 2.5}, sch)
    assert not accepts({"type": "set_quantity", "target": amt.id, "value": True}, sch)
    assert not accepts({"type": "teleport"}, sch)
    assert not accepts({}, sch)
    assert accepts({"type": "back"}, sch)


@pytest.mark.parametrize("back", [False, True])
def test_schema_back_branch_follows_can_go_back(product, back):
    sch = action_schema(product, can_go_back=back)
    assert accepts({"type": "back"}, sch) is back
    assert accepts({"type": "read"}, sch) and accepts({"type": "leave"}, sch)


def test_schema_static_mode_accepts_scroll_to_any_section(product, play):
    for obs in (product, play):
        sch = action_schema(obs, can_go_back=True)
        for s in obs.sections:
            assert accepts({"type": "scroll_to", "target": s.id}, sch)
        assert not accepts({"type": "scroll_to", "target": "s-deadbeef"}, sch)
        assert not accepts({"type": "scroll_to", "target": obs.elements[0].id}, sch)


def test_schema_omits_branches_with_no_legal_target():
    # a page with no interactive elements at all: only read, leave (and back) remain
    obs = read_html("<html><head><title>Bare</title></head><body><main><section><h1>Bare</h1><p>Text.</p></section></main></body></html>",
                    url="/bare.html")
    assert not obs.elements
    sch = action_schema(obs, can_go_back=False)
    assert accepts({"type": "read"}, sch) and accepts({"type": "leave"}, sch)
    for t in ("click", "select_option", "set_quantity", "search", "scroll_to", "back"):
        assert not accepts({"type": t, "target": "e-00000000", "value": 2, "text": "x"}, sch)
        assert not accepts({"type": t}, sch)


def test_schema_target_enums_hold_exactly_the_legal_ids(play):
    sch = action_schema(play, can_go_back=False)
    ids = {e.id for e in play.elements}
    for e in play.elements:
        accepted = accepts({"type": "click", "target": e.id}, sch)
        assert accepted == is_legal_click(play, e)
    assert not accepts({"type": "click", "target": "e-deadbeef"}, sch)
    assert ids  # sanity


def is_legal_click(obs, e):
    try:
        validate(A("click", e.id), obs, can_go_back=False)
    except IllegalAction:
        return False
    return True


@pytest.mark.parametrize("back", [False, True])
def test_schema_agrees_with_validate_on_store_pages_static(back):
    for path in ("/index.html", "/collections/wall-art.html", "/products/dune-gradient-print.html", "/cart.html",
                 "/checkout.html"):
        problems = schema_vs_validate_problems(store_obs(path), back)
        assert not problems, (path, problems[:5])


@pytest.mark.parametrize("back", [False, True])
def test_schema_agrees_with_validate_on_fixture_page_static(play, back):
    problems = schema_vs_validate_problems(play, back)
    assert not problems, problems[:5]
