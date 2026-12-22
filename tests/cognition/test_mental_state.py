"""Black-box tests for ecosim.cognition.mental_state and the step schema (micro-phase 2.3), written from
docs/shopper.md alone (sections 1, 2 and 5).

No model calls and no browser: observations come from ``read_html`` (static mode) on small HTML strings and on the
mock store's product page file.

``step_schema`` is looked up in ``ecosim.cognition.mental_state`` first and ``ecosim.cognition.prompts`` second
(the spec lists both modules and does not say which one holds it).
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from ecosim.cognition.mental_state import Belief, MentalState
from ecosim.config.action_config import Action, action_schema
from ecosim.world.page_reader import read_html

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("schema_check_arrays", _HERE / "schema_check_arrays.py")
schema_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(schema_check)
accepts = schema_check.accepts

ROOT = Path(__file__).resolve().parents[2]
PRODUCT_HTML = ROOT / "stores" / "tamsin-hollow" / "products" / "dune-gradient-print.html"


def _lookup(name: str):
    for modname in ("ecosim.cognition.mental_state", "ecosim.cognition.prompts"):
        mod = importlib.import_module(modname)
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError(f"{name} is in neither ecosim.cognition.mental_state nor ecosim.cognition.prompts")


step_schema = _lookup("step_schema")

# --------------------------------------------------------------------------- spec limits (docs/shopper.md section 1)

STAGES = ("explore", "evaluate", "compare", "decide", "confirm")
CONFIDENCES = ("low", "medium", "high")
LIM = {"object": 60, "attribute": 40, "judgement": 80, "evidence": 100}
DOUBT_MAX = 100
INTENTION_MAX = 140
MAX_BELIEFS = 4
MAX_DOUBTS = 3


def belief_dict(**over) -> dict:
    d = {"object": "the print", "attribute": "price", "judgement": "fair for the size",
         "evidence": "$26.00 for 8 x 10 in", "confidence": "medium"}
    d.update(over)
    return d


def state_dict(**over) -> dict:
    d = {"stage": "evaluate", "beliefs": [belief_dict()], "doubts": ["is the canvas worth extra?"],
         "intention": "check the prices by option before deciding"}
    d.update(over)
    return d


def max_state_dict() -> dict:
    return {
        "stage": "evaluate",
        "beliefs": [belief_dict(**{k: "b" * n for k, n in LIM.items()}, confidence="high") for _ in range(MAX_BELIEFS)],
        "doubts": ["d" * DOUBT_MAX] * MAX_DOUBTS,
        "intention": "i" * INTENTION_MAX,
    }


def product_obs():
    return read_html(PRODUCT_HTML.read_text(encoding="utf-8"), url="http://shop.test/products/dune-gradient-print.html")


def element(obs, role: str, name: str):
    hits = [e for e in obs.elements if e.role == role and e.name == name]
    assert len(hits) == 1, f"expected exactly one {role} {name!r}, got {len(hits)}"
    return hits[0]


# --------------------------------------------------------------------------- MentalState / Belief


def test_initial_state_matches_spec():
    s = MentalState.initial()
    assert s.stage == "explore"
    assert list(s.beliefs) == []
    assert list(s.doubts) == []
    assert s.intention == ""


def test_initial_is_valid_and_round_trips():
    s = MentalState.initial()
    again = MentalState.from_dict(s.to_dict())
    assert again == s
    assert s.to_dict() == {"stage": "explore", "beliefs": [], "doubts": [], "intention": ""}
    assert MentalState.initial() == MentalState.initial()


def test_initial_passes_the_state_schema():
    schema = step_schema(product_obs(), can_go_back=False)
    assert accepts(MentalState.initial().to_dict(), schema["properties"]["state"])


def test_round_trip_full_state():
    d = state_dict(beliefs=[belief_dict(), belief_dict(object="shipping", attribute="speed", confidence="low")],
                   doubts=["a", "b"])
    s = MentalState.from_dict(d)
    assert s.to_dict() == d
    assert MentalState.from_dict(s.to_dict()) == s


def test_belief_round_trip():
    b = Belief(**belief_dict())
    assert b.to_dict() == belief_dict()
    assert Belief.from_dict(b.to_dict()) == b


def test_to_dict_is_json_serialisable_plain_data():
    s = MentalState.from_dict(max_state_dict())
    out = json.loads(json.dumps(s.to_dict()))
    assert out == max_state_dict()


def test_state_and_belief_are_frozen():
    s = MentalState.from_dict(state_dict())
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.stage = "decide"
    b = Belief(**belief_dict())
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.confidence = "high"


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_is_valid(stage):
    assert MentalState.from_dict(state_dict(stage=stage)).stage == stage


@pytest.mark.parametrize("stage", ["browse", "", "EXPLORE", "Explore", " explore", None, 3, ["explore"]])
def test_invalid_stage_rejected_by_from_dict(stage):
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(stage=stage))


@pytest.mark.parametrize("stage", ["browse", "", "EXPLORE", None])
def test_invalid_stage_rejected_by_constructor(stage):
    with pytest.raises(ValueError):
        MentalState(stage=stage, beliefs=[], doubts=[], intention="")


@pytest.mark.parametrize("conf", CONFIDENCES)
def test_every_confidence_is_valid(conf):
    assert Belief(**belief_dict(confidence=conf)).confidence == conf


@pytest.mark.parametrize("conf", ["none", "LOW", "Medium", "", None, 0.5, 1, ["low"]])
def test_invalid_confidence_rejected(conf):
    with pytest.raises(ValueError):
        Belief(**belief_dict(confidence=conf))
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(beliefs=[belief_dict(confidence=conf)]))


@pytest.mark.parametrize("field", list(LIM))
def test_belief_field_at_limit_passes_one_over_fails(field):
    n = LIM[field]
    ok = Belief(**belief_dict(**{field: "x" * n}))
    assert getattr(ok, field) == "x" * n
    with pytest.raises(ValueError):
        Belief(**belief_dict(**{field: "x" * (n + 1)}))
    # same limit through the state's from_dict
    MentalState.from_dict(state_dict(beliefs=[belief_dict(**{field: "x" * n})]))
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(beliefs=[belief_dict(**{field: "x" * (n + 1)})]))


def test_intention_at_limit_passes_one_over_fails():
    MentalState.from_dict(state_dict(intention="i" * INTENTION_MAX))
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(intention="i" * (INTENTION_MAX + 1)))
    with pytest.raises(ValueError):
        MentalState(stage="explore", beliefs=[], doubts=[], intention="i" * (INTENTION_MAX + 1))


def test_doubt_length_at_limit_passes_one_over_fails():
    MentalState.from_dict(state_dict(doubts=["d" * DOUBT_MAX]))
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(doubts=["d" * (DOUBT_MAX + 1)]))
    # only one over-long doubt among valid ones is enough
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(doubts=["ok", "d" * (DOUBT_MAX + 1)]))


def test_limits_count_characters_not_bytes():
    MentalState.from_dict(state_dict(intention="é" * INTENTION_MAX))
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(intention="é" * (INTENTION_MAX + 1)))


@pytest.mark.parametrize("n", range(0, MAX_BELIEFS + 1))
def test_belief_counts_zero_to_four_pass(n):
    s = MentalState.from_dict(state_dict(beliefs=[belief_dict()] * n))
    assert len(s.beliefs) == n


def test_fifth_belief_fails():
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(beliefs=[belief_dict()] * (MAX_BELIEFS + 1)))
    with pytest.raises(ValueError):
        MentalState(stage="explore", beliefs=[Belief(**belief_dict())] * (MAX_BELIEFS + 1), doubts=[], intention="")


@pytest.mark.parametrize("n", range(0, MAX_DOUBTS + 1))
def test_doubt_counts_zero_to_three_pass(n):
    s = MentalState.from_dict(state_dict(doubts=["d"] * n))
    assert len(s.doubts) == n


def test_fourth_doubt_fails():
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(doubts=["d"] * (MAX_DOUBTS + 1)))
    with pytest.raises(ValueError):
        MentalState(stage="explore", beliefs=[], doubts=["d"] * (MAX_DOUBTS + 1), intention="")


def test_maximal_state_is_valid():
    s = MentalState.from_dict(max_state_dict())
    assert len(s.beliefs) == MAX_BELIEFS and len(s.doubts) == MAX_DOUBTS
    assert len(s.intention) == INTENTION_MAX


@pytest.mark.parametrize("bad", [
    {"doubts": [1]}, {"doubts": "not a list"}, {"intention": None}, {"intention": 5},
    {"beliefs": "nope"}, {"beliefs": [None]}, {"beliefs": [belief_dict(object=None)]},
    {"beliefs": [belief_dict(evidence=3)]},
])
def test_wrong_types_rejected(bad):
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(**bad))


@pytest.mark.parametrize("missing", ["stage", "beliefs", "doubts", "intention"])
def test_missing_state_key_rejected(missing):
    d = state_dict()
    del d[missing]
    with pytest.raises(ValueError):
        MentalState.from_dict(d)


@pytest.mark.parametrize("missing", ["object", "attribute", "judgement", "evidence", "confidence"])
def test_missing_belief_key_rejected(missing):
    d = belief_dict()
    del d[missing]
    with pytest.raises(ValueError):
        MentalState.from_dict(state_dict(beliefs=[d]))


# --------------------------------------------------------------------------- step_schema


def valid_step(obs, **state_over) -> dict:
    atc = element(obs, "button", "Add to cart")
    return {"state": state_dict(**state_over), "action": Action("click", target=atc.id).to_dict()}


def test_step_schema_is_plain_json():
    schema = step_schema(product_obs(), can_go_back=True)
    assert json.loads(json.dumps(schema)) == schema


def test_step_schema_uses_only_checkable_keywords():
    schema_check.check_supported(step_schema(product_obs(), can_go_back=True))


def test_step_schema_accepts_a_valid_step():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts(valid_step(obs), schema)


def test_step_schema_accepts_every_stage_and_action_shape():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=True)
    for stage in STAGES:
        assert accepts({"state": state_dict(stage=stage), "action": {"type": "read"}}, schema), stage
    for a in ({"type": "leave"}, {"type": "back"}, {"type": "read"}):
        assert accepts({"state": state_dict(), "action": a}, schema), a


def test_step_schema_accepts_initial_state_and_maximal_state():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts({"state": MentalState.initial().to_dict(), "action": {"type": "read"}}, schema)
    assert accepts({"state": max_state_dict(), "action": {"type": "leave"}}, schema)


def test_step_schema_top_level_shape():
    schema = step_schema(product_obs(), can_go_back=False)
    assert schema["type"] == "object"
    assert list(schema["required"]) == ["state", "action"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"state", "action"}


def test_step_schema_state_comes_before_action():
    schema = step_schema(product_obs(), can_go_back=False)
    assert list(schema["properties"]) == ["state", "action"]


def test_step_schema_embeds_the_1_4_action_schema():
    obs = product_obs()
    for back in (False, True):
        schema = step_schema(obs, can_go_back=back)
        assert schema["properties"]["action"] == action_schema(obs, can_go_back=back)


def test_step_schema_can_go_back_controls_back():
    obs = product_obs()
    step = {"state": state_dict(), "action": {"type": "back"}}
    assert not accepts(step, step_schema(obs, can_go_back=False))
    assert accepts(step, step_schema(obs, can_go_back=True))


def test_step_schema_rejects_missing_action():
    obs = product_obs()
    assert not accepts({"state": state_dict()}, step_schema(obs, can_go_back=False))


def test_step_schema_rejects_missing_state():
    obs = product_obs()
    step = valid_step(obs)
    del step["state"]
    assert not accepts(step, step_schema(obs, can_go_back=False))


def test_step_schema_rejects_illegal_action_target():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    bad = {"state": state_dict(), "action": {"type": "click", "target": "e-00000000"}}
    assert not accepts(bad, schema)
    # a section id is not a click target, but in static mode it is a legal scroll_to target (decision 0018)
    sec = obs.sections[0].id
    assert not accepts({"state": state_dict(), "action": {"type": "click", "target": sec}}, schema)
    assert accepts({"state": state_dict(), "action": {"type": "scroll_to", "target": sec}}, schema)
    assert not accepts({"state": state_dict(), "action": {"type": "scroll_to", "target": "s-deadbeef"}}, schema)
    # an option the select does not offer
    size = element(obs, "select", "Size")
    assert not accepts({"state": state_dict(),
                        "action": {"type": "select_option", "target": size.id, "value": "99 x 99 in"}}, schema)


def test_step_schema_rejects_a_fifth_belief():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts(valid_step(obs, beliefs=[belief_dict()] * MAX_BELIEFS), schema)
    assert not accepts(valid_step(obs, beliefs=[belief_dict()] * (MAX_BELIEFS + 1)), schema)


def test_step_schema_rejects_a_fourth_doubt():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts(valid_step(obs, doubts=["d"] * MAX_DOUBTS), schema)
    assert not accepts(valid_step(obs, doubts=["d"] * (MAX_DOUBTS + 1)), schema)


def test_step_schema_rejects_an_overlong_intention():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts(valid_step(obs, intention="i" * INTENTION_MAX), schema)
    assert not accepts(valid_step(obs, intention="i" * (INTENTION_MAX + 1)), schema)


@pytest.mark.parametrize("field", list(LIM))
def test_step_schema_belief_field_limits(field):
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    n = LIM[field]
    assert accepts(valid_step(obs, beliefs=[belief_dict(**{field: "x" * n})]), schema)
    assert not accepts(valid_step(obs, beliefs=[belief_dict(**{field: "x" * (n + 1)})]), schema)


def test_step_schema_doubt_length_limit():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert accepts(valid_step(obs, doubts=["d" * DOUBT_MAX]), schema)
    assert not accepts(valid_step(obs, doubts=["d" * (DOUBT_MAX + 1)]), schema)


def test_step_schema_rejects_bad_stage_and_confidence():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert not accepts(valid_step(obs, stage="browse"), schema)
    assert not accepts(valid_step(obs, beliefs=[belief_dict(confidence="certain")]), schema)


def test_step_schema_rejects_extra_top_level_property():
    obs = product_obs()
    step = valid_step(obs)
    step["thoughts"] = "hmm"
    assert not accepts(step, step_schema(obs, can_go_back=False))


def test_step_schema_rejects_extra_property_inside_state():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    assert not accepts(valid_step(obs, mood="bored"), schema)
    assert not accepts(valid_step(obs, beliefs=[belief_dict(extra="x")]), schema)


@pytest.mark.parametrize("missing", ["stage", "beliefs", "doubts", "intention"])
def test_step_schema_requires_every_state_field(missing):
    obs = product_obs()
    step = valid_step(obs)
    del step["state"][missing]
    assert not accepts(step, step_schema(obs, can_go_back=False))


def test_step_schema_requires_every_belief_field():
    obs = product_obs()
    schema = step_schema(obs, can_go_back=False)
    for missing in ("object", "attribute", "judgement", "evidence", "confidence"):
        d = belief_dict()
        del d[missing]
        assert not accepts(valid_step(obs, beliefs=[d]), schema), missing


def test_step_schema_on_a_small_hand_built_page_with_search_and_quantity():
    html = ("<html><head><title>Mini</title></head><body><h1>Mini shop</h1>"
            "<form><label for=q>Search</label><input id=q type=text name=q></form>"
            "<label for=n>Quantity</label><input id=n type=number value=1>"
            "<a href='/cart.html'>Cart</a></body></html>")
    obs = read_html(html, url="http://shop.test/mini.html")
    schema = step_schema(obs, can_go_back=False)
    box = element(obs, "textbox", "Search")
    qty = element(obs, "number", "Quantity")
    ok_search = {"state": state_dict(), "action": {"type": "search", "target": box.id, "text": "lamp"}}
    assert accepts(ok_search, schema)
    ok_qty = {"state": state_dict(), "action": {"type": "set_quantity", "target": qty.id, "value": 2}}
    assert accepts(ok_qty, schema)
    bad_target = {"state": state_dict(), "action": {"type": "search", "target": qty.id, "text": "lamp"}}
    assert not accepts(bad_target, schema)


def test_step_schema_does_not_change_between_calls():
    obs = product_obs()
    assert step_schema(obs, can_go_back=True) == step_schema(obs, can_go_back=True)
