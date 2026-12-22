"""Black-box tests for ecosim.cognition.prompts (micro-phase 2.3), written from docs/shopper.md alone.

No model calls, no browser. Observations come from ``read_html`` (static mode).

Snapshot: tests/cognition/fixtures/prompt_snapshot.json. Generate or refresh with
``ECOSIM_UPDATE_GOLDEN=1 pytest tests/cognition/test_prompts.py -k snapshot`` and review by eye.

ASSUMPTION (the spec does not define the history item type): a history item is any object exposing
``action`` (an ``Action``), ``target_role``, ``target_name``, ``navigated`` and the new page's title. ``hist_item``
below is the only place that builds one; adapt it if 2.3 settles on a different type.
"""

from __future__ import annotations

import difflib
import importlib
import importlib.util
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from ecosim.cognition.mental_state import Belief, MentalState
from ecosim.config.action_config import Action
from ecosim.profile.profile_sampler import Persona, sample
from ecosim.world.page_reader import read_html

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("schema_check_arrays", _HERE / "schema_check_arrays.py")
schema_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(schema_check)

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "stores" / "tamsin-hollow"
SNAPSHOT = _HERE / "fixtures" / "prompt_snapshot.json"


def _lookup(name: str):
    for modname in ("ecosim.cognition.prompts", "ecosim.cognition.mental_state"):
        mod = importlib.import_module(modname)
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError(f"{name} is in neither ecosim.cognition.prompts nor ecosim.cognition.mental_state")


build_messages = _lookup("build_messages")
render_persona = _lookup("render_persona")
parse_step = _lookup("parse_step")
StepOutputError = _lookup("StepOutputError")
step_schema = _lookup("step_schema")

NOT_AVAILABLE = "Persona: not available."

# --------------------------------------------------------------------------- fixtures / helpers


def page_obs(rel: str = "products/dune-gradient-print.html"):
    return read_html((STORE / rel).read_text(encoding="utf-8"), url="http://shop.test/" + rel)


def small_obs(title: str):
    return read_html(f"<html><head><title>{title}</title></head><body><h1>{title}</h1>"
                     f"<p>Only {title} here.</p><a href='/x.html'>Go</a></body></html>", url="http://shop.test/s.html")


def hist_item(action: Action, role=None, name=None, new_title=None):
    return SimpleNamespace(
        action=action, target_role=role, target_name=name,
        navigated=new_title is not None, new_title=new_title, page_title=new_title, title=new_title,
        url_before="http://shop.test/a", url_after="http://shop.test/b" if new_title else "http://shop.test/a",
        error=None, purchase_intent=False,
    )


WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


def numbered_history(n: int):
    return [hist_item(Action("click", target=f"e-{i:08d}"), "link", WORDS[i]) for i in range(n)]


def fixed_persona(**over) -> Persona:
    d = dict(persona_id="fixed-1", age_band="35-44", income_band="50-75k", region="South",
             shopping_frequency="few_times_month", price_sensitivity=0.8, patience=0.2,
             big_five={"openness": 0.9, "conscientiousness": 0.5, "extraversion": 0.5,
                       "agreeableness": 0.5, "neuroticism": 0.1},
             goal="find a wall print for a bedroom", budget=60.0)
    d.update(over)
    return Persona(**d)


def sparse_persona() -> Persona:
    return Persona(persona_id="sparse", age_band=None, income_band=None, region=None, shopping_frequency=None,
                   price_sensitivity=0.5, patience=0.5, big_five={}, goal="look around the store", budget=None)


def state_with(n_beliefs=1, n_doubts=1) -> MentalState:
    b = Belief(object="the print", attribute="price", judgement="fair for the size",
               evidence="$26.00 for 8 x 10 in", confidence="medium")
    return MentalState(stage="evaluate", beliefs=[b] * n_beliefs, doubts=["is canvas worth it?"] * n_doubts,
                       intention="check prices by option")


def flat(messages) -> str:
    assert isinstance(messages, list) and messages
    for m in messages:
        assert set(m) >= {"role", "content"} and m["role"] in {"system", "user", "assistant"}
        assert isinstance(m["content"], str)
    return "\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


def system_text(messages) -> str:
    assert messages[0]["role"] == "system"
    return messages[0]["content"]


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def build(obs=None, persona="default", history=(), prev=None, variant="full"):
    obs = obs or page_obs()
    persona = fixed_persona() if persona == "default" else persona
    return build_messages(obs, persona, list(history), prev, variant=variant)


def history_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines()
            if re.match(r"^\s*\d+\. (click|select_option|set_quantity|search|scroll_to|back|read|leave)\b", ln)]


# --------------------------------------------------------------------------- parse_step


def good_payload(**over) -> dict:
    p = {"state": {"stage": "evaluate",
                   "beliefs": [{"object": "the print", "attribute": "price", "judgement": "fair",
                                "evidence": "$26.00", "confidence": "medium"}],
                   "doubts": ["is canvas worth it?"], "intention": "add it to the cart"},
         "action": {"type": "click", "target": "e-00761978"}}
    p.update(over)
    return p


def test_parse_step_accepts_a_dict():
    state, action = parse_step(good_payload())
    assert isinstance(state, MentalState) and isinstance(action, Action)
    assert state.stage == "evaluate" and state.intention == "add it to the cart"
    assert action == Action("click", target="e-00761978")


def test_parse_step_accepts_a_json_string():
    state, action = parse_step(json.dumps(good_payload()))
    assert state.stage == "evaluate"
    assert action.type == "click"


def test_parse_step_dict_and_string_agree():
    assert parse_step(good_payload()) == parse_step(json.dumps(good_payload()))


@pytest.mark.parametrize("action", [
    {"type": "read"}, {"type": "leave"}, {"type": "back"},
    {"type": "search", "target": "e-1", "text": "lamp"},
    {"type": "set_quantity", "target": "e-1", "value": 2},
    {"type": "select_option", "target": "e-1", "value": "Canvas"},
    {"type": "scroll_to", "target": "s-1"},
])
def test_parse_step_each_action_shape(action):
    _, a = parse_step(good_payload(action=action))
    assert a.to_dict() == action


def test_parse_step_initial_state_and_empty_lists():
    p = good_payload(state=MentalState.initial().to_dict())
    state, _ = parse_step(p)
    assert state == MentalState.initial()


def _bad(**kw):
    p = good_payload()
    for k, v in kw.items():
        if v is _DROP:
            del p[k]
        else:
            p[k] = v
    return p


_DROP = object()


def _state(**over):
    s = dict(good_payload()["state"])
    s.update(over)
    return s


BAD = {
    "missing_action": _bad(action=_DROP),
    "missing_state": _bad(state=_DROP),
    "extra_top_level": {**good_payload(), "thoughts": "x"},
    "empty_object": {},
    "state_not_object": _bad(state="explore"),
    "action_not_object": _bad(action="read"),
    "unknown_stage": _bad(state=_state(stage="browse")),
    "fifth_belief": _bad(state=_state(beliefs=[good_payload()["state"]["beliefs"][0]] * 5)),
    "fourth_doubt": _bad(state=_state(doubts=["d"] * 4)),
    "overlong_intention": _bad(state=_state(intention="i" * 141)),
    "extra_state_property": _bad(state=_state(mood="bored")),
    "bad_confidence": _bad(state=_state(beliefs=[{**good_payload()["state"]["beliefs"][0], "confidence": "sure"}])),
    "unknown_action_type": _bad(action={"type": "buy"}),
    "action_extra_field": _bad(action={"type": "read", "target": "e-1"}),
    "click_without_target": _bad(action={"type": "click"}),
    "quantity_not_int": _bad(action={"type": "set_quantity", "target": "e-1", "value": "two"}),
    "state_missing_field": _bad(state={k: v for k, v in good_payload()["state"].items() if k != "doubts"}),
}


@pytest.mark.parametrize("name", list(BAD))
def test_parse_step_rejects_bad_payload_dict(name):
    with pytest.raises(StepOutputError):
        parse_step(BAD[name])


@pytest.mark.parametrize("name", list(BAD))
def test_parse_step_rejects_bad_payload_json_string(name):
    with pytest.raises(StepOutputError):
        parse_step(json.dumps(BAD[name]))


@pytest.mark.parametrize("raw", ["", "not json", "{", '{"state": ', "[]", "null", "42", '"read"',
                                 json.dumps(good_payload())[:-5]])
def test_parse_step_rejects_non_json_or_wrong_json_shape(raw):
    with pytest.raises(StepOutputError):
        parse_step(raw)


@pytest.mark.parametrize("raw", [None, 5, [], ["state", "action"]])
def test_parse_step_rejects_wrong_input_type(raw):
    with pytest.raises(StepOutputError):
        parse_step(raw)


# --------------------------------------------------------------------------- system text


def test_system_text_is_identical_for_every_call():
    base = system_text(build())
    assert system_text(build(obs=page_obs("cart.html"), persona=sample(1, 3)[0], history=numbered_history(3))) == base
    assert system_text(build(prev=state_with())) == base
    assert system_text(build(obs=small_obs("Other"), persona=None)) == base


def test_system_text_content():
    t = system_text(build()).lower()
    assert "leav" in t and re.search(r"normal|acceptable|fine|okay|perfectly", t), "leaving must be called acceptable"
    assert "leave" in t
    assert "this person" in t or "this particular person" in t
    assert "optimal" in t, "act as the person would, not optimally"
    assert re.search(r"only (what|the)|shown|listed", t), "use only what is shown"
    assert "scroll_to" in t and "[below]" in t and "[above]" in t
    assert "payment" in t and "personal" in t and "never" in t
    assert "json" in t and "only" in t


# "evaluate" is a mental-state stage and is allowed; what must never appear is any hint of being evaluated.
FORBIDDEN = [r"\btest", "experiment", "score", "a/b", "variant", "edited", "benchmark",
             r"\bevaluation", r"\bevaluated\b", r"\bevaluator"]


@pytest.mark.parametrize("variant", ["full", "no_persona"])
@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_system_text_has_no_forbidden_words(pattern, variant):
    t = system_text(build(variant=variant)).lower()
    assert not re.search(pattern, t), f"system text contains {pattern!r}"


def test_no_forbidden_words_anywhere_outside_the_page_text():
    obs = small_obs("Quiet page")
    text = flat(build(obs=obs, persona=fixed_persona(), history=numbered_history(2), prev=state_with())).lower()
    text = text.replace(obs.text.lower(), "")
    for pattern in FORBIDDEN:
        assert not re.search(pattern, text), pattern


# --------------------------------------------------------------------------- message layout


def test_obs_text_appears_verbatim():
    obs = page_obs()
    assert obs.text in flat(build(obs=obs))


def test_block_order_page_persona_history_state():
    obs = page_obs()
    p = fixed_persona()
    f = flat(build(obs=obs, persona=p, history=numbered_history(2), prev=state_with()))
    i_page = f.index(obs.text)
    i_persona = f.index(render_persona(p))
    i_hist = f.index("1. click link \"alpha\"")
    i_state = f.index('"stage"')
    assert i_page + len(obs.text) <= i_persona < i_hist < i_state
    assert f.index(system_text(build())) < i_page


def test_prefix_sharing_two_personas_same_page():
    obs = page_obs()
    pa, pb = sample(2, seed=11)
    ta, tb = render_persona(pa), render_persona(pb)
    assert ta != tb
    hist = numbered_history(2)
    fa = flat(build(obs=obs, persona=pa, history=hist, prev=state_with()))
    fb = flat(build(obs=obs, persona=pb, history=hist, prev=state_with()))
    ia, ib = fa.index(ta), fb.index(tb)
    assert ia == ib and fa[:ia] == fb[:ib], "everything before the persona block must be byte-identical"
    assert fa.index(obs.text) + len(obs.text) <= ia, "system and page both sit inside the shared prefix"
    assert fa[ia + len(ta):] == fb[ib + len(tb):], "after the persona block nothing depends on the persona"


def test_prefix_sharing_in_message_list_form():
    obs = page_obs()
    pa, pb = sample(2, seed=12)
    ma, mb = build(obs=obs, persona=pa), build(obs=obs, persona=pb)
    shared = 0
    for x, y in zip(ma, mb):
        if x == y:
            shared += 1
        else:
            break
    assert shared >= 1 and ma[0] == mb[0], "the system message is shared"
    # the first differing message may start with shared text (system+page); the differing part holds the persona
    ta = render_persona(pa)
    assert any(ta in m["content"] for m in ma[shared:])


def test_same_persona_on_two_pages_differs_from_the_page_block_on():
    p = fixed_persona()
    o1, o2 = page_obs("products/dune-gradient-print.html"), page_obs("cart.html")
    assert o1.text != o2.text
    m1, m2 = build(obs=o1, persona=p), build(obs=o2, persona=p)
    assert system_text(m1) == system_text(m2)
    f1, f2 = flat(m1), flat(m2)
    start = f1.index(o1.text)
    assert f2.index(o2.text) == start, "the page block starts at the same offset"
    assert common_prefix_len(f1, f2) == start + common_prefix_len(o1.text, o2.text)


def test_history_and_state_do_not_move_the_page_block():
    obs = page_obs()
    a = flat(build(obs=obs))
    b = flat(build(obs=obs, history=numbered_history(5), prev=state_with(4, 3)))
    start = a.index(obs.text)
    assert b.index(obs.text) == start
    assert a[:start + len(obs.text)] == b[:start + len(obs.text)]


def test_build_messages_is_deterministic():
    args = dict(obs=page_obs(), persona=fixed_persona(), history=numbered_history(4), prev=state_with())
    assert build(**args) == build(**args)


def test_build_messages_does_not_mutate_inputs():
    h = numbered_history(8)
    before = list(h)
    build(history=h)
    assert h == before


# --------------------------------------------------------------------------- variants


_UNIT = re.compile(r"(?<=[.!?])\s+|\n+")


def units(messages):
    out = []
    for m in messages:
        for u in _UNIT.split(m["content"]):
            if u.strip():
                out.append((m["role"], u.strip()))
    return out


def test_no_persona_differs_only_by_persona_block_and_one_system_rule_line():
    obs, p, hist, st = page_obs(), fixed_persona(), numbered_history(2), state_with()
    full = build(obs=obs, persona=p, history=hist, prev=st, variant="full")
    nop = build(obs=obs, persona=p, history=hist, prev=st, variant="no_persona")
    uf, un = units(full), units(nop)
    persona_units = {u for u in _UNIT.split(render_persona(p)) if u.strip()}
    sm = difflib.SequenceMatcher(None, uf, un, autojunk=False)
    deleted_system, deleted_other = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        assert tag == "delete", f"no_persona must only remove text from full, got {tag}: {uf[i1:i2]} -> {un[j1:j2]}"
        for role, u in uf[i1:i2]:
            (deleted_system if role == "system" else deleted_other).append(u)
    # exactly one rule LINE of the system text goes (it may hold more than one sentence)
    sys_full = next(m["content"] for m in full if m["role"] == "system")
    gone = [l for l in sys_full.splitlines() if l.strip() and all(u.strip() in l for u in deleted_system)]
    assert deleted_system and len(gone) == 1, f"exactly one system rule line should go: {deleted_system}"
    assert deleted_other and all(u.strip() in {x.strip() for x in persona_units} for u in deleted_other)


def test_no_persona_omits_every_persona_trace():
    p = fixed_persona()
    f = flat(build(persona=p, variant="no_persona"))
    assert render_persona(p) not in f
    assert "Persona:" not in f
    assert p.goal not in f


def test_no_persona_ignores_the_persona_argument():
    a = build(persona=fixed_persona(), variant="no_persona")
    b = build(persona=sample(1, 5)[0], variant="no_persona")
    c = build(persona=None, variant="no_persona")
    assert a == b == c


def test_no_persona_keeps_the_rest_of_the_prompt():
    obs = page_obs()
    nop = flat(build(obs=obs, variant="no_persona", history=numbered_history(2), prev=state_with()))
    assert obs.text in nop
    assert len(history_lines(nop)) == 2
    assert '"stage"' in nop


def test_variant_full_with_no_persona_gives_fixed_line():
    f = flat(build(persona=None, variant="full"))
    lines = [ln.strip() for ln in f.splitlines()]
    assert lines.count(NOT_AVAILABLE) == 1


def test_default_variant_is_full():
    assert build_messages(page_obs(), fixed_persona(), [], None) == build(variant="full")


# --------------------------------------------------------------------------- persona rendering


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def test_full_persona_is_three_to_five_sentences():
    n = len(sentences(render_persona(fixed_persona())))
    assert 3 <= n <= 5, n


def test_sampled_personas_render_three_to_five_sentences():
    for p in sample(40, seed=7):
        text = render_persona(p)
        assert 3 <= len(sentences(text)) <= 5, (p, text)


def test_sampled_personas_never_show_missing_values():
    bad = re.compile(r"\b(none|unknown|null|nan)\b", re.I)
    for p in sample(40, seed=8):
        assert not bad.search(render_persona(p)), render_persona(p)


def test_persona_with_every_nullable_field_none():
    text = render_persona(sparse_persona())
    assert text.strip()
    assert not re.search(r"\b(none|unknown|null|nan)\b", text, re.I), text
    assert "look around the store" in text


def test_none_fields_are_left_out_not_guessed():
    full = render_persona(fixed_persona())
    for field, token in [("region", "South"), ("budget", "60")]:
        assert token in full
        assert token not in render_persona(fixed_persona(**{field: None})), field
    no_region = render_persona(fixed_persona(region=None))
    for other in ("Northeast", "Midwest", "West"):
        assert other not in no_region


def test_persona_text_uses_words_not_raw_floats():
    text = render_persona(fixed_persona())
    assert not re.search(r"\d\.\d", text), text
    assert "0.8" not in text and "0.9" not in text


def test_persona_text_contains_goal_region_and_budget():
    text = render_persona(fixed_persona())
    assert "find a wall print for a bedroom" in text
    assert "South" in text
    assert "60" in text


def test_notable_traits_change_the_text_unremarkable_do_not():
    mid = {k: 0.5 for k in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")}
    high_o = {**mid, "openness": 0.95}
    low_o = {**mid, "openness": 0.05}
    t_mid = render_persona(fixed_persona(big_five=mid))
    t_high = render_persona(fixed_persona(big_five=high_o))
    t_low = render_persona(fixed_persona(big_five=low_o))
    assert len({t_mid, t_high, t_low}) == 3


def test_persona_rendering_is_deterministic():
    p = fixed_persona()
    assert render_persona(p) == render_persona(p)
    assert render_persona(p) == render_persona(Persona.from_dict(p.to_dict()))
    for q in sample(5, seed=9):
        assert render_persona(q) == render_persona(Persona.from_dict(q.to_dict()))


def test_no_persona_gives_exactly_the_fixed_line():
    lines = [ln.strip() for ln in flat(build(persona=None)).splitlines()]
    assert NOT_AVAILABLE in lines
    assert sum(1 for ln in lines if ln.startswith("Persona:")) == 1


def test_full_persona_block_is_what_render_persona_returns():
    p = fixed_persona()
    assert render_persona(p) in flat(build(persona=p))


# --------------------------------------------------------------------------- history


def test_history_zero_items():
    f = flat(build(history=[]))
    assert history_lines(f) == []
    assert "earlier step" not in f


def test_history_six_items_all_shown_no_summary():
    f = flat(build(history=numbered_history(6)))
    lines = history_lines(f)
    assert len(lines) == 6
    assert "earlier step" not in f
    for line, w in zip(lines, WORDS):
        assert f'click link "{w}"' in line


def test_history_nine_items_only_last_six_plus_summary():
    f = flat(build(history=numbered_history(9)))
    lines = history_lines(f)
    assert len(lines) == 6
    for line, w in zip(lines, WORDS[3:9]):
        assert f'click link "{w}"' in line, "oldest first, last six only"
    for w in WORDS[:3]:
        assert f'"{w}"' not in f
    assert "(… 3 earlier steps)" in f


def test_history_summary_count_tracks_length():
    assert "(… 6 earlier steps)" in flat(build(history=numbered_history(12)))


def test_history_summary_sits_before_the_listed_steps():
    f = flat(build(history=numbered_history(9)))
    assert f.index("(… 3 earlier steps)") < f.index('"delta"')


def test_history_line_format():
    h = [hist_item(Action("click", target="e-1"), "button", "Add to cart")]
    lines = history_lines(flat(build(history=h)))
    assert len(lines) == 1
    assert re.fullmatch(r'\s*\d+\. click button "Add to cart"', lines[0]), lines[0]


def test_history_navigated_step_shows_new_page_title():
    h = [hist_item(Action("click", target="e-1"), "link", "Wall Art", new_title="Wall Art | Tamsin Hollow"),
         hist_item(Action("click", target="e-2"), "button", "Add to cart")]
    lines = history_lines(flat(build(history=h)))
    assert lines[0].rstrip().endswith('"Wall Art" -> Wall Art | Tamsin Hollow'), lines[0]
    assert " -> " not in lines[1]


def test_history_for_target_less_actions_has_no_none_text():
    h = [hist_item(Action("read")), hist_item(Action("back"), new_title="Home | Tamsin Hollow")]
    lines = history_lines(flat(build(history=h)))
    assert len(lines) == 2
    assert lines[0].split(". ", 1)[1].startswith("read")
    assert lines[1].split(". ", 1)[1].startswith("back")
    assert not any(re.search(r"\bNone\b", ln) for ln in lines)
    assert lines[1].rstrip().endswith(" -> Home | Tamsin Hollow")


def test_no_step_counter_or_step_limit_anywhere():
    obs = small_obs("Quiet page")
    for n in (0, 3, 9):
        f = flat(build(obs=obs, history=numbered_history(n), prev=state_with())).replace(obs.text, "")
        low = f.lower()
        assert not re.search(r"step \d+ of|\d+ of \d+|steps? (left|remaining)|remaining steps|max(imum)? (number of )?steps", low)
        assert "limit" not in low
        assert "budget of steps" not in low
        assert not re.search(r"\bstep \d+\b", low), "no 'step N' counter"


# --------------------------------------------------------------------------- previous state


def test_first_step_shows_just_arrived():
    f = flat(build(prev=None))
    assert "(none: just arrived)" in f
    assert '"stage"' not in f


def test_given_state_appears_as_compact_json():
    s = state_with(2, 2)
    f = flat(build(prev=s))
    cands = {json.dumps(s.to_dict(), separators=(",", ":"), sort_keys=sk, ensure_ascii=ea)
             for sk in (False, True) for ea in (False, True)}
    assert any(c in f for c in cands), "state must appear as one compact JSON object (no spaces after , or :)"
    assert "(none: just arrived)" not in f


def test_state_json_on_one_line():
    s = state_with(2, 2)
    f = flat(build(prev=s))
    line = [ln for ln in f.splitlines() if '"stage"' in ln]
    assert len(line) == 1
    assert json.loads(line[0][line[0].index("{"):])["stage"] == "evaluate"


def test_initial_state_renders_as_json_not_arrival_marker():
    f = flat(build(prev=MentalState.initial()))
    assert '"stage":"explore"' in f.replace(": ", ":")


# --------------------------------------------------------------------------- snapshot


def snapshot_messages():
    obs = page_obs()
    p = fixed_persona()
    hist = [hist_item(Action("click", target="e-1"), "link", "Wall Art", new_title="Wall Art | Tamsin Hollow"),
            hist_item(Action("click", target="e-2"), "link", "Dune Gradient Art Print",
                      new_title="Dune Gradient Art Print | Tamsin Hollow"),
            hist_item(Action("read"))]
    return build(obs=obs, persona=p, history=hist, prev=state_with(2, 1))


def test_prompt_snapshot():
    msgs = snapshot_messages()
    if os.environ.get("ECOSIM_UPDATE_GOLDEN") == "1":
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(msgs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    if not SNAPSHOT.exists():
        pytest.fail(f"missing {SNAPSHOT}: the lead must generate it with ECOSIM_UPDATE_GOLDEN=1 "
                    "pytest tests/cognition/test_prompts.py -k snapshot, then review it by eye and commit it")
    want = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    if msgs != want:
        a = json.dumps(want, indent=2, ensure_ascii=False).splitlines()
        b = json.dumps(msgs, indent=2, ensure_ascii=False).splitlines()
        diff = "\n".join(list(difflib.unified_diff(a, b, "snapshot", "now", lineterm=""))[:80])
        pytest.fail("prompt changed; review the diff and regenerate with ECOSIM_UPDATE_GOLDEN=1 if intended:\n" + diff)


# --------------------------------------------------------------------------- token budget (chars / 4)


def tokens(s: str) -> float:
    return len(s) / 4


def test_input_budget_first_step_on_mock_product_page():
    f = flat(build(obs=page_obs(), persona=sample(1, 21)[0], history=[], prev=None))
    assert tokens(f) < 1500, tokens(f)


def test_input_budget_mid_session_on_mock_product_page():
    f = flat(build(obs=page_obs(), persona=sample(1, 22)[0], history=numbered_history(6), prev=state_with(2, 2)))
    assert tokens(f) < 1500, tokens(f)


def longest_legal_action(obs) -> dict:
    cands = list(schema_check.candidate_actions(obs))
    boxes = [e for e in obs.elements if e.role == "textbox" and not e.disabled]
    for e in boxes:
        cands.append(Action("search", target=e.id, text="x" * 100))
    legal = [a for a in cands if schema_check.is_legal(a, obs, True)]
    assert legal
    return max((a.to_dict() for a in legal), key=lambda d: len(json.dumps(d)))


def test_largest_valid_output_fits_in_700_tokens():
    obs = page_obs()
    b = {"object": "o" * 60, "attribute": "a" * 40, "judgement": "j" * 80, "evidence": "e" * 100,
         "confidence": "medium"}
    state = {"stage": "evaluate", "beliefs": [b] * 4, "doubts": ["d" * 100] * 3, "intention": "i" * 140}
    out = {"state": state, "action": longest_legal_action(obs)}
    assert schema_check.accepts(out, step_schema(obs, can_go_back=True)), "the budget case must itself be valid"
    assert tokens(json.dumps(out)) < 700, tokens(json.dumps(out))


# --------------------------------------------------------------------------- seen tracker (fix/shopper-memory)

SeenTracker = _lookup("SeenTracker")


def bm(obs, persona, history, seen=None):
    return build_messages(obs, persona, list(history), None, seen=seen)


def lobs(url, title, secs):
    """A layout-mode observation stand-in: secs = [(id, heading, in_view)]."""
    return SimpleNamespace(
        mode="layout", url=url, title=title, text=f"PAGE: {title}",
        sections=[SimpleNamespace(id=i, heading=h, in_view=v) for i, h, v in secs])


def seen_block(tr, obs):
    m = bm(obs=obs, persona=fixed_persona(), history=numbered_history(1), seen=tr)
    return m[2]["content"]


def test_seen_block_exact_text_and_position():
    tr = SeenTracker()
    o = lobs("/p.html", "Print", [("s-1", "Gallery", True), ("s-2", "Details", False), ("s-3", "Reviews", False),
                                  ("s-4", "", True)])
    tr.observe(o)
    c = seen_block(tr, o)
    assert ("On this page you have already looked at: Gallery.\nNot yet looked at: Details; Reviews.\n"
            "Pages visited: this page.") in c
    assert c.index("So far:") < c.index("On this page you") < c.index("Previous state:")


def test_seen_accumulates_per_url_and_survives_revisit():
    tr = SeenTracker()
    a1 = lobs("/a", "Home", [("s-1", "Hero", True), ("s-2", "Shop", False)])
    a2 = lobs("/a", "Home", [("s-1", "Hero", False), ("s-2", "Shop", True)])
    b = lobs("/b", "Print", [("s-9", "Gallery", True)])
    for o in (a1, a2, b):
        tr.observe(o)
    c = seen_block(tr, a1)
    assert "already looked at: Hero; Shop." in c and "Not yet looked at" not in c
    assert "Pages visited: Print; this page." in c
    c = seen_block(tr, b)
    assert "already looked at: Gallery." in c and "Pages visited: Home; this page." in c
    tr.observe(a1)  # idempotent, and a revisit keeps the memory
    assert tr.seen_ids("/a") == {"s-1", "s-2"}


def test_seen_empty_lines_omitted():
    tr = SeenTracker()
    o = lobs("/a", "Home", [("s-1", "Hero", False)])
    tr.observe(o)
    c = seen_block(tr, o)
    assert "already looked at" not in c and "Not yet looked at: Hero." in c


def test_static_mode_and_none_render_nothing():
    tr = SeenTracker()
    obs = page_obs()
    tr.observe(obs)
    assert tr.seen_ids(obs.url) == frozenset()
    base = bm(obs=obs, persona=fixed_persona(), history=numbered_history(1))
    assert bm(obs=obs, persona=fixed_persona(), history=numbered_history(1), seen=tr) == base
    o = lobs("/a", "Home", [("s-1", "Hero", True)])
    assert bm(obs=o, persona=fixed_persona(), history=numbered_history(1), seen=None) == \
        bm(obs=o, persona=fixed_persona(), history=numbered_history(1))


def test_seen_block_keeps_cacheable_prefix():
    tr = SeenTracker()
    o = lobs("/a", "Home", [("s-1", "Hero", True)])
    tr.observe(o)
    m1 = bm(obs=o, persona=fixed_persona(), history=numbered_history(1), seen=tr)
    m2 = bm(obs=o, persona=sample(1, 5)[0], history=numbered_history(2), seen=tr)
    assert m1[:2] == m2[:2]


def test_system_text_names_where_the_scroll_id_is():
    t = system_text(build())
    assert "square brackets" in t and "scroll_to" in t and "already looked at" in t
    assert "Update the state every turn" in t


# --------------------------------------------------------------------------- on-screen-is-read rule and the stalled line


def test_system_text_says_what_is_on_screen_is_already_read():
    t = system_text(build())
    assert "What is on screen (sections marked [in view]) has already been read" in t
    assert "don't repeat an action that changed nothing" in t and "having read what is on screen" in t


def _stall_history(types, navigated_last=False):
    items = [hist_item(Action("click", target="e-00000001"), "link", "Print")]
    for i, t in enumerate(types):
        a = Action("read") if t == "read" else Action("scroll_to", target=f"s-{i:08d}")
        items.append(hist_item(a, "section" if t != "read" else None, "Details" if t != "read" else None))
    return items


def test_seen_block_says_every_section_was_looked_at():
    tr = SeenTracker()
    o = lobs("/a", "Home", [("s-1", "Hero", True), ("s-2", "Shop", True)])
    tr.observe(o)
    c = bm(obs=o, persona=fixed_persona(), history=numbered_history(1), seen=tr)[2]["content"]
    assert ("On this page you have already looked at: Hero; Shop.\nYou have looked at every section of this page.\n"
            "Pages visited: this page.") in c


def test_stalled_line_counts_trailing_scrolls_and_reads_only():
    tr = SeenTracker()
    o = lobs("/a", "Home", [("s-1", "Hero", True)])
    tr.observe(o)
    line = "actions only moved around this page or re-read it; nothing else has happened."
    two = bm(obs=o, persona=fixed_persona(), history=_stall_history(["scroll_to", "read"]), seen=tr)[2]["content"]
    assert line not in two
    four = bm(obs=o, persona=fixed_persona(), history=_stall_history(["scroll_to", "read", "scroll_to", "scroll_to"]),
              seen=tr)[2]["content"]
    assert "Your last 4 " + line in four
    assert four.index("You have looked at every section") < four.index("Your last 4") < four.index("Pages visited")
    broken = _stall_history(["scroll_to"] * 4) + numbered_history(1) + _stall_history(["scroll_to"])[1:]
    assert line not in bm(obs=o, persona=fixed_persona(), history=broken, seen=tr)[2]["content"]
    # no tracker (OPeRA replay, static mode): never rendered
    assert line not in bm(obs=o, persona=fixed_persona(), history=_stall_history(["scroll_to"] * 5))[2]["content"]


# --------------------------------------------------------------------------- prompt variants (docs/prompt-dev.md)

PROMPT_VARIANTS = _lookup("PROMPT_VARIANTS")
prompt_system_text = _lookup("system_text")
render_history = _lookup("render_history")
HistoryItem = _lookup("HistoryItem")
CANDIDATES = [v for v in PROMPT_VARIANTS if v != "control"]
CONTROL_SYSTEM_SHA16 = "331a039c4ae57a59"


def scroll(px=None):
    return HistoryItem(action=Action("scroll_to"), target_role="section", target_name=None, scroll_px=px)


def click(name):
    return HistoryItem(action=Action("click", target="e-00000001"), target_role="link", target_name=name)


def mixed_history():
    return [click("alpha"), scroll(300), scroll(500), scroll(-200), click("bravo"), scroll(120), click("charlie"),
            scroll(40), scroll(60)]


def vbuild(pv, history=None, variant="full", prev=None, persona="default"):
    persona = fixed_persona() if persona == "default" else persona
    return build_messages(page_obs(), persona, mixed_history() if history is None else history, prev,
                          variant=variant, prompt_variant=pv)


def test_the_candidate_set_is_the_control_plus_four():
    assert PROMPT_VARIANTS[0] == "control" and len(PROMPT_VARIANTS) == 5 and len(set(PROMPT_VARIANTS)) == 5


@pytest.mark.parametrize("variant", ["full", "no_persona"])
def test_control_is_byte_identical_to_the_prompt_without_the_parameter(variant):
    for hist, prev in ((mixed_history(), None), (numbered_history(9), state_with()), ([], None)):
        a = build_messages(page_obs(), fixed_persona(), hist, prev, variant=variant)
        b = build_messages(page_obs(), fixed_persona(), hist, prev, variant=variant, prompt_variant="control")
        assert json.dumps(a) == json.dumps(b)
    P = importlib.import_module("ecosim.cognition.prompts")
    assert prompt_system_text("full", "control") == P.SYSTEM_TEXT
    assert prompt_system_text("no_persona", "control") == P.SYSTEM_TEXT_NO_PERSONA


def test_control_system_text_is_pinned():
    # The live prompt's system text: a change here is a change to the frozen prompt and must be deliberate.
    import hashlib
    t = prompt_system_text("full", "control")
    assert (len(t), hashlib.sha256(t.encode()).hexdigest()[:16]) == (2220, CONTROL_SYSTEM_SHA16)


def test_unknown_prompt_variant_is_refused():
    with pytest.raises(ValueError):
        vbuild("nope")
    with pytest.raises(ValueError):
        prompt_system_text("full", "nope")
    with pytest.raises(ValueError):
        prompt_system_text("nope", "control")


def test_static_page_changes_four_system_lines_and_nothing_else():
    c, v = vbuild("control"), vbuild("static_page")
    assert c[1:] == v[1:], "the page and the tail are untouched"
    cl, vl = c[0]["content"].split("\n"), v[0]["content"].split("\n")
    assert len(cl) == len(vl)
    changed = [i for i, (a, b) in enumerate(zip(cl, vl)) if a != b]
    assert len(changed) == 4
    t = v[0]["content"]
    assert "[below]" not in t and "[above]" not in t and "thinking last" not in t and "every turn" not in t
    assert "already looked at unless" not in t
    # the control's newer wording about the viewport and what an action changed (neither is known in replay)
    assert "[in view]" in c[0]["content"] and "is on screen" in c[0]["content"]
    for gone in ("[in view]", "on screen", "already been read", "changed nothing"):
        assert gone not in t, gone
    static_lines = [vl[i] for i in changed]
    assert static_lines[0].startswith("You simulate one person") and static_lines[1].startswith("- You can only act on")
    assert static_lines[2].startswith("- You are not told which sections") and static_lines[3].startswith("- No earlier state")
    assert '"--- [s-1a2b3c4d] Title"' in t and "scroll_to" in t and "No earlier state is given" in t
    assert "not told which part" in t and "not told which sections" in t


def test_action_guide_adds_one_system_line_and_nothing_else():
    c, v = vbuild("control"), vbuild("action_guide")
    assert c[1:] == v[1:]
    cl, vl = c[0]["content"].split("\n"), v[0]["content"].split("\n")
    added = [ln for ln in vl if ln not in cl]
    assert len(added) == 1 and len(vl) == len(cl) + 1 and [ln for ln in vl if ln in cl] == cl
    from ecosim.config.action_config import ACTION_TYPES
    for t in ACTION_TYPES:
        assert re.search(rf"\b{t}:", added[0]), f"the guide must describe {t}"
    assert vl.index(added[0]) == next(i for i, ln in enumerate(vl) if "only act on elements" in ln) + 1


def test_scroll_runs_changes_only_the_history_block():
    c, v = vbuild("control"), vbuild("scroll_runs")
    assert c[:2] == v[:2], "system and page are untouched"
    cb, vb = c[2]["content"].split("\n\n"), v[2]["content"].split("\n\n")
    assert len(cb) == len(vb)
    assert [i for i, (a, b) in enumerate(zip(cb, vb)) if a != b] == [next(i for i, b in enumerate(cb) if b.startswith("So far:"))]


def test_scroll_runs_equals_control_when_no_two_scrolls_are_adjacent():
    for hist in ([], [click("alpha")], [click("alpha"), scroll(100), click("bravo"), scroll(50)], numbered_history(9)):
        assert vbuild("control", history=hist) == vbuild("scroll_runs", history=hist)


def test_replay_is_the_three_changes_together():
    r = vbuild("replay")
    assert r[2] == vbuild("scroll_runs")[2] and r[1] == vbuild("control")[1]
    lines = r[0]["content"].split("\n")
    static, guide = vbuild("static_page")[0]["content"].split("\n"), vbuild("action_guide")[0]["content"].split("\n")
    extra = [ln for ln in guide if ln not in vbuild("control")[0]["content"].split("\n")]
    assert [ln for ln in lines if ln not in extra] == static and [ln for ln in lines if ln in extra] == extra


@pytest.mark.parametrize("pv", CANDIDATES)
def test_candidates_compose_with_no_persona(pv):
    full, nop = vbuild(pv), vbuild(pv, variant="no_persona")
    fl, nl = full[0]["content"].split("\n"), nop[0]["content"].split("\n")
    assert len(fl) == len(nl) + 1 and [ln for ln in fl if ln in nl] == nl
    assert "description of the person" in [ln for ln in fl if ln not in nl][0]
    assert "Persona:" in full[2]["content"] and "Persona:" not in nop[2]["content"]
    assert full[1] == nop[1]


@pytest.mark.parametrize("pv", CANDIDATES)
@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_candidates_have_no_forbidden_words(pattern, pv):
    obs = page_obs()
    text = flat(vbuild(pv)).lower().replace(obs.text.lower(), "")
    assert not re.search(pattern, text), f"{pv} contains {pattern!r}"


@pytest.mark.parametrize("pv", CANDIDATES)
def test_candidates_keep_the_page_message_and_the_layout(pv):
    c, v = vbuild("control"), vbuild(pv)
    assert [m["role"] for m in v] == ["system", "user", "user"] and v[1] == c[1]
    assert v[2]["content"].endswith(c[2]["content"].split("\n\n")[-1])
    assert "Previous state: (none)" in v[2]["content"]
    # the system text of a candidate is the same for every page, persona and history
    other = build_messages(small_obs("Other"), None, [], None, prompt_variant=pv)
    assert other[0] == v[0]


def test_scroll_run_lines():
    h = mixed_history()
    lines = render_history(h, collapse_scrolls=True).split("\n")
    assert lines == ["So far:", '1. click link "alpha"', "2-4. scrolled 3 times in a row: 800px down, 200px up",
                     '5. click link "bravo"', "6. scroll_to section", '7. click link "charlie"',
                     "8-9. scrolled 2 times in a row: 100px down"]
    assert render_history(h) == render_history(h, collapse_scrolls=False)
    assert len(render_history(h).split("\n")) == 1 + 1 + 6  # header, "(... earlier)", six steps


def test_scroll_run_without_recorded_distance_gives_the_count_only():
    assert render_history([scroll(), scroll(), scroll(5)], collapse_scrolls=True).split("\n")[1:] == [
        "1-3. scrolled 3 times in a row"]
    untyped = [hist_item(Action("scroll_to", target="s-00000001"), "section", "Reviews") for _ in range(2)]
    assert render_history(untyped, collapse_scrolls=True).split("\n")[1:] == ["1-2. scrolled 2 times in a row"]


def test_scroll_runs_keeps_six_lines_and_counts_the_steps_it_leaves_out():
    h = [click("a"), scroll(10), scroll(10)] + [x for i in range(6) for x in (click(WORDS[i]), scroll(100), scroll(100))]
    lines = render_history(h, collapse_scrolls=True).split("\n")
    assert lines[1] == "(… 12 earlier steps)" and len(lines) == 2 + 6
    assert lines[2].startswith("13. click") and lines[-1].startswith("20-21. scrolled 2 times")
    # the same six lines now cover nine steps where the control covers six
    assert render_history(h).split("\n")[1] == "(… 15 earlier steps)"


def test_scroll_runs_long_run_is_one_line():
    h = [click("a")] + [scroll(250) for _ in range(40)]
    assert render_history(h, collapse_scrolls=True).split("\n") == [
        "So far:", '1. click link "a"', "2-41. scrolled 40 times in a row: 10,000px down"]
