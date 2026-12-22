"""5.2 OPeRA action-mapping tests. Synthetic rows and pages only (invented content): no OPeRA data is committed."""
import json
from types import SimpleNamespace as NS

import pytest

from ecosim.config.action_config import Action
from ecosim.profile import opera_actions as M
from ecosim.world.page_reader import read_html


def row(at, ct=None, nt=None, **kw):
    return {"action_type": at, "click_type": ct, "navigation_type": nt, "semantic_id": None, "target": None,
            "simplified_html": "", "simplified_html_new_page": None, "input_text": None, **kw}


def box():
    return row("click", "search", semantic_id="nav_bar.search_input",
               target=json.dumps({"tagName": "INPUT", "outerHTML": '<input type="text">'}))


def go():
    return row("click", "search", semantic_id="nav_bar.search_button",
               target=json.dumps({"tagName": "INPUT", "outerHTML": '<input type="submit">'}))


def typed(t="lamp"):
    return row("input", input_text=t)


# ---- row typing -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("r,full,test1", [
    (row("scroll"), "scroll_to", "scroll_to"),
    (typed(), "search", "search"),
    (go(), "search", "search"),
    (row("click", "suggested_term"), "search", "search"),
    (row("click", "purchase"), "click_purchase", "click_purchase"),
    (row("click", "product_option"), "select_option", "click_other"),
    (row("click", "quantity"), "set_quantity", "click_other"),
    (row("click", "review"), "click_other", "click_other"),
    (row("click", "product_link"), "click_other", "click_other"),
    (row("click", "nav_bar"), "click_other", "click_other"),
    (row("click", "page_related"), "click_other", "click_other"),
    (row("click", "filter"), "click_other", "click_other"),
    (row("click", "cart_side_bar"), "click_other", "click_other"),
    (row("click", "cart_page_select"), "click_other", "click_other"),
    (row("click", "other"), "click_other", "click_other"),
    (row("navigation", nt="back"), "back", "back"),
])
def test_truth_type_table(r, full, test1):
    assert M.truth_type(r, "full") == full and M.truth_type(r) == test1 and M.exclusion_reason(r) is None


@pytest.mark.parametrize("r,reason", [
    (row("tab_activate"), "tab_activate"),
    (row("navigation", nt="new"), "navigation_new"),
    (row("navigation", nt="reload"), "navigation_reload"),
    (row("navigation", nt="forward"), "navigation_forward"),
    (row("click", "mystery"), "unknown_click_type"),
    (row("hover"), "unknown_action_type"),
])
def test_unmappable_rows(r, reason):
    assert M.truth_type(r) is None and M.exclusion_reason(r) == reason


def test_unknown_vocab():
    with pytest.raises(ValueError):
        M.truth_type(row("scroll"), "x")


# ---- search segments and leave ----------------------------------------------------------------------------------

def segs(rows):
    steps, ex = M.map_rows(rows, "purchase")
    return [(s.index, s.truth, s.consumed) for s in steps], ex


def test_typing_then_submit_is_one_search():
    assert segs([typed(), go()])[0] == [(0, "search", (1,))]


def test_box_click_typing_submit_is_one_search():
    assert segs([row("scroll"), box(), typed(), go()])[0] == [(0, "scroll_to", ()), (1, "search", (2, 3))]


def test_two_searches_back_to_back_are_two_steps():
    assert segs([typed(), go(), typed("x"), go()])[0] == [(0, "search", (1,)), (2, "search", (3,))]


def test_suggested_term_ends_the_segment():
    assert segs([typed(), row("click", "suggested_term"), typed(), go()])[0] == [(0, "search", (1,)), (2, "search", (3,))]


def test_typing_alone_is_a_search_and_box_focus_alone_is_not():
    assert segs([typed(), row("scroll")])[0] == [(0, "search", ()), (1, "scroll_to", ())]
    assert segs([box(), row("scroll")])[0] == [(0, "click_other", ()), (1, "scroll_to", ())]


def test_submit_without_typing_is_a_search():
    assert segs([box(), go()])[0] == [(0, "search", (1,))]


def test_exclusions_are_listed_and_search_runs_do_not_cross_other_rows():
    steps, ex = M.map_rows([typed(), row("tab_activate"), go()], "purchase")
    assert [(s.index, s.consumed) for s in steps] == [(0, ()), (2, ())]
    assert [(e.index, e.reason) for e in ex] == [(1, "tab_activate")]


def test_leave_step_added_unless_session_ends_on_purchase():
    rows = [row("scroll"), row("click", "purchase")]
    assert [s.truth for s in M.map_rows(rows, "purchase")[0]] == ["scroll_to", "click_purchase"]
    steps, _ = M.map_rows(rows, "leave", session_id="s")
    assert steps[-1].truth == "leave" and steps[-1].synthetic and steps[-1].index == 2 and steps[-1].session_id == "s"


def test_leave_step_is_seen_on_the_last_rows_new_page_when_recorded():
    last = row("tab_activate", simplified_html="old", simplified_html_new_page="new")
    steps, _ = M.map_rows([row("scroll"), last], "leave")
    assert steps[-1].row["simplified_html"] == "new" and last["simplified_html"] == "old"


def test_leave_on_a_session_ending_in_an_excluded_row():
    steps, ex = M.map_rows([row("scroll"), row("navigation", nt="new")], "leave")
    assert [s.truth for s in steps] == ["scroll_to", "leave"] and len(ex) == 1


# ---- purchase-intent rule ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("role,name,want", [
    ("button", "Add to Cart", True), ("button", "Add to cart", True), ("button", "  add  to   basket ", True),
    ("button", "Buy Now", True), ("button", "Buy it now", True), ("button", "Proceed to checkout", True),
    ("link", "Continue to checkout", True), ("button", "Place your order", True), ("button", "Subscribe & Save", True),
    ("button", "Set up subscription", True), ("button", "Set Up Now", True), ("button", "Submit", True),
    ("link", "Submit", False),                       # only a button named Submit counts
    ("link", "Save 5% now with Subscribe & Save", False), ("button", "Add to list", False),
    ("button", "Save for later", False), ("link", "Go to Cart", False), ("link", "Cart", False),
    ("button", "Next", False), ("button", "Delete", False), ("button", "Buy it again", False),
    ("select", "Add to Cart", False), ("radio", "Buy now", False), ("textbox", "Search", False),
    ("button", "", False), ("button", "Large", False), ("link", "Add to Cart widgets for your cart", True),
])
def test_purchase_rule_table(role, name, want):
    assert M.is_purchase_intent(NS(role=role, name=name)) is want


PAGE = ("<title>T</title><main><h1>Item</h1><button>Add to Cart</button><a href='/p/2'>Other item</a>"
        "<select name='q'><option>1</option><option>2</option></select></main>")


def test_predicted_type():
    obs = read_html(PAGE, url="https://shop.example/p/1")
    by = {e.name: e for e in obs.elements}
    assert M.predicted_type(Action("click", target=by["Add to Cart"].id), obs) == "click_purchase"
    assert M.predicted_type(Action("click", target=by["Other item"].id), obs) == "click_other"
    sel = next(e for e in obs.elements if e.role == "select")
    a = Action("select_option", target=sel.id, value="2")
    assert M.predicted_type(a, obs) == "click_other" and M.predicted_type(a, obs, "full") == "select_option"
    assert M.predicted_type(Action("set_quantity", target="x", value=2), obs) == "click_other"
    for t in ("search", "scroll_to", "back", "read", "leave"):
        assert M.predicted_type(Action(t), obs) == t
    with pytest.raises(ValueError):
        M.predicted_type(Action("click", target="e-00000000"), obs)


@pytest.mark.parametrize("role,name,want", [
    ("textbox", "Search Amazon", "search"), ("searchbox", "Search", "search"), ("combobox", "Search or jump to", "search"),
    ("button", "Go", "search"), ("button", " go ", "search"), ("button", "Search", "search"),
    ("textbox", "Email address", "click_other"), ("textbox", "Quantity", "click_other"),
    ("link", "Go", "click_other"), ("button", "Go to cart", "click_other"), ("link", "Search results", "click_other"),
    ("button", "Add to Cart", "click_purchase"), ("button", "Submit", "click_purchase"),   # purchase wins, as before
    ("link", "Alpha", "click_other"), ("button", "", "click_other"),
])
def test_one_click_rule_types_search_controls_like_the_truth(role, name, want):
    assert M.click_type(NS(role=role, name=name)) == want


def test_a_predicted_click_on_a_search_control_is_typed_search_like_the_truth_row():
    page = ("<title>T</title><main><input type='text' name='nav.q' aria-label='Search Amazon'>"
            "<button>Go</button><a href='/a'>Alpha</a></main>")
    obs = read_html(page, url="https://shop.example/")
    by = {e.name: e for e in obs.elements}
    for name, want in (("Search Amazon", "search"), ("Go", "search"), ("Alpha", "click_other")):
        assert M.predicted_type(Action("click", target=by[name].id), obs) == want
    # the truth side types the recorded search clicks (box, Go button) as search too
    assert M.truth_type({"action_type": "click", "click_type": "search"}) == "search"
    assert M.truth_type({"action_type": "click", "click_type": "suggested_term"}) == "search"
    assert M.truth_type({"action_type": "click", "click_type": "product_link"}) == "click_other"


def test_history_wording_names_what_an_unnamed_click_was():
    assert M.unnamed_phrase("click:product_option") == "unnamed product option"
    assert M.unnamed_phrase("click:review") == "unnamed review or rating control"
    assert M.unnamed_phrase("click:nothing_known") == "unnamed page element"


def test_a_search_with_no_recorded_text_has_no_text_not_an_empty_string(monkeypatch):
    rows = [row("click", "suggested_term", semantic_id="a_term"), row("scroll")]
    monkeypatch.setattr(M._loader, "steps", lambda sid, columns=None, data_dir=None: rows)
    M._session_history.cache_clear()
    hist = M.history_items("s", len(rows))
    assert hist[0].action.type == "search" and hist[0].action.text is None  # the prompt would otherwise print = ""
    M._session_history.cache_clear()


def test_merge_rare():
    assert M.merge_rare({"a": 20, "b": 19}) == {"a": "a", "b": "other"}


# ---- history ----------------------------------------------------------------------------------------------------

HIST_PAGE = "<title>T</title><main><a href='/a' name='lnk.a'>Alpha</a><button name='buy'>Add to Cart</button></main>"


def test_history_items(monkeypatch):
    def h(**kw):
        return row("click", simplified_html=HIST_PAGE, url="https://shop.example/p/1", **kw)
    rows = [
        row("scroll", scroll_detail=json.dumps({"scroll_distance_y": -40})),
        h(click_type="product_link", ) | {"semantic_id": "lnk.a"},
        h(click_type="purchase") | {"semantic_id": "gone"},          # does not resolve: typed placeholder
        row("tab_activate"),
        typed("lamp") | {"simplified_html": HIST_PAGE, "url": "https://shop.example/p/1"},
        go(),
        row("navigation", nt="back"),
    ]
    monkeypatch.setattr(M._loader, "steps", lambda sid, columns=None, data_dir=None: rows)
    M._session_history.cache_clear()
    hist = M.history_items("s", len(rows))
    assert [x.index for x in hist] == [0, 1, 2, 4, 6]
    assert hist[0].action.type == "scroll_to" and hist[0].detail == {"direction": "up", "pixels": 40}
    assert hist[0].role == "page"  # reads "scroll_to page ...", not "scroll_to section ..." (no section ids in static pages)
    assert (hist[1].action.type, hist[1].role, hist[1].name, hist[1].resolved) == ("click", "link", "Alpha", True)
    assert (hist[2].role, hist[2].name, hist[2].resolved, hist[2].action.target) == ("button", "", False, None)
    assert hist[3].action.type == "search" and hist[3].action.text == "lamp" and hist[3].role == "textbox"
    assert hist[2].kind == "click:purchase" and hist[1].kind == "click:product_link"
    assert hist[4].action.type == "back"
    assert [x.index for x in M.history_items("s", 2)] == [0, 1]
    M._session_history.cache_clear()


# ---- real data: aggregate sanity only, skipped when OPeRA is not present -----------------------------------------

def test_real_data_aggregates():
    from ecosim.profile import opera_loader as L
    try:
        sessions = L.sessions()
    except (FileNotFoundError, RuntimeError):
        pytest.skip("OPeRA data not present")
    sample = sessions[:25]
    rows_n = mapped_n = leave_n = 0
    for s in sample:
        sid = s["session_id"]
        rows = L.steps(sid, columns=[c for c in M._STEP_COLUMNS if "html" not in c])  # light: keeps peak memory low
        steps, ex = M.map_rows(rows, L.session_outcome(sid), session_id=sid)
        rows_n += len(rows)
        mapped_n += sum(1 + len(m.consumed) for m in steps if not m.synthetic) + len(ex)
        leave_n += sum(m.synthetic for m in steps)
        assert steps[-1].truth == ("click_purchase" if L.session_outcome(sid) == "purchase" else "leave")
    assert mapped_n == rows_n                       # every row is a step, absorbed into one, or excluded
    assert 0 < leave_n < len(sample)
