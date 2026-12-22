"""5.3 OPeRA adapter tests. Synthetic HTML and rows only (invented content): no OPeRA data is committed."""
import json

import pytest

from ecosim.profile import opera_adapter as A
from ecosim.world.page_reader import read_html


def row(html, sid=None, tag="", inner="", outer="", url="https://shop.example/p/item?x=1", **extra):
    target = json.dumps({"tagName": tag, "id": "", "className": "", "innerText": inner, "outerHTML": outer}) if (tag or outer or inner) else "{}"
    return {"simplified_html": html, "url": url, "semantic_id": sid, "target": target, **extra}


def el(obs, name):
    return [e for e in obs.elements if e.name == name]


def resolve(r):
    obs = A.observation(r)
    return obs, A.resolve_target(r, obs)


def test_observation_is_static_capped_and_url_is_a_path():
    obs = A.observation(row("<title>T</title><main><a href='/a'>A</a></main>"))
    assert obs.mode == "static" and obs.url == "/p/item" and not obs.truncated


def test_rule1_own_name_attribute():
    html = "<main><a href='/a' name='x.one'>Alpha</a><a href='/b' name='x.two'>Beta</a></main>"
    r = row(html, "x.two", "a", "Beta")
    obs, got = resolve(r)
    assert got == el(obs, "Beta")[0].id


def test_rule1_wrapper_with_one_control_inside():
    html = "<main><ul><li name='w.1'><a href='/a'>Alpha</a></li><li name='w.2'><a href='/b'>Beta</a></li></ul></main>"
    r = row(html, "w.2", "span", "Beta")
    obs, got = resolve(r)
    assert got == el(obs, "Beta")[0].id


def test_rule1_name_on_element_inside_the_control():
    html = "<main><a href='/a'><span name='in.1'>Alpha</span></a><a href='/b'><span name='in.2'>Beta</span></a></main>"
    obs, got = resolve(row(html, "in.1", "span", "Alpha"))
    assert got == el(obs, "Alpha")[0].id


def test_rule2a_shared_name_narrowed_by_target_attribute():
    html = ("<main><input type='radio' name='grp' value='s'><input type='radio' name='grp' value='m'>"
            "<input type='radio' name='grp' value='l'></main>")
    r = row(html, "grp", "input", "", "<input type='radio' name='grp' value='m'>")
    obs, got = resolve(r)
    assert got == obs.elements[1].id


def test_rule2b_shared_name_narrowed_by_text():
    html = "<main><div name='row'><a href='/a'>Alpha</a><a href='/b'>Beta</a></div></main>"
    obs, got = resolve(row(html, "row", "span", "Beta"))
    assert got == el(obs, "Beta")[0].id


def test_rule2c_containment():
    html = "<main><div name='row'><a href='/a'>Alpha widget</a><a href='/b'>Beta gadget</a></div></main>"
    obs, got = resolve(row(html, "row", "span", "gadget"))
    assert got == el(obs, "Beta gadget")[0].id


def test_ambiguous_returns_none():
    html = "<main><div name='row'><a href='/a'>Alpha</a><a href='/b'>Beta</a></div></main>"
    r = row(html, "row", "span", "")
    obs, got = resolve(r)
    assert got is None and A.diagnose(r, obs)[0] == "ambiguous"


def test_duplicates_are_reported_and_all_returned():
    html = "<main><div name='row'><a href='/a'>Same</a><a href='/a'>Same</a></div></main>"
    r = row(html, "row", "span", "")
    obs = A.observation(r)
    assert A.resolve_target(r, obs) is None
    assert A.diagnose(r, obs)[0] == "duplicate"
    assert sorted(A.matching_ids(r, obs)) == sorted(e.id for e in obs.elements)


def test_rule3_no_semantic_id_uses_target_attributes_then_text():
    html = "<main><a href='/a' id='k1'>Alpha</a><a href='/b' id='k2'>Beta</a><button>Go</button></main>"
    obs, got = resolve(row(html, None, "a", "Alpha", "<a href='/b' id='k2'>Beta</a>"))
    assert got == el(obs, "Beta")[0].id
    obs, got = resolve(row(html, None, "button", "Go"))
    assert got == el(obs, "Go")[0].id


def test_rule3_needs_a_signal_and_never_guesses():
    html = "<main><a href='/a'>Alpha</a></main>"
    r = row(html, None, "div", "")
    assert A.diagnose(r, A.observation(r)) == ("no_target", None)
    r = row(html, "missing.id", "div", "Nothing like it")
    assert A.diagnose(r, A.observation(r)) == ("absent", None)


def test_wrapper_without_a_control_is_not_a_control():
    html = "<main><ul><li name='opt.1'></li></ul><a href='/a'>Alpha</a></main>"
    r = row(html, "opt.1", "input", "")
    assert A.diagnose(r, A.observation(r)) == ("not_a_control", None)


def test_hidden_control_is_never_a_candidate():
    html = "<main><a href='/a' name='h' hidden>Ghost</a><a href='/b'>Real</a></main>"
    r = row(html, "h", "a", "Ghost")
    assert A.resolve_target(r, A.observation(r)) is None


def test_target_cut_by_the_cap_is_reported_not_returned():
    n = A.CAP_TOKENS // 5  # ~18 tokens per link line, so the page is well over the cap whatever the cap is
    links = "".join(f"<li name='n.{i}'><a href='/p/{i}'>Product number {i} with a fairly long title</a></li>" for i in range(n))
    html = "<main><section><h2>List</h2><button name='buy'>Buy</button><ul>" + links + "</ul></section></main>"
    last = n - 1
    r = row(html, f"n.{last}", "a", f"Product number {last} with a fairly long title")
    obs = A.observation(r)
    assert obs.truncated
    assert A.diagnose(r, obs)[0] == "cut" and A.resolve_target(r, obs) is None
    uncapped = read_html(html, url=r["url"], cap_tokens=10**9)
    assert A.resolve_target(r, uncapped) == el(uncapped, f"Product number {last} with a fairly long title")[0].id
    r2 = row(html, "buy", "button", "Buy")
    assert A.resolve_target(r2, A.observation(r2)) == el(obs, "Buy")[0].id


def test_obs_from_other_html_is_refused():
    r = row("<main><a href='/a' name='q'>A</a></main>", "q", "a", "A")
    other = A.observation(row("<main><a href='/b'>B</a><a href='/c'>C</a></main>"))
    assert A.resolve_target(r, other) is None


# ---- real data: skipped unless OPeRA is present; asserts aggregate sanity only
def test_real_data_resolution_rate_sanity():
    from ecosim.profile import opera_loader as L
    try:
        d = L.OperaData(L.default_data_dir())
        sessions = [s["session_id"] for s in d.sessions()][:20]
    except (FileNotFoundError, RuntimeError):
        pytest.skip("OPeRA data not present")
    n = ok = found = 0
    for sid in sessions:
        for r in d.steps(sid, columns=["action_type", "semantic_id", "target", "url", "simplified_html"]):
            if r["action_type"] not in ("click", "input"):
                continue
            obs = A.observation(r)
            st, _ = A.diagnose(r, obs)
            n += 1
            ok += st == "resolved"
            found += st in ("resolved", "cut", "duplicate")
    assert n > 100
    assert ok / n >= REAL_RESOLVED_MIN and found / n >= REAL_FOUND_MIN


REAL_RESOLVED_MIN = 0.42  # measured 0.441 on the first 20 sessions, minus 2 points
REAL_FOUND_MIN = 0.677  # resolved + cut + duplicate: measured 0.697
