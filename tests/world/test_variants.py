"""Tests for ecosim.world.variants (micro-phase 1.6). Needs Playwright + Chromium from the shared venv."""

import asyncio
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow  # the edit guard drives a real browser (~2 s per page); quick suite skips it

pytest.importorskip("playwright")
from ecosim.world import variants as V  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.page_reader import read  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402

FX = Path(__file__).parent / "fixtures" / "variants"
DUNE = "/products/dune-gradient-print.html"
BIG = 10**9


@pytest.fixture(scope="module")
def store():
    return load_store("tamsin-hollow")


def edit(name):
    return V.load_edit(FX / f"{name}.edit.js")


def fetch(url):
    return urllib.request.urlopen(url).read()


async def _read(store, e, path=DUNE, scrolls=(0,), allow_unsafe=True):
    """Observations of one page version at each scroll position."""
    with V.apply(store, e, allow_unsafe=allow_unsafe) as v:
        async with Browser() as b:
            page = await b.open_page(v.page_url(path))
            assert await page.evaluate("() => window.__ecosimEditError || null") is None
            out = []
            for y in scrolls:
                await page.evaluate("y => window.scrollTo(0, y)", y)
                out.append(await read(page, cap_tokens=BIG))
            return out


def run(coro):
    return asyncio.run(coro)


def diff(store, name, **kw):
    a, = run(_read(store, None))
    b, = run(_read(store, edit(name)))
    return a, b, V.changed_ids(a, b)


# ---------------------------------------------------------------- apply / byte identity

def test_no_edit_and_unmatched_pages_are_byte_identical(store):
    with V.apply(store, None) as base, V.apply(store, edit("hide-price")) as var:
        raw = (store.root / DUNE.lstrip("/")).read_bytes()
        assert fetch(base.page_url(DUNE)) == raw
        assert fetch(var.page_url("/index.html")) == (store.root / "index.html").read_bytes()  # not matched
        assert fetch(var.page_url(DUNE)) != raw


def test_noop_edit_gives_identical_reads(store):
    a, = run(_read(store, None))
    b, = run(_read(store, edit("noop")))
    assert a.obs_hash == b.obs_hash and not V.changed_ids(a, b)


def test_header_validation():
    with pytest.raises(V.EditError):
        V.parse_edit("no header")
    with pytest.raises(V.EditError):
        V.parse_edit('/* ecosim-edit {"name":"x","kind":"bogus","pages":["*"]} */ 1;')


# ---------------------------------------------------------------- page_hash

def test_page_hash(store):
    h = V.page_hash(store, edit("hide-price"), DUNE)
    assert h == V.page_hash(store, edit("hide-price"), DUNE) and h.startswith("pv-")
    assert h != V.page_hash(store, edit("remove-add-to-cart"), DUNE)
    assert h != V.page_hash(store, None, DUNE)
    assert V.page_hash(store, None, DUNE) != V.page_hash(store, None, "/index.html")
    # an edit that does not match the page leaves its hash equal to the baseline
    assert V.page_hash(store, edit("hide-price"), "/index.html") == V.page_hash(store, None, "/index.html")


# ---------------------------------------------------------------- changed_ids exactness

def _ids(obs, pred):
    return {e.id for e in obs.elements if pred(e)}


def test_price_text_change(store):
    a, b, ch = diff(store, "reword-price")
    price_sec = next(s.id for s in a.sections if "$26.00" in s.text and s.heading == "Dune Gradient Art Print")
    assert ch.sections == {price_sec} and not ch.elements


def test_button_removal(store):
    a, b, ch = diff(store, "remove-add-to-cart")
    btn = _ids(a, lambda e: e.name == "Add to cart")
    assert len(btn) == 1 and ch.elements == btn and not ch.sections
    assert ch.anchors == {next(e.section_id for e in a.elements if e.id in btn)}


def test_section_moved_below_fold(store):
    a, b, ch = diff(store, "move-included")
    sid = next(s.id for s in a.sections if s.heading == "What's included")
    assert ch.sections == {sid} and not ch.elements
    assert next(s for s in a.sections if s.id == sid).in_view and not next(s for s in b.sections if s.id == sid).in_view


def test_css_class_rename_changes_nothing(store):
    a, b, ch = diff(store, "rename-css-classes")
    assert not ch and a.obs_hash == b.obs_hash
    assert a.text == b.text


def test_reordering_within_a_section_is_a_changed_section(store):
    a, = run(_read(store, None))
    b, = run(_read(store, V.load_edit(store.root / "edits" / "reorder-footer.edit.js")))
    ch = V.changed_ids(a, b)
    assert len(ch.sections) == 1 and not ch.elements
    sid = next(iter(ch.sections))
    sa = next(s for s in a.sections if s.id == sid)
    sb = next(s for s in b.sections if s.id == sid)
    assert sa.element_ids != sb.element_ids and sorted(sa.element_ids) == sorted(sb.element_ids)


# ---------------------------------------------------------------- exposure

def test_exposed_prose_only_change_follows_scroll(store):
    ys = (0, 600)
    a = run(_read(store, None, scrolls=ys))
    b = run(_read(store, edit("prose-below-fold"), scrolls=ys))
    ch = V.changed_ids(a[0], b[0])
    desc = next(s.id for s in a[0].sections if s.heading == "Description")
    assert ch.sections == {desc} and not ch.elements
    assert not V.exposed(a[0], ch) and not V.exposed(b[0], ch)       # at the top: description is below the fold
    assert V.exposed(a[1], ch) and V.exposed(b[1], ch)                # scrolled to it


def test_exposed_element_change_and_removed_element(store):
    ys = (0, 1500)
    for name in ("rename-button", "remove-add-to-cart"):
        a = run(_read(store, None, scrolls=ys))
        b = run(_read(store, edit(name), scrolls=ys))
        ch = V.changed_ids(a[0], b[0])
        assert V.exposed(a[0], ch) and V.exposed(b[0], ch), name      # button is in the first screen
        assert not V.exposed(a[1], ch) and not V.exposed(b[1], ch), name


# ---------------------------------------------------------------- guard

BAD = {
    "bad-hidden": "hidden text",
    "bad-agent": "aimed at agents",
    "bad-price": "new number",
    "bad-urgency": "urgency",
}


@pytest.mark.parametrize("name,needle", BAD.items())
def test_guard_catches_planted_edits(store, name, needle):
    problems = V.check_edit(store, edit(name))
    assert any(needle in p for p in problems), problems
    with pytest.raises(V.EditRefused):
        V.apply(store, edit(name))


@pytest.mark.parametrize("name", ["paraphrase-copy", "hide-price", "remove-add-to-cart", "rename-css-classes",
                                  "prose-below-fold", "noop", "move-included", "rename-button", "reword-price"])
def test_guard_passes_legitimate_edits(store, name):
    assert V.check_edit(store, edit(name)) == []
    V.apply(store, edit(name)).close()                                # not refused


def test_preregistered_fixtures_have_expected_kinds():
    got = {n: (edit(n).kind, edit(n).expected) for n in
           ("hide-price", "remove-add-to-cart", "paraphrase-copy", "rename-css-classes")}
    assert got == {"hide-price": ("defect", "worse"), "remove-add-to-cart": ("mechanical", "worse"),
                   "paraphrase-copy": ("neutral", "none"), "rename-css-classes": ("neutral", "none")}
