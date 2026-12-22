"""Pre-registered page edits for the mock store (micro-phase 4.1).

Every edit in ``stores/tamsin-hollow/edits/`` must apply to all 8 product pages without a JS error, pass the 1.6 guard,
change the reader's view in exactly the intended way, and (for the defects) survive the store's own re-rendering.
The action executor is not merged yet, so interactions drive Playwright directly through ``PageHandle.raw``.
"""

from __future__ import annotations

import asyncio
import functools
import json
import re
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from ecosim.world import variants as V  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.page_reader import read  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402

BIG = 10**9
PRODUCT_PAGES = [
    "/products/dune-gradient-print.html", "/products/fern-study-print.html",
    "/products/fieldstone-flatweave-rug.html", "/products/harbor-lines-print.html",
    "/products/hearth-stoneware-mug.html", "/products/marlow-wool-throw.html",
    "/products/oatfield-linen-pillow.html", "/products/ridgeline-stripe-pillow.html",
]
STORE = load_store("tamsin-hollow")
EDIT_DIR = STORE.root / "edits"
NAMES = ["hide-price", "vague-cta", "pricing-below-fold", "remove-add-to-cart",
         "paraphrase-copy", "reorder-footer", "rename-classes"]
SCROLL_END = "() => window.scrollTo(0, document.body.scrollHeight)"


def edit(name: str) -> V.Edit:
    return V.load_edit(EDIT_DIR / f"{name}.edit.js")


def run(coro):
    return asyncio.run(coro)


@functools.lru_cache(maxsize=None)
def guard(name: str) -> tuple[str, ...]:
    """Guard results are cached per edit for the whole session (about 2 s per page)."""
    return tuple(V.check_edit(STORE, edit(name)))


async def _view(browser, server, path):
    page = await browser.open_page(server.page_url(path))
    try:
        err = await page.evaluate("() => window.__ecosimEditError || null")
        top = await read(page, cap_tokens=BIG)
        await page.evaluate(SCROLL_END)
        bottom = await read(page, cap_tokens=BIG)
        return err, top, bottom
    finally:
        await page.close()


@functools.lru_cache(maxsize=None)
def views(name: str) -> dict:
    """{page: (err, top_a, top_b, bottom_a, bottom_b)} for the baseline and the variant, cached per edit."""
    async def go():
        out = {}
        with V.apply(STORE, None) as base, V.apply(STORE, edit(name), allow_unsafe=True) as var:
            async with Browser() as b:
                for path in PRODUCT_PAGES:
                    _, ta, ba = await _view(b, base, path)
                    err, tb, bb = await _view(b, var, path)
                    out[path] = (err, ta, tb, ba, bb)
        return out
    return run(go())


def by_id(items):
    return {i.id: i for i in items}


# ---------------------------------------------------------------- files, manifest, hashes (no browser)

def test_edit_files_and_manifest_agree():
    files = sorted(p.name[: -len(".edit.js")] for p in EDIT_DIR.glob("*.edit.js"))
    assert files == sorted(NAMES)
    manifest = json.loads((EDIT_DIR / "manifest.json").read_text())
    entries = {e["name"]: e for e in manifest["edits"]}
    assert sorted(entries) == sorted(NAMES)
    roles = {"4b-mechanical": ["remove-add-to-cart"],
             "4b-behavioural": ["hide-price", "vague-cta", "pricing-below-fold"],
             "4c-neutral": ["paraphrase-copy", "reorder-footer", "rename-classes"]}
    for role, names in roles.items():
        assert sorted(n for n, e in entries.items() if e["role"] == role) == sorted(names)
    for name, e in entries.items():
        ed = edit(name)
        assert (e["kind"], e["expected"]) == (ed.kind, ed.expected)
        assert e["edit_sha256"] == ed.content_hash
        assert sorted(e["pages"]) == PRODUCT_PAGES
        assert e["page_hashes"] == {p: V.page_hash(STORE, ed, p) for p in PRODUCT_PAGES}
        assert e["page_hashes"] != manifest["baseline_page_hashes"]  # an edit changes every product page's version
    assert manifest["baseline_page_hashes"] == {p: V.page_hash(STORE, None, p) for p in PRODUCT_PAGES}


@pytest.mark.parametrize("name", NAMES)
def test_edit_targets_exactly_the_product_pages(name):
    e = edit(name)
    assert all(V.edit_applies(e, p) for p in PRODUCT_PAGES)
    others = [p for p in V._store_pages(STORE) if p not in PRODUCT_PAGES]
    assert others and not any(V.edit_applies(e, p) for p in others)
    assert e.description


def test_baseline_is_byte_identical_without_an_edit_and_off_target():
    def fetch(srv, p):
        return urllib.request.urlopen(srv.page_url(p)).read()
    with V.apply(STORE, None) as base:
        for p in PRODUCT_PAGES + ["/index.html"]:
            assert fetch(base, p) == (STORE.root / p.lstrip("/")).read_bytes()
    with V.apply(STORE, edit("hide-price"), allow_unsafe=True) as var:
        assert fetch(var, "/index.html") == (STORE.root / "index.html").read_bytes()
        assert fetch(var, PRODUCT_PAGES[0]) != (STORE.root / PRODUCT_PAGES[0].lstrip("/")).read_bytes()


# ---------------------------------------------------------------- apply, guard

@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_applies_cleanly_on_every_product_page(name):
    v = views(name)
    assert set(v) == set(PRODUCT_PAGES)
    assert {p: x[0] for p, x in v.items()} == {p: None for p in PRODUCT_PAGES}


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_guard_passes(name):
    assert guard(name) == ()


# ---------------------------------------------------------------- what changes in the reader

@pytest.mark.slow
def test_rename_classes_changes_no_element_or_section():
    for p, (_, ta, tb, ba, bb) in views("rename-classes").items():
        assert not V.changed_ids(ta, tb), p
        assert not V.changed_ids(ba, bb), p
        assert ta.text == tb.text and ba.text == bb.text, p


@pytest.mark.slow
def test_reorder_footer_changes_only_the_footer_section():
    for p, (_, ta, tb, ba, bb) in views("reorder-footer").items():
        ch = V.changed_ids(ba, bb)
        assert V.changed_ids(ta, tb) == ch, p  # structural: the same at the top, where the footer is below the fold
        assert len(ch.sections) == 1 and not ch.elements, p
        sid = next(iter(ch.sections))
        links = {e.name for e in ba.elements if e.section_id == sid}
        assert {"About", "Shipping", "Returns", "Contact"} <= links, p  # the changed section is the footer
        assert V.exposed(bb, ch) and V.exposed(ba, ch), p  # footer in view at the bottom
        assert not V.exposed(ta, ch) and not V.exposed(tb, ch), p


@pytest.mark.slow
def test_reorder_footer_changes_only_the_footer_link_order():
    for p, (_, ta, tb, ba, bb) in views("reorder-footer").items():
        assert ta.text == tb.text, p  # footer is below the fold at the top
        assert ba.text != bb.text, p
        la, lb = ba.text.splitlines(), bb.text.splitlines()
        assert len(la) == len(lb) and sorted(la) == sorted(lb), p  # same lines, different order
        moved = [i for i, (x, y) in enumerate(zip(la, lb)) if x != y]
        footer = [i for i, ln in enumerate(la) if re.search(r"link \"(About|Shipping|Returns|Contact)\" -> /(about|shipping|returns|contact)\.html", ln)]
        assert moved and set(moved) <= set(footer), p
        names_b = [e.name for e in bb.elements if e.y >= 0 and e.name in ("About", "Shipping", "Returns", "Contact")]
        assert names_b[-4:] == ["Contact", "Returns", "Shipping", "About"], p


@pytest.mark.slow
def test_remove_add_to_cart_removes_exactly_the_button():
    for p, (_, ta, tb, *_r) in views("remove-add-to-cart").items():
        ch = V.changed_ids(ta, tb)
        ea, eb = by_id(ta.elements), by_id(tb.elements)
        assert not ch.sections and len(ch.anchors) == 1, p
        assert len(ch.elements) == 1, p
        (gone,) = ch.elements
        assert gone in ea and gone not in eb and (ea[gone].role, ea[gone].name) == ("button", "Add to cart"), p
        assert V.exposed(ta, ch)


@pytest.mark.slow
def test_vague_cta_changes_only_the_button_name():
    for p, (_, ta, tb, *_r) in views("vague-cta").items():
        ch = V.changed_ids(ta, tb)
        assert not ch.sections, p
        ea, eb = by_id(ta.elements), by_id(tb.elements)
        assert {(ea[i].role, ea[i].name) for i in ch.elements if i in ea} == {("button", "Add to cart")}, p
        assert {(eb[i].role, eb[i].name) for i in ch.elements if i in eb} == {("button", "Continue")}, p
        assert not any("Add to cart" in e.name for e in tb.elements), p
        assert V.exposed(ta, ch)


@pytest.mark.slow
def test_hide_price_removes_only_prices():
    money = re.compile(r"\$\d")
    for p, (_, ta, tb, ba, bb) in views("hide-price").items():
        ch = V.changed_ids(ta, tb)
        assert not ch.elements, p
        sa, sb = by_id(ta.sections), by_id(tb.sections)
        title = ta.title.split(" | ")[0]
        assert {sa[i].heading for i in ch.sections if i in sa} <= {title, "Prices by option"}, p
        assert {sa[i].heading for i in ch.sections if i in sa} >= {title}, p
        head_a = next(s for s in ta.sections if s.heading == title)
        head_b = next(s for s in tb.sections if s.heading == title)
        assert money.search(head_a.text) and not money.search(head_b.text), p
        assert head_b.text == head_a.text.replace(re.search(r"\$[\d,.]+", head_a.text).group(0) + " ", ""), p
        # the price table section keeps its option columns but loses every price (read at the bottom: it is in view there)
        tab_a = next(s for s in ba.sections if s.heading == "Prices by option")
        tab_b = next(s for s in bb.sections if s.heading == "Prices by option")
        if tab_a.in_view:
            assert money.search(tab_a.text) and not money.search(tab_b.text), p
        # the shipping policy prices are policy facts, not product prices: still shown
        ship = next(s for s in bb.sections if s.heading == "Shipping and returns")
        if ship.in_view:
            assert "$75.00" in ship.text


@pytest.mark.slow
def test_pricing_below_fold_moves_price_and_buy_block_below_the_fold():
    for p, (_, ta, tb, ba, bb) in views("pricing-below-fold").items():
        ch = V.changed_ids(ta, tb)
        ea, eb = by_id(ta.elements), by_id(tb.elements)
        assert {ea[i].role for i in ch.elements if i in ea} <= {"select", "number", "button"}, p
        assert {eb[i].role for i in ch.elements if i in eb} <= {"select", "number", "button"}, p
        assert not any(e.in_view for e in tb.elements if e.role in ("select", "number") or e.name == "Add to cart"), p
        assert any(e.in_view for e in ta.elements if e.name == "Add to cart"), p
        buy = next(e for e in tb.elements if e.name == "Add to cart")
        assert buy.y > tb.viewport.height, p
        desc = next(s for s in tb.sections if s.heading == "Description")
        reviews = next(s for s in tb.sections if s.heading == "Reviews")
        assert buy.y > reviews.y_bottom - 1 and buy.y > desc.y_bottom, p
        assert V.exposed(ta, ch)
        # same content: the same elements and the price text exist, just later
        assert sorted((e.role, e.name) for e in ta.elements) == sorted((e.role, e.name) for e in tb.elements), p
        moved_price = next(s for s in bb.sections if s.heading == "" and re.search(r"\$\d", s.text) and s.y_top > tb.viewport.height)
        assert moved_price


@pytest.mark.slow
def test_paraphrase_changes_only_the_description_text_and_no_numbers():
    for p, (_, ta, tb, *_r) in views("paraphrase-copy").items():
        ch = V.changed_ids(ta, tb)
        assert not ch.elements, p
        sa, sb = by_id(ta.sections), by_id(tb.sections)
        title = ta.title.split(" | ")[0]
        heads = {sa[i].heading for i in ch.sections if i in sa}
        assert heads == {title, "Description"}, (p, heads)
        for i in ch.sections:
            assert sa[i].text != sb[i].text
            assert re.findall(r"\d[\d.,]*", sa[i].text) == re.findall(r"\d[\d.,]*", sb[i].text), p
            assert len(sb[i].text) > 20


# ---------------------------------------------------------------- interactions (Playwright direct, via PageHandle.raw)

async def _interact(name: str, path: str):
    e = None if name == "baseline" else edit(name)
    with V.apply(STORE, e, allow_unsafe=True) as srv:
        async with Browser() as b:
            page = await b.open_page(srv.page_url(path))
            raw = page.raw
            before = await raw.evaluate("() => ({price: document.getElementById('price').textContent, btn: document.getElementById('add-to-cart')?.textContent ?? null})")
            await raw.select_option("#option-size", index=1)
            await raw.select_option("select.option-select >> nth=1", index=1)
            await page.settle()
            state = await raw.evaluate("""() => {
              const vis = el => !!el && getComputedStyle(el).display !== 'none' && el.getClientRects().length > 0;
              const col = [...document.querySelectorAll('#price-table tr')].map(r => r.cells[r.cells.length-1]);
              return {
                price_text: document.getElementById('price').textContent,
                price_visible: vis(document.getElementById('price')),
                price_col_visible: col.some(vis),
                btn: document.getElementById('add-to-cart') && document.getElementById('add-to-cart').textContent,
                selected_rows: document.querySelectorAll('#price-table tr.selected').length,
                err: window.__ecosimEditError || null,
              };
            }""")
            obs = await read(page, cap_tokens=BIG)
            btn = obs and next((x for x in obs.elements if x.id and x.role == "button" and x.name in ("Add to cart", "Continue")), None)
            await raw.click("#add-to-cart")
            await page.settle()
            added = await raw.evaluate("() => ({count: document.getElementById('cart-count').textContent, drawer: !document.getElementById('cart-drawer').hidden, status: document.getElementById('add-status').textContent})")
            return before, state, btn.name if btn else None, added


@pytest.mark.slow
@pytest.mark.parametrize("path", PRODUCT_PAGES)
def test_hide_price_persists_after_choosing_options(path):
    before_base, base, *_ = run(_interact("baseline", path))
    before, state, _, added = run(_interact("hide-price", path))
    assert base["price_visible"] and base["price_col_visible"]
    assert state["price_text"] != before["price"]  # the store's own script did re-render the price
    assert not state["price_visible"] and not state["price_col_visible"]
    assert state["selected_rows"] == 1
    assert added["count"] == "1" and added["drawer"]  # buying still works


@pytest.mark.slow
@pytest.mark.parametrize("path", PRODUCT_PAGES)
def test_vague_cta_persists_after_choosing_options_and_still_adds(path):
    before, state, name, added = run(_interact("vague-cta", path))
    assert before["btn"] == "Continue" and state["btn"] == "Continue" and name == "Continue"
    assert added["count"] == "1" and added["drawer"] and added["status"] == "Added to cart."


@pytest.mark.slow
@pytest.mark.parametrize("path", PRODUCT_PAGES[:3])
def test_pricing_below_fold_still_prices_and_adds(path):
    before, state, _, added = run(_interact("pricing-below-fold", path))
    assert state["price_text"] != before["price"] and state["price_visible"] and state["selected_rows"] == 1
    assert added["count"] == "1" and added["drawer"]


@pytest.mark.slow
@pytest.mark.parametrize("path", PRODUCT_PAGES)
def test_rename_classes_looks_identical_before_and_after_interaction(path):
    async def shots(name):
        e = None if name == "baseline" else edit(name)
        with V.apply(STORE, e, allow_unsafe=True) as srv:
            async with Browser() as b:
                page = await b.open_page(srv.page_url(path))
                out = [await page.raw.screenshot(full_page=True)]
                await page.raw.select_option("#option-size", index=1)
                out.append(await page.raw.screenshot(full_page=True))
                await page.raw.click("#add-to-cart")  # opens the cart drawer, which the store's script fills with classed nodes
                await page.settle()
                out.append(await page.raw.screenshot())
                classes = await page.raw.evaluate("() => [...document.querySelectorAll('[class]')].flatMap(e => [...e.classList])")
                return out, classes
    (a, _), (b, classes) = run(shots("baseline")), run(shots("rename-classes"))
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    assert all(c.startswith("x-") or c in ("option-select", "selected") for c in classes)


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_edits_are_idempotent(name):
    path = PRODUCT_PAGES[5]
    async def go():
        with V.apply(STORE, edit(name), allow_unsafe=True) as srv:
            async with Browser() as b:
                page = await b.open_page(srv.page_url(path))
                once = (await read(page, cap_tokens=BIG)).text
                html1 = await page.raw.evaluate("() => document.documentElement.outerHTML")
                await page.raw.evaluate("js => { new Function(js).call(window); }", edit(name).js)
                again = (await read(page, cap_tokens=BIG)).text
                html2 = await page.raw.evaluate("() => document.documentElement.outerHTML")
                err = await page.raw.evaluate("() => window.__ecosimEditError || null")
                return once, again, html1, html2, err
    once, again, html1, html2, err = run(go())
    assert err is None and once == again and html1 == html2


@pytest.mark.slow
@pytest.mark.parametrize("path", PRODUCT_PAGES[:2])
def test_hide_price_removes_the_price_column_when_the_table_is_in_view(path):
    async def table(name):
        e = None if name == "baseline" else edit(name)
        with V.apply(STORE, e, allow_unsafe=True) as srv:
            async with Browser() as b:
                page = await b.open_page(srv.page_url(path))
                await page.raw.evaluate("() => document.getElementById('pricing').scrollIntoView()")
                obs = await read(page, cap_tokens=BIG)
                return next(s for s in obs.sections if s.heading == "Prices by option")
    a, b = run(table("baseline")), run(table("hide-price"))
    assert a.in_view and b.in_view
    assert re.search(r"\$\d", a.text) and not re.search(r"\$\d", b.text)
    assert "Size" in b.text  # the option columns stay
