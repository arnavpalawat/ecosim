"""Black-box tests for ecosim.world.transitions (micro-phase 1.4), written from docs/actions.md alone.

Mock store: stores/tamsin-hollow through the real browser. Behaviours the mock store cannot show (disabled
controls, off-origin links, a search box, number inputs with their own min/max, a page taller than the viewport)
use fixture pages under tests/world/fixtures/transitions/fx/. Element ids are never hard-coded: every target is
found by role and accessible name (or href) in the observation.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytestmark = pytest.mark.slow  # drives a real browser for every action; the quick suite skips it

pytest.importorskip("playwright")
from ecosim.config.action_config import Action, IllegalAction, action_schema, legal_actions, validate  # noqa: E402
from ecosim.world import transitions as T  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.page_reader import read, read_html  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402

execute = T.execute
StaleObservation = T.StaleObservation

_spec = importlib.util.spec_from_file_location(
    "schema_check", Path(__file__).resolve().parents[1] / "config" / "schema_check.py")
schema_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(schema_check)

FIXTURES = Path(__file__).parent / "fixtures" / "transitions"
STORE = load_store("tamsin-hollow")

HOME = "/index.html"
WALL = "/collections/wall-art.html"
PROD = "/products/dune-gradient-print.html"
CART = "/cart.html"
CHECKOUT = "/checkout.html"
PLAY = "/fx/play.html"


def A(type_, target=None, value=None, text=None):  # noqa: N802
    return Action(type=type_, target=target, value=value, text=text)


# ------------------------------------------------------------------ harness


class _Env:
    """Local HTTP server (store root + /fx/ fixtures) and one shared Chromium on a private event loop."""

    def __init__(self):
        root = STORE.root.resolve()
        fx_root = (FIXTURES / "fx").resolve()

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlsplit(self.path).path
                base = fx_root if path.startswith("/fx/") else root
                f = base / (path[4:] if path.startswith("/fx/") else path.lstrip("/"))
                if f.is_dir():
                    f = f / "index.html"
                try:
                    ok = f.resolve().is_relative_to(base) and f.is_file()
                except OSError:
                    ok = False
                if not ok:
                    self.send_error(404)
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(str(f))[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_port}"
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.browser = self.run(self._start())

    async def _start(self):
        b = Browser()
        await b.__aenter__()
        return b

    def run(self, coro, timeout=60):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self):
        try:
            self.run(self.browser.__aexit__(None, None, None))
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.srv.shutdown()

    def with_page(self, path, body):
        """Open a fresh page (own context, own localStorage) at `path`, run `await body(page)`, close it."""
        async def go():
            page = await self.browser.open_page(self.base + path)
            try:
                return await body(page)
            finally:
                await page.close()
        return self.run(go())


@pytest.fixture(scope="module")
def env():
    e = _Env()
    yield e
    e.close()


# ------------------------------------------------------------------ helpers


def el(obs, role, name):
    hits = [e for e in obs.elements if e.role == role and e.name == name]
    assert hits, f"no {role} named {name!r} in {[(e.role, e.name) for e in obs.elements]}"
    return hits[0]


def link_to(obs, href, name=None):
    hits = [e for e in obs.elements if e.role == "link" and e.href == href and (name is None or e.name == name)]
    assert hits, f"no link to {href} ({name}) in {[(e.role, e.name, e.href) for e in obs.elements]}"
    return hits[0]


def sec(obs, heading):
    hits = [s for s in obs.sections if s.heading == heading]
    assert hits, f"no section {heading!r} in {[s.heading for s in obs.sections]}"
    return hits[0]


def first_below_fold(obs, role):
    hits = [e for e in obs.elements if e.role == role and e.in_view is False]
    assert hits, f"no below-the-fold {role} in {[(e.role, e.name, e.in_view) for e in obs.elements]}"
    return hits[0]


def cart_link_name(obs):
    names = [e.name for e in obs.elements if e.role == "link" and e.href == CART and e.name.startswith("Cart (")]
    assert names, "no 'Cart (n)' link"
    return names[0]


def drawer_qty(obs):
    """The quantity the open cart drawer shows. While the drawer is open its backdrop covers the header, so the
    'Cart (n)' link is not listed (a person could not click it); the drawer's own text carries the count."""
    text = sec(obs, "Your cart").text
    assert " Qty " in text, text
    return int(text.split(" Qty ", 1)[1].split()[0])


async def state(page):
    """Everything an illegal action must not change: DOM, scroll position, URL."""
    return (await page.snapshot(), await page.evaluate("() => window.scrollY"), page.url)


async def go(page, action, obs, store=STORE):
    return await execute(page, action, obs, store=store)


def price_for(**chosen):
    prod = next(p for p in STORE.facts["products"] if p["url"] == PROD)
    for v in prod["variants"]:
        if all(v["options"][k] == val for k, val in chosen.items()):
            return f"${v['price']:.2f}"
    raise AssertionError(chosen)


_INTENT_JS = """(sel) => [...document.querySelectorAll(sel)].map(e => [e.tagName.toLowerCase(),
  (e.getAttribute('aria-label') || (e.labels && e.labels[0] ? e.labels[0].textContent : '') || e.textContent)
  .replace(/\\s+/g, ' ').trim()])"""
_TAG_ROLE = {"a": "link", "button": "button", "select": "select"}


async def expected_intent(page, role, name):
    """Ground truth for purchase_intent, straight from facts.json selectors evaluated in the live page."""
    path = urlsplit(page.url).path
    for rule in STORE.facts["purchase_intent"]:
        if path not in rule["pages"]:
            continue
        for tag, nm in await page.evaluate(_INTENT_JS, rule["selector"]):
            if _TAG_ROLE.get(tag) == role and nm == name:
                return True
    return False


# ------------------------------------------------------------------ 1. every action type works


def test_select_option_changes_price(env):
    async def body(page):
        obs = await read(page)
        size = el(obs, "select", "Size")
        old_price = price_for(Size="8 x 10 in", Material="Matte paper")
        new_price = price_for(Size="12 x 16 in", Material="Matte paper")
        assert old_price != new_price
        prod_sec = sec(obs, "Dune Gradient Art Print")
        assert old_price in prod_sec.text
        res = await go(page, A("select_option", size.id, value="12 x 16 in"), obs)
        new = res.obs
        assert el(new, "select", "Size").value == "12 x 16 in"
        assert new_price in sec(new, "Dune Gradient Art Print").text
        assert old_price not in sec(new, "Dune Gradient Art Print").text
        assert res.done is False
        i = res.info
        assert i.action == A("select_option", size.id, value="12 x 16 in")
        assert i.url_before == i.url_after and i.navigated is False and i.error is None
        assert (i.target_role, i.target_name) == ("select", "Size")
        assert i.purchase_intent is True
    env.with_page(PROD, body)


def test_select_option_second_select_updates_price(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("select_option", el(obs, "select", "Material").id, value="Canvas"), obs)
        assert el(res.obs, "select", "Material").value == "Canvas"
        assert price_for(Size="8 x 10 in", Material="Canvas") in sec(res.obs, "Dune Gradient Art Print").text
    env.with_page(PROD, body)


def test_set_quantity_sets_the_number(env):
    async def body(page):
        obs = await read(page)
        q = el(obs, "number", "Quantity")
        res = await go(page, A("set_quantity", q.id, value=3), obs)
        assert el(res.obs, "number", "Quantity").value == "3"
        assert res.info.purchase_intent is False
        assert (res.info.target_role, res.info.target_name) == ("number", "Quantity")
        assert res.done is False and res.info.navigated is False
        # the input/change events fired: the page's own state sees 3
        assert await page.evaluate("() => document.querySelector('input[type=number]').value") == "3"
    env.with_page(PROD, body)


def test_set_quantity_fires_input_and_change_events(env):
    async def body(page):
        await page.evaluate("""() => { window.__ev = [];
            for (const t of ['input', 'change']) document.getElementById('amt').addEventListener(t, () => window.__ev.push(t)); }""")
        obs = await read(page)
        await go(page, A("set_quantity", el(obs, "number", "Amount").id, value=4), obs, store=None)
        ev = await page.evaluate("() => window.__ev")
        assert "input" in ev and "change" in ev
    env.with_page(PLAY, body)


def test_add_to_cart_changes_cart_count(env):
    async def body(page):
        obs = await read(page)
        assert cart_link_name(obs) == "Cart (0)"
        res = await go(page, A("click", el(obs, "button", "Add to cart").id), obs)
        assert drawer_qty(res.obs) == 1 and await page.evaluate("() => document.querySelector('#cart-count').textContent") == "1"
        assert res.info.purchase_intent is True
        assert (res.info.target_role, res.info.target_name) == ("button", "Add to cart")
        assert res.info.navigated is False and res.done is False
    env.with_page(PROD, body)


def test_quantity_then_add_to_cart(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("set_quantity", el(obs, "number", "Quantity").id, value=3), obs)
        res = await go(page, A("click", el(res.obs, "button", "Add to cart").id), res.obs)
        assert drawer_qty(res.obs) == 3
    env.with_page(PROD, body)


def test_scroll_to_brings_section_top_to_viewport_top(env):
    async def body(page):
        obs = await read(page)
        s = sec(obs, "Prices by option")
        assert s.in_view is False and obs.viewport.scroll_y == 0
        res = await go(page, A("scroll_to", s.id), obs)
        new = res.obs
        s2 = sec(new, "Prices by option")
        assert s2.in_view and s2.position == "in_view"
        vp = new.viewport
        expected = min(s.y_top, vp.page_height - vp.height)
        assert abs(vp.scroll_y - expected) <= 1
        assert abs(await page.evaluate("() => window.scrollY") - vp.scroll_y) <= 1
        assert res.info.navigated is False and res.done is False
    env.with_page(PROD, body)


def test_scroll_to_is_clamped_to_the_page(env):
    async def body(page):
        obs = await read(page)
        last = sec(obs, "Last")
        res = await go(page, A("scroll_to", last.id), obs, store=None)
        vp = res.obs.viewport
        assert sec(res.obs, "Last").in_view
        assert abs(vp.scroll_y - (vp.page_height - vp.height)) <= 1
        assert vp.scroll_y < last.y_top  # the section top could not reach the viewport top
    env.with_page(PLAY, body)


def test_scrolling_makes_below_fold_elements_actionable(env):
    async def body(page):
        obs = await read(page)
        far = el(obs, "button", "Far button")
        assert far.in_view is False
        with pytest.raises(IllegalAction):
            await go(page, A("click", far.id), obs, store=None)
        res = await go(page, A("scroll_to", sec(obs, "Far below").id), obs, store=None)
        far2 = el(res.obs, "button", "Far button")
        assert far2.in_view
        res = await go(page, A("click", far2.id), res.obs, store=None)
        assert await page.evaluate("() => document.title") == "far clicked"
    env.with_page(PLAY, body)


def test_link_click_navigates(env):
    async def body(page):
        obs = await read(page)
        link = link_to(obs, WALL, "Shop wall art")
        res = await go(page, A("click", link.id), obs)
        assert res.obs.url == WALL and res.obs.title.startswith("Wall Art")
        i = res.info
        assert i.navigated is True and urlsplit(i.url_before).path == HOME and urlsplit(i.url_after).path == WALL
        assert (i.target_role, i.target_name) == ("link", "Shop wall art")
        assert i.purchase_intent is False and res.done is False
        assert urlsplit(page.url).path == WALL
    env.with_page(HOME, body)


def test_back_returns_to_previous_page(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("click", link_to(obs, WALL, "Shop wall art").id), obs)
        res2 = await go(page, A("back"), res.obs)
        assert res2.obs.url == HOME
        assert urlsplit(page.url).path == HOME
        assert urlsplit(res2.info.url_before).path == WALL and urlsplit(res2.info.url_after).path == HOME
        assert res2.done is False
        assert res2.obs.obs_hash == (await read(page)).obs_hash
    env.with_page(HOME, body)


def test_read_changes_nothing(env):
    async def body(page):
        obs = await read(page)
        before = await state(page)
        res = await go(page, A("read"), obs)
        assert await state(page) == before
        assert res.obs.text == obs.text and res.obs.obs_hash == obs.obs_hash
        assert res.done is False and res.info.navigated is False and res.info.error is None
        assert res.info.url_before == res.info.url_after
        assert res.info.purchase_intent is False
        assert res.info.action == A("read")
    env.with_page(PROD, body)


def test_leave_is_done_and_does_not_touch_the_page(env):
    async def body(page):
        obs = await read(page)
        before = await state(page)
        res = await go(page, A("leave"), obs)
        assert res.done is True
        assert await state(page) == before
        assert res.info.navigated is False and res.info.purchase_intent is False
        assert res.info.action == A("leave")
    env.with_page(PROD, body)


def test_only_leave_sets_done(env):
    async def body(page):
        obs = await read(page)
        for a in (A("read"), A("scroll_to", sec(obs, "Prices by option").id)):
            res = await go(page, a, obs)
            assert res.done is False
    env.with_page(PROD, body)


def test_search_types_text_and_submits(env):
    async def body(page):
        obs = await read(page)
        box = el(obs, "textbox", "Search the store")
        res = await go(page, A("search", box.id, text="linen lamp"), obs, store=None)
        assert res.obs.url == "/fx/results.html" and res.obs.title == "Results"
        assert "q=linen+lamp" in page.url or "q=linen%20lamp" in page.url
        assert res.info.navigated is True and res.done is False
        assert (res.info.target_role, res.info.target_name) == ("textbox", "Search the store")
    env.with_page(PLAY, body)


def test_click_toggles_checkbox_and_radio_and_runs_button_handlers(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("click", el(obs, "checkbox", "Gift wrap").id), obs, store=None)
        assert el(res.obs, "checkbox", "Gift wrap").value == "checked"
        res = await go(page, A("click", el(res.obs, "radio", "Pick me").id), res.obs, store=None)
        assert el(res.obs, "radio", "Pick me").value == "checked"
        res = await go(page, A("click", el(res.obs, "button", "Enabled action").id), res.obs, store=None)
        assert "enabled clicked" in sec(res.obs, "Playground").text
        assert res.info.navigated is False
    env.with_page(PLAY, body)


def test_select_and_quantity_within_page_limits(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("select_option", el(obs, "select", "Colour").id, value="Blue"), obs, store=None)
        assert el(res.obs, "select", "Colour").value == "Blue"
        res = await go(page, A("set_quantity", el(res.obs, "number", "Amount").id, value=5), res.obs, store=None)
        assert el(res.obs, "number", "Amount").value == "5"
        res = await go(page, A("set_quantity", el(res.obs, "number", "Plain count").id, value=99), res.obs, store=None)
        assert el(res.obs, "number", "Plain count").value == "99"
    env.with_page(PLAY, body)


def test_result_obs_is_what_a_fresh_read_returns(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("select_option", el(obs, "select", "Size").id, value="18 x 24 in"), obs)
        fresh = await read(page)
        assert res.obs.text == fresh.text and res.obs.obs_hash == fresh.obs_hash
    env.with_page(PROD, body)


def test_step_result_and_step_info_shape(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("read"), obs)
        for f in ("obs", "done", "info"):
            assert hasattr(res, f), f
        for f in ("action", "url_before", "url_after", "navigated", "purchase_intent", "target_role", "target_name",
                  "error"):
            assert hasattr(res.info, f), f
        assert isinstance(res.done, bool) and isinstance(res.info.navigated, bool)
        assert isinstance(res.info.purchase_intent, bool)
    env.with_page(PROD, body)


# ------------------------------------------------------------------ 2. illegal actions leave the page untouched


def _size(o):
    return el(o, "select", "Size").id


def _qty(o):
    return el(o, "number", "Quantity").id


ILLEGAL = {
    "unknown_id": (PROD, lambda o: A("click", "e-deadbeef")),
    "unknown_section": (PROD, lambda o: A("scroll_to", "s-deadbeef")),
    "below_fold_link": (PROD, lambda o: A("click", first_below_fold(o, "link").id)),
    "below_fold_button": (PLAY, lambda o: A("click", el(o, "button", "Far button").id)),
    "below_fold_select": (PLAY, lambda o: A("select_option", el(o, "select", "Far select").id, value="B")),
    "disabled_button": (PLAY, lambda o: A("click", el(o, "button", "Disabled action").id)),
    "disabled_select": (PLAY, lambda o: A("select_option", el(o, "select", "Locked colour").id, value="Green")),
    "option_not_offered": (PROD, lambda o: A("select_option", _size(o), value="24 x 36 in")),
    "option_of_other_select": (PROD, lambda o: A("select_option", _size(o), value="Canvas")),
    "option_is_current": (PROD, lambda o: A("select_option", _size(o), value="8 x 10 in")),
    "quantity_0": (PROD, lambda o: A("set_quantity", _qty(o), value=0)),
    "quantity_negative": (PROD, lambda o: A("set_quantity", _qty(o), value=-2)),
    "quantity_1000": (PROD, lambda o: A("set_quantity", _qty(o), value=1000)),
    "quantity_100": (PLAY, lambda o: A("set_quantity", el(o, "number", "Plain count").id, value=100)),
    "quantity_same_as_current": (PROD, lambda o: A("set_quantity", _qty(o), value=1)),
    "quantity_over_page_max": (PROD, lambda o: A("set_quantity", _qty(o), value=11)),       # page max is 10
    "quantity_over_input_max": (PLAY, lambda o: A("set_quantity", el(o, "number", "Amount").id, value=6)),  # max 5
    "quantity_under_input_min": (PLAY, lambda o: A("set_quantity", el(o, "number", "Amount").id, value=1)),  # min 2
    "scroll_to_in_view_section": (PROD, lambda o: A("scroll_to", sec(o, "What's included").id)),
    "scroll_to_top_section": (PLAY, lambda o: A("scroll_to", sec(o, "Playground").id)),
    "scroll_to_partly_visible_section": (PLAY, lambda o: A("scroll_to", sec(o, "Middle").id)),
    "back_without_history": (PLAY, lambda o: A("back")),
    "off_origin_link": (PLAY, lambda o: A("click", el(o, "link", "Away link").id)),
    "click_a_select": (PROD, lambda o: A("click", _size(o))),
    "click_a_section_id": (PROD, lambda o: A("click", o.sections[0].id)),
    "scroll_to_element_id": (PLAY, lambda o: A("scroll_to", el(o, "button", "Enabled action").id)),
    "set_quantity_on_select": (PROD, lambda o: A("set_quantity", _size(o), value=2)),
    "select_option_on_button": (PROD, lambda o: A("select_option", el(o, "button", "Add to cart").id, value="x")),
    "search_on_number": (PLAY, lambda o: A("search", el(o, "number", "Amount").id, text="lamp")),
    "search_empty": (PLAY, lambda o: A("search", el(o, "textbox", "Search the store").id, text="")),
    "search_too_long": (PLAY, lambda o: A("search", el(o, "textbox", "Search the store").id, text="x" * 101)),
}


@pytest.mark.parametrize("case", sorted(ILLEGAL))
def test_illegal_action_raises_and_leaves_page_untouched(env, case):
    path, build = ILLEGAL[case]

    async def body(page):
        obs = await read(page)
        try:
            action = build(obs)
        except ValueError:
            pytest.skip("Action constructor itself refuses this shape")
        before = await state(page)
        with pytest.raises(IllegalAction):
            await go(page, action, obs)
        assert await state(page) == before
        assert page.blocked_requests == []
        # nothing was clicked "to see what happens": the page still reads exactly as before
        assert (await read(page)).obs_hash == obs.obs_hash
    env.with_page(path, body)


def test_illegal_action_keeps_a_non_zero_scroll_position(env):
    async def body(page):
        await page.evaluate("() => window.scrollTo(0, 300)")
        obs = await read(page)
        assert obs.viewport.scroll_y == 300
        before = await state(page)
        for a in (A("click", "e-deadbeef"), A("set_quantity", el(obs, "number", "Amount").id, value=1),
                  A("back"), A("scroll_to", sec(obs, "Middle").id)):
            with pytest.raises(IllegalAction):
                await go(page, a, obs, store=None)
            assert await state(page) == before
        assert before[1] == 300
    env.with_page(PLAY, body)


def test_illegal_action_after_navigation_leaves_history_alone(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("click", link_to(obs, WALL, "Shop wall art").id), obs)
        before = await state(page)
        with pytest.raises(IllegalAction):
            await go(page, A("click", "e-deadbeef"), res.obs)
        assert await state(page) == before
        back = await go(page, A("back"), res.obs)   # history still intact: back is legal here
        assert back.obs.url == HOME
    env.with_page(HOME, body)


# ------------------------------------------------------------------ 3. StaleObservation


def test_stale_when_the_page_navigated_away(env):
    async def body(page):
        obs = await read(page)
        add = el(obs, "button", "Add to cart")
        await page.raw.goto(env.base + CART)
        await page.settle()
        before = await state(page)
        with pytest.raises(StaleObservation):
            await go(page, A("click", add.id), obs)
        assert await state(page) == before
    env.with_page(PROD, body)


def test_stale_when_the_page_changed_under_the_observation(env):
    async def body(page):
        obs = await read(page)
        cart_old = link_to(obs, CART, "Cart (0)")
        await page.raw.click("#add-to-cart")     # the page's own handler renames the "Cart (0)" link
        await page.raw.click("#drawer-close")    # (and opens the drawer over it: close that, so only the name differs)
        await page.settle()
        assert cart_link_name(await read(page)) != "Cart (0)"
        before = await state(page)
        with pytest.raises(StaleObservation):
            await go(page, A("click", cart_old.id), obs)
        assert await state(page) == before
    env.with_page(PROD, body)


def test_stale_applies_to_every_targeted_action_type(env):
    async def body(page):
        obs = await read(page)
        size, qty = el(obs, "select", "Size"), el(obs, "number", "Quantity")
        section = sec(obs, "Prices by option")
        await page.raw.goto(env.base + CART)
        await page.settle()
        before = await state(page)
        for a in (A("select_option", size.id, value="12 x 16 in"), A("set_quantity", qty.id, value=2),
                  A("scroll_to", section.id)):
            with pytest.raises(StaleObservation):
                await go(page, a, obs)
            assert await state(page) == before
    env.with_page(PROD, body)


def test_unknown_id_is_illegal_not_stale(env):
    async def body(page):
        obs = await read(page)
        with pytest.raises(IllegalAction):
            await go(page, A("click", "e-deadbeef"), obs)
    env.with_page(PROD, body)


# ------------------------------------------------------------------ 4. purchase_intent


def test_purchase_intent_is_false_without_a_store(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("click", el(obs, "button", "Add to cart").id), obs, store=None)
        assert res.info.purchase_intent is False
    env.with_page(PROD, body)


def test_purchase_intent_matches_facts_selectors_on_product_page(env):
    """Ground truth comes from evaluating the facts.json selectors in the page: add to cart and the option selects
    are True; quantity and plain links are False; the drawer's Checkout link is True once the drawer opens."""
    async def body(page):
        obs = await read(page)
        seen = {}
        res = None
        steps = [
            ("select", "Size", A("select_option", el(obs, "select", "Size").id, value="12 x 16 in")),
            ("select", "Material", A("select_option", el(obs, "select", "Material").id, value="Canvas")),
            ("number", "Quantity", A("set_quantity", el(obs, "number", "Quantity").id, value=2)),
        ]
        for role, name, action in steps:
            exp = await expected_intent(page, role, name)
            res = await go(page, action, obs)
            obs = res.obs
            assert res.info.purchase_intent is exp, (role, name)
            seen[(role, name)] = exp
        exp = await expected_intent(page, "button", "Add to cart")
        res = await go(page, A("click", el(obs, "button", "Add to cart").id), obs)
        assert res.info.purchase_intent is exp
        seen[("button", "Add to cart")] = exp
        obs = res.obs
        exp = await expected_intent(page, "link", "Checkout")
        res = await go(page, A("click", link_to(obs, CHECKOUT, "Checkout").id), obs)
        assert res.info.purchase_intent is exp
        seen[("link", "Checkout")] = exp
        # the facts file says these three kinds are purchase intent; quantity is not
        assert seen == {("select", "Size"): True, ("select", "Material"): True, ("number", "Quantity"): False,
                        ("button", "Add to cart"): True, ("link", "Checkout"): True}
    env.with_page(PROD, body)


def test_purchase_kind_names_the_facts_entry(env):
    """add to cart -> add_to_cart, an option select -> option, a checkout control -> checkout, a plain link -> None."""
    async def body(page):
        obs = await read(page)
        res = await go(page, A("select_option", el(obs, "select", "Size").id, value="12 x 16 in"), obs)
        assert (res.info.purchase_kind, res.info.purchase_intent) == ("option", True)
        res = await go(page, A("set_quantity", el(res.obs, "number", "Quantity").id, value=2), res.obs)
        assert (res.info.purchase_kind, res.info.purchase_intent) == (None, False)
        res = await go(page, A("click", el(res.obs, "button", "Add to cart").id), res.obs)
        assert (res.info.purchase_kind, res.info.purchase_intent) == ("add_to_cart", True)
        res = await go(page, A("click", link_to(res.obs, CHECKOUT, "Checkout").id), res.obs)
        assert res.info.purchase_kind == "checkout"
        assert (await go(page, A("read"), res.obs)).info.purchase_kind is None
    env.with_page(PROD, body)


def test_purchase_kind_none_for_plain_link_and_without_store(env):
    async def body(page):
        obs = await read(page)
        e = [e for e in obs.elements if e.role == "link" and e.in_view and e.href in ("/about.html", "/shipping.html")][0]
        res = await go(page, A("click", e.id), obs)
        assert res.info.purchase_kind is None
    env.with_page(PROD, body)

    async def body2(page):
        obs = await read(page)
        res = await go(page, A("click", el(obs, "button", "Add to cart").id), obs, store=None)
        assert res.info.purchase_kind is None
    env.with_page(PROD, body2)


@pytest.mark.parametrize("path", [HOME, WALL, PROD, CART, CHECKOUT])
def test_purchase_intent_false_for_plain_links(env, path):
    """Links that no facts selector matches on that page (nav, breadcrumbs, 'Cart (n)') are not purchase intent."""
    async def body(page):
        obs = await read(page)
        wanted = [e for e in obs.elements if e.role == "link" and e.in_view and e.href in ("/about.html", "/shipping.html")]
        assert wanted
        e = wanted[0]
        assert await expected_intent(page, e.role, e.name) is False
        res = await go(page, A("click", e.id), obs)
        assert res.info.purchase_intent is False
    env.with_page(path, body)


def test_purchase_intent_proceed_to_checkout_on_cart_page(env):
    async def body(page):
        obs = await read(page)
        res = await go(page, A("click", el(obs, "button", "Add to cart").id), obs)
        res = await go(page, A("click", link_to(res.obs, CART, "View cart").id), res.obs)
        assert res.obs.url == CART
        proceed = link_to(res.obs, CHECKOUT, "Proceed to checkout")
        assert await expected_intent(page, "link", "Proceed to checkout") is True
        res = await go(page, A("click", proceed.id), res.obs)
        assert res.info.purchase_intent is True and res.obs.url == CHECKOUT
    env.with_page(PROD, body)


# ------------------------------------------------------------------ 5. layout-mode legality and schema


def test_layout_legality_only_in_view_elements(env):
    async def body(page):
        obs = await read(page)
        add = el(obs, "button", "Add to cart")
        footer = first_below_fold(obs, "link")
        validate(A("click", add.id), obs, can_go_back=False)
        with pytest.raises(IllegalAction):
            validate(A("click", footer.id), obs, can_go_back=False)
        la = schema_check_strings(legal_actions(obs, can_go_back=False))
        assert add.id in la and footer.id not in la
    env.with_page(PROD, body)


def test_layout_scroll_to_legal_only_for_sections_not_in_view(env):
    async def body(page):
        obs = await read(page)
        for s in obs.sections:
            if s.in_view:
                with pytest.raises(IllegalAction):
                    validate(A("scroll_to", s.id), obs, can_go_back=False)
            else:
                validate(A("scroll_to", s.id), obs, can_go_back=False)
        sch = action_schema(obs, can_go_back=False)
        for s in obs.sections:
            assert schema_check.accepts({"type": "scroll_to", "target": s.id}, sch) is (not s.in_view)
    env.with_page(PROD, body)


def test_static_mode_of_the_same_live_page_allows_everything_in_view(env):
    async def body(page):
        live = await read(page)
        static = read_html(await page.snapshot(), url=PROD)
        footer_static = next(e for e in static.elements if e.id == first_below_fold(live, "link").id)
        validate(A("click", footer_static.id), static, can_go_back=False)
        for s in static.sections:
            validate(A("scroll_to", s.id), static, can_go_back=False)   # static mode: every section (decision 0018)
    env.with_page(PROD, body)


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("path,scroll", [(PROD, 0), (PROD, 100000), (PLAY, 0), (PLAY, 2400), (PLAY, 100000),
                                          (HOME, 0), (CART, 0)])
def test_schema_agrees_with_validate_in_layout_mode(env, path, scroll, back):
    async def body(page):
        if scroll:
            await page.evaluate("(y) => window.scrollTo(0, y)", scroll)
        obs = await read(page)
        problems = schema_check.schema_vs_validate_problems(obs, back)
        assert not problems, problems[:5]
    env.with_page(path, body)


def test_schema_rejects_each_illegal_example_in_layout_mode(env):
    async def body(page):
        obs = await read(page)
        sch = action_schema(obs, can_go_back=False)
        ok = [A("read"), A("leave"), A("click", el(obs, "button", "Enabled action").id),
              A("select_option", el(obs, "select", "Colour").id, value="Green"),
              A("set_quantity", el(obs, "number", "Amount").id, value=4),
              A("search", el(obs, "textbox", "Search the store").id, text="lamp"),
              A("scroll_to", sec(obs, "Far below").id)]
        bad = [A("click", "e-deadbeef"), A("click", el(obs, "button", "Far button").id),
               A("click", el(obs, "button", "Disabled action").id), A("click", el(obs, "link", "Away link").id),
               A("select_option", el(obs, "select", "Colour").id, value="Red"),
               A("select_option", el(obs, "select", "Colour").id, value="Mauve"),
               A("select_option", el(obs, "select", "Far select").id, value="B"),
               A("set_quantity", el(obs, "number", "Amount").id, value=0),
               A("set_quantity", el(obs, "number", "Amount").id, value=1000),
               A("scroll_to", sec(obs, "Middle").id), A("back")]
        for a in ok:
            assert schema_check.accepts(a.to_dict(), sch), a
        for a in bad:
            assert not schema_check.accepts(a.to_dict(), sch), a
    env.with_page(PLAY, body)


def schema_check_strings(x):
    """All strings reachable in a LegalActions-like value (its exact shape is not specified, only its content)."""
    out = set()
    if isinstance(x, str):
        out.add(x)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            out |= schema_check_strings(getattr(x, f.name))
    elif isinstance(x, dict):
        for k, v in x.items():
            out |= schema_check_strings(k) | schema_check_strings(v)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            out |= schema_check_strings(v)
    elif hasattr(x, "__dict__"):
        out |= schema_check_strings(vars(x))
    return out


# ------------------------------------------------------------------ 6. determinism


def _checkout_link(o):
    return link_to(o, CHECKOUT, "Checkout")


SCRIPTS = {
    "cart_script": (PROD, [
        lambda o: A("select_option", el(o, "select", "Size").id, value="12 x 16 in"),
        lambda o: A("select_option", el(o, "select", "Material").id, value="Canvas"),
        lambda o: A("set_quantity", el(o, "number", "Quantity").id, value=2),
        lambda o: A("click", el(o, "button", "Add to cart").id),
        lambda o: A("read"),
        lambda o: A("click", _checkout_link(o).id),
    ]),
    "browse_script": (HOME, [
        lambda o: A("click", link_to(o, WALL, "Shop wall art").id),
        lambda o: A("click", link_to(o, PROD).id),
        lambda o: A("scroll_to", sec(o, "Prices by option").id),
        lambda o: A("back"),   # back to the wall-art collection (scroll_to adds no history entry)
        lambda o: A("read"),
        lambda o: A("click", link_to(o, PROD).id),   # into the product again (the collection has no Reviews section)
    ]),
}


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_same_script_twice_gives_identical_observations(env, script):
    path, steps = SCRIPTS[script]
    assert len(steps) == 6

    async def run_once(page):
        obs = await read(page)
        trace = [(obs.text, obs.obs_hash)]
        for build in steps:
            res = await go(page, build(obs), obs)
            obs = res.obs
            trace.append((obs.text, obs.obs_hash))
        return trace

    first = env.with_page(path, run_once)
    second = env.with_page(path, run_once)
    assert len(first) == 7 and first == second
    assert len({h for _, h in first}) > 3   # the script really changes what the shopper sees


def test_same_action_from_same_state_gives_same_result_info(env):
    async def once(page):
        obs = await read(page)
        res = await go(page, A("select_option", el(obs, "select", "Size").id, value="18 x 24 in"), obs)
        i = res.info
        return (res.obs.text, res.done, i.action, i.navigated, i.purchase_intent, i.target_role, i.target_name, i.error)
    assert env.with_page(PROD, once) == env.with_page(PROD, once)


# ------------------------------------------------------------------ 7. full funnel


def test_full_funnel_home_to_checkout_stub(env):
    async def body(page):
        trace = []

        async def step(obs, action, role=None, name=None):
            exp = await expected_intent(page, role, name) if role else False
            res = await go(page, action, obs)
            assert res.info.purchase_intent is exp, (action, res.info)
            assert res.done is False and res.info.error is None
            trace.append((res.info.target_role, res.info.target_name, res.info.purchase_intent))
            return res.obs

        obs = await read(page)
        assert obs.url == HOME
        # home -> collection
        obs = await step(obs, A("click", link_to(obs, WALL, "Shop wall art").id), "link", "Shop wall art")
        assert obs.url == WALL
        # collection -> product
        obs = await step(obs, A("click", link_to(obs, PROD, "Dune Gradient Art Print").id), "link", "Dune Gradient Art Print")
        assert obs.url == PROD and cart_link_name(obs) == "Cart (0)"
        # choose options
        obs = await step(obs, A("select_option", el(obs, "select", "Size").id, value="12 x 16 in"), "select", "Size")
        obs = await step(obs, A("select_option", el(obs, "select", "Material").id, value="Canvas"), "select", "Material")
        obs = await step(obs, A("set_quantity", el(obs, "number", "Quantity").id, value=2), "number", "Quantity")
        assert price_for(Size="12 x 16 in", Material="Canvas") in sec(obs, "Dune Gradient Art Print").text
        # add to cart
        obs = await step(obs, A("click", el(obs, "button", "Add to cart").id), "button", "Add to cart")
        assert drawer_qty(obs) == 2             # the drawer is open over the header's cart link
        # cart
        obs = await step(obs, A("click", link_to(obs, CART, "View cart").id), "link", "View cart")
        assert obs.url == CART and cart_link_name(obs) == "Cart (2)"
        assert "Your cart is empty" not in obs.text
        # checkout stub
        obs = await step(obs, A("click", link_to(obs, CHECKOUT, "Proceed to checkout").id), "link", "Proceed to checkout")
        assert obs.url == CHECKOUT and obs.title.startswith("Checkout")
        assert cart_link_name(obs) == "Cart (2)"
        assert "No payment is taken" in obs.text and "demo store" in obs.text
        assert page.blocked_requests == []
        intents = [(r, n) for r, n, p in trace if p]
        assert intents == [("select", "Size"), ("select", "Material"), ("button", "Add to cart"),
                           ("link", "Proceed to checkout")]
        # and the session can end
        res = await go(page, A("leave"), obs)
        assert res.done is True and res.obs.url == CHECKOUT
    env.with_page(HOME, body)


# ------------------------------------------------------------------ covered targets (Test 2 rehearsal, finding 1)

COVERED = "/fx/covered.html"


def test_a_control_under_the_open_cart_drawer_is_not_a_legal_target(env):
    """After Add to cart the drawer's backdrop covers the page. The header's cart link is then neither listed nor
    legal, and an observation from before the drawer opened is stale for it (nothing is touched, nothing waits)."""
    async def body(page):
        before = await read(page)
        add = el(before, "button", "Add to cart")
        obs = (await go(page, A("click", add.id), before)).obs
        legal = legal_actions(obs, can_go_back=False)
        names = {e.name for e in obs.elements}
        assert names == {"Close", "View cart", "Checkout"} and not any(n.startswith("Cart (") for n in names)
        assert set(legal.click) == {e.id for e in obs.elements}
        was = await state(page)
        t = asyncio.get_running_loop().time()
        with pytest.raises(StaleObservation):
            await go(page, A("click", add.id), before)             # covered now: the id no longer resolves
        assert asyncio.get_running_loop().time() - t < 1.0 and await state(page) == was
        # the drawer's own controls work, and closing it gives the page back
        obs = (await go(page, A("click", el(obs, "button", "Close").id), obs)).obs
        assert "Add to cart" in {e.name for e in obs.elements} and cart_link_name(obs) == "Cart (1)"
    env.with_page(PROD, body)


def test_a_blocked_click_fails_fast_with_a_distinct_error_and_clicks_nothing(env):
    """A link the reader lists (it is under a fixed bar, which scrolling normally clears) but that cannot be brought
    clear: the click is not attempted, the step reports ``BLOCKED`` in well under the 5 s action timeout, and the
    page does not navigate."""
    async def body(page):
        obs = await read(page)
        stuck = el(obs, "link", "Stuck under the bar")
        t = asyncio.get_running_loop().time()
        r = await go(page, A("click", stuck.id), obs, store=None)
        took = asyncio.get_running_loop().time() - t
        assert r.info.error and r.info.error.startswith(T.BLOCKED) and "<header>" in r.info.error
        assert took < 1.0, f"{took:.2f}s"
        assert not r.info.navigated and urlsplit(page.raw.url).path == COVERED and not r.done
        assert "Timeout" not in r.info.error
    env.with_page(COVERED, body)


def test_a_click_under_a_sticky_bar_that_scrolling_clears_still_works(env):
    async def body(page):
        await page.evaluate("""() => { const a = [...document.querySelectorAll('a')].find(x => x.textContent === 'Lower link');
                                      window.scrollTo(0, a.getBoundingClientRect().top + window.scrollY - 20); }""")
        obs = await read(page)
        low = el(obs, "link", "Lower link")
        hit = await page.evaluate("""() => { const a = [...document.querySelectorAll('a')].find(x => x.textContent === 'Lower link');
                                            const r = a.getBoundingClientRect();
                                            return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2).localName; }""")
        assert hit == "header"                                      # it IS under the bar right now
        r = await go(page, A("click", low.id), obs, store=None)
        assert r.info.error is None and r.info.navigated and urlsplit(page.raw.url).path == "/fx/other.html"
    env.with_page(COVERED, body)
