"""section_in_focus on real layout observations of the mock store (2.4). Drives a browser: slow."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

from ecosim.simulation.episode_logger import section_in_focus  # noqa: E402
from ecosim.world.page_reader import read, read_html  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tt", Path(__file__).resolve().parents[1] / "world" / "test_transitions.py")
_tt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tt)


@pytest.fixture(scope="module")
def env():
    e = _tt._Env()
    yield e
    e.close()


def heading_of(obs, sid):
    return next(s.heading for s in obs.sections if s.id == sid)


def test_home_product_cart_at_scroll_0(env):
    out = {}
    for path in ("/index.html", "/products/dune-gradient-print.html", "/cart.html"):
        async def body(page, path=path):
            o = await read(page)
            sid = section_in_focus(o)
            out[path] = (heading_of(o, sid), o.viewport.scroll_y)
        env.with_page(path, body)
    assert out["/index.html"] == ("Quiet colour for the rooms you live in", 0)   # the hero, not the header
    assert out["/products/dune-gradient-print.html"] == ("Dune Gradient Art Print", 0)
    assert out["/cart.html"] == ("Your cart", 0)


def test_after_scrolling_to_reviews(env):
    async def body(page):
        o = await read(page)
        reviews = next(s for s in o.sections if s.heading == "Reviews")
        await page.evaluate(f"() => window.scrollTo(0, {reviews.y_top})")
        o = await read(page)
        assert heading_of(o, section_in_focus(o)) == "Reviews"
    env.with_page("/products/dune-gradient-print.html", body)


def test_static_mode_is_none(env):
    html = (_tt.STORE.root / "index.html").read_text()
    assert section_in_focus(read_html(html, url="/index.html")) is None
