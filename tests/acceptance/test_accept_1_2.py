"""Acceptance tests for micro-phase 1.2 Browser harness (ecosim/world/browser.py).

Complements tests/world/test_browser.py (which already covers: same fixture page twice, across processes,
env values on a fixture, network lockdown, redirects/workers/webrtc, 50 contexts, bare-loopback rejection).
This file adds: real mock-store pages, context isolation, seed semantics, per-page block lists, computed
animation/transition state, environment via the real APIs, lifecycle.
"""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytestmark = pytest.mark.slow  # every test drives the browser; kept out of the quick suite

pytest.importorskip("playwright")
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.store import load_store, serve  # noqa: E402


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(scope="module")
def store_url():
    with serve(load_store("tamsin-hollow")) as url:
        yield url.rstrip("/")


@pytest.fixture(scope="module")
def hostport(store_url):
    return store_url.split("//", 1)[1]


class _Counting(BaseHTTPRequestHandler):
    hits: list = []

    def do_GET(self):
        self.hits.append(self.path)
        self.send_error(404)

    def log_message(self, *a):
        pass


@pytest.fixture
def offlist():
    hits: list = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (_Counting,), {"hits": hits}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", hits
    srv.shutdown()


def test_tamsin_hollow_pages_snapshot_identically(store_url, hostport):
    """1.2 done-when: the same page loaded twice gives an identical DOM snapshot (real mock-store pages)."""
    paths = ["/", "/cart.html", "/checkout.html", "/shipping.html"]

    async def go():
        out = {}
        async with Browser(allow_hosts=[hostport]) as b:
            for path in paths:
                snaps = []
                for _ in range(2):
                    async with await b.open_page(store_url + path) as p:
                        snaps.append(await p.snapshot())
                out[path] = snaps
        return out

    for path, (a, b) in run(go()).items():
        assert a == b, path
        assert a.startswith("<!DOCTYPE") and "</html>" in a, path


def test_tamsin_hollow_product_page_snapshots_identically(store_url, hostport):
    """1.2 done-when: identical snapshot for a product page, loaded concurrently in two contexts."""
    facts = load_store("tamsin-hollow").facts
    url = store_url + facts["products"][0]["url"]

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            pages = await asyncio.gather(b.open_page(url), b.open_page(url))
            snaps = [await p.snapshot() for p in pages]
            blocked = [p.blocked_requests for p in pages]
            return snaps, blocked

    (a, b), blocked = run(go())
    assert a == b
    assert blocked == [[], []]  # the mock store never reaches off-list hosts


def test_contexts_are_isolated(store_url, hostport):
    """1.2 deliverable: one browser, many contexts; storage and cookies do not leak between contexts."""

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            p1 = await b.open_page(store_url + "/")
            await p1.evaluate("() => { localStorage.setItem('k', 'v'); document.cookie = 'c=1'; sessionStorage.setItem('s','1'); }")
            p2 = await b.open_page(store_url + "/")
            seen2 = await p2.evaluate("() => [localStorage.getItem('k'), document.cookie, sessionStorage.getItem('s')]")
            seen1 = await p1.evaluate("() => [localStorage.getItem('k'), document.cookie]")
            return seen1, seen2

    seen1, seen2 = run(go())
    assert seen1 == ["v", "c=1"]
    assert seen2 == [None, "", None]


def test_seed_semantics(store_url, hostport):
    """1.2 determinism guarantee: same seed gives the same random sequence in every context; a different seed differs."""
    js = "() => [Math.random(), Math.random(), crypto.randomUUID(), Array.from(crypto.getRandomValues(new Uint8Array(4)))]"

    async def sample(seed):
        async with Browser(allow_hosts=[hostport], seed=seed) as b:
            out = []
            for _ in range(2):
                async with await b.open_page(store_url + "/") as p:
                    out.append(await p.evaluate(js))
            return out

    a1, a2 = run(sample(7))
    (b1, _) = run(sample(8))
    assert a1 == a2
    assert a1 != b1
    assert all(0 <= x < 1 for x in a1[:2]) and a1[0] != a1[1]


def test_fixed_time_is_configurable_and_constant(store_url, hostport):
    """1.2 determinism guarantee: Date is pinned to fixed_time (default and custom)."""
    js = "() => [Date.now(), new Date().toISOString()]"

    async def go(**kw):
        async with Browser(allow_hosts=[hostport], **kw) as b:
            async with await b.open_page(store_url + "/") as p:
                first = await p.evaluate(js)
                await asyncio.sleep(0.3)
                return first, await p.evaluate(js)

    d1, d2 = run(go())
    assert d1 == d2 and d1[1] == "2026-01-01T00:00:00.000Z"
    c1, c2 = run(go(fixed_time="2030-06-15T12:00:00Z"))
    assert c1 == c2 and c1[1] == "2030-06-15T12:00:00.000Z"


def test_environment_via_real_apis(store_url, hostport):
    """1.2 deliverable: fixed viewport, locale, timezone, scale factor, colour scheme, no touch."""

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            async with await b.open_page(store_url + "/") as p:
                return await p.evaluate("""() => ({
                  vw: innerWidth, vh: innerHeight, sw: screen.width, sh: screen.height, dpr: devicePixelRatio,
                  lang: navigator.language, langs: navigator.languages,
                  tz: Intl.DateTimeFormat().resolvedOptions().timeZone, off: new Date().getTimezoneOffset(),
                  dark: matchMedia('(prefers-color-scheme: dark)').matches,
                  light: matchMedia('(prefers-color-scheme: light)').matches,
                  touch: navigator.maxTouchPoints, sw_api: navigator.serviceWorker ? 'present' : 'absent',
                })""")

    e = run(go())
    assert (e["vw"], e["vh"], e["sw"], e["sh"], e["dpr"]) == (1280, 800, 1280, 800, 1)
    assert e["lang"] == "en-US" and e["langs"][0] == "en-US"
    assert e["tz"] == "UTC" and e["off"] == 0
    assert e["light"] and not e["dark"]
    assert e["touch"] == 0


def test_animations_and_transitions_zeroed_on_real_page(store_url, hostport):
    """1.2 deliverable: animations disabled. An element animated/transitioned by page CSS computes to none/0s."""

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            async with await b.open_page(store_url + "/") as p:
                return await p.evaluate("""() => {
                  const s = document.createElement('style');
                  s.textContent = '.t{animation: x 2s infinite; transition: all 3s; scroll-behavior: smooth}@keyframes x{to{opacity:0}}';
                  document.head.appendChild(s);
                  const d = document.createElement('div'); d.className = 't'; document.body.appendChild(d);
                  const c = getComputedStyle(d);
                  return [c.animationName, c.transitionDuration, c.scrollBehavior,
                          !!document.querySelector('style[data-ecosim="no-motion"]')];
                }""")

    name, dur, scroll, has_style = run(go())
    assert name == "none"
    assert float(dur.rstrip("s")) == 0
    assert scroll == "auto"
    assert has_style


def test_offlist_host_blocked_recorded_per_page(store_url, hostport, offlist):
    """1.2 deliverable: network blocked except the store; each blocked URL is recorded on its own page only."""
    off, hits = offlist

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            p1 = await b.open_page(store_url + "/")
            p2 = await b.open_page(store_url + "/")
            res = await p1.evaluate(
                "async (u) => { try { await fetch(u, {mode:'no-cors'}); return 'ok' } catch (e) { return 'err' } }",
                off + "/leak",
            )
            res_ok = await p1.evaluate("async (u) => (await fetch(u)).status", store_url + "/cart.html")
            return res, res_ok, list(p1.blocked_requests), list(p2.blocked_requests)

    res, res_ok, b1, b2 = run(go())
    assert res == "err" and res_ok == 200
    assert b1 == [off + "/leak"]
    assert b2 == []
    assert hits == []


def test_same_host_other_port_is_blocked(store_url, hostport, offlist):
    """1.2 contract: allow_hosts 'host:port' allows only that port (loopback sibling port stays blocked)."""
    off, hits = offlist
    assert off.split(":")[-1] != hostport.split(":")[-1]

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            async with await b.open_page(store_url + "/") as p:
                r = await p.evaluate(
                    "async (u) => { try { await fetch(u, {mode:'no-cors'}); return 'ok' } catch (e) { return 'err' } }",
                    off + "/x",
                )
                return r, list(p.blocked_requests)

    r, blocked = run(go())
    assert r == "err" and blocked == [off + "/x"] and hits == []


def test_data_blob_urls_allowed(store_url, hostport):
    """1.2 contract: data: and blob: requests pass and are not recorded as blocked."""

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            async with await b.open_page(store_url + "/") as p:
                r = await p.evaluate("""async () => {
                  const a = await (await fetch('data:text/plain,hello')).text();
                  const b = await (await fetch(URL.createObjectURL(new Blob(['blob!'])))).text();
                  return [a, b];
                }""")
                return r, list(p.blocked_requests)

    r, blocked = run(go())
    assert r == ["hello", "blob!"] and blocked == []


def test_page_handle_lifecycle(store_url, hostport):
    """1.2 contract: PageHandle.url/raw exposed; close() is idempotent and unregisters; open_page needs `async with`."""

    async def go():
        async with Browser(allow_hosts=[hostport]) as b:
            p = await b.open_page(store_url + "/about.html")
            assert p.url == store_url + "/about.html"
            assert p.raw.url.endswith("/about.html")
            assert len(b._handles) == 1
            await p.close()
            await p.close()
            assert len(b._handles) == 0
        with pytest.raises(AssertionError):
            await Browser(allow_hosts=[hostport]).open_page(store_url + "/")

    run(go())


def test_allow_hosts_validation():
    """1.2 contract: bare non-loopback host allowed, malformed entry rejected."""
    Browser(allow_hosts=["example.com"])
    Browser(allow_hosts=["example.com:8443", "127.0.0.1:8000"])
    with pytest.raises(ValueError):
        Browser(allow_hosts=[""])
