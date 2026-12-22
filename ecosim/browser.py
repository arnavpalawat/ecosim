"""Deterministic, network-locked headless browsing for simulated shoppers (micro-phase 1.2).

Contract (what the page reader, 1.3, may rely on)
-------------------------------------------------
    async with Browser(allow_hosts=["127.0.0.1:8000"]) as browser:   # one Chromium process
        page = await browser.open_page("http://127.0.0.1:8000/")     # one isolated context per page
        html = await page.snapshot()          # serialized DOM, identical across loads
        value = await page.evaluate("() => document.title")
        page.blocked_requests                 # list[str]: every URL we refused to send
        page.raw                              # the Playwright async Page, for 1.3/1.4
        await page.close()                    # optional: leaving the `async with` closes everything

* ``Browser(allow_hosts=None, *, seed=0, fixed_time=..., settle_timeout=10.0, headless=True)``
  ``allow_hosts`` are ``"host"`` or ``"host:port"`` strings (a bare host allows any port; scheme default ports
  are normalised, so ``example.com`` and ``example.com:443`` both match https://example.com/). When ``None``,
  each page allows only the host:port of the URL passed to ``open_page`` (the local store server).
* ``await Browser.open_page(url) -> PageHandle``: new context, navigate, wait until settled. Raises
  ``playwright.async_api.TimeoutError`` if the page does not settle in ``settle_timeout`` seconds.
* ``PageHandle``: ``url``, ``blocked_requests``, ``raw``, ``await snapshot()``, ``await evaluate(js, arg=None)``,
  ``await settle(timeout=None)``, ``await close()``. Also an async context manager.

Environment, identical for every page
-------------------------------------
Viewport 1280x800, scale factor 1, locale en-US, timezone UTC, light colour scheme, ``reduced_motion="reduce"``,
service workers blocked, permissions none, downloads off, and a CSS rule that zeroes every animation and
transition (and disables smooth scrolling and the caret).

Network lockdown (a safety requirement: a simulated shopper must never reach a real business)
---------------------------------------------------------------------------------------------
Defence in depth. (1) A context-level route aborts every http(s) request whose host is not allow-listed and
records its URL in ``blocked_requests`` (it does not see redirect targets, workers or fetchLater). (2) WebSockets
are intercepted with ``route_web_socket`` and refused. (3) The network stack itself: every context uses a dead
proxy (``http://127.0.0.1:1``) whose bypass list is exactly the allowed host:port entries, with loopback bypass
removed by Playwright, so anything else (redirects to off-list hosts, IP literals, SharedWorker/worker sockets,
other loopback ports) fails to connect. Hostnames other than the allow-list and localhost also fail to resolve.
(4) The init script removes ``RTCPeerConnection``, ``fetchLater`` and ``SharedWorker``, and Chromium runs with
``disable_non_proxied_udp`` WebRTC policy. Loopback allow entries must be ``host:port`` (a bare ``127.0.0.1`` is
rejected with ValueError so one port can't open every local port). ``data:``, ``blob:`` and ``about:`` pass.
Layers 3 and 4 block silently: blocked_requests only lists what layers 1 and 2 saw.

Determinism guarantees
----------------------
Per document load, before any page script runs: ``Math.random`` and ``crypto.getRandomValues/randomUUID`` are
replaced by a PRNG seeded with ``seed`` (so every load, in every context, sees the same sequence); ``Date`` is
pinned with Playwright's ``clock.set_fixed_time(fixed_time)`` (``Date.now()`` and ``new Date()`` are constant);
animations are off. "Settled" means: load event, network idle among allowed requests, ``document.fonts.ready``,
and two animation frames.

Remaining nondeterminism (not removed)
--------------------------------------
* ``performance.now()`` and timer ordering between concurrent async page tasks (``setTimeout`` still really
  waits), so scripts that render based on elapsed time or on a race between two fetches can differ.
* Server responses that vary (the server's own timestamps, ETags, sessions); allowed fetches are not mocked.
* Layout depends on the machine's installed fonts and Chromium build; stable on one machine, not across them.
* Pages whose scripts keep mutating the DOM after settle (carousels on timers, lazy loading on scroll).
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlsplit

from playwright.async_api import (
    Browser as _PwBrowser,
    BrowserContext,
    Page,
    Playwright,
    Route,
    WebSocketRoute,
    async_playwright,
)

VIEWPORT = {"width": 1280, "height": 800}
LOCALE = "en-US"
TIMEZONE = "UTC"
DEFAULT_SEED = 0
DEFAULT_FIXED_TIME = "2026-01-01T00:00:00Z"
DEFAULT_SETTLE_TIMEOUT = 10.0
DEAD_PROXY = "http://127.0.0.1:1"

_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}
_LOCAL_SCHEMES = ("data", "blob", "about")

_SEED_SCRIPT = """
(() => {
  let s = (%(seed)d >>> 0) || 0x9E3779B9;
  const next = () => {            // mulberry32
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (const k of ["RTCPeerConnection", "webkitRTCPeerConnection", "fetchLater", "SharedWorker"]) {
    try { Object.defineProperty(self, k, { value: undefined, configurable: false, writable: false }); } catch (e) {}
  }
  Math.random = next;
  try {
    const c = self.crypto;
    c.getRandomValues = (arr) => {
      const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
      for (let i = 0; i < u8.length; i++) u8[i] = (next() * 256) | 0;
      return arr;
    };
    c.randomUUID = () => {
      const h = [];
      for (let i = 0; i < 16; i++) h.push(((next() * 256) | 0).toString(16).padStart(2, "0"));
      h[6] = "4" + h[6][1]; h[8] = "89ab"[(next() * 4) | 0] + h[8][1];
      const x = h.join("");
      return `${x.slice(0,8)}-${x.slice(8,12)}-${x.slice(12,16)}-${x.slice(16,20)}-${x.slice(20)}`;
    };
  } catch (e) {}
})();
"""

_STYLE_SCRIPT = """
(() => {
  const css = "*,*::before,*::after{animation:none!important;transition:none!important;" +
              "scroll-behavior:auto!important;caret-color:transparent!important}";
  const add = () => {
    const el = document.createElement("style");
    el.setAttribute("data-ecosim", "no-motion");
    el.textContent = css;
    (document.head || document.documentElement).appendChild(el);
  };
  if (document.documentElement) add();
  else new MutationObserver((_, obs) => { if (document.documentElement) { obs.disconnect(); add(); } })
    .observe(document, { childList: true });
})();
"""


def _norm_host(scheme: str, hostname: str | None, port: int | None) -> tuple[str, int | None]:
    return (hostname or "").lower(), port if port is not None else _DEFAULT_PORTS.get(scheme)


def _is_loopback(host: str) -> bool:
    return host == "localhost" or host.startswith("127.") or host in ("::1", "[::1]", "0.0.0.0")


def _bypass_list(allowed: set[tuple[str, int | None]]) -> str:
    """Proxy bypass list: exactly the allowed hosts (host:port when a port is known)."""
    return ",".join(sorted(f"[{h}]:{p}" if ":" in h and p else f"{h}:{p}" if p else h for h, p in allowed))


def _parse_allow(entry: str) -> tuple[str, int | None]:
    """'host' -> (host, None) meaning any port; 'host:port' -> (host, port)."""
    parts = urlsplit("//" + entry.strip())
    if not parts.hostname:
        raise ValueError(f"bad allow_hosts entry: {entry!r}")
    host = parts.hostname.lower()
    if parts.port is None and _is_loopback(host):
        raise ValueError(f"loopback allow_hosts entry needs an explicit port (host:port): {entry!r}")
    return host, parts.port


class PageHandle:
    """One page in its own browser context. Created by ``Browser.open_page``."""

    def __init__(self, context: BrowserContext, page: Page, allowed: set[tuple[str, int | None]], settle_timeout: float, on_close=None):
        self._on_close = on_close
        self.raw = page
        self.blocked_requests: list[str] = []
        self.url = ""
        self._context = context
        self._allowed = allowed
        self._settle_timeout = settle_timeout
        self._closed = False

    def _is_allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme in _LOCAL_SCHEMES:
            return True
        host, port = _norm_host(parts.scheme, parts.hostname, parts.port)
        return any(h == host and (p is None or p == port) for h, p in self._allowed)

    async def _on_route(self, route: Route) -> None:
        url = route.request.url
        if self._is_allowed(url):
            await route.continue_()
        else:
            self.blocked_requests.append(url)
            await route.abort("blockedbyclient")

    async def _on_ws(self, ws: WebSocketRoute) -> None:
        if self._is_allowed(ws.url):
            ws.connect_to_server()
        else:
            self.blocked_requests.append(ws.url)
            await ws.close(code=1008, reason="blocked")

    async def settle(self, timeout: float | None = None) -> None:
        """Wait for load, network idle (allowed requests only), fonts, two frames."""
        ms = (self._settle_timeout if timeout is None else timeout) * 1000
        await self.raw.wait_for_load_state("load", timeout=ms)
        await self.raw.wait_for_load_state("networkidle", timeout=ms)
        await asyncio.wait_for(
            self.raw.evaluate(
                "async () => { await document.fonts.ready;"
                " await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); }"
            ),
            timeout=ms / 1000,
        )

    async def snapshot(self) -> str:
        """Serialized DOM (``<!DOCTYPE>`` + ``documentElement.outerHTML``)."""
        return await self.raw.evaluate(
            "() => (document.doctype ? new XMLSerializer().serializeToString(document.doctype) : '')"
            " + document.documentElement.outerHTML"
        )

    async def evaluate(self, js: str, arg: Any = None) -> Any:
        return await self.raw.evaluate(js, arg)

    async def close(self) -> None:
        if not self._closed:
            await self._context.close()
            self._closed = True
            if self._on_close:
                self._on_close(self)

    async def __aenter__(self) -> "PageHandle":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


class Browser:
    """One Chromium process; each ``open_page`` gets its own isolated context."""

    def __init__(
        self,
        allow_hosts: list[str] | None = None,
        *,
        seed: int = DEFAULT_SEED,
        fixed_time: str = DEFAULT_FIXED_TIME,
        settle_timeout: float = DEFAULT_SETTLE_TIMEOUT,
        headless: bool = True,
    ):
        self._allow = None if allow_hosts is None else [_parse_allow(h) for h in allow_hosts]
        self._seed = seed
        self._fixed_time = fixed_time
        self._settle_timeout = settle_timeout
        self._headless = headless
        self._pw: Playwright | None = None
        self._browser: _PwBrowser | None = None
        self._handles: set[PageHandle] = set()

    async def __aenter__(self) -> "Browser":
        self._pw = await async_playwright().start()
        try:
            # Layer 3a: every name except the allow-list (and localhost) fails to resolve.
            hosts = ["localhost", "127.0.0.1", "[::1]"] + [h for h, _ in (self._allow or [])]
            rules = "MAP * ~NOTFOUND, " + ", ".join(f"EXCLUDE {h}" for h in dict.fromkeys(hosts))
            # Layer 3b: a dead proxy is set per context (see open_page); the allow-list is its bypass list,
            # so every other host:port (IP literals, loopback ports, workers, redirects) hits a dead end.
            self._browser = await self._pw.chromium.launch(
                headless=self._headless,
                proxy={"server": "per-context"},
                args=[
                    f"--host-resolver-rules={rules}",
                    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                    "--webrtc-ip-handling-policy=disable_non_proxied_udp",
                ],
            )
        except BaseException:
            await self._pw.stop()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        for h in list(self._handles):
            try:
                await h.close()
            except Exception:
                pass
        try:
            if self._browser:
                await self._browser.close()
        finally:
            if self._pw:
                await self._pw.stop()

    async def open_page(self, url: str) -> PageHandle:
        assert self._browser is not None, "use 'async with Browser(...)'"
        parts = urlsplit(url)
        if self._allow is None:
            allowed = {_norm_host(parts.scheme, parts.hostname, parts.port)}
        else:
            allowed = set(self._allow)
        context = await self._browser.new_context(
            viewport=dict(VIEWPORT),
            screen=dict(VIEWPORT),
            proxy={"server": DEAD_PROXY, "bypass": _bypass_list(allowed)},
            device_scale_factor=1,
            locale=LOCALE,
            timezone_id=TIMEZONE,
            color_scheme="light",
            reduced_motion="reduce",
            service_workers="block",
            accept_downloads=False,
            has_touch=False,
            is_mobile=False,
        )
        try:
            page = await context.new_page()
            handle = PageHandle(context, page, allowed, self._settle_timeout, self._handles.discard)
            self._handles.add(handle)
            handle.url = url
            await context.route("**/*", handle._on_route)
            await context.route_web_socket("**/*", handle._on_ws)
            await context.add_init_script(_SEED_SCRIPT % {"seed": self._seed})
            await context.add_init_script(_STYLE_SCRIPT)
            await page.clock.set_fixed_time(self._fixed_time)
            await page.goto(url, wait_until="load", timeout=self._settle_timeout * 1000)
            await handle.settle()
            return handle
        except BaseException:
            await context.close()
            raise
