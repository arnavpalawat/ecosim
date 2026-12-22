"""Tests for ecosim.world.browser (micro-phase 1.2). Needs Playwright + Chromium from the shared venv."""

import asyncio
import os
import subprocess
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from ecosim.world.browser import Browser  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "browser"


class _Static(BaseHTTPRequestHandler):
    outside = ("", 0)

    def do_GET(self):
        if self.path.split("?")[0] in ("/r301", "/r302"):
            host, port = self.outside
            self.send_response(int(self.path[2:5]))
            self.send_header("Location", f"http://{host}:{port}/redirected")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        name = self.path.split("?")[0].lstrip("/") or "simple.html"
        f = FIXTURES / name
        if not f.is_file():
            self.send_error(404)
            return
        body = f.read_bytes()
        if name.endswith(".html"):
            host, port = self.outside
            body = body.replace(b"WSOUTSIDE", f"ws://{host}:{port}/ws".encode())
            body = body.replace(b"OUTSIDE", f"http://{host}:{port}".encode())
        self.send_response(200)
        self.send_header("Content-Type", "text/html" if name.endswith(".html") else "image/gif")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _Counting(BaseHTTPRequestHandler):
    hits: list = []

    def do_GET(self):
        self.hits.append(self.path)
        self.send_error(404)

    do_POST = do_GET

    def log_message(self, *a):
        pass


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture(scope="module")
def outside():
    """A server NOT on the allow-list: any hit means traffic escaped."""
    hits: list = []
    handler = type("H", (_Counting,), {"hits": hits})
    srv = _serve(handler)
    yield "127.0.0.1", srv.server_port, hits
    srv.shutdown()


@pytest.fixture(scope="module")
def store(outside):
    handler = type("H", (_Static,), {"outside": outside[:2]})
    srv = _serve(handler)
    yield f"127.0.0.1:{srv.server_port}"
    srv.shutdown()


def run(coro):
    return asyncio.run(coro)


def test_same_page_twice_identical_dom(store):
    async def go():
        async with Browser(allow_hosts=[store]) as b:
            snaps = []
            for _ in range(2):
                p = await b.open_page(f"http://{store}/random_time.html")
                snaps.append(await p.snapshot())
                await p.close()
            return snaps

    a, b = run(go())
    assert a == b
    assert "random=" in a and "now=1767225600000" in a  # fixed clock actually applied
    assert "anim=none" in a


def test_determinism_across_browser_processes(store):
    async def one():
        async with Browser(allow_hosts=[store]) as b:
            async with await b.open_page(f"http://{store}/random_time.html") as p:
                return await p.snapshot()

    assert run(one()) == run(one())


def test_environment(store):
    async def go():
        async with Browser(allow_hosts=[store]) as b:
            async with await b.open_page(f"http://{store}/random_time.html") as p:
                return await p.snapshot()

    html = run(go())
    assert "lang=en-US" in html
    assert "tz=UTC" in html
    assert "viewport=1280x800" in html
    assert "reduced=true" in html


def test_network_lockdown(store, outside):
    host, port, hits = outside
    hits.clear()

    async def go():
        async with Browser(allow_hosts=[store]) as b:
            p = await b.open_page(f"http://{store}/tracker.html")
            await asyncio.sleep(0.5)  # let late fetch/ws attempts happen
            return list(p.blocked_requests), await p.snapshot()

    blocked, html = run(go())
    for needle in (
        "https://example.net/analytics.js",
        "https://example.org/pixel.gif",
        "https://example.com/track",
        "wss://example.com/socket",
        f"http://{host}:{port}/ping",
        f"ws://{host}:{port}/ws",
    ):
        assert needle in blocked, (needle, blocked)
    assert not any(store in u for u in blocked)  # allowed host is not blocked
    assert hits == []  # the off-list local server saw nothing: no request left the browser


def test_default_allow_list_is_the_opened_origin(store, outside):
    async def go():
        async with Browser() as b:
            p = await b.open_page(f"http://{store}/tracker.html")
            return list(p.blocked_requests)

    blocked = run(go())
    assert "https://example.org/pixel.gif" in blocked
    assert not any(store in u for u in blocked)


def test_settle_timeout_raises(store):
    async def go():
        async with Browser(allow_hosts=[store], settle_timeout=0.001) as b:
            await b.open_page(f"http://{store}/simple.html")

    with pytest.raises(Exception):
        run(go())


def _tree_rss_kb(root_pid: int) -> int:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(map(int, line.split())) for line in out.splitlines() if line.strip()]
    kids: dict[int, list] = {}
    for pid, ppid, rss in rows:
        kids.setdefault(ppid, []).append((pid, rss))
    total, stack = 0, [root_pid]
    rss_of = {pid: rss for pid, _, rss in rows}
    while stack:
        pid = stack.pop()
        total += rss_of.get(pid, 0) if pid != root_pid else 0
        stack.extend(c for c, _ in kids.get(pid, []))
    return total


def test_50_concurrent_contexts(store, capsys):
    peak = 0

    async def sampler(stop: asyncio.Event):
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, await asyncio.to_thread(_tree_rss_kb, os.getpid()))
            await asyncio.sleep(0.2)

    async def shopper(b, i):
        async with await b.open_page(f"http://{store}/random_time.html?i={i}") as p:
            snap = await p.snapshot()
            assert "viewport=1280x800" in snap
            return snap

    async def go():
        stop = asyncio.Event()
        task = asyncio.create_task(sampler(stop))
        async with Browser(allow_hosts=[store], settle_timeout=30) as b:
            snaps = await asyncio.gather(*(shopper(b, i) for i in range(50)))
            assert len(b._handles) == 0  # every context closed
        stop.set()
        await task
        return snaps

    snaps = run(go())
    assert len(set(snaps)) == 1  # 50 isolated contexts, same deterministic DOM
    with capsys.disabled():
        print(f"\n[1.2] peak RSS of browser process tree, 50 concurrent contexts: {peak / 1024:.0f} MiB")


# ---- regression tests for leaks found in review: every one asserts 0 hits on an off-list server ----

def _udp_listener():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.setblocking(False)
    return s


def _off(outside):
    host, port, hits = outside
    hits.clear()
    return f"http://{host}:{port}", hits


def test_leak_redirects_blocked(store, outside):
    off, hits = _off(outside)

    async def go():
        async with Browser(allow_hosts=[store]) as b:
            p = await b.open_page(f"http://{store}/simple.html")
            res = await p.evaluate("async () => { try { const r = await fetch('/r302'); return r.status } catch (e) { return 'err' } }")
            try:
                await b.open_page(f"http://{store}/r301")
            except Exception:
                pass
            return res

    assert run(go()) == "err"
    assert hits == []


def test_leak_workers_and_fetchlater_blocked(store, outside):
    off, hits = _off(outside)
    host, port, _ = outside

    async def go():
        async with Browser(allow_hosts=[store]) as b:
            p = await b.open_page(f"http://{store}/simple.html")
            return await p.evaluate("""async (o) => {
              const out = {};
              out.types = [typeof SharedWorker, typeof fetchLater, typeof RTCPeerConnection, typeof webkitRTCPeerConnection];
              const src = `fetch(${JSON.stringify(o.http + '/w')}).catch(()=>{});
                try { new WebSocket(${JSON.stringify(o.ws)}) } catch (e) {}`;
              const w = new Worker(URL.createObjectURL(new Blob([src])));
              await new Promise(r => setTimeout(r, 800));
              return out;
            }""", {"http": f"http://{host}:{port}", "ws": f"ws://{host}:{port}/ws"})

    out = run(go())
    assert out["types"] == ["undefined"] * 4
    assert hits == []


def test_leak_webrtc_no_udp(store):
    sock = _udp_listener()
    port = sock.getsockname()[1]

    async def go():
        async with Browser(allow_hosts=[store]) as b:
            p = await b.open_page(f"http://{store}/simple.html")
            await p.evaluate("""async (port) => {
              try { const pc = new RTCPeerConnection({iceServers: [{urls: 'stun:127.0.0.1:' + port}]});
                    pc.createDataChannel('x'); await pc.setLocalDescription(await pc.createOffer()); } catch (e) {}
              await new Promise(r => setTimeout(r, 1000));
            }""", port)

    run(go())
    with pytest.raises(BlockingIOError):
        sock.recvfrom(100)
    sock.close()


def test_network_stack_blocks_even_without_route_layer(store, outside):
    """Layer 3 alone: drop the route handlers and an off-list loopback port still can't be reached."""
    off, hits = _off(outside)

    async def go():
        async with Browser(allow_hosts=[store]) as b:
            p = await b.open_page(f"http://{store}/simple.html")
            await p._context.unroute_all()
            await p._context.unroute_web_socket_all() if hasattr(p._context, "unroute_web_socket_all") else None
            return await p.evaluate(
                "async (u) => { try { await fetch(u, {mode: 'no-cors'}); return 'ok' } catch (e) { return 'err' } }",
                off + "/direct",
            )

    assert run(go()) == "err"
    assert hits == []


def test_bare_loopback_entry_rejected():
    for entry in ("127.0.0.1", "localhost", "[::1]"):
        with pytest.raises(ValueError):
            Browser(allow_hosts=[entry])
