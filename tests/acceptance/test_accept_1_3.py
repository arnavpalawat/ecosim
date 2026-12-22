"""Acceptance tests for micro-phase 1.3 (page reader), gap-filling beyond tests/world/test_page_reader.py.

Criterion map (docs/plan.md 1.3 "Done when" + docs/reader.md):
  golden/mock pages ........ covered in tests/world/test_page_reader.py::test_golden (4 pages x 2 modes)
  ids stable on reload ..... existing test_ids_stable_across_reload (4 pages); here: ALL store pages
  neutral CSS edit ......... existing test_ids_survive_class_rename (3 pages); here: a non-rename neutral edit, all pages
  hidden never appear ...... existing fixture tests; here: every mock-store page
  token cap ................ existing synthetic-page tests; here: every real store page under the default cap
  layout/static id equality  existing for 4 pages; here: every store page
  spec rules ............... hash/estimate formulas, note order, section.element_ids, layout/static field nulls
"""

import asyncio
import hashlib
import math
import mimetypes
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

pytestmark = pytest.mark.slow  # most tests drive the browser; kept out of the quick suite

pytest.importorskip("playwright")
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.page_reader import read, read_html  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402

STORE = load_store("tamsin-hollow")
ROOT = STORE.root.resolve()
PAGES = sorted("/" + str(p.relative_to(ROOT)) for p in ROOT.rglob("*.html"))

ELEM_ID_RE = re.compile(r"^\[(e-[0-9a-f]{8})\]", re.M)
NOTE_ORDER = ["small", "large", "low contrast", "disabled"]


class _Env:
    def __init__(self):
        root = ROOT
        self.overrides: dict[str, bytes] = {}
        ov = self.overrides

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlsplit(self.path).path
                if path in ov:
                    body, ctype = ov[path], "text/html; charset=utf-8"
                else:
                    f = root / path.lstrip("/")
                    if f.is_dir():
                        f = f / "index.html"
                    try:
                        ok = f.resolve().is_relative_to(root) and f.is_file()
                    except OSError:
                        ok = False
                    if not ok:
                        self.send_error(404)
                        return
                    body, ctype = f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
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
        self._cache = {}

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

    async def _both(self, path, cap=4000):
        async with await self.browser.open_page(self.base + path) as p:
            lay = await read(p, cap_tokens=cap)
            html = await p.snapshot()
        return lay, read_html(html, url=urlsplit(path).path, cap_tokens=cap)

    def both(self, path, cap=4000):
        key = (path, cap)
        if key not in self._cache:
            self._cache[key] = self.run(self._both(path, cap))
        return self._cache[key]


@pytest.fixture(scope="module")
def env():
    e = _Env()
    yield e
    e.close()


def _ids(o):
    return [s.id for s in o.sections], [e.id for e in o.elements]


def test_store_has_pages():
    assert len(PAGES) >= 10


@pytest.mark.parametrize("path", PAGES)
def test_every_store_page_under_cap_untruncated(env, path):
    """1.3 done-when: output stays under the token cap (every real mock-store page, both modes);
    spec §2: token_estimate = ceil(len(text)/4), obs_hash = 'sha256:' + sha256(text)[:16]."""
    for o in env.both(path):
        assert o.token_estimate <= 4000
        assert o.truncated is False and o.omitted_chars == 0
        assert o.token_estimate == math.ceil(len(o.text) / 4)
        assert re.fullmatch(r"sha256:[0-9a-f]{16}", o.obs_hash)
        assert o.obs_hash == "sha256:" + hashlib.sha256(o.text.encode("utf-8")).hexdigest()[:16]
        assert not o.text.endswith("\n")


@pytest.mark.parametrize("path", PAGES)
def test_layout_ids_equal_static_ids_all_pages(env, path):
    """1.3 done-when / spec §4: an element's id is the same in layout and static mode on every store page."""
    lay, st = env.both(path)
    sm = {e.id: e for e in st.elements}
    assert {s.id for s in lay.sections} <= {s.id for s in st.sections}
    assert {e.id for e in lay.elements} <= set(sm)
    for e in lay.elements:
        assert (sm[e.id].role, sm[e.id].name, sm[e.id].href, sm[e.id].section_id) == (e.role, e.name, e.href, e.section_id)


@pytest.mark.parametrize("path", PAGES)
def test_ids_stable_across_fresh_contexts_all_pages(env, path):
    """1.3 done-when: ids stay stable across reloads (every store page, fresh browser contexts)."""
    a = env.both(path)
    b = env.run(env._both(path))
    for x, y in zip(a, b):
        assert _ids(x) == _ids(y) and x.text == y.text and x.obs_hash == y.obs_hash


@pytest.mark.parametrize("path", PAGES)
def test_ids_survive_neutral_css_edit_all_pages(env, path):
    """1.3 done-when: ids stay stable across a neutral CSS edit (a rule changing no layout, on every store page)."""
    html = (ROOT / path.lstrip("/")).read_text(encoding="utf-8")
    assert "</head>" in html
    edited = html.replace("</head>", "<style>.zz-never-used{color:#123456}:root{--zz-neutral:1}</style></head>", 1)
    tag = path.replace("/", "_")
    env.overrides["/neutral" + tag] = edited.encode()
    a = env.both(path)
    b = env.run(env._both("/neutral" + tag))
    for x, y in zip(a, b):
        assert _ids(x) == _ids(y)


@pytest.mark.parametrize("path", PAGES)
def test_section_element_ids_listed_in_that_section(env, path):
    """spec §2: every element id of a section is listed in that section's element_ids (each element in exactly one
    section, in document order), both modes."""
    for o in env.both(path):
        order = {e.id: i for i, e in enumerate(o.elements)}
        seen = []
        for s in o.sections:
            idx = [order[i] for i in s.element_ids]
            assert idx == sorted(idx)
            seen += s.element_ids
        assert sorted(seen) == sorted(order)
        secs = {s.id: s for s in o.sections}
        for e in o.elements:
            assert e.id in secs[e.section_id].element_ids


@pytest.mark.parametrize("path", PAGES)
def test_static_shows_every_section_and_element(env, path):
    """spec §5: static mode shows every section in full (no markers, no VIEW) and lists every element line."""
    _, st = env.both(path)
    lines = st.text.split("\n")
    assert st.viewport is None and not any(l.startswith("VIEW: ") for l in lines)
    assert {e.id for e in st.elements} == set(ELEM_ID_RE.findall(st.text))
    # Section lines read "--- [s-xxxxxxxx] <label>" (decision 0018): one per section, in order, carrying its id.
    marks = [l[4:].split(" ", 1) for l in lines if l.startswith("--- ")]
    assert [m[0] for m in marks] == [f"[{s.id}]" for s in st.sections]
    for (_, label), s in zip(marks, st.sections):
        if s.heading:
            assert label == s.heading
        else:  # no heading: a parenthesised stand-in such as (header), (navigation), (footer) or (untitled)
            assert re.fullmatch(r"\([a-z ]+\)", label), label


@pytest.mark.parametrize("path", PAGES)
def test_element_note_order_all_pages(env, path):
    """spec §5/§8: notes in parentheses come last, in the order small/large, low contrast, disabled; medium is omitted."""
    for o in env.both(path):
        for line in o.text.split("\n"):
            if not line.startswith("[e-"):
                continue
            assert "(medium)" not in line
            m = re.search(r" \(([^()]*)\)$", line)
            if not m:
                continue
            notes = [n.strip() for n in m.group(1).split(",")]
            if not set(notes) <= set(NOTE_ORDER):
                continue  # trailing parens belong to a name/href, not a note
            idx = [NOTE_ORDER.index(n) for n in notes]
            assert idx == sorted(idx), line
            assert not ("small" in notes and "large" in notes)


SYN_NOTES = b"""<!doctype html><html><head><title>Notes</title></head><body><main><h1>Synthetic</h1>
<p>Visible words here</p>
<button disabled style="font-size:6px;padding:0;color:#eee;background:#fff;width:20px;height:10px">tiny</button>
<button style="width:400px;height:120px;font-size:30px">Big button</button>
</main></body></html>"""


def test_element_note_exact_order_synthetic(env):
    """1.3 done-when / spec §5: a small, low-contrast, disabled button prints exactly '(small, low contrast, disabled)';
    a large one prints '(large)'; medium prints nothing."""
    env.overrides["/syn-notes.html"] = SYN_NOTES
    lay, _ = env.both("/syn-notes.html")
    lines = [l for l in lay.text.split("\n") if l.startswith("[e-")]
    assert len(lines) == 2, lay.text
    assert lines[0].endswith('button "tiny" (small, low contrast, disabled)'), lines[0]
    assert lines[1].endswith('button "Big button" (large)'), lines[1]
    assert "(medium)" not in lay.text


@pytest.mark.parametrize("path", PAGES)
def test_layout_fields_present_static_none(env, path):
    """spec §2: Element.box / Section.y_top (and siblings) are present in layout mode and None in static mode."""
    lay, st = env.both(path)
    assert lay.viewport is not None and st.viewport is None
    for s in lay.sections:
        assert None not in (s.y_top, s.y_bottom, s.in_view, s.position)
    for e in lay.elements:
        assert e.box is not None and len(e.box) == 4 and e.size and e.in_view is not None
        assert e.low_contrast is not None and e.y == e.box[1]
        assert e.box[2] > 0 and e.box[3] > 0, "zero-size (hidden) element listed"
    for s in st.sections:
        assert (s.y_top, s.y_bottom, s.in_view, s.position) == (None, None, None, None)
    for e in st.elements:
        assert (e.box, e.y, e.size, e.in_view, e.low_contrast) == (None, None, None, None, None)


SYN_HIDDEN = b"""<!doctype html><html><head><title>Hidden</title></head><body><main><h1>Synthetic</h1>
<p>Visible words here</p>
<div hidden><section><p>HIDDENATTR secret one</p><button>Hidden btn</button></section></div>
<div aria-hidden="true"><div><span>ARIAHID secret two</span></div></div>
<div style="display:none"><b>DISPNONE secret three</b></div>
<div style="visibility:hidden"><i>VISHID secret four</i></div>
</main></body></html>"""

_HIDDEN_JS = """() => {
  const out = new Set();
  const vis = new Set();
  const isHidden = (el) => {
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      if (n.hidden || n.getAttribute('aria-hidden') === 'true') return true;
      const cs = getComputedStyle(n);
      if (cs.display === 'none' || cs.visibility === 'hidden') return true;
    }
    return false;
  };
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let t = w.nextNode(); t; t = w.nextNode()) {
    const txt = t.nodeValue.replace(/\\s+/g, ' ').trim();
    if (!txt || ['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE'].includes(t.parentElement.tagName)) continue;
    (isHidden(t.parentElement) ? out : vis).add(txt);
  }
  return [[...out], [...vis]];
}"""


async def _hidden_strings(env, path):
    async with await env.browser.open_page(env.base + path) as p:
        return await p.evaluate(_HIDDEN_JS)


def test_hidden_text_absent_synthetic(env):
    """1.3 done-when / spec §3 hard rule: hidden / aria-hidden / display:none / visibility:hidden blocks that wrap
    child tags never appear in layout (or static) text, while visible text does."""
    env.overrides["/syn-hidden.html"] = SYN_HIDDEN
    lay, st = env.both("/syn-hidden.html")
    for o in (lay, st):
        assert "Visible words here" in o.text
        for secret in ("HIDDENATTR", "ARIAHID", "DISPNONE", "VISHID", "Hidden btn"):
            assert secret not in o.text, (secret, o.text)


@pytest.mark.parametrize("path", PAGES)
def test_hidden_source_text_absent_from_layout_all_pages(env, path):
    """1.3 done-when / spec §3 hard rule: text hidden in a store page's live DOM (hidden attr, aria-hidden, computed
    display:none / visibility:hidden, at any ancestor depth) never appears in the layout observation."""
    lay, _ = env.both(path)
    hidden, visible = env.run(_hidden_strings(env, path))
    vis_joined = " ".join(visible)
    checked = 0
    for txt in hidden:
        if len(txt) <= 3 or txt in vis_joined:
            continue  # also shown somewhere visible, so it may legitimately appear
        checked += 1
        assert txt not in lay.text, (path, txt)
    if path == "/index.html":
        assert checked > 0, "index.html has a hidden cart drawer; the check must examine hidden strings"


def test_layout_perf_under_spec_target(env):
    """1.3 spec §7 performance: layout-mode read of each mock-store page target 150 ms (reported); hard guard only fails above 1000 ms (best of 5)."""
    bests = {}
    for path in ("/index.html", "/collections/wall-art.html", "/products/dune-gradient-print.html", "/cart.html"):

        async def timed():
            async with await env.browser.open_page(env.base + path) as p:
                await read(p)
                ts = []
                for _ in range(5):
                    t = time.perf_counter()
                    await read(p)
                    ts.append((time.perf_counter() - t) * 1000)
                return min(ts)

        bests[path] = env.run(timed())
    print("layout read best-of-5 ms (spec target 150):", bests)  # reported, not a hard spec assertion
    assert all(v < 1000 for v in bests.values()), bests  # generous regression guard only


def test_tiny_cap_layout_keeps_never_removed(env):
    """1.3 done-when (cap) / spec §6: with a tiny cap on a real page, PAGE/VIEW lines, '---' lines and in-view
    buttons/selects/inputs survive, and the structured observation is unaffected by the cap."""
    path = "/products/dune-gradient-print.html"
    full, _ = env.both(path)
    small, _ = env.both(path, cap=100)
    assert small.truncated is True and small.omitted_chars > 0
    lines = small.text.split("\n")
    assert lines[0].startswith("PAGE: ") and lines[1].startswith("VIEW: ")
    assert re.fullmatch(r"\[truncated: \d+ chars omitted\]", lines[-1])
    assert sum(l.startswith("--- ") for l in lines) == len(full.sections)
    in_view = {s.id for s in small.sections if s.in_view}
    shown = set(ELEM_ID_RE.findall(small.text))
    for e in small.elements:
        if e.section_id in in_view and e.role != "link":
            assert e.id in shown, (e.role, e.name)
    assert [e.id for e in small.elements] == [e.id for e in full.elements]


def test_read_html_degenerate_input_and_hash_formula():
    """spec §2: obs_hash/token_estimate formulas also hold for degenerate input; static mode doesn't raise."""
    for html in ("", "<html></html>", "<title>T</title>"):
        o = read_html(html, url="/x.html")
        assert o.mode == "static" and o.viewport is None
        assert o.obs_hash == "sha256:" + hashlib.sha256(o.text.encode()).hexdigest()[:16]
        assert o.token_estimate == math.ceil(len(o.text) / 4)
        assert o.text.startswith("PAGE: ")


def test_static_disabled_note_synthetic():
    """spec §5: in static mode the only possible note is 'disabled' (size/contrast need layout)."""
    o = read_html('<main><h1>H</h1><button disabled>Go</button><a href="/a">A</a></main>', url="/p.html")
    line = next(l for l in o.text.split("\n") if l.startswith("[e-") and '"Go"' in l)
    assert line.endswith("(disabled)") and "small" not in line and "large" not in line
    assert o.elements[0].disabled is True
