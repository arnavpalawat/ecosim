"""Black-box tests for ecosim.world.page_reader (micro-phase 1.3), written from docs/reader.md alone.

Goldens: tests/world/fixtures/reader/golden/<page>.<mode>.txt. Generate/refresh them with
``ECOSIM_UPDATE_GOLDEN=1 pytest tests/world/test_page_reader.py -k golden`` and review by eye.
"""

import asyncio
import dataclasses
import difflib
import hashlib
import json
import math
import mimetypes
import os
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytest.importorskip("playwright")
from ecosim.config.action_config import action_schema  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.page_reader import Element, Observation, Section, Viewport, read, read_html  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "reader"
GOLDEN = FIXTURES / "golden"

MOCK_PAGES = {
    "index": "/index.html",
    "collection-wall-art": "/collections/wall-art.html",
    "product-dune-gradient-print": "/products/dune-gradient-print.html",
    "cart": "/cart.html",
}
FX_PAGES = ["/fx/basics.html", "/fx/viewport.html", "/fx/stable.html", "/fx/hidden.html"]

ELEM_RE = re.compile(r'^\[e-[0-9a-f]{8}\] (link|button|select|textbox|number|checkbox|radio) "')
ELEM_ID_RE = re.compile(r"^\[(e-[0-9a-f]{8})\]", re.M)
SEC_LINE_RE = re.compile(r"^--- \[(s-[0-9a-f]{8})\] (.+?)( \[(in view|above|below)\])?$")
SEC_LAYOUT_RE = re.compile(r"^--- \[s-[0-9a-f]{8}\] .+ \[(in view|above|below)\]$")
TAG_LABELS = {"header": "(header)", "nav": "(navigation)", "footer": "(footer)", "dialog": "(dialog)"}


def sec_label(s):
    return s.heading or TAG_LABELS.get(s.tag, "(untitled)")


def sec_line(s, mode):
    return f"--- [{s.id}] {sec_label(s)}" + (f" [{POS_TEXT[s.position]}]" if mode == "layout" else "")

TRUNC_RE = re.compile(r"^\[truncated: (\d+) chars omitted\]$")
POS_TEXT = {"in_view": "in view", "above": "above", "below": "below"}


# ------------------------------------------------------------------ server + browser harness


class _Env:
    """Local HTTP server (store root + fixtures + per-test overrides) and one shared Chromium on a private loop."""

    def __init__(self):
        store = load_store("tamsin-hollow")
        self.overrides: dict[str, tuple[bytes, str]] = {}
        root = store.root.resolve()
        overrides = self.overrides

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlsplit(self.path).path
                if path in overrides:
                    body, ctype = overrides[path]
                else:
                    f = (FIXTURES / path[4:]) if path.startswith("/fx/") else (root / path.lstrip("/"))
                    if f.is_dir():
                        f = f / "index.html"
                    base = FIXTURES.resolve() if path.startswith("/fx/") else root
                    try:
                        ok = f.resolve().is_relative_to(base) and f.is_file()
                    except OSError:
                        ok = False
                    if not ok:
                        self.send_error(404)
                        return
                    body = f.read_bytes()
                    ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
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
        self._cache: dict = {}

    async def _start(self):
        b = Browser()
        await b.__aenter__()
        return b

    def run(self, coro, timeout=90):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self):
        try:
            self.run(self.browser.__aexit__(None, None, None))
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.srv.shutdown()

    def put(self, path: str, html: str | bytes, ctype="text/html; charset=utf-8"):
        self.overrides[path] = (html.encode() if isinstance(html, str) else html, ctype)

    # --- reading helpers (each opens a fresh page/context)
    async def _layout(self, path, cap, scroll):
        async with await self.browser.open_page(self.base + path) as p:
            if scroll is not None:
                await p.evaluate("(y) => window.scrollTo(0, y)", scroll)
                await asyncio.sleep(0.1)
            return await read(p, cap_tokens=cap)

    async def _static(self, path, cap):
        async with await self.browser.open_page(self.base + path) as p:
            html = await p.snapshot()
        return read_html(html, url=urlsplit(path).path, cap_tokens=cap)

    async def _snapshot(self, path):
        async with await self.browser.open_page(self.base + path) as p:
            return await p.snapshot()

    def layout(self, path, cap=4000, scroll=None):
        key = ("layout", path, cap, scroll)
        if key not in self._cache or path in self.overrides:
            self._cache[key] = self.run(self._layout(path, cap, scroll))
        return self._cache[key]

    def static(self, path, cap=4000):
        key = ("static", path, cap)
        if key not in self._cache or path in self.overrides:
            self._cache[key] = self.run(self._static(path, cap))
        return self._cache[key]

    def snapshot(self, path):
        return self.run(self._snapshot(path))

    def obs(self, path, mode, cap=4000):
        return self.layout(path, cap) if mode == "layout" else self.static(path, cap)


@pytest.fixture(scope="module")
def env():
    e = _Env()
    yield e
    e.close()


def lines_of(obs):
    return obs.text.split("\n")


def ids_in_text(text):
    return set(ELEM_ID_RE.findall(text))


def fx_html(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def by_name(obs, name, role=None):
    hits = [e for e in obs.elements if e.name == name and (role is None or e.role == role)]
    assert hits, f"no element named {name!r} (role={role}) in {[(e.role, e.name) for e in obs.elements]}"
    return hits[0]


# ------------------------------------------------------------------ 1. data types / to_dict


def test_types_are_frozen_dataclasses():
    for cls in (Observation, Section, Element, Viewport):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen, cls


def test_to_dict_is_json_serialisable_layout(env):
    obs = env.layout("/fx/basics.html")
    d = json.loads(json.dumps(obs.to_dict()))
    for k in ("url", "title", "mode", "sections", "elements", "viewport", "text", "token_estimate",
              "truncated", "omitted_chars", "obs_hash"):
        assert k in d, k
    assert d["mode"] == "layout" and d["text"] == obs.text and d["obs_hash"] == obs.obs_hash
    assert len(d["sections"]) == len(obs.sections) and len(d["elements"]) == len(obs.elements)
    assert d["elements"][0]["id"] == obs.elements[0].id
    assert d["viewport"]["width"] == obs.viewport.width


def test_to_dict_static_has_null_layout_fields():
    obs = read_html(fx_html("basics.html"), url="/fx/basics.html")
    d = json.loads(json.dumps(obs.to_dict()))
    assert d["mode"] == "static" and d["viewport"] is None
    assert all(e["box"] is None and e["in_view"] is None for e in d["elements"])


def test_instances_are_immutable():
    obs = read_html(fx_html("basics.html"), url="/fx/basics.html")
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.title = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.elements[0].name = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.sections[0].heading = "x"


def test_static_mode_layout_fields_are_none():
    obs = read_html(fx_html("basics.html"), url="/fx/basics.html")
    assert obs.mode == "static" and obs.viewport is None
    for s in obs.sections:
        assert s.y_top is None and s.y_bottom is None and s.in_view is None and s.position is None
    for e in obs.elements:
        assert e.in_view is None and e.size is None and e.low_contrast is None and e.y is None and e.box is None


def test_layout_mode_fields_are_populated(env):
    obs = env.layout("/fx/basics.html")
    assert obs.mode == "layout" and isinstance(obs.viewport, Viewport)
    v = obs.viewport
    assert (v.width, v.height) == (1280, 800)
    assert 0 <= v.scrolled_pct <= 100 and v.page_height >= v.height and v.scroll_y == 0
    for s in obs.sections:
        assert isinstance(s.y_top, int) and isinstance(s.y_bottom, int) and s.y_bottom >= s.y_top
        assert s.position in ("in_view", "above", "below") and isinstance(s.in_view, bool)
        assert s.in_view == (s.position == "in_view")
    for e in obs.elements:
        assert e.size in ("small", "medium", "large")
        assert isinstance(e.in_view, bool) and isinstance(e.low_contrast, bool) and isinstance(e.y, int)
        assert len(e.box) == 4 and all(isinstance(n, int) for n in e.box)
        assert e.y == e.box[1]


def test_url_is_path_only(env):
    obs = env.layout("/products/dune-gradient-print.html")
    assert obs.url == "/products/dune-gradient-print.html"
    assert obs.title == "Dune Gradient Art Print | Tamsin Hollow"
    assert obs.text.split("\n")[0] == f"PAGE: {obs.title} ({obs.url})"
    st = env.static("/products/dune-gradient-print.html")
    assert st.url == obs.url and st.title == obs.title


# ------------------------------------------------------------------ element semantics (accessible name, values, notes)


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_element_names_values_roles(env, mode):
    obs = env.obs("/fx/basics.html", mode)
    assert by_name(obs, "Shipping info", "link").href == "/shipping.html?x=1"
    ext = by_name(obs, "External Site", "link")
    assert ext.href == "https://example.org/out?a=1"
    assert by_name(obs, "Multi space", "link").href == "/a.html"
    assert by_name(obs, "Logo alt", "link").href == "/logo.html"
    # visible-first names (1.3 fixes, B6): the visible "X" wins over the invisible aria-label
    assert by_name(obs, "X", "button") and "Close dialog" not in obs.text
    pay = by_name(obs, "Pay now", "button")
    assert pay.disabled is True
    assert by_name(obs, "Big action", "button").disabled is False
    sel = by_name(obs, "Size", "select")
    assert sel.value == "12 x 16 in"
    assert sel.options == ["8 x 10 in", "12 x 16 in", "18 x 24 in"]
    assert by_name(obs, "Gift note", "textbox").value == "hello"
    assert by_name(obs, "Search here", "textbox")  # placeholder fallback
    qty = by_name(obs, "Qty", "number")
    assert qty.value == "2"
    assert by_name(obs, "Gift wrap", "checkbox").value == "checked"
    assert by_name(obs, "Newsletter", "checkbox").value == ""
    assert by_name(obs, "Red", "radio").value == "checked"
    assert by_name(obs, "Blue", "radio").value == ""
    # non-select elements have no options; links have href, others don't
    assert by_name(obs, "Pay now").options is None and by_name(obs, "Pay now").href is None


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_whitespace_collapsed_in_prose_and_names(env, mode):
    obs = env.obs("/fx/basics.html", mode)
    welcome = next(s for s in obs.sections if s.heading == "Welcome")
    assert "Some prose with odd whitespace." in welcome.text
    assert "  " not in welcome.text and "\n" not in welcome.text
    # interactive element text is excluded from section prose
    assert "Pay now" not in welcome.text and "Big action" not in welcome.text
    assert all(("  " not in e.name and "\n" not in e.name) for e in obs.elements)


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_sections_structure(env, mode):
    obs = env.obs("/fx/basics.html", mode)
    ids = [s.id for s in obs.sections]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"s-[0-9a-f]{8}", i) for i in ids)
    eids = [e.id for e in obs.elements]
    assert len(set(eids)) == len(eids) and all(re.fullmatch(r"e-[0-9a-f]{8}", i) for i in eids)
    secs = {s.id: s for s in obs.sections}
    for e in obs.elements:
        assert e.section_id in secs and e.id in secs[e.section_id].element_ids
    for s in obs.sections:
        assert 0 <= s.level <= 6 and (s.level == 0) == (s.heading == "")
        for eid in s.element_ids:
            assert eid in eids
    headings = [s.heading for s in obs.sections]
    assert "Welcome" in headings and "Details" in headings and "Side note" in headings
    assert next(s for s in obs.sections if s.heading == "Welcome").level == 1
    assert next(s for s in obs.sections if s.heading == "Details").level == 2
    assert next(s for s in obs.sections if s.heading == "Side note").level == 3
    # header, nav, footer are their own (untitled) sections; nested containers each count
    assert sum(1 for s in obs.sections if s.heading == "") >= 3
    # document order: Welcome before Details before Side note
    assert headings.index("Welcome") < headings.index("Details") < headings.index("Side note")
    # elements are listed in document order: element 'Shipping info' (header) first
    assert obs.elements[0].name == "Shipping info"


def test_notes_size_contrast_and_order(env):
    obs = env.layout("/fx/basics.html")
    line = {e.name: l for e in obs.elements for l in lines_of(obs) if l.startswith(f"[{e.id}]")}
    assert line["Pay now"].endswith("(disabled)")
    assert "(large)" in line["Big action"]
    assert "medium" not in line["Big action"] and "medium" not in line["Buy again"]
    tiny = by_name(obs, "t", "button")
    assert tiny.size == "small" and tiny.low_contrast is True and tiny.disabled is True
    assert by_name(obs, "Big action").low_contrast is False
    tl = line["t"]
    assert tl.index("small") < tl.index("low contrast") < tl.index("disabled")
    assert by_name(obs, "Big action").size == "large"


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_element_line_shapes(env, mode):
    obs = env.obs("/fx/basics.html", mode)
    text = obs.text
    assert re.search(r'^\[e-[0-9a-f]{8}\] select "Size" = "12 x 16 in" \| options: 8 x 10 in; 12 x 16 in; 18 x 24 in', text, re.M)
    assert re.search(r'^\[e-[0-9a-f]{8}\] link "Shipping info" -> /shipping\.html\?x=1', text, re.M)
    assert re.search(r'^\[e-[0-9a-f]{8}\] link "External Site" -> https://example\.org/out\?a=1', text, re.M)
    assert re.search(r'^\[e-[0-9a-f]{8}\] number "Qty" = "2"', text, re.M)
    assert re.search(r'^\[e-[0-9a-f]{8}\] checkbox "Gift wrap" = "checked"', text, re.M)
    assert re.search(r'^\[e-[0-9a-f]{8}\] button "Pay now".*\(disabled\)$', text, re.M)


def test_duplicate_elements_get_distinct_ids(env):
    for mode in ("layout", "static"):
        obs = env.obs("/fx/basics.html", mode)
        buys = [e for e in obs.elements if e.name == "Buy again"]
        assert len(buys) == 2 and buys[0].id != buys[1].id
        mores = [e for e in obs.elements if e.name == "More"]
        assert len(mores) == 2 and mores[0].id != mores[1].id  # same name, different href


def test_open_dialog_is_a_section():
    html = ("<html><head><title>D</title></head><body><main><section><h1>Page</h1><a href='/x.html'>X</a></section>"
            "<dialog open><h2>Dlg title</h2><button type='button'>Confirm dialog</button></dialog></main></body></html>")
    obs = read_html(html, url="/d.html")
    dlg = next(s for s in obs.sections if s.heading == "Dlg title")
    btn = by_name(obs, "Confirm dialog", "button")
    assert btn.section_id == dlg.id


def _scroll_target_ids_on_lines(obs):
    sch = action_schema(obs, can_go_back=False)
    targets = [b["properties"]["target"]["enum"] for b in sch["oneOf"] if b["properties"]["type"]["const"] == "scroll_to"]
    ids = targets[0] if targets else []
    on_lines = {m.group(1) for m in map(SEC_LINE_RE.match, lines_of(obs)) if m}
    return ids, on_lines


@pytest.mark.parametrize("mode", ["layout", "static"])
@pytest.mark.parametrize("path", list(MOCK_PAGES.values()) + FX_PAGES)
def test_every_scroll_target_id_is_in_the_text(env, path, mode):
    # the shopper can only name a section id it can read: every scroll_to target the schema offers must be on a
    # "---" line of obs.text (this is the test that would have caught the smoke-run bug, decision 0018)
    obs = env.obs(path, mode)
    ids, on_lines = _scroll_target_ids_on_lines(obs)
    if mode == "static" or any(not s.in_view for s in obs.sections):
        assert ids, "expected at least one legal scroll_to target"
    assert set(ids) <= on_lines
    assert on_lines == {s.id for s in obs.sections}   # and no cap on these pages drops a section line


def test_every_scroll_target_id_is_in_the_text_when_scrolled(env):
    obs = env.layout("/fx/viewport.html", scroll=10**6)
    ids, on_lines = _scroll_target_ids_on_lines(obs)
    assert ids and set(ids) <= on_lines


def test_section_tag_and_labels_static():
    html = ("<html><head><title>T</title></head><body>"
            "<header><a href='/h.html'>Hlink</a></header>"
            "<nav><a href='/n.html'>Nlink</a></nav>"
            "<main><section><h1>Titled</h1><a href='/t.html'>Tlink</a></section>"
            "<section><p>no heading</p><a href='/u.html'>Ulink</a></section>"
            "<article><h2>Art</h2><a href='/a.html'>Alink</a></article>"
            "<aside><p>side</p></aside></main>"
            "<footer><h2>About the shop</h2><a href='/f.html'>Flink</a></footer>"
            "<dialog open><button type='button'>Dlg btn</button></dialog>"
            "<footer><a href='/g.html'>Glink</a></footer></body></html>")
    obs = read_html(html, url="/t.html")
    got = [(s.tag, s.heading, l) for s, l in zip(obs.sections, [l for l in lines_of(obs) if l.startswith("--- ")])]
    labels = [re.match(r"^--- \[s-[0-9a-f]{8}\] (.*)$", l).group(1) for _, _, l in got]
    assert [(g[0], g[1]) for g in got] == [
        ("header", ""), ("nav", ""), ("section", "Titled"), ("section", ""), ("article", "Art"), ("aside", ""),
        ("footer", "About the shop"), ("dialog", ""), ("footer", ""),
    ]
    assert labels == ["(header)", "(navigation)", "Titled", "(untitled)", "Art", "(untitled)", "About the shop",
                      "(dialog)", "(footer)"]
    assert all("tag" in d for d in obs.to_dict()["sections"])
    ol = next(l for l in lines_of(obs) if l.startswith("OUTLINE: "))
    assert ol == "OUTLINE: Titled | Art | About the shop"   # headed sections only, and no ids


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_unnamed_header_nav_footer_get_labels(env, mode):
    obs = env.obs("/products/dune-gradient-print.html", mode)
    tags = {s.tag for s in obs.sections}
    assert {"header", "nav", "footer"} <= tags
    for s in obs.sections:
        if not s.heading and s.tag in TAG_LABELS:
            assert f"] {TAG_LABELS[s.tag]}" in sec_line(s, mode) and sec_line(s, mode) in obs.text
    assert not any(" (untitled)" in l and l.startswith("--- ") and (m := SEC_LINE_RE.match(l))
                   and next(s for s in obs.sections if s.id == m.group(1)).tag in TAG_LABELS for l in lines_of(obs))
    # a loose (heading-grouped or leading) section has no tag
    loose = env.obs("/fx/basics.html", mode)
    assert all(s.tag in {"", "header", "nav", "section", "article", "aside", "footer", "dialog"} for s in loose.sections)


def test_content_outside_containers_groups_under_preceding_heading():
    html = ("<html><head><title>T</title></head><body>"
            "<p>leading words</p><a href='/lead.html'>Lead link</a>"
            "<h1>Alpha heading</h1><a href='/a.html'>Alpha link</a>"
            "<h2>Beta heading</h2><a href='/b.html'>Beta link</a></body></html>")
    obs = read_html(html, url="/t.html")
    secs = {s.id: s for s in obs.sections}
    assert secs[by_name(obs, "Alpha link").section_id].heading == "Alpha heading"
    assert secs[by_name(obs, "Beta link").section_id].heading == "Beta heading"
    lead = secs[by_name(obs, "Lead link").section_id]
    assert lead.heading == ""
    assert all(s.tag == "" for s in obs.sections)   # loose sections have no container tag


# ------------------------------------------------------------------ format checks (independent of goldens)


def check_format(obs):
    lines = lines_of(obs)
    assert lines[0].startswith("PAGE: ")
    assert lines[0] == f"PAGE: {obs.title} ({obs.url})"
    view = [l for l in lines if l.startswith("VIEW: ")]
    if obs.mode == "layout":
        assert len(view) == 1 and lines[1] == view[0]
        assert re.match(r"^VIEW: \d+% down", view[0])
        assert f"VIEW: {obs.viewport.scrolled_pct}% down" in view[0]
    else:
        assert view == []
    secl = [l for l in lines if l.startswith("--- ")]
    assert len(secl) == len(obs.sections)
    for l, s in zip(secl, obs.sections):
        assert SEC_LINE_RE.match(l), l
        if obs.mode == "layout":
            assert SEC_LAYOUT_RE.match(l), l
        else:
            assert not re.search(r"\[(in view|above|below)\]$", l), l
        assert l == sec_line(s, obs.mode)
    byid = {e.id: e for e in obs.elements}
    for l in lines:
        if l.startswith("[e-"):
            assert ELEM_RE.match(l), l
            eid = l[1:11]
            assert eid in byid
            e = byid[eid]
            assert l.startswith(f'[{e.id}] {e.role} "{e.name}"')
    assert any(l.startswith("OUTLINE: ") for l in lines) == any(s.heading for s in obs.sections)
    assert obs.obs_hash == "sha256:" + hashlib.sha256(obs.text.encode("utf-8")).hexdigest()[:16]
    assert obs.token_estimate == math.ceil(len(obs.text) / 4)
    if obs.truncated:
        assert TRUNC_RE.match(lines[-1])
        assert obs.omitted_chars == int(TRUNC_RE.match(lines[-1]).group(1)) > 0
    else:
        assert not any(l.startswith("[truncated:") for l in lines) and obs.omitted_chars == 0
    return lines


@pytest.mark.parametrize("mode", ["layout", "static"])
@pytest.mark.parametrize("path", list(MOCK_PAGES.values()) + FX_PAGES)
def test_format(env, path, mode):
    obs = env.obs(path, mode)
    assert obs.mode == mode
    lines = check_format(obs)
    if mode == "layout":
        # prose and elements only for sections in view
        in_view = {s.id for s in obs.sections if s.in_view}
        shown = ids_in_text(obs.text)
        for e in obs.elements:
            if e.section_id in in_view:
                assert e.id in shown or obs.truncated
            else:
                assert e.id not in shown, "element of an out-of-view section is listed"
        # an out-of-view section renders only its "---" line: nothing between it and the next "---" (spec §5).
        # (Checked by block, not by searching for its prose: the same prose may legitimately appear in view.)
        out_markers = {sec_line(s, "layout") for s in obs.sections if not s.in_view}
        body = [l for l in lines_of(obs) if not TRUNC_RE.match(l)]
        for i, l in enumerate(body):
            if l in out_markers:
                nxt = body[i + 1] if i + 1 < len(body) else "--- "
                assert nxt.startswith("--- "), f"out-of-view section {l!r} shows content: {nxt!r}"
    else:
        if not obs.truncated:
            assert ids_in_text(obs.text) == {e.id for e in obs.elements}
            for s in obs.sections:
                if s.text:
                    assert s.text[:40] in obs.text


def test_outline_line(env):
    lay = env.layout("/fx/viewport.html")
    ol = next(l for l in lines_of(lay) if l.startswith("OUTLINE: "))
    assert "Alpha [in view]" in ol and "Bravo [below]" in ol and "Echo [below]" in ol and " | " in ol
    st = env.static("/fx/viewport.html")
    ol = next(l for l in lines_of(st) if l.startswith("OUTLINE: "))
    for h in ("Alpha", "Bravo", "Charlie", "Delta", "Echo"):
        assert h in ol


def test_layout_mode_below_fold_sections_have_only_marker(env):
    obs = env.layout("/products/dune-gradient-print.html")
    below = [s for s in obs.sections if s.position == "below"]
    assert below, "expected something below the fold on a product page"
    for s in below:
        assert sec_line(s, "layout") in obs.text


def test_static_mode_product_content(env):
    obs = env.static("/products/dune-gradient-print.html")
    assert re.search(r'select "Size" = "8 x 10 in" \| options: 8 x 10 in; 12 x 16 in; 18 x 24 in', obs.text)
    assert re.search(r'select "Material"', obs.text)
    assert re.search(r'number "Quantity" = "1"', obs.text)
    assert re.search(r'button "Add to cart"', obs.text)
    assert "$26.00" in obs.text and "Prices by option" in obs.text


# ------------------------------------------------------------------ golden files


def _check_golden(name, mode, text):
    f = GOLDEN / f"{name}.{mode}.txt"
    if os.environ.get("ECOSIM_UPDATE_GOLDEN") == "1":
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode("utf-8"))
        pytest.skip(f"golden (re)written: {f}")
    if not f.is_file():
        pytest.fail(f"golden file missing: {f}. Lead: generate with ECOSIM_UPDATE_GOLDEN=1, review it by eye, commit it.")
    expected = f.read_bytes().decode("utf-8")
    if expected != text:
        diff = "\n".join(difflib.unified_diff(expected.split("\n"), text.split("\n"), "golden", "actual", lineterm="", n=2))
        pytest.fail(f"golden mismatch for {f.name}:\n{diff[:4000]}")


@pytest.mark.parametrize("mode", ["layout", "static"])
@pytest.mark.parametrize("name", list(MOCK_PAGES))
def test_golden(env, name, mode):
    obs = env.obs(MOCK_PAGES[name], mode)
    _check_golden(name, mode, obs.text)


# ------------------------------------------------------------------ hidden content

BOTH_MARKERS = ["meta", "script", "stylecomment", "hiddenattr", "ariahidden", "inlinenone", "inlinevis", "template",
                "noscript", "hidbtn", "hidsel", "hidopt", "hidinput", "hidsec", "btnspan"]
LAYOUT_MARKERS = ["displaynone", "visibilityhidden", "visibilitycollapse", "opacity", "widthzero", "heightzero",
                  "clip", "clippath", "onepx", "above", "inert", "nested", "hidlink", "hidsec2", "right"]
STATIC_MARKERS = ["svgtext"]
VISIBLE_MARKERS = ["qzvisibleqz", "qzvislinkqz"]


def _all_strings(obs):
    out = [obs.text, obs.title, obs.url]
    for s in obs.sections:
        out += [s.heading, s.text]
    for e in obs.elements:
        out += [e.name, e.value or "", e.href or ""] + list(e.options or [])
    return out


def _hidden_obs(env, mode):
    return env.obs("/fx/hidden.html", mode)


def test_hidden_fixture_visible_text_present(env):
    for mode in ("layout", "static"):
        obs = _hidden_obs(env, mode)
        for m in VISIBLE_MARKERS:
            assert m in obs.text, (mode, m)
        assert by_name(obs, "qzvislinkqz", "link")
        assert by_name(obs, "Visible Button", "button")  # aria-hidden span inside the button is not part of its name


@pytest.mark.parametrize("m", BOTH_MARKERS)
@pytest.mark.parametrize("mode", ["layout", "static"])
def test_hidden_both_modes(env, m, mode):
    obs = _hidden_obs(env, mode)
    needle = f"qz{m}qz"
    for s in _all_strings(obs):
        assert needle not in s, (mode, needle, s[:200])


@pytest.mark.parametrize("m", LAYOUT_MARKERS)
def test_hidden_layout_only_techniques(env, m):
    obs = _hidden_obs(env, "layout")
    needle = f"qz{m}qz"
    for s in _all_strings(obs):
        assert needle not in s, (needle, s[:200])


@pytest.mark.parametrize("m", STATIC_MARKERS)
def test_hidden_static_only_techniques(env, m):
    obs = _hidden_obs(env, "static")
    for s in _all_strings(obs):
        assert f"qz{m}qz" not in s


# Hidden only by a stylesheet class (.h-dn): static mode has no stylesheet engine, so spec §3 doesn't require it to
# catch these. Layout mode (what live shoppers use) must.
STYLESHEET_ONLY = {"qzhidlinkqz", "qzdisplaynoneqz", "qznestedqz", "qzhidsec2qz"}


def test_hidden_elements_not_listed(env):
    for mode in ("layout", "static"):
        obs = _hidden_obs(env, mode)
        allowed = {"qzvislinkqz"} | (STYLESHEET_ONLY if mode == "static" else set())
        names = {e.name for e in obs.elements}
        assert not any("qz" in n and n not in allowed for n in names), (mode, names)


# ------------------------------------------------------------------ id stability


def _ids(obs):
    return [s.id for s in obs.sections], [e.id for e in obs.elements]


def test_ids_stable_across_reload(env):
    for path in list(MOCK_PAGES.values()) + FX_PAGES:
        for mode in ("layout", "static"):
            a = env.obs(path, mode)
            b = env.run(env._layout(path, 4000, None)) if mode == "layout" else env.run(env._static(path, 4000))
            assert _ids(a) == _ids(b), (path, mode)
            assert a.text == b.text


_CLASS_ATTR = re.compile(r'class="([^"]*)"')


def _rename_classes(html: str, css: str) -> tuple[str, str]:
    toks = sorted({t for m in _CLASS_ATTR.finditer(html) for t in m.group(1).split()})
    mapping = {t: f"zz{i:03d}x" for i, t in enumerate(toks)}
    html2 = _CLASS_ATTR.sub(lambda m: 'class="' + " ".join(mapping[t] for t in m.group(1).split()) + '"', html)
    css2 = re.sub(r"\.([A-Za-z_][\w-]*)", lambda m: "." + mapping.get(m.group(1), m.group(1)), css)
    return html2, css2


@pytest.mark.parametrize("src", ["/products/dune-gradient-print.html", "/collections/wall-art.html", "/index.html"])
def test_ids_survive_class_rename(env, src):
    root = load_store("tamsin-hollow").root
    html = (root / src.lstrip("/")).read_text(encoding="utf-8")
    css = (root / "assets" / "style.css").read_text(encoding="utf-8")
    # both variants: no store.js (so scripts can't differ), css inlined
    html = re.sub(r"<script\b[^>]*></script>", "", html)
    link = re.search(r'<link rel="stylesheet" href="/assets/style\.css">', html)
    assert link
    orig = html.replace(link.group(0), f"<style>{css}</style>")
    renamed_html, renamed_css = _rename_classes(html, css)
    renamed = renamed_html.replace(link.group(0), f"<style>{renamed_css}</style>")
    assert renamed != orig and 'class="zz' in renamed
    env.put("/rn/orig.html", orig)
    env.put("/rn/renamed.html", renamed)
    for mode in ("layout", "static"):
        a = env.layout("/rn/orig.html") if mode == "layout" else env.static("/rn/orig.html")
        b = env.layout("/rn/renamed.html") if mode == "layout" else env.static("/rn/renamed.html")
        assert a.elements and a.sections
        assert _ids(a) == _ids(b), (src, mode)


def test_ids_survive_inserting_section_above(env):
    base = fx_html("stable.html")
    inserted = base.replace(
        "<main>",
        '<main><section><h2>Brand New Promo</h2><p>Hot.</p><a href="/promo.html">Promo</a><button type="button">Claim</button></section>',
    )
    assert inserted != base
    env.put("/ins/base.html", base)
    env.put("/ins/new.html", inserted)
    for mode in ("layout", "static"):
        a = env.layout("/ins/base.html") if mode == "layout" else env.static("/ins/base.html")
        b = env.layout("/ins/new.html") if mode == "layout" else env.static("/ins/new.html")
        sa, ea = _ids(a)
        sb, eb = _ids(b)
        assert set(sa) < set(sb) and set(ea) < set(eb), mode
        # relative order of the old ids is untouched
        assert [i for i in sb if i in set(sa)] == sa
        assert [i for i in eb if i in set(ea)] == ea
        promo = by_name(b, "Claim", "button")
        assert promo.id not in ea


def test_same_heading_sections_get_distinct_ids(env):
    obs = env.static("/fx/stable.html")
    feat = [s for s in obs.sections if s.heading == "Featured"]
    assert len(feat) == 2 and feat[0].id != feat[1].id
    ids = [e.id for e in obs.elements if e.name == "Add one"]
    assert len(ids) == 3 and len(set(ids)) == 3  # two in one section (ordinal), one in the other (section id)


@pytest.mark.parametrize("path", ["/fx/basics.html", "/fx/stable.html"])
def test_ids_same_in_layout_and_static(env, path):
    lay = env.layout(path)
    st = env.static(path)
    assert _ids(lay) == _ids(st)
    st2 = read_html(env.snapshot(path), url=urlsplit(path).path)
    assert _ids(lay) == _ids(st2)


@pytest.mark.parametrize("path", list(MOCK_PAGES.values()))
def test_mock_page_layout_ids_exist_in_static(env, path):
    lay = env.layout(path)
    st = env.static(path)
    assert {s.id for s in lay.sections} <= {s.id for s in st.sections}
    assert {e.id for e in lay.elements} <= {e.id for e in st.elements}
    # same name/role/section for each shared id
    stm = {e.id: e for e in st.elements}
    for e in lay.elements:
        assert (stm[e.id].role, stm[e.id].name, stm[e.id].section_id) == (e.role, e.name, e.section_id)


# ------------------------------------------------------------------ viewport


def _pct(obs):
    return int(re.match(r"^VIEW: (\d+)%", lines_of(obs)[1]).group(1))


def _sec(obs, heading):
    return next(s for s in obs.sections if s.heading == heading)


def test_viewport_initial(env):
    o = env.layout("/fx/viewport.html")
    assert o.viewport.scroll_y == 0 and o.viewport.scrolled_pct == 0 and _pct(o) == 0
    assert o.viewport.page_height >= 4400
    assert [s.position for s in o.sections if s.heading] == ["in_view", "below", "below", "below", "below"]
    assert "qzalphaqz" in o.text and "qzbravoqz" not in o.text and "qzechoqz" not in o.text
    assert "Alpha Act" in o.text and "Echo Buy" not in o.text and "Charlie Act" not in o.text
    echo_btn = by_name(o, "Echo Buy", "button")
    assert echo_btn.in_view is False and echo_btn.id not in ids_in_text(o.text)
    assert by_name(o, "Alpha Act", "button").in_view is True
    # sticky/fixed header is in view whenever it is on screen
    assert "Sticky Home" in o.text
    sh = by_name(o, "Sticky Home", "link")
    assert sh.in_view is True
    view = lines_of(o)[1]
    assert "Alpha" in view and "Echo" not in view
    a = _sec(o, "Alpha")
    assert abs(a.y_top - 0) <= 2 and abs(a.y_bottom - 900) <= 2
    c = _sec(o, "Charlie")
    assert abs(c.y_top - 1800) <= 2 and abs(c.y_bottom - 2700) <= 2


def test_viewport_scrolled_to_bottom(env):
    top = env.layout("/fx/viewport.html")
    o = env.layout("/fx/viewport.html", scroll=10**6)
    assert o.viewport.scroll_y > 3000
    assert o.viewport.scroll_y + o.viewport.height >= o.viewport.page_height - 1
    assert o.viewport.scrolled_pct == 100 and _pct(o) == 100 > _pct(top)
    pos = {s.heading: s.position for s in o.sections if s.heading}
    assert pos["Alpha"] == "above" and pos["Bravo"] == "above" and pos["Charlie"] == "above"
    assert pos["Echo"] == "in_view"
    assert f"--- [{_sec(o, 'Alpha').id}] Alpha [above]" in o.text
    assert "qzalphaqz" not in o.text and "Alpha Act" not in o.text
    assert "qzechoqz" in o.text and "Echo Buy" in o.text
    assert by_name(o, "Echo Buy", "button").in_view is True
    assert by_name(o, "Alpha Act", "button").in_view is False
    assert "Sticky Home" in o.text and by_name(o, "Sticky Home", "link").in_view is True
    assert "Echo" in lines_of(o)[1] and "Alpha" not in lines_of(o)[1]
    # page-pixel coordinates do not move with scrolling
    assert abs(_sec(o, "Alpha").y_top - _sec(top, "Alpha").y_top) <= 2
    assert by_name(o, "Echo Buy").y == by_name(top, "Echo Buy").y


def test_viewport_scrolled_middle(env):
    o = env.layout("/fx/viewport.html", scroll=2000)
    assert o.viewport.scroll_y == 2000
    pos = {s.heading: s.position for s in o.sections if s.heading}
    assert pos == {"Alpha": "above", "Bravo": "above", "Charlie": "in_view", "Delta": "in_view", "Echo": "below"}
    assert 0 < o.viewport.scrolled_pct < 100
    assert "qzcharlieqz" in o.text and "Charlie Act" in o.text and "qzdeltaqz" in o.text  # partly-in-view counts
    assert "qzechoqz" not in o.text and "qzbravoqz" not in o.text
    assert 0 < _pct(o) < 100


# ------------------------------------------------------------------ cap and truncation

_WORDS = ("amber basket candle dune ember fern grove harbor ivory juniper kettle linen marlow oatfield pebble "
          "quilt ridge stone throw umber velvet willow yarn zephyr").split()


def _cap_page():
    rnd = random.Random(7)

    def prose(n):
        return " ".join(rnd.choice(_WORDS) for _ in range(n))

    nav = "".join(f'<a href="/nav/{i}.html">Nav link {i}</a> ' for i in range(60))
    foot = "".join(f'<a href="/foot/{i}.html">Foot link {i}</a> ' for i in range(60))
    secs = []
    for i in range(40):
        if i < 3:
            ctl = (f'<button type="button">Add {i}</button><button type="button">Wish {i}</button>'
                   f'<label>Pick {i}<select><option>A</option><option>B</option></select></label>'
                   f'<label>Count {i}<input type="number" value="1"></label>')
        else:
            ctl = f'<button type="button">Buy {i}</button>'
        links = "".join(f'<a href="/s/{i}/{j}.html">Link {i}-{j}</a> ' for j in range(4))
        secs.append(f"<section><h2>Section {i}</h2><p>{prose(800)}</p>{links}{ctl}</section>")
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>Big Page</title></head><body>"
            f"<header><nav>{nav}</nav></header><main>{''.join(secs)}</main><footer>{foot}</footer></body></html>")
    assert len(html) >= 190_000
    return html


@pytest.fixture(scope="module")
def cap_html():
    return _cap_page()


def _prose_by_section(obs):
    """Prose per section heading, parsed from the rendered text (dict: heading -> prose string)."""
    out, cur = {}, None
    for l in lines_of(obs):
        if l.startswith("--- "):
            head = SEC_LINE_RE.match(l).group(2)
            cur = out.setdefault(head, [])
        elif cur is not None and l.strip() and not l.startswith("[e-") and not TRUNC_RE.match(l):
            cur.append(l)
    return {h: "".join(x) for h, x in out.items()}


def _kinds(full):
    """ids of header/nav/footer links, and non-link elements of main sections (from an uncapped static read)."""
    secs = {s.id: s for s in full.sections}
    chrome = [e.id for e in full.elements if e.role == "link" and secs[e.section_id].heading == ""]
    ctl_secs = []
    for s in full.sections:
        if any(e.role != "link" for e in full.elements if e.section_id == s.id):
            ctl_secs.append(s.id)
    first3 = [e.id for e in full.elements if e.section_id in ctl_secs[:3] and e.role != "link"]
    other_ctl = [e.id for e in full.elements if e.section_id in ctl_secs[3:] and e.role != "link"]
    return chrome, first3, other_ctl


def test_cap_default_static(cap_html):
    full = read_html(cap_html, url="/big.html", cap_tokens=10**9)
    assert not full.truncated and full.token_estimate > 40_000
    chrome, first3, other = _kinds(full)
    assert len(chrome) == 120 and len(first3) == 12
    obs = read_html(cap_html, url="/big.html")
    check_format(obs)
    assert obs.truncated and obs.token_estimate <= 4000
    assert lines_of(obs)[-1].startswith("[truncated: ")
    shown = ids_in_text(obs.text)
    assert set(first3) <= shown, "buttons/selects/inputs of the first 3 sections must survive"
    assert len(obs.sections) == 43 and sum(l.startswith("--- ") for l in lines_of(obs)) == 43
    assert not (set(chrome) & shown), "header/nav/footer links are dropped before anything else important"


@pytest.mark.parametrize("cap", [50, 300, 1000, 2000, 4000, 8000, 20000])
def test_cap_ladder_respects_order(cap_html, cap):
    full = read_html(cap_html, url="/big.html", cap_tokens=10**9)
    chrome, first3, other = _kinds(full)
    obs = read_html(cap_html, url="/big.html", cap_tokens=cap)
    lines = check_format(obs)
    shown = ids_in_text(obs.text)
    # never removed: PAGE line, every section marker, buttons/selects/inputs of the first 3 control sections
    assert lines[0].startswith("PAGE: ")
    assert sum(l.startswith("--- ") for l in lines) == len(full.sections)
    assert set(first3) <= shown
    prose = _prose_by_section(obs)
    if not obs.truncated:
        assert obs.token_estimate <= cap
        assert set(chrome) <= shown
        return
    # step 1 runs first: once truncating, no section keeps more than ~300 chars of prose
    assert all(len(p) <= 330 for p in prose.values()), max(len(p) for p in prose.values())
    # step 2 (chrome links) goes before main-section buttons are touched
    if set(other) - shown:
        assert not (set(chrome) & shown)
    nav_present = bool(set(chrome) & shown)
    if nav_present:
        # only step 1 was needed: the first ~300 chars of each section remain
        long_ones = [s for s in full.sections if s.heading.startswith("Section") and len(s.text) > 400]
        assert long_ones and all(len(prose.get(s.heading, "")) >= 250 for s in long_ones)
        assert obs.token_estimate <= cap
    elif obs.token_estimate > cap:
        # everything removable has gone: no prose and no chrome links left; only never-removed (and unlisted) content
        assert all(len(p) == 0 for p in prose.values())


def test_cap_estimate_within_cap_at_default(cap_html):
    obs = read_html(cap_html, url="/big.html", cap_tokens=4000)
    assert obs.token_estimate <= 4000
    assert obs.omitted_chars > 100_000


def test_cap_tiny_keeps_never_removed(cap_html):
    full = read_html(cap_html, url="/big.html", cap_tokens=10**9)
    _, first3, _ = _kinds(full)
    obs = read_html(cap_html, url="/big.html", cap_tokens=10)
    assert obs.truncated and TRUNC_RE.match(lines_of(obs)[-1])
    assert lines_of(obs)[0].startswith("PAGE: ")
    assert set(first3) <= ids_in_text(obs.text)
    assert sum(l.startswith("--- ") for l in lines_of(obs)) == len(full.sections)


def test_cap_layout_mode(env, cap_html):
    env.put("/gen/big.html", cap_html)
    obs = env.layout("/gen/big.html")
    check_format(obs)
    assert obs.token_estimate <= 4000 or obs.truncated
    tiny = env.layout("/gen/big.html", cap=10)
    check_format(tiny)
    assert tiny.truncated and lines_of(tiny)[0].startswith("PAGE: ") and lines_of(tiny)[1].startswith("VIEW: ")
    in_view = {s.id for s in tiny.sections if s.in_view}
    need = {e.id for e in tiny.elements if e.section_id in in_view and e.role != "link"}
    assert need and need <= ids_in_text(tiny.text)
    assert sum(l.startswith("--- ") for l in lines_of(tiny)) == len(tiny.sections)


def test_cap_not_applied_on_small_pages(env):
    for path in MOCK_PAGES.values():
        obs = env.static(path)
        if obs.token_estimate <= 4000 and not obs.truncated:
            assert "[truncated" not in obs.text


# ------------------------------------------------------------------ determinism


def test_determinism_same_page_twice(env):
    for path in list(MOCK_PAGES.values()) + FX_PAGES:

        async def twice():
            async with await env.browser.open_page(env.base + path) as p:
                return await read(p), await read(p)

        a, b = env.run(twice())
        assert a.text == b.text and a.obs_hash == b.obs_hash, path
    html = fx_html("basics.html")
    s1, s2 = read_html(html, url="/b.html"), read_html(html, url="/b.html")
    assert s1.text == s2.text and s1.obs_hash == s2.obs_hash and s1 == s2


def test_determinism_across_fresh_contexts(env):
    for path in MOCK_PAGES.values():
        a = env.run(env._layout(path, 4000, None))
        b = env.run(env._layout(path, 4000, None))
        assert a.text == b.text and a.obs_hash == b.obs_hash, path


def test_text_has_no_timestamp_noise(env):
    obs = env.layout("/index.html")
    assert not re.search(r"\b20\d\d-\d\d-\d\dT\d\d:", obs.text)


# ------------------------------------------------------------------ performance


def test_layout_read_performance(env, capsys):
    results = {}
    for name, path in MOCK_PAGES.items():

        async def timed():
            async with await env.browser.open_page(env.base + path) as p:
                await read(p)  # warm
                ts = []
                for _ in range(5):
                    t = time.perf_counter()
                    await read(p)
                    ts.append((time.perf_counter() - t) * 1000)
                return ts

        ts = env.run(timed())
        results[name] = (min(ts), sorted(ts)[len(ts) // 2])
    with capsys.disabled():
        print()
        for name, (best, med) in results.items():
            print(f"  [perf] layout read {name}: best {best:.1f} ms, median {med:.1f} ms (target < 150 ms)")
    for name, (best, med) in results.items():
        assert best < 1000, (name, best)


# ------------------------------------------------------------------ 1.3 reader fixes (adversarial review)


def _page(env, path, body, head=""):
    env.put(path, f"<!doctype html><html><head><meta charset='utf-8'><title>T</title>{head}</head><body>{body}</body></html>")


def _strings(obs):
    return _all_strings(obs)


def _gone(obs, *markers):
    for s in _strings(obs):
        for m in markers:
            assert m not in s, (obs.mode, m, s[:200])


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_closed_details_shows_only_first_summary(env, mode):
    _page(env, "/gen/det.html",
          "<h1>Det</h1><details><summary>qzsummaryqz</summary>qzdetsecretqz <a href=/x>qzdetlinkqz</a>"
          "<button>qzdetbtnqz</button><summary>qzsecondsumqz</summary></details>"
          "<details open><summary>Opened</summary>qzopenbodyqz <a href=/y>qzopenlinkqz</a></details>")
    obs = env.obs("/gen/det.html", mode)
    _gone(obs, "qzdetsecretqz", "qzdetlinkqz", "qzdetbtnqz", "qzsecondsumqz")
    assert "qzsummaryqz" in obs.text and "qzopenbodyqz" in obs.text and by_name(obs, "qzopenlinkqz", "link")


def test_fixed_content_below_page_is_hidden(env):
    _page(env, "/gen/fix.html",
          "<h1>Fix</h1><p>qzflowqz</p>"
          "<div style='position:fixed;top:5000px;left:0'>qzfixedbelowqz <a href=/f>qzfixlinkqz</a></div>"
          "<div style='position:fixed;bottom:-500px;left:0'>qzfixedbottomqz <button>qzfixbtnqz</button></div>"
          "<div style='position:fixed;top:0;right:0'>qzfixedvisibleqz</div>")
    obs = env.layout("/gen/fix.html")
    _gone(obs, "qzfixedbelowqz", "qzfixlinkqz", "qzfixedbottomqz", "qzfixbtnqz")
    assert "qzfixedvisibleqz" in obs.text and "qzflowqz" in obs.text
    assert all(s.y_bottom <= obs.viewport.page_height for s in obs.sections)


def test_content_clipped_by_overflow_ancestor_is_hidden(env):
    _page(env, "/gen/clip.html",
          "<h1>Clip</h1>"
          "<div style='width:100px;height:20px;overflow:hidden'><p>qzclipvisibleqz</p>"
          "<p style='margin-top:100px'>qzclippedqz</p><button style='margin-top:50px'>qzclipbtnqz</button></div>"
          "<div style='width:100px;height:20px;overflow:clip'><p style='margin:0;padding-top:60px'>qzcliptwoqz</p></div>"
          "<div style='width:100px;height:20px;overflow:auto'><p style='margin-top:100px'>qzscrollableqz</p></div>")
    obs = env.layout("/gen/clip.html")
    _gone(obs, "qzclippedqz", "qzclipbtnqz", "qzcliptwoqz")
    assert "qzclipvisibleqz" in obs.text and "qzscrollableqz" in obs.text  # a human can scroll an overflow:auto box


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_hidden_options_are_not_listed(env, mode):
    _page(env, "/gen/opt.html",
          "<h1>Opt</h1><label for=s>Pick</label><select id=s><option>One</option>"
          "<option hidden>qzhidoptionqz</option><option style='display:none'>qzhidopt2qz</option>"
          "<option>Two</option></select>")
    obs = env.obs("/gen/opt.html", mode)
    assert by_name(obs, "Pick", "select").options == ["One", "Two"]
    _gone(obs, "qzhidoptionqz", "qzhidopt2qz")


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_aria_hidden_is_case_and_space_insensitive(env, mode):
    _page(env, "/gen/aria.html",
          "<h1>Aria</h1><p aria-hidden='TRUE'>qzariaupperqz</p><p aria-hidden=' true '>qzariaspaceqz</p>"
          "<a href=/a aria-hidden='True'>qzarialinkqz</a><p>qzariavisibleqz</p>")
    obs = env.obs("/gen/aria.html", mode)
    _gone(obs, "qzariaupperqz", "qzariaspaceqz", "qzarialinkqz")
    assert "qzariavisibleqz" in obs.text


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_names_are_visible_first(env, mode):
    _page(env, "/gen/names.html",
          "<h1>Names</h1><button aria-label='qzinvisible1qz' title='qzinvisible2qz'>Visible text</button>"
          "<label for=a>Visible label</label><input id=a aria-label='qzinvisible3qz' placeholder='qzinvisible4qz'>"
          "<input aria-label='aria only' title='qzinvisible5qz'>"
          "<a href=/t title='title only'><img alt='qzaltqz' src='data:image/gif;base64,R0lGODlhAQABAAAAACw='></a>"
          "<input placeholder='holder only'>")
    obs = env.obs("/gen/names.html", mode)
    names = [e.name for e in obs.elements]
    assert names[:2] == ["Visible text", "Visible label"]
    assert "aria only" in names and "holder only" in names
    assert not any(n.startswith("qzinvisible") for n in names)
    assert next(e.name for e in obs.elements if e.role == "link") in ("qzaltqz", "title only")
    _gone(obs, "qzinvisible1qz", "qzinvisible2qz", "qzinvisible3qz", "qzinvisible4qz", "qzinvisible5qz")


def test_invisible_ink_is_hidden(env):
    _page(env, "/gen/ink.html",
          "<h1>Ink</h1><p>qzinkvisibleqz</p><p style='color:transparent'>qzinktransqz</p>"
          "<p style='color:rgba(0,0,0,0)'>qzinkalpha0qz</p><p style='-webkit-text-fill-color:transparent'>qzinkfillqz</p>"
          "<p style='color:#fefefe'>qzinksamewhiteqz</p><div style='background:#123456'><p style='color:#133557'>qzinksamedarkqz</p></div>"
          "<a href=/i style='color:transparent'>qzinklinkqz</a><button style='color:#efefef'>qzinkbtnqz</button>"
          "<a href=/ok>Plain link</a>"
          "<div style='background-image:linear-gradient(red,blue)'><p style='color:#fff'>qzinkovergradientqz</p></div>"
          "<p style='color:#eee'>qzinklowbutreadableqz</p>")
    obs = env.layout("/gen/ink.html")
    _gone(obs, "qzinktransqz", "qzinkalpha0qz", "qzinkfillqz", "qzinksamewhiteqz", "qzinksamedarkqz", "qzinklinkqz", "qzinkbtnqz")
    assert "qzinkvisibleqz" in obs.text and by_name(obs, "Plain link", "link")
    assert "qzinkovergradientqz" in obs.text  # over a background image we cannot judge: keep
    assert "qzinklowbutreadableqz" in obs.text  # contrast 1.16 is low but not invisible


def test_tiny_form_controls_are_hidden(env):
    _page(env, "/gen/tiny.html",
          "<h1>Tiny</h1><input aria-label='qztinyinputqz' style='width:2px;height:20px;padding:0;border:0'>"
          "<button style='height:3px;padding:0;border:0;width:50px;overflow:visible;font-size:1px'>qztinybtnqz</button>"
          "<select aria-label='qztinyselqz' style='width:30px;height:2px;padding:0;border:0'><option>x</option></select>"
          "<textarea aria-label='qztinytaqz' style='width:30px;height:3px;padding:0;border:0'></textarea>"
          "<input aria-label='Normal field'>")
    obs = env.layout("/gen/tiny.html")
    names = [e.name for e in obs.elements]
    assert names == ["Normal field"], names


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_breaks_and_inline_controls_do_not_fuse_words(env, mode):
    _page(env, "/gen/fuse.html",
          "<h2>Sale<br>50% off</h2><p>Qty<input aria-label='q' type=number>Email</p><h2>Two<div>lines</div></h2>")
    obs = env.obs("/gen/fuse.html", mode)
    heads = [s.heading for s in obs.sections if s.heading]
    assert heads[0] == "Sale 50% off", heads
    body = " ".join(s.text for s in obs.sections)
    assert "Qty Email" in body
    assert any(h == "Two lines" for h in heads) or "Two lines" in body


@pytest.mark.parametrize("mode", ["layout", "static"])
def test_multi_select_reports_first_selected(env, mode):
    _page(env, "/gen/multi.html",
          "<h1>Multi</h1><label for=m>Colours</label><select id=m multiple>"
          "<option>Red</option><option selected>Green</option><option>Blue</option><option selected>Pink</option></select>")
    obs = env.obs("/gen/multi.html", mode)
    assert by_name(obs, "Colours", "select").value == "Green"


def _big_page(n):
    secs = "".join(
        f"<section><h2>Section {i}</h2><p>{'lorem ipsum ' * 30}{i}</p><a href='/p/{i}'>Link {i}</a>"
        f"<label for=f{i}>Field {i}</label><input id=f{i}><button>Buy {i}</button></section>" for i in range(n))
    return f"<!doctype html><title>Big</title><body><main>{secs}</main></body>"


def _best_time(html, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        obs = read_html(html, url="/big.html")
        best = min(best, time.perf_counter() - t)
    return best, obs


@pytest.mark.slow
def test_static_read_scales_linearly():
    """The cap must not be quadratic in page size. Measured as a ratio, so a loaded machine doesn't fail it:
    4x the sections should take ~4x the time (the old quadratic loops took ~16x)."""
    t1, _ = _best_time(_big_page(1000))
    t4, obs = _best_time(_big_page(4000))
    assert obs.truncated and len(obs.sections) == 4000
    assert t4 < 10 * t1, f"1,000 sections {t1:.2f}s, 4,000 sections {t4:.2f}s (ratio {t4 / t1:.1f}, want < 10)"
    assert t4 < 30, f"read_html of a 4,000-section page took {t4:.2f}s"  # generous absolute backstop


@pytest.mark.slow
def test_live_product_page_read_is_fast(env):
    async def go():
        async with await env.browser.open_page(env.base + "/products/dune-gradient-print.html") as p:
            await read(p)  # warm
            t = time.perf_counter()
            await read(p)
            return (time.perf_counter() - t) * 1000

    ms = env.run(go())
    assert ms < 150, f"{ms:.0f} ms"


# ------------------------------------------------------------------ covered controls (Test 2 rehearsal, finding 1)

PRODUCT = "/products/dune-gradient-print.html"


def _names(obs):
    return [(e.role, e.name) for e in obs.elements]


def test_controls_under_the_open_cart_drawer_are_not_listed_and_come_back_when_it_closes(env):
    """The mock store's cart drawer opens with a backdrop over the whole page. A person cannot click what is under
    it, so the reader must not offer it: only the drawer's own controls are listed. The page's prose stays (it is
    still readable through the backdrop)."""
    async def go():
        async with await env.browser.open_page(env.base + PRODUCT) as p:
            before = await read(p)
            await p.raw.click("#add-to-cart")
            opened = await read(p)
            again = await read(p)
            await p.raw.click("#drawer-close")
            closed = await read(p)
            return before, opened, again, closed

    before, opened, again, closed = env.run(go())
    assert ("button", "Add to cart") in _names(before) and ("select", "Size") in _names(before)
    assert _names(opened) == [("button", "Close"), ("link", "View cart"), ("link", "Checkout")]
    drawer = [s for s in opened.sections if s.heading == "Your cart"][0]
    assert {e.section_id for e in opened.elements} == {drawer.id}
    assert not any(n.startswith("Cart (") for _r, n in _names(opened))            # the header's cart link is covered
    assert "$26.00" in opened.text and "Added to cart." in opened.text            # prose under the backdrop stays
    assert ids_in_text(opened.text) == {e.id for e in opened.elements}
    assert opened.text == again.text and opened.obs_hash == again.obs_hash        # deterministic
    # closed again: everything is back under the ids it had before (the cart link's name changed with the count)
    ids = lambda o: {(e.role, e.name): e.id for e in o.elements if not e.name.startswith("Cart (")}
    assert ids(closed) == ids(before) and ("link", "Cart (1)") in _names(closed)


def test_covered_fixture_only_a_real_cover_hides_a_control(env):
    """A control is dropped when a click on it would land on something else, and scrolling cannot fix that. It is
    kept under a fixed bar (scrolling moves it clear), under a layer that lets clicks through, when it is merely
    scrolled out of sight inside a scrollable box, and when it is a link wrapped over two lines (whose box centre
    lies in the paragraph)."""
    env.put("/fx/covered.html", fx_html("covered.html"))
    try:
        obs = env.layout("/fx/covered.html")
    finally:
        env.overrides.pop("/fx/covered.html", None)
    names = [n for _r, n in _names(obs)]
    assert "Behind a panel" not in names
    assert "A panel lies over the button." in obs.text                             # the cover's own text is visible
    for kept in ("Bar link", "Under the sticky bar", "Behind glass", "In a scrolled box",
                 "a link that wraps over two lines here", "In the open"):
        assert kept in names, (kept, names)


def test_locate_agrees_with_read_about_covered_controls(env):
    """``locate`` runs the same walk, so an id read with the drawer open resolves to the same node, and a control
    that is covered now (its id read before the drawer opened) no longer resolves."""
    from ecosim.world.page_reader import locate

    async def go():
        async with await env.browser.open_page(env.base + PRODUCT) as p:
            before = await read(p)
            await p.raw.click("#add-to-cart")
            opened = await read(p)
            add = by_name(before, "Add to cart", "button")
            close = by_name(opened, "Close", "button")
            covered = await locate(p, add.id)
            node = await locate(p, close.id)
            return covered, await node.evaluate("e => e.id")

    covered, close_dom_id = env.run(go())
    assert covered is None and close_dom_id == "drawer-close"
