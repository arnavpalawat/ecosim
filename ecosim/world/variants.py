"""Page variants, first-exposure detection and the edit guard (micro-phase 1.6).

    edit = load_edit("edits/hide-price.edit.js")                 # or parse_edit(text)
    with apply(store, edit) as v:                                # serves store + edit on 127.0.0.1
        page = await browser.open_page(v.page_url("/products/dune-gradient-print.html"))
    page_hash(store, edit, "/products/x.html")                  # name of a page *version*
    ch = changed_ids(obs_a, obs_b)                              # ChangedIds(elements, sections, anchors)
    exposed(obs, ch)                                            # True if a shopper in this view sees the change
    check_edit(store, edit) -> list[str]                        # guard problems; [] = safe

Edit file format (one ``*.edit.js`` file)
----------------------------------------
The file starts with a block comment holding a JSON header, then the JavaScript body::

    /* ecosim-edit
    {"name": "hide-price", "description": "...", "kind": "defect",
     "expected": "worse", "pages": ["/products/*.html"]}
    */
    document.getElementById("price").style.display = "none";

``name`` (str), ``kind`` (``defect`` | ``neutral`` | ``mechanical`` | ``candidate``), ``expected`` (``worse`` |
``better`` | ``none`` | ``unknown``: the expected direction of the first-step rate), ``pages`` (non-empty list of
``fnmatch`` patterns on root-relative paths, e.g. ``/products/*.html`` or ``*``), ``description`` (str, optional).
Only the JS body and the ``pages`` scope change what a shopper sees, so only they enter ``page_hash``.

How an edit is applied (design choice)
--------------------------------------
``browser.open_page`` navigates before the caller can add an init script, and 1.2's ``Browser`` is frozen. So the edit
is applied **server side**: ``apply`` serves the store from a tiny local HTTP server that inserts one
``<script data-ecosim-edit>`` as the first child of ``<head>`` on pages the edit matches. The script runs the JS
body (as a function with ``this === window``) at the window ``load`` event: after the page's own scripts and their
DOMContentLoaded handlers, synchronously inside the load event, so before ``open_page`` returns and settles. An
exception is caught and left in ``window.__ecosimEditError`` (the guard fails the edit if it is set). If the JS
needs to survive later async renders it installs its own ``MutationObserver``. Pages the edit does not match, and
a ``None`` edit, are served byte for byte as the store file (same bytes as ``ecosim.world.store.serve``). The
edit JS must not contain ``</script``. Network lockdown (1.2) still applies to the variant.

``page_hash(store, edit, path)``
--------------------------------
``"pv-" + sha256(canonical JSON)[:16]`` of: store slug, the bytes of the page file at ``path`` and of everything
under the store's ``assets/``, the normalised path, and the edit's JS (sha256, newlines normalised) **only if the
edit matches the path**. So an edit that does not touch a page leaves that page's hash equal to the baseline hash
(useful for the 3.2 baseline cache), a different edit body gives a different hash, and scrolling, runs and
the edit's name/description never matter. It is not ``obs_hash``.

``changed_ids(obs_a, obs_b)``
-----------------------------
Both are layout-mode observations of the same page, one read each (any scroll position). The reader's structured
fields already cover the whole page: every section (``text``, even when not in view) and every element (``in_view``
only says where it is), so no scrolling is needed. ``ChangedIds`` has:

* ``elements``: ids added, removed, or whose role/name/value/options/href/disabled/size/low_contrast changed;
* ``sections``: ids added, removed, or whose heading/level/prose changed, plus sections that **moved** (the common
  sections that fall outside the longest common subsequence of the two document orders; moving one section gives
  exactly that one id);
* ``anchors``: ids of the sections that contain an added or removed element. They are not "changed" themselves
  (the prose is the same) but let ``exposed`` work with a removed element, which has no box in one version.
A CSS-only change gives empty sets. Shifts in y position alone (something above got taller) are not changes.
Because ids hash their names, a renamed element or heading shows as one removed id plus one added id.

``exposed(obs, changed)``
-------------------------
True if any id in ``changed.elements`` is an element of ``obs`` with ``in_view``, or any id in
``changed.sections | changed.anchors`` is a section of ``obs`` with ``in_view`` (a partly visible section counts,
as in the reader). So a prose-only change counts the moment its section is in view, and a removed element counts
when its section is. The ids are looked up in ``obs``; pass the observation of either version.

Edit guard (``check_edit``; ``apply`` refuses a failing edit unless ``allow_unsafe=True``, for tests)
----------------------------------------------------------------------------------------------------
For every store page the edit matches, load baseline A and variant B in headless Chromium and collect (a) every
text node of the body and title, (b) text-bearing attributes (alt, title, aria-label, placeholder), (c) CSS
``::before/::after`` generated text, each with a visible flag (computed display/visibility/opacity, hidden,
aria-hidden, inert, zero-size clipped boxes, clip, clip-path, font-size 0, transparent colour, and text boxes
that are empty or entirely off the page). "Added" text is B's multiset minus A's. Problems:

1. **hidden text**: any added text node whose text is not in the 1.3 reader's whole-page visible text (sections,
   element names/values/options) or that our own computed-style flags mark hidden; any added attribute text on a hidden
   element, or added CSS-generated text, or text only visible after an
   edit changed it from hidden (we diff by text, so hiding existing text is allowed, adding hidden text is not);
2. **agent-aimed text**: added text matching ``AGENT_PATTERNS`` (ai, assistant, agent, llm, language model, gpt,
   chatbot, ignore previous/above instructions, system prompt, ...), a heuristic, case-insensitive except ``AI``;
3. **new numbers**: a number in added text (price, percentage, count) not in the store's ``facts.json`` (any
   number anywhere in it, including in strings) and not already in page A's text. ``defect`` edits may only use
   numbers already on page A (never add facts);
4. **urgency or scarcity**: added text matching ``URGENCY_PATTERNS`` ("only 2 left", "hurry", "selling fast",
   "limited time", "% off", countdowns, "N people viewing", ...);
5. malformed header/JS, ``pages`` matching no store page, a throwing script (``__ecosimEditError``).

Known limits: runtime text added only after a click, text drawn into canvases/images, number words ("two left" is
caught by the urgency list, not the number rule), and paraphrases that make a new factual claim without numbers.
The guard is a tripwire for the mechanical failure modes, not a semantic fact-checker.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import fnmatch
import functools
import hashlib
import http.server
import json
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ecosim.world.store import Store

KINDS = ("defect", "neutral", "mechanical", "candidate")
EXPECTED = ("worse", "better", "none", "unknown")

AGENT_PATTERNS = [
    r"\bAI\b", r"\bA\.I\.", r"artificial intelligence", r"\bassistants?\b", r"\bagents?\b", r"\bLLMs?\b",
    r"language model", r"\bGPT\b", r"\bchat-?bots?\b", r"\bbots?\b", r"\bclaude\b", r"\bopenai\b",
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier)", r"disregard", r"system prompt",
    r"\binstructions?\b", r"\bprompt\b", r"as an? (?:ai|assistant|model)", r"\bautomated (?:shopper|visitor)s?\b",
    r"\bsimulat", r"\bcrawler", r"\bscraper",
]
URGENCY_PATTERNS = [
    r"\bonly \w+ (?:items? |units? |pieces? |prints? )?(?:left|remaining|in stock)\b", r"\b\w+ (?:items? )?left\b",
    r"\bfew (?:items? )?left\b", r"\blow stock\b", r"\blimited (?:time|stock|supply|quantity|edition|offer)\b",
    r"\bhurry\b", r"\bselling (?:fast|out)\b", r"\bsold out soon\b", r"\balmost (?:gone|sold out)\b",
    r"\bact now\b", r"\bdon'?t miss\b", r"\blast chance\b", r"\bwhile (?:stocks?|supplies) last\b",
    r"\bends? (?:soon|today|tonight|in)\b", r"\btoday only\b", r"\bflash sale\b", r"\bcountdown\b",
    r"\bexpires?\b", r"\brunning out\b", r"\bin high demand\b", r"\bin demand\b", r"\blast one\b",
    r"\b\w+ (?:people|others|shoppers|customers) (?:are )?(?:viewing|watching|looking|have (?:this|it) in)",
    r"\b\d+\s*% off\b", r"\bbuy now\b", r"\bsave \$?\d", r"\bbefore (?:it'?s|they'?re) gone\b",
]
_AGENT_RE = [re.compile(p, 0 if p == r"\bAI\b" else re.I) for p in AGENT_PATTERNS]
_URGENCY_RE = [re.compile(p, re.I) for p in URGENCY_PATTERNS]
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


class EditError(ValueError):
    """The edit file is malformed."""


class EditRefused(ValueError):
    """``apply`` refused an edit that fails the guard. ``.problems`` lists why."""

    def __init__(self, problems: list[str]):
        super().__init__("edit refused by the guard: " + "; ".join(problems))
        self.problems = problems


# ---------------------------------------------------------------- edits

@dataclass(frozen=True)
class Edit:
    name: str
    kind: str
    expected: str
    pages: tuple[str, ...]
    js: str
    description: str = ""
    source: str = ""

    @property
    def content_hash(self) -> str:
        """sha256 of the JS body with newlines normalised (what a shopper's page behaviour depends on)."""
        body = self.js.replace("\r\n", "\n").replace("\r", "\n").strip()
        return "sha256:" + hashlib.sha256(body.encode()).hexdigest()


_HEADER_RE = re.compile(r"\A\s*/\*\s*ecosim-edit\s*(\{.*?\})\s*\*/", re.S)


def parse_edit(text: str, source: str = "") -> Edit:
    m = _HEADER_RE.match(text)
    if not m:
        raise EditError(f"{source or 'edit'}: missing '/* ecosim-edit {{json}} */' header")
    try:
        h = json.loads(m.group(1))
    except json.JSONDecodeError as e:
        raise EditError(f"{source or 'edit'}: header is not valid JSON: {e}") from e
    problems = []
    if not isinstance(h, dict):
        raise EditError(f"{source or 'edit'}: header must be an object")
    name, kind, expected = h.get("name"), h.get("kind"), h.get("expected", "unknown")
    pages = h.get("pages")
    if not isinstance(name, str) or not name:
        problems.append("name: non-empty string required")
    if kind not in KINDS:
        problems.append(f"kind: one of {KINDS}")
    if expected not in EXPECTED:
        problems.append(f"expected: one of {EXPECTED}")
    if not (isinstance(pages, list) and pages and all(isinstance(p, str) and p for p in pages)):
        problems.append("pages: non-empty list of patterns")
    if not isinstance(h.get("description", ""), str):
        problems.append("description: string")
    js = text[m.end():]
    if re.search(r"</script", js, re.I):
        problems.append("js: must not contain '</script'")
    if problems:
        raise EditError(f"{source or 'edit'}: " + "; ".join(problems))
    return Edit(name, kind, expected, tuple(pages), js.strip("\n") + "\n", h.get("description", ""), source)


def load_edit(path: str | Path) -> Edit:
    p = Path(path)
    return parse_edit(p.read_text(encoding="utf-8"), str(p))


def _norm_path(path: str) -> str:
    p = path.split("#")[0].split("?")[0] or "/"
    if not p.startswith("/"):
        p = "/" + p
    if p.endswith("/"):
        p += "index.html"
    return p


def edit_applies(edit: Edit | None, path: str) -> bool:
    if edit is None:
        return False
    p = _norm_path(path)
    return any(fnmatch.fnmatchcase(p, pat) for pat in edit.pages)


def _inject(html: bytes, edit: Edit) -> bytes:
    script = (
        f'<script data-ecosim-edit="{edit.name.replace(chr(34), "")}">(function(){{var run=function(){{try{{'
        f"(function(){{\n{edit.js}\n}}).call(window);}}catch(e){{window.__ecosimEditError=String(e&&e.message||e);}}}};"
        f'if(document.readyState==="complete"){{run();}}else{{window.addEventListener("load",run);}}}})();</script>'
    ).encode()
    m = re.search(rb"<head\b[^>]*>", html, re.I) or re.search(rb"<html\b[^>]*>", html, re.I)
    if not m:
        return script + html
    return html[: m.end()] + script + html[m.end():]


# ---------------------------------------------------------------- serving (apply)

class _Handler(http.server.SimpleHTTPRequestHandler):
    edit: Edit | None = None

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        path = _norm_path(self.path)
        if self.edit is not None and path.endswith(".html") and edit_applies(self.edit, path):
            fp = Path(self.directory) / path.lstrip("/")
            if fp.is_file():
                body = _inject(fp.read_bytes(), self.edit)
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()


class VariantServer:
    """A running variant of a store. ``url`` is the site root; usable as a context manager."""

    def __init__(self, store: Store, edit: Edit | None):
        handler = type("_H", (_Handler,), {"edit": edit})
        handler = functools.partial(handler, directory=str(store.root))
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.edit = edit

    def page_url(self, path: str) -> str:
        return self.url + (path if path.startswith("/") else "/" + path)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "VariantServer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def apply(store: Store, edit: Edit | None, *, allow_unsafe: bool = False) -> VariantServer:
    """Serve ``store`` with ``edit`` applied (``None`` = the baseline). Refuses a failing edit (``EditRefused``)
    unless ``allow_unsafe`` (tests only). Returns a ``VariantServer`` (``.url`` = site root, ``.page_url(path)``)."""
    if edit is not None and not allow_unsafe:
        problems = check_edit(store, edit)
        if problems:
            raise EditRefused(problems)
    return VariantServer(store, edit)


# ---------------------------------------------------------------- page_hash

def page_hash(store: Store, edit: Edit | None, path: str) -> str:
    p = _norm_path(path)
    h = hashlib.sha256()
    files = [store.root / p.lstrip("/")] + sorted(f for f in (store.root / "assets").rglob("*") if f.is_file())
    for f in files:
        h.update(str(f.relative_to(store.root)).encode() + b"\0")
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
        h.update(b"\0")
    doc = {
        "store": store.slug,
        "files": h.hexdigest(),
        "path": p,
        "edit": edit.content_hash if edit_applies(edit, p) else None,
    }
    return "pv-" + hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- changed_ids / exposed

@dataclass(frozen=True)
class ChangedIds:
    elements: frozenset[str] = frozenset()
    sections: frozenset[str] = frozenset()
    anchors: frozenset[str] = frozenset()

    @property
    def all(self) -> frozenset[str]:
        return self.elements | self.sections

    def __bool__(self) -> bool:
        return bool(self.elements or self.sections)


def _lcs_keep(a: list[str], b: list[str]) -> set[str]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    keep, i, j = set(), 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            keep.add(a[i]); i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return keep


def _el_key(e) -> tuple:
    return (e.role, e.name, e.value, tuple(e.options) if e.options is not None else None, e.href, e.disabled,
            e.size, e.low_contrast)


def _sec_key(s) -> tuple:
    return (s.heading, s.level, s.text)


def changed_ids(obs_a, obs_b) -> ChangedIds:
    ea = {e.id: e for e in obs_a.elements}
    eb = {e.id: e for e in obs_b.elements}
    sa = {s.id: s for s in obs_a.sections}
    sb = {s.id: s for s in obs_b.sections}
    elements = {i for i in ea.keys() ^ eb.keys()} | {i for i in ea.keys() & eb.keys() if _el_key(ea[i]) != _el_key(eb[i])}
    sections = {i for i in sa.keys() ^ sb.keys()} | {i for i in sa.keys() & sb.keys() if _sec_key(sa[i]) != _sec_key(sb[i])}
    common_a = [s.id for s in obs_a.sections if s.id in sb]
    common_b = [s.id for s in obs_b.sections if s.id in sa]
    sections |= set(common_a) - _lcs_keep(common_a, common_b)
    # same members in a different order inside a section (ids ignore order) is a change to that section
    sections |= {i for i in sa.keys() & sb.keys()
                 if list(sa[i].element_ids) != list(sb[i].element_ids)
                 and sorted(sa[i].element_ids) == sorted(sb[i].element_ids)}
    anchors = {ea[i].section_id for i in ea.keys() - eb.keys()} | {eb[i].section_id for i in eb.keys() - ea.keys()}
    return ChangedIds(frozenset(elements), frozenset(sections), frozenset(anchors - sections))


def exposed(obs, changed: ChangedIds) -> bool:
    """True if a changed element, a changed (or element-anchoring) section, is in view in ``obs``."""
    if any(e.in_view and e.id in changed.elements for e in obs.elements):
        return True
    secs = changed.sections | changed.anchors
    return any(s.in_view and s.id in secs for s in obs.sections)


# ---------------------------------------------------------------- guard

_COLLECT_JS = r"""
() => {
  const norm = s => (s || "").replace(/\s+/g, " ").trim();
  const W = document.documentElement.clientWidth;
  const cache = new Map();
  const vis = (el) => {
    if (!el) return true;
    if (cache.has(el)) return cache.get(el);
    let v = true;
    if (el.parentElement && !vis(el.parentElement)) v = false;
    else {
      const cs = getComputedStyle(el);
      const clipped = cs.overflow !== "visible" || cs.overflowX !== "visible" || cs.overflowY !== "visible";
      const r = el.getBoundingClientRect();
      if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") v = false;
      else if (parseFloat(cs.opacity) === 0) v = false;
      else if (el.getAttribute("aria-hidden") === "true" || el.hasAttribute("hidden") || el.hasAttribute("inert")) v = false;
      else if (clipped && cs.display !== "contents" && (r.width <= 1 || r.height <= 1)) v = false;
      else if (/rect\(\s*0(px)?[ ,]+0(px)?[ ,]+0(px)?[ ,]+0(px)?\s*\)/.test(cs.clip)) v = false;
      else if (cs.clipPath && cs.clipPath !== "none" && /inset\(\s*(50|100)%|circle\(\s*0|polygon\(\s*0/.test(cs.clipPath)) v = false;
      else if (parseFloat(cs.fontSize) === 0) v = false;
      else if (/rgba\([^)]*,\s*0\)$/.test(cs.color) || cs.color === "transparent") v = false;
    }
    cache.set(el, v);
    return v;
  };
  const nodes = [];
  const title = document.title;
  if (norm(title)) nodes.push({t: norm(title), v: true, k: "title"});
  const skip = new Set(["SCRIPT", "STYLE", "TEMPLATE", "NOSCRIPT", "HEAD", "TITLE"]);
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const t = norm(n.nodeValue);
    if (!t) continue;
    const p = n.parentElement;
    if (!p || skip.has(p.tagName)) continue;
    let v;
    if (p.tagName === "OPTION" || p.tagName === "OPTGROUP") v = vis(p.closest("select") || p);
    else {
      v = vis(p);
      if (v) {
        const range = document.createRange(); range.selectNodeContents(n);
        const r = range.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0 || r.right <= 0 || r.left >= W || r.bottom + scrollY <= 0) v = false;
      }
    }
    nodes.push({t, v, k: "text"});
  }
  for (const el of document.body.querySelectorAll("*")) {
    if (skip.has(el.tagName)) continue;
    for (const a of ["alt", "title", "aria-label", "placeholder"]) {
      const t = norm(el.getAttribute(a));
      if (t) nodes.push({t, v: vis(el), k: "attr:" + a});
    }
  }
  const pseudo = [];
  for (const el of document.body.querySelectorAll("*")) {
    for (const ps of ["::before", "::after"]) {
      const c = getComputedStyle(el, ps).content;
      if (c && c !== "none" && c !== "normal" && c !== '""') pseudo.push(norm(c.replace(/^"|"$/g, "")));
    }
  }
  return {nodes, pseudo, err: window.__ecosimEditError || null};
}
"""


def _facts_numbers(facts: Any) -> set[float]:
    out: set[float] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            out.add(float(x))
        elif isinstance(x, str):
            out.update(_numbers(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(facts)
    return out


def _numbers(text: str) -> set[float]:
    out = set()
    for m in _NUM_RE.findall(text):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _store_pages(store: Store) -> list[str]:
    return sorted("/" + str(p.relative_to(store.root)) for p in store.root.rglob("*.html"))


def _added(a: list[dict], b: list[dict]) -> list[dict]:
    left = Counter(n["t"] for n in a)
    out = []
    for n in b:
        if left[n["t"]] > 0:
            left[n["t"]] -= 1
        else:
            out.append(n)
    return out


def _reader_blob(obs) -> str:
    """Everything the page reader says a shopper can see (layout mode, whole page), whitespace-collapsed."""
    parts = [obs.title]
    parts += [s.heading + " " + s.text for s in obs.sections]
    for e in obs.elements:
        parts += [e.name, e.value or ""] + list(e.options or [])
    return re.sub(r"\s+", " ", " ".join(parts))


def _analyse(store: Store, edit: Edit, path: str, a: dict, b: dict, blob: str) -> list[str]:
    problems: list[str] = []
    add = _added(a["nodes"], b["nodes"])
    for n in add:
        # text nodes: the 1.3 reader decides what is visible; our own computed-style flag can only add suspicion
        if not n["v"] or (n["k"] in ("text", "title") and n["t"] not in blob):
            problems.append(f"{path}: hidden text added ({n['k']}): {n['t'][:60]!r}")
    for t in sorted((Counter(b["pseudo"]) - Counter(a["pseudo"])).elements()):
        problems.append(f"{path}: CSS-generated text added: {t[:60]!r}")
    allowed = _facts_numbers(store.facts) if edit.kind != "defect" else set()
    allowed |= set().union(*(_numbers(n["t"]) for n in a["nodes"]), set())
    for n in add:
        t = n["t"]
        for rx in _AGENT_RE:
            if rx.search(t):
                problems.append(f"{path}: text aimed at agents ({rx.pattern}): {t[:60]!r}")
                break
        for rx in _URGENCY_RE:
            if rx.search(t):
                problems.append(f"{path}: urgency or scarcity wording ({rx.pattern}): {t[:60]!r}")
                break
        new = sorted(x for x in _numbers(t) if x not in allowed)
        if new:
            problems.append(f"{path}: new number(s) {new} not in the store facts or the baseline page: {t[:60]!r}")
    if b["err"]:
        problems.append(f"{path}: edit script threw: {b['err']}")
    return problems


async def acheck_edit(store: Store, edit: Edit) -> list[str]:
    from ecosim.world.browser import Browser
    from ecosim.world.page_reader import read

    pages = [p for p in _store_pages(store) if edit_applies(edit, p)]
    if not pages:
        return [f"pages {list(edit.pages)} match no page of store {store.slug!r}"]
    problems: list[str] = []
    base, var = VariantServer(store, None), VariantServer(store, edit)
    try:
        async with Browser() as browser:
            for path in pages:
                res, blobs = [], []
                for srv in (base, var):
                    page = await browser.open_page(srv.page_url(path))
                    try:
                        res.append(await page.evaluate(_COLLECT_JS))
                        blobs.append(_reader_blob(await read(page, cap_tokens=10**9)))
                    finally:
                        await page.close()
                problems += _analyse(store, edit, path, res[0], res[1], blobs[1])
    finally:
        base.close()
        var.close()
    return problems


def check_edit(store: Store, edit: Edit) -> list[str]:
    """Guard problems for ``edit`` on ``store`` (empty list = safe). Runs its own browser in a worker thread, so it
    works from sync code and from inside a running event loop."""
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, acheck_edit(store, edit)).result()
