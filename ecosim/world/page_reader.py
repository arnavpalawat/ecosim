"""Page reader (micro-phase 1.3): turns a page into what a simulated shopper *sees*. Contract: docs/reader.md.

    obs = await read(page, cap_tokens=4000)          # live page (PageHandle or Playwright Page): "layout" mode
    obs = read_html(html, url="", cap_tokens=4000)   # static HTML string, stdlib html.parser only: "static" mode

Architecture (why ids match across modes)
-----------------------------------------
Both modes only *tokenise* the page. Layout mode does this in one ``page.evaluate`` call (a DOM walk in JS that
returns plain data); static mode does it with ``html.parser``. Both emit the **same token stream** (container
open/close, heading start/end, text, block boundary, element) plus the list of visible ``<label>``s. Everything
after that is shared Python: section assembly, accessible-name resolution, href normalisation, id derivation,
rendering and capping. So an element's id is a pure function of (section heading, level, ordinal), role,
accessible name, href path and ordinal; it never sees classes, styles or DOM indices.

Choices where the spec leaves room (all deterministic, all applied identically in both modes)
----------------------------------------------------------------------------------------------
* Section id hashes (heading, level, container tag, ordinal among sections sharing all three). The tag is an
  addition to the spec formula: without it an offscreen skip link (an untitled loose section static mode sees but
  layout mode drops) shifts every untitled header/nav/footer ordinal and the two modes disagree.
* Containers: header, nav, section, article, aside, footer, and ``dialog[open]`` (``main`` is not one). A
  container's heading is the first visible h1-h6 that is directly inside it (not inside a nested container).
  That heading is not repeated in the section prose. Loose content (outside any container) is grouped under
  the latest loose h1-h3 (which starts a new section), else a leading untitled section. Container sections are always kept
  (even when empty); a loose section with no heading, prose or element is dropped.
* Prose: text nodes outside interactive elements, joined per block-level tag boundary (tag list ``_BLOCK``,
  never computed CSS display, so both modes agree), whitespace collapsed, paragraphs joined by one space.
* Interactive elements: ``a[href]`` link; button, ``input`` button/submit/reset/image; select; textarea and
  text-like inputs textbox; ``number``/``range`` number; checkbox; radio. ``input`` of type hidden/file/color is
  ignored. An interactive element is a leaf: its text is its name and is not prose.
* Accessible name (visible first): visible text content (an input button's value; submit/reset default to
  "Submit"/"Reset"), then labels (``label[for=id]`` plus a wrapping label without ``for``, in document order,
  nested interactive text excluded), and only if both are empty aria-label, alt (own or first visible inner
  ``img``), title, placeholder.
* href: resolved against the page URL; same-origin and relative links become path + query; other schemes
  (mailto:, javascript:) and other origins stay as written. The id hashes the path only.
* Values are whitespace-collapsed. A select without a ``selected`` option shows the first non-disabled option.
* Rendering: element notes follow the main part of the line; ``| options: ...`` is appended after the value.
  ``OUTLINE`` is omitted when no section has a heading. ``VIEW`` lists in-view headings, or ``(none)``. No
  trailing newline.
* Truncation adds one extra last-resort step after the four in the spec (step 5): if stages 1-4 still leave
  the text over the cap, removable elements (never the protected buttons/selects/inputs) are dropped from the
  end of the page backward. ``omitted_chars`` = len(untruncated text) - len(text before the marker line).

Layout-mode visibility (section 3 of the spec), per element, via computed style and its box
-------------------------------------------------------------------------------------------
Whole subtree excluded: display:none; aria-hidden="true"; ``inert``; opacity:0 (so every descendant is gone);
zero width/height with overflow not visible; a box <= 1x1 px with overflow not visible; ``clip`` to a zero rect;
``clip-path`` that clips to nothing (inset covering the box, circle(0), degenerate polygon).
The element and its own text only (children are judged on their own): computed visibility hidden/collapse (a
child may override with visible, as CSS does), a zero-size box with overflow visible, a box entirely off the
page (right of the viewport width, above page y=0, or, an addition to the spec, left of x=0, which catches
``left:-999px`` skip links). Text nodes are additionally dropped when their own rendered box is empty or
off-page (catches ``text-indent:-9999px``). "Page width" is the viewport width.

Covered controls (docs/reader.md section 8): an interactive element is not emitted when a click at the centre of
its box would land on something else (``covered`` in the JS walk: ``elementFromPoint``, with the element, its
descendants, its ancestors and its own label counting as itself). A fixed layer covers a control only if it also
covers the middle of the viewport (a modal's backdrop does, a sticky bar does not); a control scrolled out of
sight inside a scrollable box is not judged. Prose is never dropped for being covered.

Size classes (``Element.size``), from the box (w x h px) and computed font size (px)
-------------------------------------------------------------------------------------
small  if min(w, h) < 16, or area < 600, or font < 12
large  else if area >= 6000, or font >= 20
medium otherwise (never printed)

Contrast (``Element.low_contrast``)
------------------------------------
WCAG relative-luminance ratio between the computed text colour and the nearest non-transparent background found
walking up from the element (semi-transparent layers are composited over what is below, ending on white; background
images and gradients are ignored). low_contrast = ratio < 4.5, or < 3 for large text (>= 24 px, or >= 18.66 px
and bold). Checkboxes and radios are never low contrast, nor is a disabled control still showing the browser's default
disabled colour (WCAG exempts inactive components). Opacity is not folded in.

Viewport (layout mode): ``scrolled_pct`` = round(100 * scroll_y / (page_height - height)), 0 if the page fits.
A section/element is in view if its box overlaps the viewport vertically; ``above`` if it ends at or above
the viewport top, else ``below``.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

__all__ = ["Observation", "Section", "Element", "Viewport", "read", "read_html", "locate"]

# --------------------------------------------------------------------------- public types


@dataclass(frozen=True)
class Viewport:
    width: int
    height: int
    scroll_y: int
    page_height: int
    scrolled_pct: int


@dataclass(frozen=True)
class Section:
    id: str
    heading: str
    level: int
    text: str
    element_ids: list
    y_top: int | None = None
    y_bottom: int | None = None
    in_view: bool | None = None
    position: str | None = None
    tag: str = ""   # container tag (header, nav, main, section, article, aside, footer, dialog); "" = loose section


@dataclass(frozen=True)
class Element:
    id: str
    section_id: str
    role: str
    name: str
    value: str | None
    options: list | None
    href: str | None
    disabled: bool
    in_view: bool | None = None
    size: str | None = None
    low_contrast: bool | None = None
    y: int | None = None
    box: tuple | None = None


@dataclass(frozen=True)
class Observation:
    url: str
    title: str
    mode: str
    sections: list
    elements: list
    viewport: Viewport | None
    text: str
    token_estimate: int
    truncated: bool
    omitted_chars: int
    obs_hash: str

    def to_dict(self) -> dict:
        def fix(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: fix(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [fix(v) for v in x]
            return x

        return fix(asdict(self))


# --------------------------------------------------------------------------- shared constants

_CONTAINERS = ("header", "nav", "section", "article", "aside", "footer", "dialog")
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_SKIP = ("script", "style", "template", "noscript", "svg", "head", "iframe", "object", "embed", "canvas", "math")
_BLOCK = (
    "html body div p ul ol li dl dt dd table thead tbody tfoot tr td th caption section article aside header footer "
    "nav main form fieldset legend blockquote pre figure figcaption address details summary hr br dialog menu "
    "hgroup center h1 h2 h3 h4 h5 h6"
).split()
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
# input type -> role; None means "not an element". Types absent from the table are text boxes.
_INPUT_ROLES = {
    "button": "button", "submit": "button", "reset": "button", "image": "button",
    "checkbox": "checkbox", "radio": "radio", "number": "number", "range": "number",
    "hidden": None, "file": None, "color": None,
}
_CFG = {
    "block": _BLOCK, "containers": list(_CONTAINERS), "skip": list(_SKIP), "input_roles": _INPUT_ROLES,
}

_SMALL_SIDE, _SMALL_AREA, _SMALL_FONT = 16, 600, 12
_LARGE_AREA, _LARGE_FONT = 6000, 20
_MAX_PER_SECTION = 15
_PROSE_STATIC_CHARS = 300

_WS = re.compile(r"\s+")


def _collapse(s: str | None) -> str:
    return _WS.sub(" ", s or "").strip()


# --------------------------------------------------------------------------- live tokeniser (one evaluate)

_JS = r"""
(cfg) => {
  const BLOCK = new Set(cfg.block), CONT = new Set(cfg.containers), SKIP = new Set(cfg.skip);
  const IR = cfg.input_roles;
  const W = !!cfg.nodes, nodes = [];   // locate(): remember DOM nodes by index; read() leaves this off
  const sx = window.scrollX, sy = window.scrollY, vw = window.innerWidth, vh = window.innerHeight;
  const pageW = document.documentElement.clientWidth || vw;
  const toks = [], labels = [];
  const cls = new Map(), rects = new Map(), styles = new Map();
  const style = (n) => { let s = styles.get(n); if (!s) { s = getComputedStyle(n); styles.set(n, s); } return s; };
  const R = (r) => [Math.round(r.left + sx), Math.round(r.top + sy), Math.round(r.width), Math.round(r.height)];
  const pageH = Math.max(document.documentElement.scrollHeight, vh);
  const parentOf = (el) => el.parentElement;

  // inside (or being) a position:fixed box: bounds are viewport-relative, not page-relative
  const fixedMemo = new Map();
  function fixedCtx(el) {
    if (!el) return false;
    let f = fixedMemo.get(el);
    if (f === undefined) { f = style(el).position === 'fixed' || fixedCtx(parentOf(el)); fixedMemo.set(el, f); }
    return f;
  }
  const offPage = (r, fixed) => fixed
    ? (r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw)
    : ((r.left + sx + r.width <= 0) || (r.left + sx >= pageW) || (r.top + sy + r.height <= 0) || (r.top + sy >= pageH));

  // Region (viewport coords [l,t,r,b], +-Infinity = unclipped axis) that ancestors with overflow hidden|clip leave
  // visible to an element's box. Scrollable (auto|scroll) ancestors do not clip: a human can scroll them.
  const clipMemo = new Map(), contentMemo = new Map();
  const isect = (a, b) => !a ? b : !b ? a : [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])];
  function ownClip(p) {
    const t = p.localName;
    if (t === 'html' || t === 'body') return null;
    const cs = style(p);
    if (cs.display.startsWith('inline') && cs.display !== 'inline-block' && cs.display !== 'inline-flex' && cs.display !== 'inline-grid') return null;
    const cx = cs.overflowX === 'hidden' || cs.overflowX === 'clip', cy = cs.overflowY === 'hidden' || cs.overflowY === 'clip';
    if (!cx && !cy) return null;
    const r = p.getBoundingClientRect();
    const l = r.left + p.clientLeft, tp = r.top + p.clientTop;
    return [cx ? l : -Infinity, cy ? tp : -Infinity, cx ? l + p.clientWidth : Infinity, cy ? tp + p.clientHeight : Infinity];
  }
  function regionFor(n) {   // region applying to n's own box
    if (clipMemo.has(n)) return clipMemo.get(n);
    let res = null;
    const cs = style(n);
    if (cs.position !== 'fixed') {
      let p = parentOf(n);
      if (cs.position === 'absolute') {
        while (p && style(p).position === 'static' && style(p).transform === 'none' && style(p).filter === 'none') p = parentOf(p);
      }
      if (p) res = contentRegion(p);
    }
    clipMemo.set(n, res);
    return res;
  }
  function contentRegion(p) {   // region applying to p's children
    if (contentMemo.has(p)) return contentMemo.get(p);
    const res = isect(regionFor(p), ownClip(p));
    contentMemo.set(p, res);
    return res;
  }
  const clippedAway = (reg, r) => !!reg && (Math.min(r.right, reg[2]) - Math.max(r.left, reg[0]) <= 0 || Math.min(r.bottom, reg[3]) - Math.max(r.top, reg[1]) <= 0);
  const closedDetails = (el) => el.localName === 'details' && !el.open;
  const hiddenAria = (el) => (el.getAttribute('aria-hidden') || '').trim().toLowerCase() === 'true';

  function roleOf(el) {
    const t = el.localName;
    if (t === 'a') return el.hasAttribute('href') ? 'link' : null;
    if (t === 'button') return 'button';
    if (t === 'select') return 'select';
    if (t === 'textarea') return 'textbox';
    if (t === 'input') {
      const ty = (el.type || 'text').toLowerCase();
      return Object.prototype.hasOwnProperty.call(IR, ty) ? IR[ty] : 'textbox';
    }
    return null;
  }

  function zeroClip(cs, r) {
    const c = cs.clip;
    if (c && c.startsWith('rect(')) {
      const n = c.slice(5, -1).split(/[\s,]+/).filter(Boolean).map(parseFloat);
      if (n.length === 4 && !n.some(isNaN) && (n[2] <= n[0] || n[1] <= n[3])) return true;
    }
    const p = cs.clipPath;
    if (p && p !== 'none') {
      let m = /^inset\(([^)]*)\)/.exec(p);
      if (m) {
        const v = m[1].split(/\s+round\s+/)[0].trim().split(/\s+/);
        const num = (s, full) => s.endsWith('%') ? parseFloat(s) / 100 * full : parseFloat(s);
        let t, rr, b, l;
        if (v.length === 1) { t = rr = b = l = v[0]; }
        else if (v.length === 2) { t = b = v[0]; rr = l = v[1]; }
        else if (v.length === 3) { t = v[0]; rr = l = v[1]; b = v[2]; }
        else { [t, rr, b, l] = v; }
        if (num(t, r.height) + num(b, r.height) >= r.height || num(l, r.width) + num(rr, r.width) >= r.width) return true;
      }
      if (/^circle\(\s*0(px|%)?\s*(at[^)]*)?\)/.test(p)) return true;
      m = /^polygon\(([^)]*)\)/.exec(p);
      if (m) { const pts = m[1].split(',').map(s => s.trim().replace(/^(nonzero|evenodd)\s*/, '')); if (pts.length && pts.every(x => x === pts[0])) return true; }
    }
    return false;
  }

  // 2 = whole subtree excluded, 1 = this element and its own text excluded (children judged alone), 0 = visible
  function classify(el) {
    let c = cls.get(el);
    if (c === undefined) { c = classify0(el); cls.set(el, c); }
    return c;
  }
  function classify0(el) {
    const cs = style(el);
    if (cs.display === 'none') return 2;
    if (hiddenAria(el) || el.hasAttribute('inert')) return 2;
    if (parseFloat(cs.opacity) === 0) return 2;
    const par = parentOf(el);
    if (par) {   // closed <details> shows only its first <summary>; content-visibility:hidden hides the content
      if (closedDetails(par) && !(el.localName === 'summary' && el === par.querySelector(':scope > summary'))) return 2;
      if (style(par).contentVisibility === 'hidden') return 2;
    }
    const vis = cs.visibility;
    if (cs.display === 'contents') { rects.set(el, null); return (vis === 'hidden' || vis === 'collapse') ? 1 : 0; }
    let r = el.getBoundingClientRect();
    if ((r.width <= 0 || r.height <= 0) && (el.localName === 'a' || el.localName === 'button')) {
      const rg = document.createRange(); rg.selectNodeContents(el);
      const r2 = rg.getBoundingClientRect();
      if (r2.width > 0 && r2.height > 0) r = r2;
    }
    rects.set(el, r);
    if (zeroClip(cs, r)) return 2;
    const clips = cs.overflowX !== 'visible' || cs.overflowY !== 'visible';
    if (clips && r.width <= 1 && r.height <= 1) return 2;
    if (r.width <= 0 || r.height <= 0) return clips ? 2 : 1;
    if (vis === 'hidden' || vis === 'collapse') return 1;
    if (offPage(r, fixedCtx(el))) return 1;
    if (clippedAway(regionFor(el), r)) return 1;
    return 0;
  }

  // text node (parent p): page rect, or false when it has no rendered box, is off the page or is clipped away
  const textOk = (n, p) => {
    const rg = document.createRange(); rg.selectNodeContents(n);
    const r = rg.getBoundingClientRect();
    if (!(r.width > 0 && r.height > 0) || offPage(r, fixedCtx(p)) || clippedAway(contentRegion(p), r)) return false;
    return R(r);
  };

  // Invisible ink: text colour (or -webkit-text-fill-color) with alpha 0, or contrast < 1.1 against its background.
  // Not applied over background images/gradients or with a text-shadow (we cannot judge those), nor to
  // background-clip:text gradient text.
  const inkMemo = new Map();
  function inkOk(el) {
    let v = inkMemo.get(el);
    if (v === undefined) { v = !inkInvisible(el); inkMemo.set(el, v); }
    return v;
  }
  function inkInvisible(el) {
    const cs = style(el);
    const clipText = cs.webkitBackgroundClip === 'text' || cs.backgroundClip === 'text';
    const c0 = parseColor(cs.color), f = parseColor(cs.webkitTextFillColor || cs.color);
    if (!clipText && (c0[3] === 0 || f[3] === 0)) return true;
    if (clipText || cs.textShadow !== 'none') return false;
    const eb = effBg(el);
    if (eb.img) return false;
    const fg = [0, 1, 2].map(k => f[3] * f[k] + (1 - f[3]) * eb.bg[k]);
    const a = lum(fg), b = lum(eb.bg);
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05) < 1.1;
  }

  // visible text of a subtree (raw; Python collapses). skipIA: leave out nested interactive elements.
  function collect(root, skipIA) {
    const parts = []; let alt = '';
    (function rec(el, vis) {
      if (closedDetails(el) || style(el).contentVisibility === 'hidden') vis = false;
      for (let n = el.firstChild; n; n = n.nextSibling) {
        if (n.nodeType === 3) { if (vis && (!/\S/.test(n.nodeValue) || inkOk(el))) parts.push(n.nodeValue); continue; }
        if (n.nodeType !== 1) continue;
        const t = n.localName;
        if (SKIP.has(t)) continue;
        const c = classify(n);
        if (c === 2) continue;
        if (skipIA && roleOf(n)) continue;
        if (t === 'img') { if (c === 0 && !alt) alt = n.getAttribute('alt') || ''; continue; }
        const blk = BLOCK.has(t);
        if (blk) parts.push(' ');
        rec(n, c === 0);
        if (blk) parts.push(' ');
      }
    })(root, true);
    return { text: parts.join(''), alt };
  }

  let cvs = null;
  function parseColor(s) {
    const m = /^rgba?\(([^)]*)\)$/.exec((s || '').trim());
    if (m) {
      const p = m[1].split(/[\s,\/]+/).filter(Boolean);
      if (p.length >= 3) {
        let a = 1;
        if (p.length > 3) a = p[3].endsWith('%') ? parseFloat(p[3]) / 100 : parseFloat(p[3]);
        return [parseFloat(p[0]), parseFloat(p[1]), parseFloat(p[2]), isNaN(a) ? 1 : a];
      }
    }
    try {
      if (!cvs) { cvs = document.createElement('canvas'); cvs.width = cvs.height = 1; }
      const g = cvs.getContext('2d', { willReadFrequently: true });
      g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = s; g.fillRect(0, 0, 1, 1);
      const d = g.getImageData(0, 0, 1, 1).data;
      return [d[0], d[1], d[2], d[3] / 255];
    } catch (e) { return [0, 0, 0, 1]; }
  }
  const lum = (c) => { const f = c.map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]; };
  const bgMemo = new Map();
  function effBg(el) {   // nearest non-transparent background (layers composited over white); img: a background image sits in the way
    let o = bgMemo.get(el);
    if (o) return o;
    const layers = []; let img = false;
    for (let n = el; n; n = n.parentElement) {
      const cs = style(n);
      if (cs.backgroundImage !== 'none') img = true;
      const b = parseColor(cs.backgroundColor);
      if (b[3] > 0) { layers.push(b); if (b[3] >= 1) break; }
    }
    let bg = [255, 255, 255];
    for (let i = layers.length - 1; i >= 0; i--) { const l = layers[i]; bg = [0, 1, 2].map(k => l[3] * l[k] + (1 - l[3]) * bg[k]); }
    o = { bg, img }; bgMemo.set(el, o);
    return o;
  }
  function lowContrast(el, cs) {
    const bg = effBg(el).bg;
    const f0 = parseColor(cs.color);
    const fg = [0, 1, 2].map(k => f0[3] * f0[k] + (1 - f0[3]) * bg[k]);
    const a = lum(fg), b = lum(bg);
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const px = parseFloat(cs.fontSize) || 16;
    const w = cs.fontWeight === 'bold' ? 700 : (parseInt(cs.fontWeight, 10) || 400);
    const large = px >= 24 || (px >= 18.66 && w >= 700);
    return ratio < (large ? 3 : 4.5);
  }

  // Chromium's default text colour for disabled controls is rgba(16,16,16,0.3): WCAG exempts inactive components,
  // so that browser default is not flagged. An author-set colour on a disabled control is still measured.
  const uaDisabled = (cs) => { const c = parseColor(cs.color); return c[0] === 16 && c[1] === 16 && c[2] === 16 && Math.abs(c[3] - 0.3) < 0.01; };

  // Covered: would a click on the control land on something else? Hit-test the centre of its box, as a click does.
  // The control itself, anything inside it, an ancestor (an inline link wrapped over two lines has its box centre
  // in the paragraph) and its own <label> all count as the control. Scrolling can move a control clear of a FIXED
  // layer (a sticky header), and the executor scrolls a control into place before acting, so a control that is off
  // screen or under a fixed layer is covered only if the middle of the viewport, where it would be scrolled to, is
  // under a fixed layer too (a modal's backdrop). A control scrolled out of sight inside a scrollable box is not
  // judged (a person can scroll the box).
  const related = (top, el) => top === el || el.contains(top) || top.contains(el) ||
    (!!el.labels && Array.prototype.some.call(el.labels, (l) => l.contains(top)));
  const blockerAt = (el, x, y) => { const top = document.elementFromPoint(x, y); return top && !related(top, el) ? top : null; };
  function scrolledOut(el, x, y) {
    for (let p = parentOf(el); p && p.localName !== 'body' && p.localName !== 'html'; p = parentOf(p)) {
      const cs = style(p);
      if (/auto|scroll/.test(cs.overflowX + ' ' + cs.overflowY)) {
        const r = p.getBoundingClientRect();
        if (x < r.left || x >= r.right || y < r.top || y >= r.bottom) return true;
      }
    }
    return false;
  }
  function covered(el, r) {
    if (!r) return false;
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    if (scrolledOut(el, cx, cy)) return false;
    if (cx >= 0 && cx < vw && cy >= 0 && cy < vh) {
      const b = blockerAt(el, cx, cy);
      if (!b) return false;
      if (!fixedCtx(b) || fixedCtx(el)) return true;
    } else if (fixedCtx(el)) return false;
    const b = blockerAt(el, Math.min(Math.max(cx, 0), vw - 1), vh / 2);
    return !!b && fixedCtx(b);
  }

  let depth = 0, curLabel = -1;

  function control(el, role, c) {
    const t = el.localName, cs = style(el);
    const ty = t === 'input' ? (el.type || 'text').toLowerCase() : '';
    const r = rects.get(el) || el.getBoundingClientRect();
    let text = '', alt = '';
    if (t === 'a' || t === 'button') { const o = collect(el, false); text = o.text; alt = o.alt; }
    else if (ty === 'image') alt = el.getAttribute('alt') || '';
    let value = null, options = null;
    if (role === 'select') {
      options = Array.from(el.options).filter(o => !o.hidden && style(o).display !== 'none').map(o => o.text);
      const so = el.selectedOptions && el.selectedOptions[0];
      value = so ? so.text : (options.length ? options[0] : '');
    } else if (role === 'textbox' || role === 'number') value = el.value || '';
    else if (role === 'checkbox' || role === 'radio') value = el.checked ? 'checked' : '';
    const disabled = (role !== 'link' && el.hasAttribute('disabled')) || (el.getAttribute('aria-disabled') || '').trim().toLowerCase() === 'true' ||
      (role !== 'link' && !!el.closest('fieldset[disabled]'));
    const tk = {
      role, id: el.id || '', aria: el.getAttribute('aria-label') || '', text, alt,
      title: el.getAttribute('title') || '', placeholder: el.getAttribute('placeholder') || '',
      vbtn: (t === 'input' && role === 'button') ? (el.getAttribute('value') || '') : '', itype: ty,
      wrap: curLabel, href: role === 'link' ? (el.getAttribute('href') || '') : null,
      value, options, disabled, rect: R(r), font: parseFloat(cs.fontSize) || 16,
      low: (role === 'checkbox' || role === 'radio' || (disabled && uaDisabled(cs))) ? false : lowContrast(el, cs),
    };
    if (W) tk.node = nodes.push(el) - 1;
    toks.push(['el', tk]);
  }

  function walk(el) {
    const tag = el.localName;
    if (SKIP.has(tag)) return;
    const c = classify(el);
    if (c === 2) return;
    const role = roleOf(el);
    if (role) {
      if (c === 0) {
        const r = rects.get(el), t = el.localName;
        const tiny = (t === 'input' || t === 'select' || t === 'textarea' || t === 'button') && r && (r.width < 4 || r.height < 4);
        if (!tiny && ((role !== 'link' && role !== 'button') || inkOk(el)) && !covered(el, r)) control(el, role, c);
      }
      return;
    }
    const isHead = tag.length === 2 && tag[0] === 'h' && tag[1] >= '1' && tag[1] <= '6';
    if (c === 1 && isHead) return;
    const isCont = CONT.has(tag) && (tag !== 'dialog' || el.hasAttribute('open'));
    const blk = BLOCK.has(tag);
    let savedLabel = curLabel;
    if (blk) toks.push(['b']);
    if (tag === 'label' && c === 0) {
      const f = el.hasAttribute('for') ? el.getAttribute('for') : null;
      labels.push({ for: f, text: collect(el, true).text });
      curLabel = f === null ? labels.length - 1 : -1;
    }
    if (isCont) { const r = rects.get(el); const o = ['open', tag, r ? R(r) : null]; if (W) o.push(nodes.push(el) - 1); toks.push(o); depth++; }
    if (isHead) { const h = ['hs', parseInt(tag[1], 10)]; if (W) h.push(nodes.push(el) - 1); toks.push(h); }
    const ownOk = c === 0 && !closedDetails(el) && style(el).contentVisibility !== 'hidden';
    for (let n = el.firstChild; n; n = n.nextSibling) {
      if (n.nodeType === 3) {
        if (!ownOk) continue;
        if (!/\S/.test(n.nodeValue)) { toks.push(['t', n.nodeValue, null]); continue; }
        if (!inkOk(el)) continue;
        const ok = textOk(n, el);
        if (ok) toks.push(['t', n.nodeValue, depth === 0 ? ok : null]);
      } else if (n.nodeType === 1) walk(n);
    }
    if (isHead) toks.push(['he']);
    if (isCont) { depth--; toks.push(['close']); }
    curLabel = savedLabel;
    if (blk) toks.push(['b']);
  }

  const root = document.body || document.documentElement;
  if (W) nodes.push(root);   // index 0: the page itself, standing in for the leading untitled section
  walk(root);
  const de = document.documentElement;
  const out = {
    title: document.title || '', href: location.href,
    vp: { width: vw, height: vh, scroll_y: Math.round(sy), page_height: Math.max(de.scrollHeight, document.body ? document.body.scrollHeight : 0) },
    toks, labels,
  };
  return W ? { data: out, nodes } : out;
}
"""

# --------------------------------------------------------------------------- static tokeniser (html.parser)

_IMPLIED_CLOSE = {
    "li": {"li"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"}, "tr": {"tr", "td", "th"},
    "td": {"td", "th"}, "th": {"td", "th"}, "option": {"option"},
}
_P_CLOSERS = set(_BLOCK) - {"html", "body", "br", "hr"} | {"p"}
_SCOPE = {
    "ul", "ol", "table", "div", "section", "article", "aside", "header", "footer", "nav", "main", "body", "html",
    "form", "fieldset", "select", "dialog", "button", "a", "label", "td", "th", "li", "blockquote",
}
_HEAD_TAGS = {"title", "meta", "link", "base", "style", "script", "noscript", "template", "head"}


def _static_role(tag: str, a: dict) -> str | None:
    if tag == "a":
        return "link" if "href" in a else None
    if tag == "button":
        return "button"
    if tag == "select":
        return "select"
    if tag == "textarea":
        return "textbox"
    if tag == "input":
        ty = a.get("type", "text").strip().lower()
        return _INPUT_ROLES[ty] if ty in _INPUT_ROLES else "textbox"
    return None


class _StaticTokenizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[dict] = []
        self.hidden = 0
        self.toks: list = []
        self.labels: list[dict] = []
        self.title: str | None = None
        self._title_buf: list[str] | None = None
        self.cap: dict | None = None
        self.label: int | None = None
        self.fieldset_disabled = 0

    # -- helpers
    def _block(self) -> None:
        if self.cap is not None:
            self.cap["buf"].append(" ")
            return
        if self.label is not None:
            self.labels[self.label]["buf"].append(" ")
        self.toks.append(["b"])

    @staticmethod
    def _is_hidden(tag: str, a: dict) -> bool:
        if tag in _SKIP or "hidden" in a or "inert" in a:
            return True
        if a.get("aria-hidden", "").strip().lower() == "true":
            return True
        s = _WS.sub("", a.get("style", "").lower())
        if "display:none" in s or "visibility:hidden" in s or "visibility:collapse" in s:
            return True
        if tag == "dialog" and "open" not in a:
            return True
        return tag == "input" and a.get("type", "").strip().lower() == "hidden"

    def _implied_close(self, tag: str) -> None:
        closes = _IMPLIED_CLOSE.get(tag, set())
        if tag in _P_CLOSERS:
            closes = closes | {"p"}
        if not closes:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            t = self.stack[i]["tag"]
            if t in closes:
                while len(self.stack) > i:
                    self._pop()
                return
            if t in _SCOPE:
                return

    # -- parser callbacks
    def handle_starttag(self, tag, attrs):
        a: dict[str, str] = {}
        for k, v in attrs:
            a.setdefault(k, v if v is not None else "")
        self._implied_close(tag)
        if tag not in _HEAD_TAGS and any(e["tag"] == "head" for e in self.stack):
            while any(e["tag"] == "head" for e in self.stack):
                self._pop()
        void = tag in _VOID
        if tag == "title" and self._title_buf is None and self.title is None and not any(e["tag"] == "svg" for e in self.stack):
            self._title_buf = []
            self.stack.append({"tag": tag, "title": True})
            return
        if self.hidden > 0:
            if not void:
                self.stack.append({"tag": tag})
            return
        parent = self.stack[-1] if self.stack else None
        closed_child = False
        if parent is not None and parent.get("closed_details"):   # closed <details>: only its first <summary> shows
            if tag == "summary" and not parent.get("sum_seen"):
                parent["sum_seen"] = True
            else:
                closed_child = True
        if closed_child or self._is_hidden(tag, a):
            if not void:
                self.hidden += 1
                self.stack.append({"tag": tag, "hid": True})
            return
        ent: dict = {"tag": tag}
        if tag == "details" and "open" not in a:
            ent["closed_details"] = True
        if self.cap is not None:  # inside a link/button/select/textarea: only feeds its name/options
            if tag == "option" and self.cap["role"] == "select":
                self._end_option()
                self.cap["cur"] = []
                self.cap["flags"].append(("selected" in a, "disabled" in a))
            elif tag == "img" and not self.cap["alt"]:
                self.cap["alt"] = a.get("alt", "")
            elif tag in _BLOCK:
                self.cap["buf"].append(" ")
                ent["block"] = True
            if not void:
                self.stack.append(ent)
            return
        if tag == "fieldset" and "disabled" in a:
            ent["fieldset"] = True
            self.fieldset_disabled += 1
        if tag in _BLOCK:
            self._block()
            ent["block"] = True
        if tag in _CONTAINERS:
            self.toks.append(["open", tag, None])
            ent["container"] = True
        elif tag in _HEADINGS:
            self.toks.append(["hs", int(tag[1])])
            ent["heading"] = True
        if tag == "label":
            self.labels.append({"for": a.get("for") if "for" in a else None, "buf": []})
            self.label = len(self.labels) - 1
            ent["label"] = True
        role = _static_role(tag, a)
        if role:
            cap = {"tag": tag, "role": role, "a": a, "buf": [], "alt": "", "options": [], "cur": None, "flags": []}
            if void:
                self._emit_control(cap)
            else:
                self.cap = cap
                ent["cap"] = True
        if not void:
            self.stack.append(ent)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i]["tag"] == tag:
                while len(self.stack) > i:
                    self._pop()
                return

    def handle_data(self, data):
        if self._title_buf is not None:
            self._title_buf.append(data)
            return
        if self.hidden > 0:
            return
        if self.stack and self.stack[-1].get("closed_details"):
            return
        if self.cap is not None:
            if self.cap["role"] == "select":
                if self.cap["cur"] is not None:
                    self.cap["cur"].append(data)
            else:
                self.cap["buf"].append(data)
            return
        if self.label is not None:
            self.labels[self.label]["buf"].append(data)
        self.toks.append(["t", data, None])

    def close(self):
        super().close()
        while self.stack:
            self._pop()

    # -- element closing
    def _pop(self) -> None:
        e = self.stack.pop()
        if e.get("title"):
            self.title = _collapse("".join(self._title_buf or []))
            self._title_buf = None
            return
        if e.get("hid"):
            self.hidden -= 1
            return
        if e.get("cap"):
            cap, self.cap = self.cap, None
            self._end_option(cap)
            self._emit_control(cap)
        if e.get("fieldset"):
            self.fieldset_disabled -= 1
        if e.get("heading"):
            self.toks.append(["he"])
        if e.get("container"):
            self.toks.append(["close"])
        if e.get("label"):
            self.label = None
        if e.get("block"):
            self._block()

    def _end_option(self, cap: dict | None = None) -> None:
        cap = cap or self.cap
        if cap is not None and cap["cur"] is not None:
            cap["options"].append(_collapse("".join(cap["cur"])))
            cap["cur"] = None

    def _emit_control(self, cap: dict) -> None:
        a, role, tag = cap["a"], cap["role"], cap["tag"]
        ty = a.get("type", "text").strip().lower() if tag == "input" else ""
        value, options = None, None
        if role == "select":
            options = cap["options"]
            flags = cap["flags"]
            sel = [i for i, f in enumerate(flags) if f[0]]
            if sel:   # first selected option of a multi-select; the browser keeps the last one of a single select
                idx = sel[0] if "multiple" in a else sel[-1]
            else:
                free = [i for i, f in enumerate(flags) if not f[1]]
                idx = free[0] if free else 0
            value = options[idx] if idx < len(options) else ""
        elif role in ("textbox", "number"):
            value = a.get("value", "")
        elif role in ("checkbox", "radio"):
            value = "checked" if "checked" in a else ""
        if tag == "textarea":
            raw = "".join(cap["buf"])
            value = raw[1:] if raw.startswith("\n") else raw
        label = self.label
        wrap = label if label is not None and self.labels[label]["for"] is None else -1
        disabled = (role != "link" and "disabled" in a) or a.get("aria-disabled", "").strip().lower() == "true" or (
            role != "link" and self.fieldset_disabled > 0)
        tok = {
            "role": role, "id": a.get("id", ""), "aria": a.get("aria-label", ""),
            "text": "" if tag in ("input", "select", "textarea") else "".join(cap["buf"]),
            "alt": a.get("alt", "") if ty == "image" else cap["alt"],
            "title": a.get("title", ""), "placeholder": a.get("placeholder", ""),
            "vbtn": a.get("value", "") if tag == "input" and role == "button" else "", "itype": ty,
            "wrap": wrap, "href": a.get("href", "") if role == "link" else None,
            "value": value, "options": options, "disabled": disabled,
        }
        self.toks.append(["el", tok])

    def finish(self) -> list[dict]:
        self.close()
        # selected option for selects (needs the option attributes; resolved from the captured options)
        return [{"for": l["for"], "text": "".join(l["buf"])} for l in self.labels]


# The select-value tracking now lives in _StaticTokenizer; ecosim/profile/opera_adapter.py (5.3) subclasses this name.
_StaticTokenizerSel = _StaticTokenizer


# --------------------------------------------------------------------------- shared assembly


class _Sec:
    __slots__ = ("tag", "rect", "heading", "level", "paras", "buf", "elems", "loose", "ext", "id", "node")

    def __init__(self, tag, rect, loose):
        self.tag, self.rect, self.loose = tag, rect, loose
        self.heading: str | None = None
        self.level = 0
        self.paras: list[str] = []
        self.buf: list[str] = []
        self.elems: list[dict] = []
        self.ext: list[int] | None = None
        self.id = ""
        self.node: int | None = None   # locate() only: index of the section's DOM node

    def flush(self) -> None:
        s = _collapse("".join(self.buf))
        self.buf = []
        if s:
            self.paras.append(s)

    def grow(self, rect) -> None:
        if rect is None:
            return
        y0, y1 = rect[1], rect[1] + rect[3]
        if self.ext is None:
            self.ext = [y0, y1]
        else:
            self.ext = [min(self.ext[0], y0), max(self.ext[1], y1)]


def _assemble(toks: list, layout: bool) -> list[_Sec]:
    allsecs: list[_Sec] = []
    stack: list[_Sec] = []
    loose: list[_Sec | None] = [None]
    hcap: dict | None = None

    def target() -> _Sec:
        if stack:
            return stack[-1]
        if loose[0] is None:
            loose[0] = _Sec(None, None, True)
            loose[0].node = 0
            allsecs.append(loose[0])
        return loose[0]

    for tok in toks:
        k = tok[0]
        if k == "t":
            if hcap is not None:
                hcap["buf"].append(tok[1])
                hcap["sec"].grow(tok[2])
            else:
                s = target()
                s.buf.append(tok[1])
                if s.loose:
                    s.grow(tok[2])
        elif k == "b":
            if hcap is None:
                target().flush()
            else:
                hcap["buf"].append(" ")
        elif k == "open":
            if hcap is None:
                target().flush()
            s = _Sec(tok[1], tok[2], False)
            s.node = tok[3] if len(tok) > 3 else None
            allsecs.append(s)
            stack.append(s)
        elif k == "close":
            if stack:
                stack[-1].flush()
                stack.pop()
        elif k == "hs":
            if hcap is not None:
                continue
            level = tok[1]
            if stack:
                sec = stack[-1]
                sec.flush()
                as_heading = sec.heading is None
            elif level <= 3:
                if loose[0] is not None:
                    loose[0].flush()
                sec = _Sec(None, None, True)
                sec.node = tok[2] if len(tok) > 2 else None
                allsecs.append(sec)
                loose[0] = sec
                as_heading = True
            else:
                sec = target()
                sec.flush()
                as_heading = False
            hcap = {"sec": sec, "as_heading": as_heading, "level": level, "buf": []}
        elif k == "he":
            if hcap is None:
                continue
            text = _collapse("".join(hcap["buf"]))
            sec = hcap["sec"]
            if hcap["as_heading"]:
                if text:
                    sec.heading, sec.level = text, hcap["level"]
            elif text:
                sec.paras.append(text)
            hcap = None
        elif k == "el":
            s = target()
            (hcap["buf"] if hcap is not None else s.buf).append(" ")   # an inline control splits the prose
            s.elems.append(tok[1])
            if s.loose and layout:
                s.grow(tok[1].get("rect"))
    for s in allsecs:
        s.flush()
    return [s for s in allsecs if not s.loose or s.heading or s.paras or s.elems]


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:8]


def _resolve_href(raw: str, base: str, origin: str) -> str:
    raw = raw.strip()
    joined = urljoin(base, raw) if base else raw
    p = urlsplit(joined)
    if p.scheme in ("http", "https") and p.netloc:
        if origin and p.netloc.lower() == origin:
            return p.path + ("?" + p.query if p.query else "")
        return joined
    if p.scheme:
        return raw
    return p.path + ("?" + p.query if p.query else "")


def _label_index(labels: list[dict]) -> dict:
    """label texts (collapsed, non-empty) keyed by their ``for`` id, built once per page."""
    idx: dict[str, list[tuple[int, str]]] = {}
    for i, lab in enumerate(labels):
        t = _collapse(lab["text"])
        if t and lab["for"]:
            idx.setdefault(lab["for"], []).append((i, t))
    return idx


def _name(tok: dict, labels: list[dict], by_for: dict) -> str:
    """Visible-first accessible name: visible text, then a visible label, and only if both are empty the
    invisible attributes (aria-label, alt, title, placeholder)."""
    n = _collapse(tok["text"])
    if n:
        return n
    n = _collapse(tok["vbtn"])
    if not n and tok["itype"] in ("submit", "reset"):
        n = tok["itype"].capitalize()
    if n:
        return n
    found = list(by_for.get(tok["id"], ())) if tok["id"] else []
    w = tok["wrap"]
    if 0 <= w < len(labels) and labels[w]["for"] is None:
        t = _collapse(labels[w]["text"])
        if t:
            found.append((w, t))
    if found:
        return " ".join(t for _, t in sorted(found))
    return (_collapse(tok["aria"]) or _collapse(tok["alt"]) or _collapse(tok["title"])
            or _collapse(tok["placeholder"]))


def _size_class(w: int, h: int, font: float) -> str:
    area = w * h
    if min(w, h) < _SMALL_SIDE or area < _SMALL_AREA or font < _SMALL_FONT:
        return "small"
    if area >= _LARGE_AREA or font >= _LARGE_FONT:
        return "large"
    return "medium"


def _overlaps(top: int, bottom: int, scroll_y: int, height: int) -> bool:
    return top - scroll_y < height and bottom - scroll_y > 0


def _derive_ids(secs: list[_Sec], labels: list[dict], base: str, origin: str) -> list[list[tuple]]:
    """The one id derivation, shared by ``_build`` (read, read_html) and ``locate``. Sets ``s.id`` on every section
    and returns, per section, ``(token, element id, accessible name, resolved href)`` for each of its elements."""
    by_for = _label_index(labels)
    seen_sec: dict[tuple, int] = {}
    out: list[list[tuple]] = []
    for s in secs:
        key = (s.heading or "", s.level, s.tag or "")
        n = seen_sec.get(key, 0)
        seen_sec[key] = n + 1
        s.id = "s-" + _h("sec", key[0], str(key[1]), key[2], str(n))
        seen_el: dict[tuple, int] = {}
        items = []
        for t in s.elems:
            name = _name(t, labels, by_for)
            href = _resolve_href(t["href"], base, origin) if t["href"] is not None else None
            hp = ""
            if href is not None:
                hs = urlsplit(href)
                hp = href if hs.scheme else hs.path
                if t["href"].strip().startswith("#"):  # same-page anchor: don't hash the page's own URL
                    hp = t["href"].strip()
            ek = (t["role"], name)
            on = seen_el.get(ek, 0)
            seen_el[ek] = on + 1
            items.append((t, "e-" + _h("el", s.id, t["role"], name, hp, str(on)), name, href))
        out.append(items)
    return out


def _build(*, toks, labels, title, url_path, base, origin, mode, vp, cap_tokens) -> Observation:
    layout = mode == "layout"
    secs = _assemble(toks, layout)

    # ids (shared by both modes)
    sections: list[Section] = []
    elements: list[Element] = []
    infos: list[dict] = []
    for s, items in zip(secs, _derive_ids(secs, labels, base, origin)):
        eids = []
        els = []
        for t, eid, name, href in items:
            value = None if t["value"] is None else _collapse(t["value"])
            options = None if t["options"] is None else [_collapse(o) for o in t["options"]]
            kw: dict[str, Any] = {}
            note_small = note_large = low = False
            if layout:
                x, y, w, h = t["rect"]
                size = _size_class(w, h, t["font"])
                kw = dict(
                    in_view=_overlaps(y, y + h, vp["scroll_y"], vp["height"]), size=size,
                    low_contrast=bool(t["low"]), y=y, box=(x, y, w, h),
                )
            el = Element(id=eid, section_id=s.id, role=t["role"], name=name, value=value, options=options,
                         href=href, disabled=bool(t["disabled"]), **kw)
            elements.append(el)
            els.append(el)
            eids.append(eid)
        text = " ".join(s.paras)
        kw = {}
        if layout:
            if s.rect is not None:
                y0, y1 = s.rect[1], s.rect[1] + s.rect[3]
            elif s.ext is not None:
                y0, y1 = s.ext
            else:
                y0 = y1 = 0
            iv = _overlaps(y0, y1, vp["scroll_y"], vp["height"])
            pos = "in_view" if iv else ("above" if y1 - vp["scroll_y"] <= 0 else "below")
            kw = dict(y_top=y0, y_bottom=y1, in_view=iv, position=pos)
        sections.append(Section(id=s.id, heading=s.heading or "", level=s.level if s.heading else 0, text=text,
                                element_ids=eids, tag=s.tag or "", **kw))
        infos.append({"tag": s.tag, "els": els, "prose": text})

    viewport = None
    if layout:
        ph, vh = vp["page_height"], vp["height"]
        pct = 0 if ph <= vh else int(round(100 * vp["scroll_y"] / (ph - vh)))
        viewport = Viewport(vp["width"], vh, vp["scroll_y"], ph, max(0, min(100, pct)))

    text, truncated, omitted = _render_capped(title, url_path, sections, infos, viewport, layout, cap_tokens)
    return Observation(
        url=url_path, title=title, mode=mode, sections=sections, elements=elements, viewport=viewport, text=text,
        token_estimate=math.ceil(len(text) / 4), truncated=truncated, omitted_chars=omitted,
        obs_hash="sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )


# --------------------------------------------------------------------------- rendering and cap


_TAG_LABELS = {"header": "(header)", "nav": "(navigation)", "footer": "(footer)", "dialog": "(dialog)"}


def _sec_label(s: Section) -> str:
    """What a section line calls the section: its heading, else a label from its container tag, else ``(untitled)``."""
    return s.heading or _TAG_LABELS.get(s.tag, "(untitled)")


def _sec_line(s: Section, layout: bool) -> str:
    """``--- [<section id>] <label>`` plus ``[in view|above|below]`` in layout mode. The id is what ``scroll_to`` names."""
    line = f"--- [{s.id}] {_sec_label(s)}"
    return line + f" [{s.position.replace('_', ' ')}]" if layout else line


def _el_line(e: Element, layout: bool) -> str:
    s = f'[{e.id}] {e.role} "{e.name}"'
    if e.value is not None:
        s += f' = "{e.value}"'
    if e.href is not None:
        s += f" -> {e.href}"
    if e.options is not None:
        s += " | options: " + "; ".join(e.options)
    notes = []
    if layout and e.size in ("small", "large"):
        notes.append(e.size)
    if layout and e.low_contrast:
        notes.append("low contrast")
    if e.disabled:
        notes.append("disabled")
    if notes:
        s += " (" + ", ".join(notes) + ")"
    return s


def _render_capped(title, url_path, sections, infos, viewport, layout, cap_tokens):
    head = [f"PAGE: {title} ({url_path})"]
    if layout:
        iv = [s.heading for s in sections if s.in_view and s.heading]
        head.append(f"VIEW: {viewport.scrolled_pct}% down · in view: " + ("; ".join(iv) if iv else "(none)"))
    outline = [
        (f"{s.heading} [{s.position.replace('_', ' ')}]" if layout else s.heading) for s in sections if s.heading
    ]
    if outline:
        head.append("OUTLINE: " + " | ".join(outline))

    shown = [(s.in_view if layout else True) for s in sections]
    prose = [i["prose"] if shown[k] else "" for k, i in enumerate(infos)]
    keep: list[list[Element]] = [list(i["els"]) if shown[k] else [] for k, i in enumerate(infos)]
    protected: set[str] = set()
    if layout:
        for k, i in enumerate(infos):
            if shown[k]:
                protected.update(e.id for e in i["els"] if e.role != "link")
    else:
        n = 0
        for i in infos:
            nl = [e.id for e in i["els"] if e.role != "link"]
            if nl and n < 3:
                protected.update(nl)
                n += 1

    def body() -> str:
        lines = list(head)
        for k, s in enumerate(sections):
            lines.append(_sec_line(s, layout))
            if prose[k]:
                lines.append(prose[k])
            lines.extend(_el_line(e, layout) for e in keep[k])
        return "\n".join(lines)

    full = body()
    limit = cap_tokens * 4
    if len(full) <= limit:
        return full, False, 0
    full_len = len(full)

    # Running length of body(): every line costs len + 1 ("\n"), minus one for the last. Stages 3 and 5 update it
    # per cut instead of rebuilding the text.
    elen: dict[str, int] = {e.id: len(_el_line(e, layout)) for i in infos for e in i["els"]}
    mark = [len(_sec_line(s, layout)) for s in sections]

    def total() -> int:
        t = sum(len(h) + 1 for h in head)
        for k in range(len(sections)):
            t += mark[k] + 1
            if prose[k]:
                t += len(prose[k]) + 1
            t += sum(elen[e.id] + 1 for e in keep[k])
        return t - 1

    cur = [total()]

    def final_len() -> int:   # length of body + "\n" + marker line
        return cur[0] + 1 + len(f"[truncated: {full_len - cur[0]} chars omitted]")

    def done():
        b = body()
        return b + "\n" + f"[truncated: {len(full) - len(b)} chars omitted]", True, len(full) - len(b)

    def fits() -> bool:
        return final_len() <= limit

    # 1. static: prose beyond the first 300 chars of each section
    if not layout:
        prose = [p[:_PROSE_STATIC_CHARS].rstrip() if len(p) > _PROSE_STATIC_CHARS else p for p in prose]
        cur[0] = total()
    if fits():
        return done()
    # 2. link elements in header / nav / footer sections
    for k, i in enumerate(infos):
        if i["tag"] in ("header", "nav", "footer"):
            keep[k] = [e for e in keep[k] if e.role != "link"]
    cur[0] = total()
    if fits():
        return done()
    # 3. remaining prose, from the end of the longest section first
    heap = [(-len(p), k) for k, p in enumerate(prose) if p]
    heapq.heapify(heap)
    while heap:
        over = final_len() - limit
        if over <= 0:
            return done()
        n, k = heapq.heappop(heap)
        old = prose[k]
        cut = min(len(old), max(over, 1))
        new = old[: len(old) - cut].rstrip()
        prose[k] = new
        cur[0] -= len(old) - len(new) + (1 if not new else 0)
        if new:
            heapq.heappush(heap, (-len(new), k))
    if fits():
        return done()
    # 4. elements beyond the first 15 per section (buttons, selects, inputs before links)
    for k in range(len(keep)):
        if len(keep[k]) > _MAX_PER_SECTION:
            nonlinks = [e for e in keep[k] if e.role != "link"]
            prot = [e for e in nonlinks if e.id in protected]
            kept_nl = prot + [e for e in nonlinks if e.id not in protected][: max(0, _MAX_PER_SECTION - len(prot))]
            ids = {e.id for e in kept_nl}
            slots = max(0, _MAX_PER_SECTION - len(kept_nl))
            ids.update(e.id for e in [e for e in keep[k] if e.role == "link"][:slots])
            keep[k] = [e for e in keep[k] if e.id in ids]
    cur[0] = total()
    if fits():
        return done()
    # 5. last resort (not in the spec): drop removable elements from the end of the page backward
    for k in range(len(keep) - 1, -1, -1):
        j = len(keep[k]) - 1
        while j >= 0 and not fits():
            e = keep[k][j]
            if e.id not in protected:
                del keep[k][j]
                cur[0] -= elen[e.id] + 1
            j -= 1
        if fits():
            break
    return done()


# --------------------------------------------------------------------------- public entry points


def read_html(html: str, *, url: str = "", cap_tokens: int = 4000) -> Observation:
    """Static mode: stdlib-only parse of an HTML string. Layout fields are None, there is no viewport."""
    p = _StaticTokenizer()
    p.feed(html)
    labels = p.finish()
    sp = urlsplit(url)
    return _build(
        toks=p.toks, labels=labels, title=p.title or "", url_path=sp.path, base=url,
        origin=sp.netloc.lower(), mode="static", vp=None, cap_tokens=cap_tokens,
    )


async def read(page, *, cap_tokens: int = 4000) -> Observation:
    """Layout mode: one ``page.evaluate`` call, then Python builds the observation."""
    data = await page.evaluate(_JS, _CFG)
    sp = urlsplit(data["href"])
    return _build(
        toks=data["toks"], labels=data["labels"], title=_collapse(data["title"]), url_path=sp.path,
        base=data["href"], origin=sp.netloc.lower(), mode="layout", vp=data["vp"], cap_tokens=cap_tokens,
    )


async def locate(page, element_or_section_id: str):
    """The live DOM node (a Playwright ``ElementHandle``) whose id, as ``read`` derives it, is the given one, or None.

    Runs the same JS walk as ``read`` (with node bookkeeping switched on) and the same Python assembly and id
    derivation (``_assemble``, ``_derive_ids``), so an id means the same node in both. The page is not mutated: no
    attributes, no text. A section id resolves to its container node, or for a heading-grouped (loose) section to its
    heading, or for the leading untitled section to the body. Accepts a ``PageHandle`` or a Playwright ``Page``.
    """
    raw = getattr(page, "raw", page)
    holder = await raw.evaluate_handle(_JS, {**_CFG, "nodes": True})
    try:
        data = await holder.evaluate("r => r.data")
        secs = _assemble(data["toks"], True)
        found: int | None = None
        for s, items in zip(secs, _derive_ids(secs, data["labels"], data["href"], urlsplit(data["href"]).netloc.lower())):
            if s.id == element_or_section_id:
                found = s.node
                break
            for t, eid, _name_, _href in items:
                if eid == element_or_section_id:
                    found = t.get("node")
                    break
            if found is not None:
                break
        if found is None:
            return None
        return (await holder.evaluate_handle("(r, i) => r.nodes[i]", found)).as_element()
    finally:
        await holder.dispose()
