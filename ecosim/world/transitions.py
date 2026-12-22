"""Action executor (micro-phase 1.4): carries out one ``Action`` on a live page. Contract: docs/actions.md.

    result = await execute(page, action, obs, store=None)      # -> StepResult(obs, done, info)
    await can_go_back(page)                                    # same history check execute uses

Order of work
-------------
1. ``validate`` against the observation (and the executor's own ``can_go_back``): ``IllegalAction``, nothing touched.
2. ``locate`` the target id in the live page (``page_reader.locate``: same walk and ids as ``read``). No match means
   the page moved on: ``StaleObservation``, nothing touched. A target that still resolves is executed even if its
   page changed otherwise (ids are the contract).
3. Page-specific checks that need the live node (a number input's own min/max, a link that really leaves the origin,
   a search box that sits in a form with other fields). They only read, so a refusal is still ``IllegalAction`` with
   the page exactly as it was (same DOM, scroll position, URL).
4. Act: scroll into place if needed, then the action. ``await page.settle()``, then ``read(page)``.
   A click is hit-tested first (``_JS_CLICK_BLOCKED``): if it would land on something that covers the target, also
   after the target is scrolled to the middle of the viewport (a modal's backdrop, not a sticky bar), nothing is
   clicked and the step's ``error`` starts with ``BLOCKED`` and names
   what is in the way. That takes milliseconds; without it Playwright retries the click until the 5 s timeout. The
   reader does not list covered controls, so this is the backstop for an observation that is out of date.

There are no wall-clock sleeps: ``settle`` is the only waiting. ``purchase_intent`` is decided before acting, on the
page the shopper was on: the store's ``purchase_intent`` selectors whose ``pages`` include that page's path are
tested against the located node with ``el.matches``.

Safety (spec section 3): the only things this module can do to a page are the eight vocabulary actions. A search
only goes to a text box whose form holds no other field (a checkout or address form is refused), and a link is only
clicked if it really resolves to the page's own origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError

from ecosim.config.action_config import (
    BACK, CLICK, LEAVE, READ, SCROLL_TO, SEARCH, SELECT_OPTION, SET_QUANTITY,
    Action, IllegalAction, StaleObservation, validate,
)
from ecosim.world.page_reader import Observation, locate, read

__all__ = ["execute", "can_go_back", "StepResult", "StepInfo", "IllegalAction", "StaleObservation", "BLOCKED"]

BLOCKED = "blocked: "    # StepInfo.error starts with this when a click was not made because the target is covered

_ACTION_TIMEOUT_MS = 5000


@dataclass(frozen=True)
class StepInfo:
    action: Action
    url_before: str
    url_after: str
    navigated: bool
    purchase_intent: bool
    target_role: str | None
    target_name: str | None
    error: str | None
    # the ``kind`` of the facts purchase_intent entry the target matched on this page (None when not purchase intent)
    purchase_kind: str | None = None


@dataclass(frozen=True)
class StepResult:
    obs: Observation
    done: bool
    info: StepInfo


async def can_go_back(page) -> bool:
    """True if the browser has an earlier entry to go back to (False on a fresh page, right after any navigation)."""
    return bool(await page.evaluate(
        "() => (window.navigation && typeof navigation.canGoBack === 'boolean')"
        " ? navigation.canGoBack : history.length > 1"
    ))


def _strip_fragment(url: str) -> str:
    return urlsplit(url)._replace(fragment="").geturl()


def _page_key(url: str) -> str:
    p = urlsplit(url).path or "/"
    return p + "index.html" if p.endswith("/") else p


# page-side snippets (each takes the located node) -----------------------------------------------------------

_JS_MATCHES = "(el, sels) => sels.some(s => { try { return el.matches(s); } catch (e) { return false; } })"

_JS_LINK_OK = "(el) => { try { return new URL(el.href, location.href).origin === location.origin; } catch (e) { return false; } }"

_JS_OPTION_INDEX = """(el, v) => {
  const c = (s) => s.replace(/\\s+/g, ' ').trim();
  return Array.from(el.options).findIndex(o => !o.hidden && getComputedStyle(o).display !== 'none' && c(o.text) === v);
}"""

_JS_QTY_CHECK = """(el, v) => {
  if (el.disabled || el.readOnly) return 'the input is disabled';
  const mn = parseFloat(el.min), mx = parseFloat(el.max);
  if (!isNaN(mn) && v < mn) return 'below the input minimum ' + mn;
  if (!isNaN(mx) && v > mx) return 'above the input maximum ' + mx;
  return null;
}"""

_JS_QTY_SET = """(el, v) => {
  const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  set.call(el, String(v));
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
}"""

_JS_SEARCH_CHECK = """(el) => {
  if (el.localName !== 'input') return 'only a single-line text input can be searched';
  const ty = (el.type || 'text').toLowerCase();
  if (ty !== 'text' && ty !== 'search') return 'input type ' + ty + ' is not a search box';
  if (el.disabled || el.readOnly) return 'the input is disabled';
  if (el.form) {
    const fields = Array.from(el.form.elements).filter(x => x.matches(
      'input:not([type=hidden]):not([type=submit]):not([type=button]):not([type=reset]):not([type=image]), textarea, select'));
    if (fields.length !== 1 || fields[0] !== el) return 'its form has other fields; only a single search box is reachable';
  }
  return null;
}"""

# What a click on the node's centre would hit instead of the node, or null when it would hit the node (the node
# itself, anything inside it, an ancestor, or its own <label>: the same test as the reader's ``covered``). null too
# when the centre is outside the viewport: Playwright's own click then decides. Only the tag name is reported: ids
# and class names are the page's internals and must not make two versions of a page log different errors.
_JS_CLICK_BLOCKED = """(el) => {
  const r = el.getBoundingClientRect();
  const x = r.left + r.width / 2, y = r.top + r.height / 2;
  if (!(r.width > 0 && r.height > 0) || x < 0 || y < 0 || x >= window.innerWidth || y >= window.innerHeight) return null;
  const top = document.elementFromPoint(x, y);
  if (!top || top === el || el.contains(top) || top.contains(el)) return null;
  if (el.labels && Array.prototype.some.call(el.labels, (l) => l.contains(top))) return null;
  return top.localName;
}"""

_JS_SCROLL_TOP = """(el) => {
  const de = document.documentElement;
  const pageH = Math.max(de.scrollHeight, document.body ? document.body.scrollHeight : 0);
  const y = Math.round(el.getBoundingClientRect().top + window.scrollY);
  window.scrollTo({ top: Math.max(0, Math.min(y, pageH - window.innerHeight)), left: window.scrollX, behavior: 'instant' });
}"""


async def _purchase_kind(page, node, store) -> str | None:
    """The ``kind`` of the first facts ``purchase_intent`` entry (for this page) whose selector matches the node."""
    if store is None or node is None:
        return None
    here = _page_key(page.raw.url)
    for r in store.facts.get("purchase_intent", []):
        if here in {_page_key(u) for u in r["pages"]} and await node.evaluate(_JS_MATCHES, [r["selector"]]):
            return r["kind"]
    return None


def _target_label(obs: Observation, target: str | None) -> tuple[str | None, str | None]:
    if target is None:
        return None, None
    for e in obs.elements:
        if e.id == target:
            return e.role, e.name
    for s in obs.sections:
        if s.id == target:
            return "section", s.heading
    return None, None


async def execute(page, action: Action, obs: Observation, *, store=None) -> StepResult:
    """Carry out ``action`` (legal on ``obs``) on ``page``; see the module docstring for the order of work."""
    validate(action, obs, can_go_back=await can_go_back(page))
    t = action.type
    url_before = page.raw.url
    role, name = _target_label(obs, action.target)
    error: str | None = None
    kind: str | None = None

    if t == LEAVE:
        info = StepInfo(action, url_before, url_before, False, False, None, None, None)
        return StepResult(obs=obs, done=True, info=info)

    node = None
    try:
        if t in (CLICK, SELECT_OPTION, SET_QUANTITY, SEARCH, SCROLL_TO):
            node = await locate(page, action.target)
            if node is None:
                raise StaleObservation(f"{t}: {action.target!r} no longer resolves on {urlsplit(url_before).path}")
            if t != SCROLL_TO:
                # read-only live checks first: a refusal must leave scroll position and DOM exactly as they were
                if t == CLICK and role == "link" and not await node.evaluate(_JS_LINK_OK):
                    raise IllegalAction("click: the link does not resolve to the store's own origin")
                if t == SELECT_OPTION:
                    idx = await node.evaluate(_JS_OPTION_INDEX, action.value)
                    if idx < 0:
                        raise IllegalAction(f"select_option: the page does not offer {action.value!r}")
                if t == SET_QUANTITY:
                    why = await node.evaluate(_JS_QTY_CHECK, action.value)
                    if why:
                        raise IllegalAction(f"set_quantity: {action.value} is {why}")
                if t == SEARCH:
                    why = await node.evaluate(_JS_SEARCH_CHECK)
                    if why:
                        raise IllegalAction(f"search: {why}")
                kind = await _purchase_kind(page, node, store)
        try:
            if t == CLICK:
                await node.scroll_into_view_if_needed(timeout=_ACTION_TIMEOUT_MS)
                cover = await node.evaluate(_JS_CLICK_BLOCKED)
                if cover:     # under a sticky bar, perhaps: bring it to the middle of the viewport and look again
                    await node.evaluate("(el) => el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'})")
                    cover = await node.evaluate(_JS_CLICK_BLOCKED)
                if cover:
                    error = f"{BLOCKED}the click would land on <{cover}>, which covers the target; nothing was clicked"
                else:
                    await node.click(timeout=_ACTION_TIMEOUT_MS)
            elif t == SELECT_OPTION:
                await node.scroll_into_view_if_needed(timeout=_ACTION_TIMEOUT_MS)
                await node.select_option(index=idx, timeout=_ACTION_TIMEOUT_MS)
            elif t == SET_QUANTITY:
                await node.scroll_into_view_if_needed(timeout=_ACTION_TIMEOUT_MS)
                await node.evaluate(_JS_QTY_SET, action.value)
            elif t == SEARCH:
                await node.scroll_into_view_if_needed(timeout=_ACTION_TIMEOUT_MS)
                await node.fill("", timeout=_ACTION_TIMEOUT_MS)
                await node.focus()
                await page.raw.keyboard.type(action.text)
                await node.press("Enter", timeout=_ACTION_TIMEOUT_MS)
            elif t == SCROLL_TO:
                await node.evaluate(_JS_SCROLL_TOP)
            elif t == BACK:
                await page.raw.go_back(wait_until="load", timeout=_ACTION_TIMEOUT_MS * 2)
            # READ: nothing to do
        except PlaywrightError as e:  # the page refused (covered, detached, timed out): report it, still re-read
            error = (str(e).strip().splitlines() or [type(e).__name__])[0]
    finally:
        if node is not None:
            try:
                await node.dispose()
            except PlaywrightError:
                pass

    await page.settle()
    new_obs = await read(page)
    url_after = page.raw.url
    try:
        page.url = url_after
    except AttributeError:
        pass
    navigated = _strip_fragment(url_after) != _strip_fragment(url_before)
    info = StepInfo(action, url_before, url_after, navigated, kind is not None, role, name, error, kind)
    return StepResult(obs=new_obs, done=False, info=info)
