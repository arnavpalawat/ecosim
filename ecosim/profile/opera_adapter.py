"""OPeRA pages -> our page-reader format (micro-phase 5.3).

OPeRA is research-only data: nothing computed here may be committed with OPeRA content in it.

API
    observation(step_row)            -> Observation   static-mode read of the step's ``simplified_html``, 4,000-token cap
    resolve_target(step_row, obs)    -> element id | None
    diagnose(step_row, obs)          -> (status, element id | None)

``step_row`` is a dict from ``opera_loader.steps`` with at least ``simplified_html`` and ``url`` (observation) and
``semantic_id``, ``target`` (a JSON string with ``tagName``, ``id``, ``innerText``, ``outerHTML``, ``className``)
(resolution). We don't map action types (that's 5.2), only targets.

WHAT OPeRA RECORDS. ``semantic_id`` is the value of the ``name`` attribute of some element in ``simplified_html``
(verified on real data: the string occurs as ``name="<semantic_id>"``). It need not sit on the clicked control: it can
sit on a wrapper (``li``, ``span``, ``div``) around the control, and radio/checkbox groups share one name. ``target`` is
the DOM node actually clicked (so it can be an ``img`` or ``span`` inside a link). The reader's ``Element`` has no
attribute dictionary, so the adapter re-parses with the reader's own static tokenizer, captured per control (same
parser, same hidden-content rules, same control order), and maps control i to ``obs.elements[i]``.

MATCHING RULE (first rule that yields exactly one control wins; an ambiguous result is ``None``, never a guess):
 1. Candidates from ``semantic_id``: controls whose own ``name`` attribute equals it; controls nested inside a wrapper
    element carrying it; or the control that encloses an element carrying it.
 2. If several candidates, narrow with the target, each filter applied only if it leaves at least one candidate:
    a. same tag as the clicked node and equal ``id`` / ``href`` / ``value`` / ``aria-label`` (from the target's outerHTML);
    b. accessible name == the target's ``innerText`` (whitespace collapsed);
    c. one contains the other (both at least 3 characters).
 3. No ``semantic_id`` candidate at all: run the same filters over every control, but only when the target gave an
    attribute (a) or text (b, c) to match on. A control hidden by the reader's visibility rules is never a candidate.
Position (role + order) is deliberately not used: static mode has no layout, so it would be a guess.

STATUS from ``diagnose``: ``resolved`` (the element is in the rendered text), ``cut`` (matched, but the 4,000-token cap
removed its line: the shopper couldn't pick it), ``ambiguous`` (more than one different candidate left),
``duplicate`` (several indistinguishable controls: same role, name, href; ``matching_ids`` returns them all),
``not_a_control`` (the page carries the recorded element, but as a wrapper with no link/button/input inside),
``absent`` (nothing in the page matches), ``no_target`` (the row records no target at all). ``resolve_target`` returns an id only for
``resolved``.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any

from ecosim.world.page_reader import Observation, _StaticTokenizerSel, read_html

CAP_TOKENS = 8000  # pre-registration A3 (was 4,000 under A1); the live simulator keeps the reader's 4,000 default
_WS = re.compile(r"\s+")
_ATTRS = ("id", "href", "value", "aria-label")
_EL_LINE = re.compile(r"^\[(e-[0-9a-f]{8})\]", re.M)


def _collapse(s: str | None) -> str:
    return _WS.sub(" ", s or "").strip()


# --------------------------------------------------------------------------- page side


class _Capture(_StaticTokenizerSel):
    """The reader's static tokenizer, plus per-control attributes and the wrappers that carry a ``name``."""

    def __init__(self) -> None:
        super().__init__()
        self.ctl_attrs: list[dict[str, str]] = []
        self.ctl_tags: list[str] = []
        self.ctl_roles: list[str] = []
        self.holders: list[dict[str, Any]] = []

    def _emit_control(self, cap):
        super()._emit_control(cap)
        self.ctl_attrs.append(cap["a"])
        self.ctl_tags.append(cap["tag"])
        self.ctl_roles.append(cap["role"])

    def handle_starttag(self, tag, attrs):
        a: dict[str, str] = {}
        for k, v in attrs:
            a.setdefault(k, v if v is not None else "")
        n0, depth0, in_cap = len(self.ctl_attrs), len(self.stack), self.cap is not None
        super().handle_starttag(tag, attrs)
        name = a.get("name")
        if not name:
            return
        rec: dict[str, Any] = {"name": name, "kind": "wrap", "start": n0, "end": n0, "idx": n0}
        pushed = len(self.stack) > depth0 and self.stack[-1].get("tag") == tag
        if in_cap:
            rec["kind"] = "inside"            # nested in a control that is still open: that control is index n0
        elif len(self.ctl_attrs) > n0 or (self.cap is not None and self.cap["tag"] == tag and pushed):
            rec["kind"] = "self"
        elif pushed and not self.stack[-1].get("hid"):
            self.stack[-1]["rec"] = rec        # end index is filled in when the element closes
            rec["end"] = None
        self.holders.append(rec)

    def _pop(self) -> None:
        top = self.stack[-1] if self.stack else None
        super()._pop()
        if top is not None and "rec" in top:
            top["rec"]["end"] = len(self.ctl_attrs)


_PAGE_CACHE: tuple[int, int, _Capture] | None = None


def _capture(html: str) -> _Capture:
    global _PAGE_CACHE
    key = (id(html), len(html))
    if _PAGE_CACHE is not None and _PAGE_CACHE[:2] == key and _PAGE_CACHE[2].html is html:  # type: ignore[attr-defined]
        return _PAGE_CACHE[2]
    p = _Capture()
    p.html = html  # type: ignore[attr-defined]
    p.feed(html)
    p.finish()
    _PAGE_CACHE = (key[0], key[1], p)
    return p


# --------------------------------------------------------------------------- target side


class _FirstTag(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.attrs: dict[str, str] | None = None

    def handle_starttag(self, tag, attrs):
        if self.attrs is None:
            self.attrs = {k: (v or "") for k, v in attrs}


def _target(step_row: dict) -> dict[str, Any]:
    """tagName (lowercase), attrs (id, href, value, aria-label that are non-empty), text (collapsed innerText)."""
    raw = step_row.get("target")
    t: dict = {}
    if isinstance(raw, dict):
        t = raw
    elif raw:
        try:
            t = json.loads(raw)
        except ValueError:
            t = {}
    attrs: dict[str, str] = {}
    oh = t.get("outerHTML") or ""
    if oh:
        p = _FirstTag()
        try:
            p.feed(oh[:4000])
        except Exception:  # malformed fragments: just no attributes
            pass
        attrs = {k: v for k, v in (p.attrs or {}).items() if k in _ATTRS and v}
    if t.get("id") and "id" not in attrs:
        attrs["id"] = t["id"]
    return {"tag": (t.get("tagName") or "").lower(), "attrs": attrs, "text": _collapse(t.get("innerText"))}


# --------------------------------------------------------------------------- matching


def _narrow(cands: list[int], page: _Capture, obs: Observation, tgt: dict, *, strict: bool) -> list[int]:
    """Apply filters a, b, c (module docstring). strict: a filter that leaves nothing empties the result (used when
    searching all controls); otherwise a filter that leaves nothing is skipped."""
    attrs, text = tgt["attrs"], tgt["text"]
    cur = cands
    filters = []
    if attrs and tgt["tag"]:
        filters.append(lambda i: page.ctl_tags[i] == tgt["tag"]
                       and all(page.ctl_attrs[i].get(k) == v for k, v in attrs.items()))
    if text:
        filters.append(lambda i: obs.elements[i].name == text)
        if len(text) >= 3:
            filters.append(lambda i: len(obs.elements[i].name) >= 3
                           and (text in obs.elements[i].name or obs.elements[i].name in text))
    if strict and not filters:
        return []
    for f in filters:
        if len(cur) == 1 and not strict:
            break
        keep = [i for i in cur if f(i)]
        if keep or strict:
            cur = keep
        if len(cur) <= 1 and strict:
            break
    return cur


def _candidates(page: _Capture, sid: str) -> list[int]:
    out: list[int] = []
    for h in page.holders:
        if h["name"] != sid:
            continue
        if h["kind"] in ("self", "inside"):
            idxs = [h["idx"]]
        else:
            end = h["end"] if h["end"] is not None else len(page.ctl_attrs)
            idxs = list(range(h["start"], end))
        for i in idxs:
            if 0 <= i < len(page.ctl_attrs) and i not in out:
                out.append(i)
    return out


def _match(step_row: dict, obs: Observation) -> tuple[str, list[str]]:
    html = step_row.get("simplified_html") or ""
    sid = step_row.get("semantic_id") or ""
    tgt = _target(step_row)
    if not sid and not (tgt["attrs"] or tgt["text"]):
        return "no_target", []
    page = _capture(html)
    if len(page.ctl_attrs) != len(obs.elements) or any(
            r != e.role for r, e in zip(page.ctl_roles, obs.elements)):
        return "absent", []  # obs was not read from this row's HTML: refuse rather than mis-map ids
    cands = _candidates(page, sid) if sid else []
    if len(cands) > 1:
        cands = _narrow(cands, page, obs, tgt, strict=False)
    elif not cands:
        cands = _narrow(list(range(len(page.ctl_attrs))), page, obs, tgt, strict=True)
    if not cands:
        in_page = bool(sid) and any(h["name"] == sid for h in page.holders)
        return ("not_a_control" if in_page else "absent"), []
    els = [obs.elements[i] for i in cands]
    if len(els) > 1:
        same = len({(e.role, e.name, e.href) for e in els}) == 1
        return ("duplicate" if same else "ambiguous"), [e.id for e in els]
    return ("resolved" if els[0].id in _visible_ids(obs) else "cut"), [els[0].id]


def diagnose(step_row: dict, obs: Observation) -> tuple[str, str | None]:
    """(status, element id or None). Statuses: resolved, cut, ambiguous, duplicate (several indistinguishable
    controls match: same role, name and href), not_a_control (the page has the recorded element, but it holds
    no link/button/input the reader lists), absent, no_target."""
    status, ids = _match(step_row, obs)
    return status, (ids[0] if status in ("resolved", "cut") else None)


def matching_ids(step_row: dict, obs: Observation) -> list[str]:
    """Every element id that matches and is visible in obs.text: one for ``resolved``, several for ``duplicate``
    (any of them is a correct choice), empty otherwise."""
    status, ids = _match(step_row, obs)
    vis = _visible_ids(obs)
    return [i for i in ids if i in vis] if status in ("resolved", "duplicate") else []


def _visible_ids(obs: Observation) -> set[str]:
    return set(_EL_LINE.findall(obs.text))


# --------------------------------------------------------------------------- public API


def observation(step_row: dict) -> Observation:
    return read_html(step_row["simplified_html"], url=step_row.get("url") or "", cap_tokens=CAP_TOKENS)


def resolve_target(step_row: dict, obs: Observation) -> str | None:
    status, eid = diagnose(step_row, obs)
    return eid if status == "resolved" else None
