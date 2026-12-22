"""OPeRA recorded actions -> our action vocabulary and metric types (micro-phase 5.2). Mapping: docs/opera-mapping.md.

OPeRA is research-only data: nothing computed here may be committed with OPeRA content in it.

Test 1's primary metric compares the *type* of the model's next action with the type of the recorded one. Both sides
are typed by fixed rules, applied identically to every model and baseline:

    truth_type(row, vocab="test1")      -> metric type | None     row-level typing of one recorded step
    exclusion_reason(row)               -> str | None             why a row has no type (None if it has one)
    is_purchase_intent(element)         -> bool                   the prediction-side rule (role + name only)
    is_search_control(element)          -> bool                   the search box / search button rule (role + name only)
    click_type(element)                 -> metric type            ONE rule for a click on a listed element: purchase, search or click_other
    predicted_type(action, obs, vocab)  -> metric type            the model's action, typed
    map_rows(rows, outcome)             -> (steps, exclusions)    pure; collapses search runs, appends the leave step
    mapped_steps(session_id)            -> [MappedStep]           map_rows over the loader's rows
    history_items(session_id, upto)     -> [HistoryItem]          recorded actions before row ``upto``, as our Actions

Two vocabularies (``vocab``): ``"full"`` is the nine pre-registered types, with ``product_option`` -> select_option and
``quantity`` -> set_quantity. ``"test1"`` (default, the proposal) merges select_option and set_quantity into
click_other, because the prediction side cannot type a click on a swatch or a +/- button as either (docs/opera-mapping.md).

SEARCH. Our ``search`` types the text and submits in one action; OPeRA records the box click, the typing and the
submit as separate rows. A run of consecutive input / ``search`` click / ``suggested_term`` click rows is cut after each
submit (a ``search`` click on a button, or a suggested term). A segment holding any typing or submit is ONE ``search``
step, represented by its first row; its other rows are absorbed ("consumed"). A segment of only box-focus clicks is
``click_other`` rows.

LEAVE (pre-registration A1). A session whose last row is not a purchase click (``opera_loader.session_outcome``) gets a
final synthetic ``leave`` step, seen on the last row's page (its ``simplified_html_new_page`` if recorded).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

from ecosim.config.action_config import (
    BACK, CLICK, CLICK_OTHER, CLICK_PURCHASE, LEAVE, READ, SCROLL_TO, SEARCH, SELECT_OPTION, SET_QUANTITY, Action,
)
from ecosim.profile import opera_adapter as _adapter
from ecosim.profile import opera_loader as _loader

__all__ = [
    "VOCABS", "truth_type", "exclusion_reason", "is_purchase_intent", "is_search_control", "click_type",
    "unnamed_phrase", "predicted_type", "map_rows", "mapped_steps",
    "history_items", "MappedStep", "HistoryItem", "Exclusion", "merge_rare", "MIN_TRUE_STEPS",
]

VOCABS = ("test1", "full")
MIN_TRUE_STEPS = 20  # pre-registration section 3: types with fewer true test steps merge into "other"

# click_type values that OPeRA labels. Anything else is unmappable ("unknown_click_type").
_CLICK_TYPES = ("review", "search", "product_option", "product_link", "other", "purchase", "nav_bar", "page_related",
                "quantity", "suggested_term", "cart_side_bar", "cart_page_select", "filter")
_SEARCH_PARTS = ("input", "search", "suggested_term")  # row kinds that make up one search action


# --------------------------------------------------------------------------- row-level typing


def _row_kind(row: dict) -> str | None:
    """A short key for the row, or None when the row has no type: see docs/opera-mapping.md, section 2."""
    at = row.get("action_type")
    if at == "scroll":
        return "scroll"
    if at == "input":
        return "input"
    if at == "click":
        ct = row.get("click_type")
        return f"click:{ct}" if ct in _CLICK_TYPES else None
    if at == "navigation":
        return "navigation:back" if row.get("navigation_type") == "back" else None
    return None


def exclusion_reason(row: dict) -> str | None:
    """None when the row maps to a type; otherwise one of the documented reasons."""
    if _row_kind(row) is not None:
        return None
    at = row.get("action_type")
    if at == "tab_activate":
        return "tab_activate"
    if at == "navigation":
        return f"navigation_{row.get('navigation_type') or 'unknown'}"
    if at == "click":
        return "unknown_click_type"
    return "unknown_action_type"


def truth_type(row: dict, vocab: str = "test1") -> str | None:
    """The metric type of one recorded row, or None when it is unmappable. Row-level: a search click maps to
    ``search`` here even when ``map_rows`` absorbs it into the run's first step."""
    if vocab not in VOCABS:
        raise ValueError(f"unknown vocab {vocab!r}")
    k = _row_kind(row)
    if k is None:
        return None
    if k == "scroll":
        return SCROLL_TO
    if k in ("input", "click:search", "click:suggested_term"):
        return SEARCH
    if k == "navigation:back":
        return BACK
    if k == "click:purchase":
        return CLICK_PURCHASE
    if vocab == "full" and k == "click:product_option":
        return SELECT_OPTION
    if vocab == "full" and k == "click:quantity":
        return SET_QUANTITY
    return CLICK_OTHER


# --------------------------------------------------------------------------- prediction-side purchase-intent rule

# Buttons and links whose accessible name says "put this in the cart / buy / check out / subscribe". Fixed in advance
# from commerce vocabulary; tested against OPeRA's own labels in results/5.2-opera-mapping.md.
_PURCHASE_NAME = re.compile(
    r"\b(add to (cart|basket|bag|trolley)|buy (it )?now|check ?out|place (your )?order|set up (now|subscription))\b"
    r"|^subscribe\b",
    re.I,
)
# Amazon's "Buy Now" is an <input type=submit> with no value attribute, which the reader names with the HTML default.
_AMAZON_SUBMIT = re.compile(r"^submit$", re.I)
_WS = re.compile(r"\s+")


def is_purchase_intent(element: Any) -> bool:
    """True for a button or link whose name matches the purchase list (add to cart, buy now, checkout, place order,
    subscribe, set up subscription) or is the bare name ``Submit`` on a button. Role and name only: the rule never
    reads the page or the store. Product-option swatches and dropdowns are NOT purchase intent here (see the doc)."""
    role = getattr(element, "role", None)
    if role not in ("button", "link"):
        return False
    name = _WS.sub(" ", getattr(element, "name", "") or "").strip()
    if _PURCHASE_NAME.search(name):
        return True
    return role == "button" and bool(_AMAZON_SUBMIT.match(name))


# The search box and its button. Truth types OPeRA's ``search`` clicks (the box, the Go button) as ``search`` (a search
# is one step, A4), so a predicted click on the same element must be typed the same way. Measured on the 10 tuning
# users (counts only): all 168 recorded search clicks that resolve to an element are a "Search ..." textbox or the "Go"
# button, and no other recorded click type resolves to either. Not symmetric: a lone box-focus click that the mapping
# keeps as click_other (5 of 777 click and typing steps) is typed search here.
_SEARCH_FIELD = re.compile(r"\bsearch\b", re.I)
_SEARCH_BUTTON = re.compile(r"^(go|search)$", re.I)


def is_search_control(element: Any) -> bool:
    """True for a text box whose name says search, or a button named exactly ``Go`` or ``Search``. Role and name only."""
    role = getattr(element, "role", None)
    name = _WS.sub(" ", getattr(element, "name", "") or "").strip()
    if role in ("textbox", "searchbox", "combobox"):
        return bool(_SEARCH_FIELD.search(name))
    return role == "button" and bool(_SEARCH_BUTTON.match(name))


def click_type(element: Any) -> str:
    """The metric type of a click on one listed element, the single rule both the model's clicks and the check of
    the truth mapping use: ``click_purchase`` (``is_purchase_intent``), else ``search`` (``is_search_control``), else
    ``click_other``."""
    if is_purchase_intent(element):
        return CLICK_PURCHASE
    return SEARCH if is_search_control(element) else CLICK_OTHER


def predicted_type(action: Action, obs: Any, vocab: str = "test1") -> str:
    """The metric type of a model's action. A click is typed by ``click_type`` of its target in ``obs``
    (click_purchase, search or click_other). ``test1`` types select_option and set_quantity as click_other. ``read``
    has no recorded counterpart and stays ``read``. Raises ValueError for a click whose target is not in ``obs`` (the
    caller treats that as invalid output, never as excluded)."""
    if vocab not in VOCABS:
        raise ValueError(f"unknown vocab {vocab!r}")
    if action.type == CLICK:
        el = next((e for e in obs.elements if e.id == action.target), None)
        if el is None:
            raise ValueError(f"click target {action.target!r} is not in the observation")
        return click_type(el)
    if action.type in (SELECT_OPTION, SET_QUANTITY):
        return CLICK_OTHER if vocab == "test1" else action.type
    if action.type in (SEARCH, SCROLL_TO, BACK, READ, LEAVE):
        return action.type
    raise ValueError(f"unknown action type {action.type!r}")


def merge_rare(counts: dict[str, int], min_true: int = MIN_TRUE_STEPS) -> dict[str, str]:
    """type -> class. Types with fewer than ``min_true`` true steps map to ``other``; the rest to themselves."""
    return {t: (t if n >= min_true else "other") for t, n in counts.items()}


# --------------------------------------------------------------------------- session-level mapping


@dataclass(frozen=True)
class Exclusion:
    index: int
    reason: str


@dataclass(frozen=True)
class MappedStep:
    session_id: str
    index: int                       # row index in the session; the synthetic leave has index == number of rows
    truth: str                       # metric type in the requested vocab
    truth_full: str                  # metric type in the nine-type vocab
    kind: str                        # "scroll", "input", "click:<click_type>", "navigation:back" or "leave"
    row: dict                        # the recorded row (page columns included); for the leave, the last row
    synthetic: bool = False
    consumed: tuple[int, ...] = ()   # indices of the later rows of this step's search segment


def _segment_searches(rows: Sequence[dict]) -> dict[int, tuple[int, ...]]:
    """start index -> indices of the other rows, for each search segment; rows of a segment with no typing and no
    submit are not included (they stay click_other rows)."""
    out: dict[int, tuple[int, ...]] = {}
    i, n = 0, len(rows)
    while i < n:
        k = _row_kind(rows[i])
        if k not in ("input", "click:search", "click:suggested_term"):
            i += 1
            continue
        j, has = i, False
        while j < n:
            kj = _row_kind(rows[j])
            if kj not in ("input", "click:search", "click:suggested_term"):
                break
            submit = kj == "click:suggested_term" or (kj == "click:search" and _is_submit_click(rows[j]))
            has = has or kj == "input" or submit
            j += 1
            if submit:
                break
        if has:
            out[i] = tuple(range(i + 1, j))
        i = j
    return out


def _is_submit_click(row: dict) -> bool:
    """A ``search`` click is a submit when it is on the search button, not the text box. On the real data the two are
    told apart by the recorded element: semantic_id ``nav_bar.search_button`` / ``nav_bar.search_input``, and the
    target's ``type`` attribute (submit / text). Anything that is not clearly the box counts as a submit."""
    sid = row.get("semantic_id") or ""
    if sid.endswith("search_input"):
        return False
    if sid.endswith("search_button"):
        return True
    t = row.get("target")
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except ValueError:
            t = {}
    oh = ((t or {}).get("outerHTML") or "")[:600].lower().replace("'", '"')
    return 'type="text"' not in oh and 'type="search"' not in oh


def map_rows(rows: Sequence[dict], outcome: str, *, session_id: str = "", vocab: str = "test1"):
    """Pure mapping of one session's rows (in recorded order). ``outcome`` is ``opera_loader.session_outcome``:
    ``"purchase"`` adds no leave step; anything else appends the synthetic one. Returns (steps, exclusions)."""
    segs = _segment_searches(rows)
    absorbed = {j for ids in segs.values() for j in ids}
    steps: list[MappedStep] = []
    excl: list[Exclusion] = []
    for i, r in enumerate(rows):
        if i in absorbed:
            continue
        t = truth_type(r, vocab)
        if t == SEARCH and i not in segs:   # a box-focus click with no typing or submit in its segment
            t = CLICK_OTHER
        if t is None:
            excl.append(Exclusion(i, exclusion_reason(r) or "unknown"))
            continue
        steps.append(MappedStep(session_id, i, t, "click_other" if _row_kind(r) in ("click:search",) and i not in segs else truth_type(r, "full"),
                                _row_kind(r) or "", r,
                                consumed=segs.get(i, ())))
    if outcome != "purchase" and rows:
        last = dict(rows[-1])
        if last.get("simplified_html_new_page"):
            last["simplified_html"] = last["simplified_html_new_page"]
        steps.append(MappedStep(session_id, len(rows), LEAVE, LEAVE, "leave", last, synthetic=True))
    return steps, excl


_STEP_COLUMNS = ("session_id", "action_id", "timestamp", "action_type", "navigation_type", "simplified_html",
                 "simplified_html_new_page", "url", "scroll_detail", "click_type", "semantic_id", "target",
                 "input_text")


def mapped_steps(session_id: str, *, vocab: str = "test1", data_dir=None) -> list[MappedStep]:
    """The session's mappable steps in order, with the synthetic leave step last when the session did not end on a
    purchase click. Rows carry the page and target columns 5.3's adapter needs."""
    rows = _loader.steps(session_id, columns=_STEP_COLUMNS, data_dir=data_dir)
    steps, _ = map_rows(rows, _loader.session_outcome(session_id, data_dir), session_id=session_id, vocab=vocab)
    return steps


# --------------------------------------------------------------------------- history for the prompt


@dataclass(frozen=True)
class HistoryItem:
    index: int                # row index of the recorded action
    action: Action            # our action; target is an element id on that step's own page, or None
    role: str                 # element role as the prompt shows it (a typed placeholder when unresolved)
    name: str                 # element name ("" when unresolved)
    resolved: bool            # the click/typing target resolved to an element (resolved, duplicate or cut)
    kind: str                 # as MappedStep.kind
    detail: dict = field(default_factory=dict)  # scroll: {"direction", "pixels"}


# role of the typed placeholder when a click does not resolve, by click_type
_PLACEHOLDER_ROLE = {"purchase": "button", "quantity": "button", "review": "button", "product_option": "button"}


# What kind of control an unnamed click was, by OPeRA's click type, for the prompt's history line
_KIND_PHRASE = {"review": "review or rating control", "product_option": "product option", "quantity": "quantity control",
                "product_link": "product link", "nav_bar": "navigation bar item", "page_related": "page control",
                "cart_side_bar": "cart sidebar item", "cart_page_select": "cart item selector",
                "filter": "filter control", "purchase": "purchase button", "other": "page element",
                "search": "search control", "suggested_term": "search suggestion"}


def unnamed_phrase(kind: str) -> str:
    """"unnamed <what it is>" for a recorded click with no element name (``kind`` as ``HistoryItem.kind``)."""
    return "unnamed " + _KIND_PHRASE.get(kind.split(":", 1)[-1], "page element")


def _scroll_detail(row: dict) -> dict:
    d = row.get("scroll_detail")
    if isinstance(d, str):
        try:
            d = json.loads(d)
        except ValueError:
            d = {}
    d = d or {}
    dy = d.get("scroll_distance_y") or 0
    return {"direction": "down" if dy >= 0 else "up", "pixels": abs(int(dy))}


def _history_item(session_rows: Sequence[dict], i: int, seg_consumed: tuple[int, ...] | None) -> HistoryItem | None:
    """``seg_consumed`` is None when row i does not start a search segment."""
    r = session_rows[i]
    k = _row_kind(r)
    if k is None:
        return None
    if k == "scroll":
        return HistoryItem(i, Action(SCROLL_TO), "page", "", False, k, _scroll_detail(r))
    if k == "navigation:back":
        return HistoryItem(i, Action(BACK), "", "", False, k)
    ids, role, name, ok = None, "link", "", False
    if r.get("simplified_html"):
        obs = _adapter.observation(r)
        status, eid = _adapter.diagnose(r, obs)
        if eid is not None:
            el = next(e for e in obs.elements if e.id == eid)
            ids, role, name, ok = eid, el.role, el.name, True
        elif status == "duplicate":
            m = _adapter.matching_ids(r, obs)
            el = next((e for e in obs.elements if m and e.id == m[0]), None)
            if el is not None:
                ids, role, name, ok = el.id, el.role, el.name, True
    if seg_consumed is not None:
        text = ""
        for j in (i, *seg_consumed):
            if _row_kind(session_rows[j]) == "input":
                text = (session_rows[j].get("input_text") or "").strip()
        # an unknown term (a clicked suggestion, or a submit without typing) has no text: the prompt then shows no ``= ""``
        return HistoryItem(i, Action(SEARCH, target=ids, text=text[:100] or None), "textbox", name if ok else "", ok,
                           "input", {"text_known": bool(text)})
    if not ok:
        role = _PLACEHOLDER_ROLE.get(k.split(":", 1)[1], "link")
    return HistoryItem(i, Action(CLICK, target=ids), role, name, ok, k)


@lru_cache(maxsize=4)
def _session_history(session_id: str, data_dir: str | None) -> tuple[HistoryItem, ...]:
    rows = _loader.steps(session_id, columns=_STEP_COLUMNS, data_dir=data_dir)
    segs = _segment_searches(rows)
    absorbed = {j for ids in segs.values() for j in ids}
    items = []
    for i in range(len(rows)):
        if i in absorbed:
            continue
        it = _history_item(rows, i, segs.get(i))
        if it is not None:
            items.append(it)
    return tuple(items)


def history_items(session_id: str, upto_step: int, *, data_dir=None) -> list[HistoryItem]:
    """The recorded actions at rows before ``upto_step`` (a MappedStep.index), as our Actions. Unmappable rows
    (tab switches, new-page loads) are left out; a search segment is one item. Unresolved targets keep a typed
    placeholder (role by click type, name "")."""
    return [h for h in _session_history(session_id, str(data_dir) if data_dir else None) if h.index < upto_step]
