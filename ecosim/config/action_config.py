"""Action vocabulary and legality (micro-phase 1.4). Contract: docs/actions.md. Standard library only.

    Action(type, target, value, text)                    frozen; to_dict() / from_dict() round-trip exactly
    legal_actions(obs, *, can_go_back) -> LegalActions   the legal targets (and select values) per action type
    action_schema(obs, *, can_go_back) -> dict           JSON Schema for schema-constrained decoding
    validate(action, obs, *, can_go_back) -> None        raises IllegalAction(reason)
    metric_type(action, purchase_intent) -> str          one of the nine metric types of pre-registration section 2

Legality is a pure function of the observation (plus the caller's ``can_go_back``), so it works for static-mode
observations too: there every element counts as in view, and ``scroll_to`` is legal for every section (no viewport,
so it means "move on to that part of the page"; changed 2026-12-22, decision 0018). The three functions share
one set of predicates (``_click_ok`` ...), so the schema and ``validate`` cannot disagree. The one deliberate
looseness is the quantity: the observation does not carry an input's own min/max or (in the schema) its current
value, so the schema accepts any integer 1..99 for an actionable number input; ``validate`` additionally refuses
the current value, and the executor checks the page's own limits.

The schema uses only: oneOf, type, enum, const, properties, required, additionalProperties, integer
minimum/maximum, string minLength/maxLength. It is one flat ``oneOf``: one branch per legal action type, except
``select_option`` which has one branch per legal select (so the option values are an enum per target).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "Action", "IllegalAction", "StaleObservation", "LegalActions", "legal_actions", "action_schema", "validate",
    "metric_type", "ACTION_TYPES", "METRIC_TYPES", "CLICK", "SELECT_OPTION", "SET_QUANTITY", "SEARCH", "SCROLL_TO",
    "BACK", "READ", "LEAVE", "CLICK_PURCHASE", "CLICK_OTHER", "QUANTITY_MIN", "QUANTITY_MAX", "SEARCH_MIN",
    "SEARCH_MAX",
]

CLICK, SELECT_OPTION, SET_QUANTITY, SEARCH = "click", "select_option", "set_quantity", "search"
SCROLL_TO, BACK, READ, LEAVE = "scroll_to", "back", "read", "leave"
ACTION_TYPES = (CLICK, SELECT_OPTION, SET_QUANTITY, SEARCH, SCROLL_TO, BACK, READ, LEAVE)

CLICK_PURCHASE, CLICK_OTHER = "click_purchase", "click_other"
METRIC_TYPES = (CLICK_PURCHASE, CLICK_OTHER, SELECT_OPTION, SET_QUANTITY, SEARCH, SCROLL_TO, BACK, READ, LEAVE)

QUANTITY_MIN, QUANTITY_MAX = 1, 99
SEARCH_MIN, SEARCH_MAX = 1, 100

_CLICK_ROLES = ("link", "button", "checkbox", "radio")

# which fields each type carries (and must carry)
_FIELDS: dict[str, tuple[str, ...]] = {
    CLICK: ("target",), SELECT_OPTION: ("target", "value"), SET_QUANTITY: ("target", "value"),
    SEARCH: ("target", "text"), SCROLL_TO: ("target",), BACK: (), READ: (), LEAVE: (),
}


class IllegalAction(Exception):
    """The action is not legal on this observation. Raised before anything is done to the page."""


class StaleObservation(Exception):
    """The observation no longer matches the page: a target id does not resolve any more."""


# --------------------------------------------------------------------------- Action


@dataclass(frozen=True)
class Action:
    type: str
    target: str | None = None
    value: str | int | None = None
    text: str | None = None

    def to_dict(self) -> dict:
        """Serialised form: only the fields that apply to the type, omitting ``None``."""
        out: dict[str, Any] = {"type": self.type}
        for f in _FIELDS.get(self.type, ("target", "value", "text")):
            v = getattr(self, f)
            if v is not None:
                out[f] = v
        return out

    @staticmethod
    def from_dict(d: dict) -> "Action":
        """Strict inverse of ``to_dict``: unknown keys, unknown types and wrong field combinations raise ValueError."""
        if not isinstance(d, dict):
            raise ValueError("action must be an object")
        t = d.get("type")
        if t not in ACTION_TYPES:
            raise ValueError(f"unknown action type {t!r}")
        want = set(_FIELDS[t]) | {"type"}
        extra = set(d) - want
        if extra:
            raise ValueError(f"{t}: unexpected field(s) {sorted(extra)}")
        missing = want - set(d)
        if missing:
            raise ValueError(f"{t}: missing field(s) {sorted(missing)}")
        for f in ("target", "text"):
            if f in d and not isinstance(d[f], str):
                raise ValueError(f"{t}: {f} must be a string")
        if "value" in d:
            v = d["value"]
            if t == SET_QUANTITY and (not isinstance(v, int) or isinstance(v, bool)):
                raise ValueError("set_quantity: value must be an integer")
            if t == SELECT_OPTION and not isinstance(v, str):
                raise ValueError("select_option: value must be a string")
        return Action(type=t, target=d.get("target"), value=d.get("value"), text=d.get("text"))


def metric_type(action: Action, purchase_intent: bool) -> str:
    """Pre-registration section 2: click splits by purchase intent; every other type is its own metric type."""
    if action.type == CLICK:
        return CLICK_PURCHASE if purchase_intent else CLICK_OTHER
    if action.type not in ACTION_TYPES:
        raise ValueError(f"unknown action type {action.type!r}")
    return action.type


# --------------------------------------------------------------------------- legality predicates (shared)


def _index(obs) -> tuple[dict, dict]:
    return {e.id: e for e in obs.elements}, {s.id: s for s in obs.sections}


def _actionable(el, secs: dict) -> bool:
    """Enabled, and listed in the observation: its section is in view (always true in static mode)."""
    if el.disabled:
        return False
    s = secs.get(el.section_id)
    return (s.in_view if s is not None else el.in_view) is not False


def _own_origin(href: str | None) -> bool:
    """Observation hrefs are path+query for the store's own origin; anything with a scheme or host is off-origin."""
    if href is None:
        return False
    p = urlsplit(href.strip())
    return not p.scheme and not p.netloc and not href.strip().startswith("//")


def _click_ok(el, secs) -> bool:
    return el.role in _CLICK_ROLES and _actionable(el, secs) and (el.role != "link" or _own_origin(el.href))


def _select_values(el, secs) -> list[str]:
    if el.role != "select" or not _actionable(el, secs):
        return []
    seen: list[str] = []
    for o in el.options or []:
        if o != el.value and o not in seen:
            seen.append(o)
    return seen


def _number_ok(el, secs) -> bool:
    return el.role == "number" and _actionable(el, secs)


def _search_ok(el, secs) -> bool:
    return el.role == "textbox" and _actionable(el, secs)


def _scroll_ok(sec, obs) -> bool:
    """Layout mode: only a section not in view. Static mode (no viewport): every section."""
    return obs.mode != "layout" or sec.in_view is False


def _int_value(s: Any) -> int | None:
    try:
        return int(str(s).strip())
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- legal_actions


@dataclass(frozen=True)
class LegalActions:
    """Legal targets per action type, in document order. ``select_option`` maps element id -> legal values."""
    click: tuple = ()
    select_option: dict = field(default_factory=dict)
    set_quantity: tuple = ()
    search: tuple = ()
    scroll_to: tuple = ()
    back: bool = False
    read: bool = True
    leave: bool = True


def legal_actions(obs, *, can_go_back: bool) -> LegalActions:
    _, secs = _index(obs)
    click, qty, search = [], [], []
    select: dict[str, tuple] = {}
    for e in obs.elements:
        if _click_ok(e, secs):
            click.append(e.id)
        vals = _select_values(e, secs)
        if vals:
            select[e.id] = tuple(vals)
        if _number_ok(e, secs):
            qty.append(e.id)
        if _search_ok(e, secs):
            search.append(e.id)
    scroll = [s.id for s in obs.sections if _scroll_ok(s, obs)]
    return LegalActions(
        click=tuple(click), select_option=select, set_quantity=tuple(qty), search=tuple(search),
        scroll_to=tuple(scroll), back=bool(can_go_back),
    )


# --------------------------------------------------------------------------- validate


def validate(action: Action, obs, *, can_go_back: bool) -> None:
    t = action.type
    if t not in ACTION_TYPES:
        raise IllegalAction(f"unknown action type {t!r}")
    for f in ("target", "value", "text"):
        if f not in _FIELDS[t] and getattr(action, f) is not None:
            raise IllegalAction(f"{t} takes no {f}")
    if t == READ or t == LEAVE:
        return
    if t == BACK:
        if not can_go_back:
            raise IllegalAction("back: there is no history to go back to")
        return
    els, secs = _index(obs)
    target = action.target
    if not isinstance(target, str) or not target:
        raise IllegalAction(f"{t}: a target id is required")
    if t == SCROLL_TO:
        sec = secs.get(target)
        if sec is None:
            raise IllegalAction(f"scroll_to: {target!r} is not a section of this page")
        if not _scroll_ok(sec, obs):
            raise IllegalAction(f"scroll_to: section {sec.heading or target!r} is already in view")
        return
    el = els.get(target)
    if el is None:
        raise IllegalAction(f"{t}: {target!r} is not an element of this page")
    if el.disabled:
        raise IllegalAction(f"{t}: {el.role} {el.name!r} is disabled")
    if not _actionable(el, secs):
        raise IllegalAction(f"{t}: {el.role} {el.name!r} is not in view (scroll to its section first)")
    if t == CLICK:
        if el.role not in _CLICK_ROLES:
            raise IllegalAction(f"click: cannot click a {el.role}")
        if el.role == "link" and not _own_origin(el.href):
            raise IllegalAction(f"click: link {el.href!r} leaves the store")
    elif t == SELECT_OPTION:
        if el.role != "select":
            raise IllegalAction(f"select_option: {el.role} {el.name!r} is not a select")
        v = action.value
        if not isinstance(v, str) or v not in (el.options or []):
            raise IllegalAction(f"select_option: {v!r} is not an option of {el.name!r}")
        if v == el.value:
            raise IllegalAction(f"select_option: {v!r} is already selected")
    elif t == SET_QUANTITY:
        if el.role != "number":
            raise IllegalAction(f"set_quantity: {el.role} {el.name!r} is not a number input")
        v = action.value
        if not isinstance(v, int) or isinstance(v, bool):
            raise IllegalAction("set_quantity: value must be an integer")
        if not QUANTITY_MIN <= v <= QUANTITY_MAX:
            raise IllegalAction(f"set_quantity: {v} is outside {QUANTITY_MIN}..{QUANTITY_MAX}")
        if v == _int_value(el.value):
            raise IllegalAction(f"set_quantity: quantity is already {v}")
    elif t == SEARCH:
        if el.role != "textbox":
            raise IllegalAction(f"search: {el.role} {el.name!r} is not a text box")
        x = action.text
        if not isinstance(x, str) or not SEARCH_MIN <= len(x) <= SEARCH_MAX:
            raise IllegalAction(f"search: text must be {SEARCH_MIN}..{SEARCH_MAX} characters")


# --------------------------------------------------------------------------- action_schema


def _branch(type_: str, props: dict | None = None) -> dict:
    p = {"type": {"const": type_}}
    p.update(props or {})
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def action_schema(obs, *, can_go_back: bool) -> dict:
    la = legal_actions(obs, can_go_back=can_go_back)
    branches = [_branch(READ), _branch(LEAVE)]
    if la.back:
        branches.append(_branch(BACK))
    if la.click:
        branches.append(_branch(CLICK, {"target": {"type": "string", "enum": list(la.click)}}))
    for eid, vals in la.select_option.items():
        branches.append(_branch(SELECT_OPTION, {
            "target": {"type": "string", "const": eid},
            "value": {"type": "string", "enum": list(vals)},
        }))
    if la.set_quantity:
        branches.append(_branch(SET_QUANTITY, {
            "target": {"type": "string", "enum": list(la.set_quantity)},
            "value": {"type": "integer", "minimum": QUANTITY_MIN, "maximum": QUANTITY_MAX},
        }))
    if la.search:
        branches.append(_branch(SEARCH, {
            "target": {"type": "string", "enum": list(la.search)},
            "text": {"type": "string", "minLength": SEARCH_MIN, "maxLength": SEARCH_MAX},
        }))
    if la.scroll_to:
        branches.append(_branch(SCROLL_TO, {"target": {"type": "string", "enum": list(la.scroll_to)}}))
    return {"oneOf": branches}
