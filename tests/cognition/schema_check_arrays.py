"""Copy of tests/config/schema_check.py extended with array keywords (items, minItems, maxItems) for micro-phase 2.3.

Original docstring: test support for micro-phase 1.4: a tiny JSON-Schema checker and a schema-vs-validate consistency probe.

Only the keywords docs/actions.md implies are supported. Anything else in a schema under test fails loudly with
"unsupported keyword", so a richer schema never passes silently.
"""

from __future__ import annotations

from typing import Any

from ecosim.config.action_config import Action, IllegalAction, action_schema, validate

SUPPORTED = {
    "oneOf", "type", "enum", "const", "properties", "required", "additionalProperties",
    "minimum", "maximum", "minLength", "maxLength",
    "items", "minItems", "maxItems",  # added in this copy for the 2.3 step schema (arrays)
}
ANNOTATIONS = {"$schema", "$id", "title", "description"}  # carry no validation semantics


def check_supported(schema: Any, path: str = "$") -> None:
    """Walk a schema and fail on any keyword the checker does not implement."""
    if not isinstance(schema, dict):
        raise AssertionError(f"schema node at {path} is {type(schema).__name__}, not an object")
    for k, v in schema.items():
        if k in ANNOTATIONS:
            continue
        if k not in SUPPORTED:
            raise AssertionError(f"unsupported keyword {k!r} at {path}: extend tests/config/schema_check.py or change the schema")
        if k == "oneOf":
            assert isinstance(v, list) and v, f"oneOf at {path} must be a non-empty list"
            for i, sub in enumerate(v):
                check_supported(sub, f"{path}.oneOf[{i}]")
        elif k == "properties":
            assert isinstance(v, dict), f"properties at {path} must be an object"
            for name, sub in v.items():
                check_supported(sub, f"{path}.properties.{name}")
        elif k == "items":
            check_supported(v, f"{path}.items")
        elif k == "additionalProperties":
            if isinstance(v, dict):
                check_supported(v, f"{path}.additionalProperties")
            else:
                assert isinstance(v, bool), f"additionalProperties at {path} must be bool or schema"


def _is_type(inst: Any, t: str) -> bool:
    if t == "object":
        return isinstance(inst, dict)
    if t == "string":
        return isinstance(inst, str)
    if t == "integer":
        return isinstance(inst, int) and not isinstance(inst, bool)
    if t == "number":
        return isinstance(inst, (int, float)) and not isinstance(inst, bool)
    if t == "boolean":
        return isinstance(inst, bool)
    if t == "array":
        return isinstance(inst, list)
    if t == "null":
        return inst is None
    raise AssertionError(f"unsupported keyword value: type {t!r}")


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def accepts(inst: Any, schema: dict) -> bool:
    """True iff `inst` validates against `schema` (JSON-Schema semantics for the supported keywords)."""
    check_supported(schema)
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(inst, t) for t in ts):
            return False
    if "enum" in schema and not any(_same(inst, v) for v in schema["enum"]):
        return False
    if "const" in schema and not _same(inst, schema["const"]):
        return False
    if isinstance(inst, dict):
        for r in schema.get("required", []):
            if r not in inst:
                return False
        props = schema.get("properties", {})
        for k, v in inst.items():
            if k in props:
                if not accepts(v, props[k]):
                    return False
            else:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    return False
                if isinstance(ap, dict) and not accepts(v, ap):
                    return False
    if _is_type(inst, "integer") or (isinstance(inst, float) and not isinstance(inst, bool)):
        if "minimum" in schema and inst < schema["minimum"]:
            return False
        if "maximum" in schema and inst > schema["maximum"]:
            return False
    if isinstance(inst, str):
        if "minLength" in schema and len(inst) < schema["minLength"]:
            return False
        if "maxLength" in schema and len(inst) > schema["maxLength"]:
            return False
    if isinstance(inst, list):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            return False
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            return False
        if "items" in schema and not all(accepts(x, schema["items"]) for x in inst):
            return False
    if "oneOf" in schema:
        if sum(1 for sub in schema["oneOf"] if accepts(inst, sub)) != 1:
            return False
    return True


# ------------------------------------------------------------------ schema vs validate


def is_legal(action: Action, obs, can_go_back: bool) -> bool:
    try:
        validate(action, obs, can_go_back=can_go_back)
    except IllegalAction:
        return False
    return True


def candidate_actions(obs) -> list[Action]:
    """A grid of plausible and implausible actions built from an observation (no ids are hard-coded)."""
    out: list[Action] = []

    def A(t, target=None, value=None, text=None):  # noqa: N802
        try:
            a = Action(type=t, target=target, value=value, text=text)
        except ValueError:  # the constructor may refuse e.g. empty text; the grid just skips those
            return None
        out.append(a)
        return a

    A("read"), A("leave"), A("back"), A("click", "e-00000000"), A("scroll_to", "s-00000000")
    A("search", "e-00000000", text="lamp")
    for s in obs.sections:
        A("scroll_to", s.id)
        A("click", s.id)
    for e in obs.elements:
        A("scroll_to", e.id)
        A("click", e.id)
        A("search", e.id, text="lamp")
        A("search", e.id, text="")
        A("search", e.id, text="x" * 100)
        A("search", e.id, text="x" * 101)
        for v in (0, 1, 2, 99, 100, 1000, -1):
            A("set_quantity", e.id, value=v)
        if e.value and e.value.isdigit():
            A("set_quantity", e.id, value=int(e.value))
        A("select_option", e.id, value="No such option")
        for o in e.options or []:
            A("select_option", e.id, value=o)
    return out


def schema_vs_validate_problems(obs, can_go_back: bool) -> list[str]:
    """Differences between `validate` and `action_schema` over the candidate grid (empty list = consistent).

    Rules: every legal action must be accepted by the schema. An illegal action must be rejected, with one allowed
    exception: set_quantity values inside 1..99 on an enabled number input (the schema cannot know the input's current value or its own
    min/max; the executor checks those).
    """
    schema = action_schema(obs, can_go_back=can_go_back)
    check_supported(schema)
    problems = []
    by_id = {e.id: e for e in obs.elements}
    for a in candidate_actions(obs):
        legal = is_legal(a, obs, can_go_back)
        acc = accepts(a.to_dict(), schema)
        if legal and not acc:
            problems.append(f"legal but schema rejects: {a.to_dict()}")
        if not legal and acc:
            el = by_id.get(a.target)
            relaxed = (a.type == "set_quantity" and isinstance(a.value, int) and 1 <= a.value <= 99
                       and el is not None and el.role == "number" and not el.disabled)
            if not relaxed:
                problems.append(f"illegal but schema accepts: {a.to_dict()}")
    return problems
