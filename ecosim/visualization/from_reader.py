"""Turn a 1.3 page reader Observation (layout mode) into a viewer page layout: one entry of pages.json.

Spec: docs/reader.md §2. Takes an Observation or its to_dict() output, so it doesn't import the reader.
Ids come from the reader (s-… for sections, e-… for elements); none are made up here.

    from ecosim.visualization.from_reader import page_from_observation
    from ecosim.visualization.records import pages_doc
    pages = pages_doc(store=slug, pages={"A": page_from_observation(obs_a, page_hash=hash_a),
                                         "B": page_from_observation(obs_b, page_hash=hash_b, edit=edit,
                                                                     changed_ids=changed_ids(obs_a, obs_b))})

`page_hash` identifies the page version (1.6 / 3.2 supply it). It is not `obs_hash`, which changes with scroll.
"""

from __future__ import annotations

from typing import Any, Iterable

from .records import page_layout


def _as_dict(obs: Any) -> dict:
    if isinstance(obs, dict):
        return obs
    to_dict = getattr(obs, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise ValueError("expected a page reader Observation or its to_dict() output")


# A section with no heading is named by its container tag, in the words the reader's own text uses (decision 0018).
_TAG_LABELS = {"header": "(header)", "nav": "(navigation)", "footer": "(footer)", "dialog": "(dialog)"}


def _text(e: dict) -> str:
    """What the viewer prints for an element: its accessible name, plus the current value for selects and inputs."""
    name, value = e.get("name") or "", e.get("value")
    if e.get("role") in ("select", "textbox", "number") and value:
        return f"{name}: {value}" if name else str(value)
    return name


def page_from_observation(obs: Any, *, page_hash: str, edit: str | None = None,
                          changed_ids: Iterable[str] = (), screenshot: str | None = None) -> dict:
    """One page layout for pages.json, from a layout-mode Observation of the whole page.

    Sections become {name: section id, label: heading (or the container tag when there is none), y: y_top,
    height: y_bottom - y_top}, sorted by y with an enclosing section before the sections nested in it. Elements
    keep their reader id, role and box. Sections with no height (nothing to draw) are left out together with their
    elements. Raises ValueError for a static-mode Observation (it has no geometry) or when the result breaks the
    viewer contract.
    """
    o = _as_dict(obs)
    if o.get("mode") != "layout":
        raise ValueError("needs a layout-mode Observation; static mode has no geometry")
    vp = o.get("viewport") or {}
    changed = [str(i) for i in changed_ids]
    changed_set = set(changed)

    by_section: dict[str, list[dict]] = {}
    for e in o.get("elements") or []:
        el = {"id": e["id"], "role": e["role"], "text": _text(e), "changed": e["id"] in changed_set}
        if e.get("box") is not None:
            x, y, w, h = e["box"]
            el["box"] = {"x": x, "y": y, "w": w, "h": h}
        by_section.setdefault(e.get("section_id"), []).append(el)

    sections = []
    for s in o.get("sections") or []:
        top, bottom = s.get("y_top"), s.get("y_bottom")
        if top is None or bottom is None or bottom <= top:
            continue
        sec: dict[str, Any] = {"name": s["id"], "y": top, "height": bottom - top}
        label = s.get("heading") or _TAG_LABELS.get(s.get("tag") or "")
        if label:
            sec["label"] = label
        sec["elements"] = by_section.get(s["id"], [])
        sections.append(sec)
    sections.sort(key=lambda s: (s["y"], -s["height"]))

    return page_layout(page_hash=page_hash, sections=sections, height=vp.get("page_height"),
                       width=vp.get("width") or 1280, edit=edit, changed_ids=changed, screenshot=screenshot)
