"""Build pages.json, the page layouts the viewer draws sessions over. Stdlib only.

Used for real pages (from_reader.py, capture.py) and for the mock pages. Session logs are not built here: they
have one writer, ecosim.simulation.episode_logger (docs/logs.md).
"""

from __future__ import annotations

import copy

from .schema import SCHEMA_VERSION, check_pages


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def page_layout(*, page_hash, sections, height=None, width=1280, edit=None, changed_ids=(),
                screenshot=None) -> dict:
    """One page entry for pages.json. height defaults to the bottom of the last section."""
    sections = copy.deepcopy(list(sections))
    if height is None:
        # only well-formed sections count; _check_one_page reports the rest
        ends = [s["y"] + s["height"] for s in sections
                if isinstance(s, dict) and _is_num(s.get("y")) and _is_num(s.get("height"))]
        height = max(ends, default=0)
    pg = {"page_hash": page_hash, "edit": edit, "height": height,
          "changed_ids": list(changed_ids), "sections": sections}
    if width != 1280:
        pg["width"] = width
    if screenshot is not None:
        pg["screenshot"] = screenshot
    problems = _check_one_page(pg)
    if problems:
        raise ValueError("invalid page: " + "; ".join(problems))
    return pg


def _check_one_page(pg: dict) -> list[str]:
    doc = {"schema_version": SCHEMA_VERSION, "store": "-", "viewport": {"width": 1, "height": 1},
           "pages": {"-": pg}}
    return check_pages(doc)


def pages_doc(*, store, pages, viewport=(1280, 800)) -> dict:
    return {"schema_version": SCHEMA_VERSION, "store": store,
            "viewport": {"width": viewport[0], "height": viewport[1]}, "pages": pages}
