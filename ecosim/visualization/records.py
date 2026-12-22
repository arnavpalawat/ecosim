"""Build viewer data: page layouts (pages.json) and mock session records (sessions.jsonl). Stdlib only.

page_layout and pages_doc build layouts for real pages too (see from_reader.py). SessionRecorder is for mock data
only: real session logs have one producer, 2.4's episode logger, and the viewer only reads and validates them
(decision 0015). Remove SessionRecorder once 2.4 exists. Everything built here is checked against
ecosim.visualization.schema, the same rules real logs must pass.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

from .schema import SCHEMA_VERSION, TRAITS, check_pages, check_session

_PERSONA_ORDER = ("persona_id", "age_band", "income_band", "region", "shopping_frequency",
                  "price_sensitivity", "patience", "big_five", "goal", "budget")


def persona_dict(p) -> dict:
    """A plain JSON-safe dict from an ecosim.profile.profile_sampler.Persona or a dict, in dataclass field order."""
    if dataclasses.is_dataclass(p) and not isinstance(p, type):
        d = dataclasses.asdict(p)
    elif isinstance(p, dict):
        d = copy.deepcopy(p)
    else:
        raise ValueError("persona must be a dataclass or a dict")
    b = d.get("big_five")
    if isinstance(b, dict):
        d["big_five"] = {**{k: b[k] for k in TRAITS if k in b}, **{k: v for k, v in b.items() if k not in TRAITS}}
    out = {k: d[k] for k in _PERSONA_ORDER if k in d}
    out.update({k: v for k, v in d.items() if k not in out})
    return out


class SessionRecorder:
    """Collects the steps of one shopper session on one page version and builds the record."""

    def __init__(self, *, session_id, store, page_version, page_hash, seed, persona,
                 crowd_id=None, edit=None, model=None):
        self._head = {"session_id": session_id, "crowd_id": crowd_id, "store": store,
                      "page_version": page_version, "page_hash": page_hash, "edit": edit,
                      "seed": seed, "model": model}
        self._persona = persona_dict(persona)
        self.steps: list[dict] = []
        self.first_exposure_step: int | None = None
        self._done = False

    def step(self, *, section, state, action, obs_hash=None, usage=None, latency_ms=None, url=None) -> dict:
        if self._done:
            raise ValueError("session already finished")
        s = {"step": len(self.steps)}
        for k, v in (("obs_hash", obs_hash), ("section", section), ("state", state), ("action", action),
                     ("usage", usage), ("latency_ms", latency_ms), ("url", url)):
            if k == "section" or k in ("state", "action") or v is not None:
                s[k] = copy.deepcopy(v)
        self.steps.append(s)
        return s

    def mark_exposure(self) -> None:
        """First exposure is the next step to be recorded. Only the first call counts."""
        if self._done:
            raise ValueError("session already finished")
        if self.first_exposure_step is None:
            self.first_exposure_step = len(self.steps)

    def finish(self, outcome_type) -> dict:
        if self._done:
            raise ValueError("session already finished")
        if not self.steps:
            raise ValueError("cannot finish a session with no steps")
        h = self._head
        last = self.steps[-1]
        rec = {"schema_version": SCHEMA_VERSION, "session_id": h["session_id"]}
        if h["crowd_id"] is not None:
            rec["crowd_id"] = h["crowd_id"]
        rec.update(store=h["store"], page_version=h["page_version"], page_hash=h["page_hash"],
                   edit=h["edit"], seed=h["seed"])
        if h["model"] is not None:
            rec["model"] = h["model"]
        rec.update(persona=self._persona, first_exposure_step=self.first_exposure_step,
                   steps=copy.deepcopy(self.steps),
                   outcome={"type": outcome_type, "step": last["step"], "section": last["section"]})
        problems = check_session(rec)
        if problems:
            raise ValueError("invalid session: " + "; ".join(problems))
        self._done = True
        return rec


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


def append_jsonl(path, records) -> None:
    with open(Path(path), "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, allow_nan=False) + "\n")
