"""Session logger (micro-phase 2.4). Contract: docs/logs.md (frozen). Standard library only (plus the 1.4 action types).

    log = SessionLog.start(crowd_id=..., store=..., page_version="A", edit=None, entry_path="/index.html", seed=1,
                           model=..., prompt_commit=..., variant="full", persona=persona)
    log.add_step(obs=obs, state=state, action=action, info=info, page_hash=..., exposed=False, usage=..., ...)
    log.add_failed_step(obs=obs, page_hash=..., error="...", ...)       # then the session ends with end="error"
    record = log.finish(end="leave")        # the only place outcomes, totals and first_exposure_step are computed
    validate_record(record) -> list[str]    # every problem found; [] when valid
    SessionLog.from_record(record)          # round-trip (validates first)
    append_jsonl(path, record)              # fcntl-locked, one line, fsync; safe with many processes
    read_jsonl(path)                        # validated records; raises on anything it cannot trust
    section_in_focus(obs) -> str | None

Records are plain dicts made of JSON types only. No raw page text is stored: observations enter only as their hash.

Choices where the spec leaves room (all recorded in the handoff)
-----------------------------------------------------------------
* ``usage`` totals cover the steps this session actually ran: all steps, or for a fork the steps from
  ``forked_from.step`` on (copied steps were paid for by the baseline session). ``calls`` is the sum of ``attempts``, and a step's
  ``attempts`` counts HTTP calls to the model server (the client's own retry after invalid JSON counts), not the
  session loop's attempts (docs/session.md, ecosim/policy/llm_policy.py).
  ``usd`` comes from ``finish(usd=...)`` because the logger knows no prices.
* ``reached_checkout`` is ``end == "checkout"`` (the session loop ends a session the moment the shopper reaches the
  checkout page, so the last step's click is what got there).
* A failed step carries the previous step's mental state (the state did not change), or an empty "explore" state when
  it is the first step; its ``metric_type`` is ``null``.
* ``section_in_focus`` ignores sections whose container tag (``Section.tag``) is header, nav or footer, unless
  nothing else is in view.
"""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from ecosim.config.action_config import METRIC_TYPES, Action, metric_type

__all__ = ["SCHEMA_VERSION", "SessionLog", "SchemaVersionError", "validate_record", "append_jsonl", "read_jsonl",
           "section_in_focus"]

SCHEMA_VERSION = "1.0"
ENDS = ("leave", "step_cap", "checkout", "error")
PAGE_VERSIONS = ("A", "B")
VARIANTS = ("full", "no_persona")
PURCHASE_KINDS = ("add_to_cart", "option", "checkout")

_TOP_KEYS = ("schema_version", "session_id", "crowd_id", "store", "page_version", "edit", "entry_path", "seed", "model",
             "prompt_commit", "variant", "persona", "forked_from", "first_exposure_step", "steps", "outcome", "usage",
             "started_at", "wall_seconds")
_STEP_KEYS = ("step", "url", "page_hash", "obs_hash", "section", "state", "action", "target", "metric_type",
              "purchase_intent", "purchase_kind", "navigated", "exposed", "usage", "latency_ms", "attempts", "error")
_OUTCOME_KEYS = ("end", "step", "section", "first_step", "first_step_at", "add_to_cart", "add_to_cart_at",
                 "reached_checkout")
_USAGE_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "calls", "usd")
_STEP_USAGE_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens")
_EMPTY_STATE = {"stage": "explore", "beliefs": [], "doubts": [], "intention": ""}
_TIME_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")


class SchemaVersionError(ValueError):
    """A record's ``schema_version`` is not the one this reader understands. It never guesses."""


# --------------------------------------------------------------------------- small helpers


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _plain(x: Any) -> Any:
    """A deep copy made of JSON types only (tuples become lists); objects with ``to_dict`` are converted first."""
    if hasattr(x, "to_dict"):
        x = x.to_dict()
    return json.loads(json.dumps(x, allow_nan=False))


def _usage3(u: Any) -> dict:
    get = (lambda k: u.get(k, 0)) if isinstance(u, dict) else (lambda k: getattr(u, k, 0)) if u is not None else (lambda k: 0)
    out = {k: get(k) for k in _STEP_USAGE_KEYS}
    for k, v in out.items():
        if not _is_int(v) or v < 0:
            raise ValueError(f"usage.{k} must be an int >= 0, got {v!r}")
    return out


def _path_of(url: str) -> str:
    p = urlsplit(url)
    return p.path + (f"?{p.query}" if p.query else "")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- section_in_focus


def _union_len(spans: list[tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


_CHROME_TAGS = ("header", "nav", "footer")


def section_in_focus(obs) -> str | None:
    """The one section the shopper is "in": most visible area, innermost when nested, ties by document order.

    ``None`` for a static-mode observation (no viewport) or when nothing is in view. Visible area is measured on the
    section's own area: a section nested inside another takes its own area away from the parent, so the innermost
    section wins where it fills the view and the parent wins where its own content does. Sections whose container
    tag (``Section.tag``) is header, nav or footer only count when nothing else is in view.
    """
    vp = getattr(obs, "viewport", None)
    if vp is None:
        return None
    lo, hi = vp.scroll_y, vp.scroll_y + vp.height
    spans: list[tuple[Any, float, float, bool]] = []   # (section, visible_top, visible_bottom, counts), document order
    for s in obs.sections:
        if s.y_top is None or s.y_bottom is None:
            continue
        a, b = max(s.y_top, lo), min(s.y_bottom, hi)
        if b > a:
            spans.append((s, a, b, getattr(s, "tag", "") not in _CHROME_TAGS))
    if not spans:
        return None

    def own_area(i: int) -> float:
        s, a, b, _ = spans[i]
        inner = [(a2, b2) for j, (t, a2, b2, _) in enumerate(spans)
                 if j > i and t.y_top >= s.y_top - 1 and t.y_bottom <= s.y_bottom + 1]
        return (b - a) - _union_len(inner)

    pool = [i for i, sp in enumerate(spans) if sp[3]] or list(range(len(spans)))
    best = max(pool, key=lambda i: (own_area(i), -i))
    return spans[best][0].id


# --------------------------------------------------------------------------- outcome (the one place it is computed)


def _compute_outcome(steps: list[dict], end: str) -> dict:
    first = next((s["step"] for s in steps if s.get("purchase_intent") is True), None)
    cart = next((s["step"] for s in steps if s.get("purchase_kind") == "add_to_cart"), None)
    last = steps[-1]
    return {"end": end, "step": last["step"], "section": last["section"],
            "first_step": first is not None, "first_step_at": first,
            "add_to_cart": cart is not None, "add_to_cart_at": cart,
            "reached_checkout": end == "checkout"}


def _compute_usage(steps: list[dict], fork_step: int, usd: float) -> dict:
    own = [s for s in steps if s["step"] >= fork_step]
    return {"prompt_tokens": sum(s["usage"]["prompt_tokens"] for s in own),
            "cached_tokens": sum(s["usage"]["cached_tokens"] for s in own),
            "completion_tokens": sum(s["usage"]["completion_tokens"] for s in own),
            "calls": sum(s["attempts"] for s in own), "usd": usd}


def _first_exposure(steps: list[dict]) -> int | None:
    return next((s["step"] for s in steps if s.get("exposed") is True), None)


# --------------------------------------------------------------------------- SessionLog


class SessionLog:
    """Builds one session record. The header is fixed by ``start``; steps are appended; ``finish`` seals it."""

    def __init__(self, header: dict, steps: list[dict], t0: float):
        self._header = header
        self._steps = steps
        self._t0 = t0
        self._record: dict | None = None

    # ---- construction

    @classmethod
    def start(cls, *, crowd_id: str, store: str, page_version: str, edit: str | None, entry_path: str, seed: int,
              model: str, prompt_commit: str, variant: str, persona: Any, forked_from: dict | None = None,
              steps: list[dict] | None = None, started_at: str | None = None) -> "SessionLog":
        """``steps`` (optional, for a fork): the copied step dicts of the baseline session, before ``forked_from.step``."""
        persona = None if persona is None else _plain(persona)
        pid = persona.get("persona_id") if isinstance(persona, dict) else None
        header = {
            "schema_version": SCHEMA_VERSION,
            "session_id": f"{crowd_id}/{pid if isinstance(pid, str) else 'none'}/{page_version}",
            "crowd_id": crowd_id, "store": store, "page_version": page_version, "edit": edit,
            "entry_path": entry_path, "seed": seed, "model": model, "prompt_commit": prompt_commit,
            "variant": variant, "persona": persona,
            "forked_from": None if forked_from is None else _plain(forked_from),
            "started_at": started_at or _now(),
        }
        return cls(header, [copy.deepcopy(s) for s in (steps or [])], time.monotonic())

    @classmethod
    def from_record(cls, record: dict) -> "SessionLog":
        """A finished log from a record (round-trip). Raises ``ValueError`` listing every problem if it is invalid."""
        problems = validate_record(record)
        if problems:
            raise ValueError("invalid session record: " + "; ".join(problems))
        rec = copy.deepcopy(record)
        header = {k: rec[k] for k in ("schema_version", "session_id", "crowd_id", "store", "page_version", "edit",
                                      "entry_path", "seed", "model", "prompt_commit", "variant", "persona",
                                      "forked_from", "started_at")}
        log = cls(header, rec["steps"], time.monotonic())
        log._record = rec
        return log

    def __len__(self) -> int:
        return len(self._steps)

    # ---- steps

    def _check_open(self) -> None:
        if self._record is not None:
            raise ValueError("the log is finished")
        if self._steps and self._steps[-1]["action"] is None:
            raise ValueError("a failed step ends the session; call finish(end='error')")

    @staticmethod
    def _target(obs, action: Action, info) -> dict | None:
        tid = action.target
        if tid is None:
            return None
        for e in obs.elements:
            if e.id == tid:
                return {"id": tid, "role": e.role, "text": e.name}
        for s in obs.sections:
            if s.id == tid:
                return {"id": tid, "role": "section", "text": s.heading}
        role, name = getattr(info, "target_role", None), getattr(info, "target_name", None)
        return None if role is None else {"id": tid, "role": role, "text": name or ""}

    def add_step(self, *, obs, state, action, info, page_hash: str, exposed: bool, usage=None, latency_ms: int = 0,
                 attempts: int = 1) -> dict:
        """Log one step taken on ``obs`` (the observation the shopper saw) and return the step dict."""
        self._check_open()
        act = action if isinstance(action, Action) else Action.from_dict(action)
        step = {
            "step": len(self._steps),
            "url": _path_of(obs.url),
            "page_hash": page_hash,
            "obs_hash": obs.obs_hash,
            "section": section_in_focus(obs),
            "state": _plain(state),
            "action": act.to_dict(),
            "target": self._target(obs, act, info),
            "metric_type": metric_type(act, bool(info.purchase_intent)),
            "purchase_intent": bool(info.purchase_intent),
            "purchase_kind": getattr(info, "purchase_kind", None),
            "navigated": bool(info.navigated),
            "exposed": bool(exposed),
            "usage": _usage3(usage),
            "latency_ms": int(round(latency_ms)),
            "attempts": attempts,
            "error": info.error,
        }
        self._steps.append(step)
        return copy.deepcopy(step)

    def add_failed_step(self, *, obs, page_hash: str, error: str, usage=None, latency_ms: int = 0, attempts: int = 1,
                        exposed: bool = False) -> dict:
        """Log a step whose model output stayed invalid after retries. The session ends: ``finish(end='error')``."""
        self._check_open()
        step = {
            "step": len(self._steps),
            "url": _path_of(obs.url),
            "page_hash": page_hash,
            "obs_hash": obs.obs_hash,
            "section": section_in_focus(obs),
            "state": copy.deepcopy(self._steps[-1]["state"]) if self._steps else copy.deepcopy(_EMPTY_STATE),
            "action": None,
            "target": None,
            "metric_type": None,
            "purchase_intent": False,
            "purchase_kind": None,
            "navigated": False,
            "exposed": bool(exposed),
            "usage": _usage3(usage),
            "latency_ms": int(round(latency_ms)),
            "attempts": attempts,
            "error": str(error),
        }
        self._steps.append(step)
        return copy.deepcopy(step)

    # ---- sealing

    def finish(self, end: str, *, usd: float = 0.0) -> dict:
        """Seal the log and return the record. Outcome, totals and ``first_exposure_step`` are computed here, nowhere
        else. Raises ``ValueError`` listing every problem if the result would not validate. Calling it again on a
        finished log recomputes the same record (``started_at`` and ``wall_seconds`` stay fixed)."""
        if not self._steps:
            raise ValueError("a session needs at least one step")
        if self._record is not None:
            wall = self._record["wall_seconds"]
            usd = self._record["usage"]["usd"] if usd == 0.0 else usd
        else:
            wall = round(time.monotonic() - self._t0, 3)
        fork = self._header["forked_from"]
        rec = {
            **{k: copy.deepcopy(self._header[k]) for k in _TOP_KEYS if k in self._header and k != "started_at"},
            "first_exposure_step": _first_exposure(self._steps),
            "steps": copy.deepcopy(self._steps),
            "outcome": _compute_outcome(self._steps, end),
            "usage": _compute_usage(self._steps, fork["step"] if fork else 0, usd),
            "started_at": self._header["started_at"],
            "wall_seconds": wall,
        }
        rec = {k: rec[k] for k in _TOP_KEYS}
        problems = validate_record(rec)
        if problems:
            raise ValueError("invalid session record: " + "; ".join(problems))
        self._record = rec
        return copy.deepcopy(rec)

    def to_record(self) -> dict:
        """The finished record (a copy). Raises if the log is not finished."""
        if self._record is None:
            raise ValueError("the log is not finished")
        return copy.deepcopy(self._record)


# --------------------------------------------------------------------------- validate_record


def _str(d: dict, k: str, w: str, out: list[str], *, none_ok: bool = False) -> None:
    v = d.get(k)
    if not (isinstance(v, str) or (none_ok and v is None)):
        out.append(f"{w}{k} must be a {'string or null' if none_ok else 'string'}")


def _step_problems(i: int, s: Any, version_a: bool) -> list[str]:
    w = f"steps[{i}]."
    if not isinstance(s, dict):
        return [f"steps[{i}] must be an object"]
    out: list[str] = []
    for k in _STEP_KEYS:
        if k not in s:
            out.append(f"{w}{k} is missing")
    for k in s:
        if k not in _STEP_KEYS:
            out.append(f"{w}{k} is not a known field")
    if out:
        return out
    if not _is_int(s["step"]):
        out.append(f"{w}step must be an int")
    for k in ("url", "page_hash", "obs_hash"):
        _str(s, k, w, out)
    _str(s, "section", w, out, none_ok=True)
    for k in ("purchase_intent", "navigated", "exposed"):
        if not isinstance(s[k], bool):
            out.append(f"{w}{k} must be a boolean")
    if s["exposed"] is True and version_a:
        out.append(f"{w}exposed is true but the page version is A")
    if not (_is_int(s["latency_ms"]) and s["latency_ms"] >= 0):
        out.append(f"{w}latency_ms must be an int >= 0")
    if not (_is_int(s["attempts"]) and s["attempts"] >= 1):
        out.append(f"{w}attempts must be an int >= 1")
    _str(s, "error", w, out, none_ok=True)
    u = s["usage"]
    if not isinstance(u, dict) or set(u) != set(_STEP_USAGE_KEYS):
        out.append(f"{w}usage must be an object with exactly {list(_STEP_USAGE_KEYS)}")
    else:
        for k in _STEP_USAGE_KEYS:
            if not (_is_int(u[k]) and u[k] >= 0):
                out.append(f"{w}usage.{k} must be an int >= 0")
    st = s["state"]
    if not isinstance(st, dict) or set(st) != {"stage", "beliefs", "doubts", "intention"}:
        out.append(f"{w}state must be an object with stage, beliefs, doubts, intention")
    k = s["purchase_kind"]
    if k is not None and k not in PURCHASE_KINDS:
        out.append(f"{w}purchase_kind must be null or one of {'|'.join(PURCHASE_KINDS)}")
    if isinstance(s["purchase_intent"], bool) and s["purchase_intent"] != (k is not None):
        out.append(f"{w}purchase_intent must be true exactly when purchase_kind is not null")
    a, mt, tg = s["action"], s["metric_type"], s["target"]
    if a is None:
        if not (isinstance(s["error"], str) and s["error"]):
            out.append(f"{w}a step with action null needs an error")
        if mt is not None:
            out.append(f"{w}metric_type must be null when action is null")
        if tg is not None:
            out.append(f"{w}target must be null when action is null")
        return out
    try:
        act = Action.from_dict(a)
    except ValueError as e:
        out.append(f"{w}action is invalid: {e}")
        act = None
    if mt not in METRIC_TYPES:
        out.append(f"{w}metric_type must be one of {'|'.join(METRIC_TYPES)}")
    elif act is not None and isinstance(s["purchase_intent"], bool) and mt != metric_type(act, s["purchase_intent"]):
        out.append(f"{w}metric_type {mt!r} does not match the action and purchase_intent")
    if tg is not None:
        if not (isinstance(tg, dict) and set(tg) == {"id", "role", "text"}
                and all(isinstance(tg[x], str) for x in tg)):
            out.append(f"{w}target must be null or an object of strings id, role, text")
        elif act is not None and tg["id"] != act.target:
            out.append(f"{w}target.id must equal the action's target")
    elif act is not None and act.target is not None:
        out.append(f"{w}target is null but the action has a target")
    return out


def validate_record(record: Any) -> list[str]:
    """Every problem found in a session record; ``[]`` when it is valid."""
    if not isinstance(record, dict):
        return ["record must be an object"]
    out: list[str] = []
    for k in _TOP_KEYS:
        if k not in record:
            out.append(f"{k} is missing")
    for k in record:
        if k not in _TOP_KEYS:
            out.append(f"{k} is not a known field")
    if out:
        return out
    r = record
    if r["schema_version"] != SCHEMA_VERSION:
        out.append(f"schema_version must be {SCHEMA_VERSION!r}, got {r['schema_version']!r}")
    for k in ("session_id", "crowd_id", "store", "entry_path", "model", "prompt_commit", "started_at"):
        _str(r, k, "", out)
    _str(r, "edit", "", out, none_ok=True)
    if r["page_version"] not in PAGE_VERSIONS:
        out.append(f"page_version must be one of {'|'.join(PAGE_VERSIONS)}")
    if r["variant"] not in VARIANTS:
        out.append(f"variant must be one of {'|'.join(VARIANTS)}")
    if not _is_int(r["seed"]):
        out.append("seed must be an int")
    if isinstance(r["started_at"], str) and not _TIME_RE.match(r["started_at"]):
        out.append("started_at must look like 2026-12-22T18:00:00Z")
    if not (_is_num(r["wall_seconds"]) and r["wall_seconds"] >= 0):
        out.append("wall_seconds must be a number >= 0")
    p = r["persona"]
    if p is not None and not (isinstance(p, dict) and isinstance(p.get("persona_id"), str)):
        out.append("persona must be null or an object with a string persona_id")
    pid = p["persona_id"] if isinstance(p, dict) and isinstance(p.get("persona_id"), str) else "none"
    if isinstance(r["crowd_id"], str) and r["session_id"] != f"{r['crowd_id']}/{pid}/{r['page_version']}":
        out.append("session_id must be <crowd_id>/<persona_id>/<page_version>")
    steps = r["steps"]
    if not isinstance(steps, list) or not steps:
        out.append("steps must be a non-empty list")
        steps = []
    f = r["forked_from"]
    if f is not None:
        if not (isinstance(f, dict) and set(f) == {"session_id", "step"} and isinstance(f["session_id"], str)
                and _is_int(f["step"]) and 0 <= f["step"] <= max(len(steps), 0)):
            out.append("forked_from must be null or {session_id: str, step: int within the steps}")
            f = None
    for i, s in enumerate(steps):
        out += _step_problems(i, s, r["page_version"] == "A")
    ok_steps = [s for s in steps if isinstance(s, dict) and all(k in s for k in _STEP_KEYS)]
    if len(ok_steps) == len(steps) and steps:
        for i, s in enumerate(steps):
            if s["step"] != i:
                out.append(f"steps[{i}].step must equal its index {i} (numbering is contiguous from 0)")
        for i, s in enumerate(steps[:-1]):
            if s["action"] is None:
                out.append(f"steps[{i}] failed but is not the last step")
            elif s["action"].get("type") == "leave":
                out.append(f"steps[{i}] is a leave but is not the last step")
        fe = _first_exposure(steps)
        if r["first_exposure_step"] != fe:
            out.append(f"first_exposure_step must be {fe!r} (the first exposed step), got {r['first_exposure_step']!r}")
        out += _outcome_problems(r["outcome"], steps)
        fork_step = f["step"] if f else 0
        try:
            want = _compute_usage(steps, fork_step, 0.0)
        except (KeyError, TypeError):
            want = None
        u = r["usage"]
        if not isinstance(u, dict) or set(u) != set(_USAGE_KEYS):
            out.append(f"usage must be an object with exactly {list(_USAGE_KEYS)}")
        elif want is not None:
            for k in _USAGE_KEYS[:4]:
                if u[k] != want[k]:
                    out.append(f"usage.{k} must equal the sum over this session's steps ({want[k]}), got {u[k]!r}")
            if not (_is_num(u["usd"]) and u["usd"] >= 0):
                out.append("usage.usd must be a number >= 0")
    return out


def _outcome_problems(o: Any, steps: list[dict]) -> list[str]:
    if not isinstance(o, dict) or set(o) != set(_OUTCOME_KEYS):
        return [f"outcome must be an object with exactly {list(_OUTCOME_KEYS)}"]
    out: list[str] = []
    if o["end"] not in ENDS:
        out.append(f"outcome.end must be one of {'|'.join(ENDS)}")
        return out
    try:
        want = _compute_outcome(steps, o["end"])
    except (KeyError, TypeError):
        return out
    for k in _OUTCOME_KEYS:
        if o[k] != want[k] or type(o[k]) is not type(want[k]):
            out.append(f"outcome.{k} must be {want[k]!r} given the steps, got {o[k]!r}")
    last = steps[-1]
    if o["end"] == "leave" and not (last["action"] and last["action"].get("type") == "leave"):
        out.append("outcome.end is leave but the last action is not leave")
    if o["end"] == "error" and not (isinstance(last["error"], str) and last["error"]):
        out.append("outcome.end is error but the last step has no error")
    if last["action"] is None and o["end"] != "error":
        out.append("the last step failed, so outcome.end must be error")
    return out


# --------------------------------------------------------------------------- JSONL


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    """Append one validated record as one line. Takes an exclusive ``flock``, writes the whole line, fsyncs.

    Safe when many processes append to the same file: lines are never interleaved or torn. Refuses an invalid
    record (``ValueError``) and NaN or Infinity anywhere in it.
    """
    problems = validate_record(record)
    if problems:
        raise ValueError("refusing to write an invalid session record: " + "; ".join(problems))
    data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    """Yield each record of a log file. Raises ``ValueError`` (naming the line) for a blank, torn or invalid line and
    ``SchemaVersionError`` for an unknown ``schema_version``: nothing is skipped silently."""
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            where = f"{path}:{n}"
            if not line.strip():
                raise ValueError(f"{where}: blank line")
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as e:
                raise ValueError(f"{where}: not valid JSON ({e})") from None
            if not isinstance(rec, dict):
                raise ValueError(f"{where}: not a JSON object")
            if rec.get("schema_version") != SCHEMA_VERSION:
                raise SchemaVersionError(f"{where}: unknown schema_version {rec.get('schema_version')!r}")
            problems = validate_record(rec)
            if problems:
                raise ValueError(f"{where}: invalid session record: " + "; ".join(problems))
            yield rec
