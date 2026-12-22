"""Viewer data contract (schema 0.2-draft) and its checks. Stdlib only.

A data folder holds sessions.jsonl and pages.json (plus image files that pages.json names by
relative path). See docs/viz-handoff.md for where each field comes from.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA_VERSION = "0.2-draft"
STAGES = ("explore", "evaluate", "compare", "decide", "confirm")
ACTION_TYPES = ("click", "scroll_to", "search", "select_option", "set_quantity", "back", "read", "leave")
OUTCOME_TYPES = ("add_to_cart", "checkout", "leave", "step_cap")
ROLES = ("heading", "text", "button", "select", "link", "rating", "image")

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")
PERSONA_STR = ("age_band", "income_band", "region", "shopping_frequency")
PERSONA_UNIT = ("price_sensitivity", "patience")
EPS = 1e-6
PX_TOL = 1.0  # page px: measured layouts round edges (1.3 reader: adjacent sections can share 1 px)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _unit(x) -> bool:
    return _num(x) and 0 <= x <= 1


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif")


def _safe_screenshot(sc) -> bool:
    """A plain relative image path: no scheme, drive, backslash, absolute or parent parts."""
    if not isinstance(sc, str) or not sc or ":" in sc or "\\" in sc or sc.startswith("/"):
        return False
    if ".." in Path(sc).parts or "\x00" in sc:
        return False
    return sc.lower().endswith(IMAGE_EXTS)


def _persona_problems(p) -> list[str]:
    if not isinstance(p, dict):
        return ["persona must be an object"]
    out = []
    if not isinstance(p.get("persona_id"), str):
        out.append("persona.persona_id must be a string")
    for k in PERSONA_STR:
        if k in p and not isinstance(p[k], str):
            out.append(f"persona.{k} must be a string")
    for k in PERSONA_UNIT:
        if k in p and not _unit(p[k]):
            out.append(f"persona.{k} must be a number in 0..1")
    if "big_five" in p:
        b = p["big_five"]
        if not isinstance(b, dict):
            out.append("persona.big_five must be an object")
        else:
            for t in TRAITS:
                if t in b and not _unit(b[t]):
                    out.append(f"persona.big_five.{t} must be a number in 0..1")
    if "goal" in p and not isinstance(p["goal"], str):
        out.append("persona.goal must be a string")
    if p.get("budget") is not None and not _num(p["budget"]):
        out.append("persona.budget must be a number or null")
    return out


def _step_problems(i: int, s) -> list[str]:
    w = f"steps[{i}]"
    if not isinstance(s, dict):
        return [f"{w} must be an object"]
    out = []
    if s.get("step") != i or not _int(s.get("step")):
        out.append(f"{w}.step must equal its index {i}")
    if not isinstance(s.get("section"), str):
        out.append(f"{w}.section must be a string")
    if "obs_hash" in s and not isinstance(s["obs_hash"], str):
        out.append(f"{w}.obs_hash must be a string")
    if "url" in s and not isinstance(s["url"], str):
        out.append(f"{w}.url must be a string")
    if "latency_ms" in s and not (_int(s["latency_ms"]) and s["latency_ms"] >= 0):
        out.append(f"{w}.latency_ms must be an int >= 0")
    if "usage" in s:
        u = s["usage"]
        if not isinstance(u, dict):
            out.append(f"{w}.usage must be an object")
        else:
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                if not (_int(u.get(k)) and u[k] >= 0):
                    out.append(f"{w}.usage.{k} must be an int >= 0")
    # state
    st = s.get("state")
    if not isinstance(st, dict):
        out.append(f"{w}.state must be an object")
    else:
        if st.get("stage") not in STAGES:
            out.append(f"{w}.state.stage must be one of {'|'.join(STAGES)}")
        if not isinstance(st.get("intention"), str):
            out.append(f"{w}.state.intention must be a string")
        d = st.get("doubts")
        if not (isinstance(d, list) and all(isinstance(x, str) for x in d)):
            out.append(f"{w}.state.doubts must be a list of strings")
        bs = st.get("beliefs")
        if not isinstance(bs, list):
            out.append(f"{w}.state.beliefs must be a list")
        else:
            for j, b in enumerate(bs):
                if not isinstance(b, dict):
                    out.append(f"{w}.state.beliefs[{j}] must be an object")
                    continue
                for k in ("object", "attribute", "judgement", "evidence"):
                    if not isinstance(b.get(k), str):
                        out.append(f"{w}.state.beliefs[{j}].{k} must be a string")
                if not _unit(b.get("confidence")):
                    out.append(f"{w}.state.beliefs[{j}].confidence must be a number in 0..1")
    # action
    a = s.get("action")
    if not isinstance(a, dict):
        out.append(f"{w}.action must be an object")
        return out
    t = a.get("type")
    if t not in ACTION_TYPES:
        out.append(f"{w}.action.type must be one of {'|'.join(ACTION_TYPES)}")
    if t in ("click", "select_option", "set_quantity") and not isinstance(a.get("id"), str):
        out.append(f"{w}.action.id is required for {t}")
    if t == "scroll_to" and not isinstance(a.get("section"), str):
        out.append(f"{w}.action.section is required for scroll_to")
    if t == "search" and not isinstance(a.get("text"), str):
        out.append(f"{w}.action.text is required for search")
    for k in ("id", "section", "text"):
        if k in a and not isinstance(a[k], str):
            out.append(f"{w}.action.{k} must be a string")
    if t == "select_option" and "value" not in a:
        out.append(f"{w}.action.value is required for select_option")
    if t == "set_quantity" and not (_int(a.get("n")) and a["n"] >= 1):
        out.append(f"{w}.action.n must be an int >= 1 for set_quantity")
    if "target" in a:
        g = a["target"]
        if not isinstance(g, dict):
            out.append(f"{w}.action.target must be an object")
        else:
            for k in ("id", "role", "text"):
                if k in g and not isinstance(g[k], str):
                    out.append(f"{w}.action.target.{k} must be a string")
            if isinstance(g.get("id"), str) and isinstance(a.get("id"), str) and g["id"] != a["id"]:
                out.append(f"{w}.action.target.id must equal action.id")
    return out


def check_session(rec: dict) -> list[str]:
    """Problems with one session record; [] means valid."""
    if not isinstance(rec, dict):
        return ["record must be an object"]
    out = []
    if not isinstance(rec.get("schema_version"), str):
        out.append("schema_version must be a string")
    for k in ("session_id", "store", "page_version", "page_hash"):
        if not isinstance(rec.get(k), str):
            out.append(f"{k} must be a string")
    if not _int(rec.get("seed")):
        out.append("seed must be an int")
    for k in ("crowd_id", "model", "edit"):
        if rec.get(k) is not None and not isinstance(rec[k], str):
            out.append(f"{k} must be a string or null")
    out += _persona_problems(rec.get("persona"))
    steps = rec.get("steps")
    if not isinstance(steps, list) or not steps:
        out.append("steps must be a non-empty array")
        steps = []
    for i, s in enumerate(steps):
        out += _step_problems(i, s)
    k = rec.get("first_exposure_step")
    if k is not None and not (_int(k) and steps and 0 <= k < len(steps)):
        out.append("first_exposure_step must be null or an int with 0 <= k < len(steps)")
    o = rec.get("outcome")
    if not isinstance(o, dict):
        out.append("outcome must be an object")
    else:
        if o.get("type") not in OUTCOME_TYPES:
            out.append(f"outcome.type must be one of {'|'.join(OUTCOME_TYPES)}")
        if steps:
            if o.get("step") != len(steps) - 1 or not _int(o.get("step")):
                out.append(f"outcome.step must equal len(steps)-1 ({len(steps) - 1})")
            last = steps[-1] if isinstance(steps[-1], dict) else {}
            if o.get("section") != last.get("section"):
                out.append("outcome.section must equal the last step's section")
            if o.get("type") == "leave":
                la = last.get("action")
                if not (isinstance(la, dict) and la.get("type") == "leave"):
                    out.append("outcome.type is leave but the last action is not leave")
    return out


def _page_problems(v: str, pg) -> list[str]:
    w = f"page {v}"
    if not isinstance(pg, dict):
        return [f"{w}: must be an object"]
    out = []
    if not isinstance(pg.get("page_hash"), str):
        out.append(f"{w}: page_hash must be a string")
    if pg.get("edit") is not None and not isinstance(pg["edit"], str):
        out.append(f"{w}: edit must be a string or null")
    height = pg.get("height")
    if not (_num(height) and height > 0):
        out.append(f"{w}: height must be a number > 0")
        height = None
    width = pg.get("width", 1280)
    if not (_num(width) and width > 0):
        out.append(f"{w}: width must be a number > 0")
        width = 1280
    c = pg.get("changed_ids")
    if not (isinstance(c, list) and all(isinstance(x, str) for x in c)):
        out.append(f"{w}: changed_ids must be a list of strings")
    if "screenshot" in pg:
        sc = pg["screenshot"]
        if not _safe_screenshot(sc):
            out.append(f"{w}: screenshot must be a relative path to an image file inside the data folder")
    secs = pg.get("sections")
    if not isinstance(secs, list) or not secs:
        out.append(f"{w}: sections must be a non-empty list")
        return out
    names, ids = set(), set()
    # Sections are sorted by y. They may nest (1.3 makes nested containers their own sections), but a section
    # that starts inside another must also end inside it: partial overlaps are errors.
    prev_y, open_ends, max_end = None, [], None
    for i, s in enumerate(secs):
        sw = f"{w} sections[{i}]"
        if not isinstance(s, dict):
            out.append(f"{sw} must be an object")
            continue
        n = s.get("name")
        if not isinstance(n, str):
            out.append(f"{sw}: name must be a string")
        elif n in names:
            out.append(f"{w}: duplicate section name {n!r}")
        else:
            names.add(n)
        y, h = s.get("y"), s.get("height")
        if not (_num(y) and y >= 0):
            out.append(f"{sw}: y must be a number >= 0")
        if not (_num(h) and h > 0):
            out.append(f"{sw}: height must be a number > 0")
        if "x" in s and not _num(s["x"]):
            out.append(f"{sw}: x must be a number")
        if "width" in s and not (_num(s["width"]) and s["width"] > 0):
            out.append(f"{sw}: width must be a number > 0")
        if "label" in s and not isinstance(s["label"], str):
            out.append(f"{sw}: label must be a string")
        if _num(y) and _num(h) and h > 0:
            if prev_y is not None and y < prev_y - EPS:
                out.append(f"{sw}: out of order (y {y} < previous y {prev_y})")
            prev_y = y
            while open_ends and open_ends[-1] <= y + PX_TOL:
                open_ends.pop()
            if open_ends and y + h > open_ends[-1] + PX_TOL:
                out.append(f"{sw}: partially overlaps the section it starts in (ends at {y + h}, "
                           f"enclosing section ends at {open_ends[-1]})")
            open_ends.append(y + h)
            max_end = y + h if max_end is None else max(max_end, y + h)
        els = s.get("elements")
        if not isinstance(els, list):
            out.append(f"{sw}: elements must be a list")
            continue
        for j, e in enumerate(els):
            ew = f"{sw} elements[{j}]"
            if not isinstance(e, dict):
                out.append(f"{ew} must be an object")
                continue
            eid = e.get("id")
            if not isinstance(eid, str):
                out.append(f"{ew}: id must be a string")
            elif eid in ids:
                out.append(f"{w}: duplicate element id {eid!r}")
            else:
                ids.add(eid)
            if not isinstance(e.get("role"), str):
                out.append(f"{ew}: role must be a string")
            if not isinstance(e.get("text"), str):
                out.append(f"{ew}: text must be a string")
            if not isinstance(e.get("changed"), bool):
                out.append(f"{ew}: changed must be a boolean")
            if "box" in e:
                b = e["box"]
                if not (isinstance(b, dict) and all(_num(b.get(k)) for k in ("x", "y", "w", "h"))):
                    out.append(f"{ew}: box must be an object with numeric x, y, w, h")
    if height is not None and max_end is not None and max_end > height + PX_TOL:
        out.append(f"{w}: a section ends at {max_end}, past page height {height}")
    return out


def check_pages(doc: dict) -> list[str]:
    """Problems with a pages.json document; [] means valid."""
    if not isinstance(doc, dict):
        return ["pages.json must be an object"]
    out = []
    if not isinstance(doc.get("schema_version"), str):
        out.append("schema_version must be a string")
    if not isinstance(doc.get("store"), str):
        out.append("store must be a string")
    vp = doc.get("viewport")
    if not (isinstance(vp, dict) and all(_num(vp.get(k)) and vp[k] > 0 for k in ("width", "height"))):
        out.append("viewport must be an object with width and height numbers > 0")
    pages = doc.get("pages")
    if not isinstance(pages, dict) or not pages:
        out.append("pages must be a non-empty object")
        return out
    for v, pg in pages.items():
        out += _page_problems(v, pg)
    return out


def _page_index(pg: dict) -> tuple[set, set]:
    secs, ids = set(), set()
    sections = pg.get("sections")
    for s in sections if isinstance(sections, list) else []:
        if isinstance(s, dict):
            if isinstance(s.get("name"), str):
                secs.add(s["name"])
            els = s.get("elements")
            for e in els if isinstance(els, list) else []:
                if isinstance(e, dict) and isinstance(e.get("id"), str):
                    ids.add(e["id"])
    return secs, ids


def check_bundle(sessions: list[dict], pages: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings) for sessions plus pages, including the cross-file rules."""
    errors: list[str] = [f"pages: {p}" for p in check_pages(pages)]
    warnings: list[str] = []
    pgs = pages.get("pages") if isinstance(pages, dict) else None
    pgs = pgs if isinstance(pgs, dict) else {}
    index = {v: _page_index(pg) for v, pg in pgs.items() if isinstance(pg, dict)}
    seen_ids: set = set()
    by_pair: dict = {}
    for n, rec in enumerate(sessions):
        sid = rec.get("session_id") if isinstance(rec, dict) else None
        tag = f"session {sid}" if isinstance(sid, str) else f"session #{n + 1}"
        errors += [f"{tag}: {p}" for p in check_session(rec)]
        if not isinstance(rec, dict):
            continue
        if isinstance(sid, str):
            if sid in seen_ids:
                errors.append(f"{tag}: duplicate session_id")
            seen_ids.add(sid)
        v = rec.get("page_version")
        pid = (rec.get("persona") or {}).get("persona_id") if isinstance(rec.get("persona"), dict) else None
        if isinstance(v, str) and isinstance(pid, str):
            if (pid, v) in by_pair:
                errors.append(f"{tag}: persona {pid} already has a session on page {v}")
            else:
                by_pair[(pid, v)] = rec
        if not isinstance(v, str):
            continue  # already reported by check_session
        if v not in pgs:
            errors.append(f"{tag}: page_version {v!r} is not in pages.json")
            continue
        if v not in index:
            continue  # the page itself is already reported as invalid
        if rec.get("page_hash") != pgs[v].get("page_hash"):
            errors.append(f"{tag}: page_hash does not match page {v}")
        secs, ids = index[v]
        for i, s in enumerate(rec.get("steps") or []):
            if not isinstance(s, dict):
                continue
            if isinstance(s.get("section"), str) and s["section"] not in secs:
                errors.append(f"{tag}: steps[{i}].section {s['section']!r} is not a section of page {v}")
            a = s.get("action")
            if isinstance(a, dict):
                for label, val in (("action.id", a.get("id")),
                                   ("action.target.id", (a.get("target") or {}).get("id")
                                    if isinstance(a.get("target"), dict) else None)):
                    if isinstance(val, str) and val not in ids:
                        errors.append(f"{tag}: steps[{i}].{label} {val!r} is not an element of page {v}")
    # fork at first exposure (plan 3.2)
    if pgs:
        base = next((v for v, pg in sorted(pgs.items()) if isinstance(pg, dict) and pg.get("edit") is None),
                    sorted(pgs)[0])
        for (pid, v), rec in by_pair.items():
            k = rec.get("first_exposure_step")
            if v == base or not _int(k) or not isinstance(rec.get("steps"), list) or not 0 <= k < len(rec["steps"]):
                continue
            b = by_pair.get((pid, base))
            if b is None:
                continue
            if rec["steps"][:k] != (b.get("steps") if isinstance(b.get("steps"), list) else [])[:k]:
                warnings.append(f"session {rec.get('session_id')}: steps[:{k}] differ from baseline "
                                f"session {b.get('session_id')} (fork at first exposure)")
    return errors, warnings


def load_sessions(path) -> list[dict]:
    """Read a sessions.jsonl file. Blank lines are skipped; a bad line raises ValueError('line N: ...')."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"line {n}: not valid JSON ({e.msg})") from None
            except RecursionError:
                raise ValueError(f"line {n}: JSON nested too deeply") from None
            if not isinstance(rec, dict):
                raise ValueError(f"line {n}: not a JSON object")
            out.append(rec)
    return out


def validate_dir(path) -> tuple[list[str], list[str]]:
    """Validate <path>/sessions.jsonl and <path>/pages.json. A missing file is an error."""
    root = Path(path)
    errors: list[str] = []
    sessions = pages = None
    sp, pp = root / "sessions.jsonl", root / "pages.json"
    if not sp.is_file():
        errors.append(f"missing file: {sp}")
    else:
        try:
            sessions = load_sessions(sp)
        except (ValueError, OSError) as e:
            errors.append(f"sessions.jsonl: {e}")
    if not pp.is_file():
        errors.append(f"missing file: {pp}")
    else:
        try:
            pages = json.loads(pp.read_text(encoding="utf-8"))
        except (ValueError, OSError, RecursionError) as e:
            errors.append(f"pages.json: {e}")
    if sessions is None or pages is None:
        return errors, []
    e, w = check_bundle(sessions, pages)
    pgs = pages.get("pages") if isinstance(pages, dict) else None
    for v, pg in (pgs.items() if isinstance(pgs, dict) else []):
        sc = pg.get("screenshot") if isinstance(pg, dict) else None
        if isinstance(sc, str) and _safe_screenshot(sc):
            f = root / sc
            if not f.is_file():
                w.append(f"page {v}: screenshot file {sc!r} not found in data folder")
            elif not f.resolve().is_relative_to(root.resolve()):
                w.append(f"page {v}: screenshot {sc!r} resolves outside the data folder (symlink)")
    return errors + e, w
