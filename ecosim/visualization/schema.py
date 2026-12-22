"""What the viewer reads, and its checks.

A data folder holds sessions.jsonl and pages.json (plus image files that pages.json names by relative path).
sessions.jsonl is the real session log (docs/logs.md, written only by ecosim.simulation.episode_logger); a record
is valid here exactly when the logger's own validate_record accepts it. pages.json is the viewer's own file: the
layout of the page each version's sessions start on. See docs/viz-handoff.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ecosim.simulation.episode_logger import SCHEMA_VERSION as SESSION_SCHEMA_VERSION
from ecosim.simulation.episode_logger import validate_record

SCHEMA_VERSION = "0.2-draft"  # of pages.json; session records carry SESSION_SCHEMA_VERSION
EPS = 1e-6
PX_TOL = 1.0  # page px: measured layouts round edges (1.3 reader: adjacent sections can share 1 px)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif")


def _safe_screenshot(sc) -> bool:
    """A plain relative image path: no scheme, drive, backslash, absolute or parent parts."""
    if not isinstance(sc, str) or not sc or ":" in sc or "\\" in sc or sc.startswith("/"):
        return False
    if ".." in Path(sc).parts or "\x00" in sc:
        return False
    return sc.lower().endswith(IMAGE_EXTS)


def check_session(rec) -> list[str]:
    """Problems with one session record; [] means valid. The rules are the logger's (docs/logs.md)."""
    return validate_record(rec)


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


def _sans_page_hash(steps: list) -> list:
    return [{k: v for k, v in s.items() if k != "page_hash"} if isinstance(s, dict) else s for s in steps]


def check_bundle(sessions: list[dict], pages: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings) for sessions plus pages, including the cross-file rules.

    pages.json holds one page per version. A session may visit other pages too (each step names its page by
    page_hash); those steps are counted in one warning, since the viewer has no layout to place them on.
    """
    errors: list[str] = [f"pages: {p}" for p in check_pages(pages)]
    warnings: list[str] = []
    pgs = pages.get("pages") if isinstance(pages, dict) else None
    pgs = pgs if isinstance(pgs, dict) else {}
    index = {v: _page_index(pg) for v, pg in pgs.items() if isinstance(pg, dict)}
    seen_ids: set = set()
    by_pair: dict = {}
    off_steps = off_sessions = 0
    for n, rec in enumerate(sessions):
        sid = rec.get("session_id") if isinstance(rec, dict) else None
        tag = f"session {sid}" if isinstance(sid, str) else f"session #{n + 1}"
        problems = check_session(rec)
        errors += [f"{tag}: {p}" for p in problems]
        if not isinstance(rec, dict):
            continue
        if isinstance(sid, str):
            if sid in seen_ids:
                errors.append(f"{tag}: duplicate session_id")
            seen_ids.add(sid)
        if problems:
            continue  # the cross-file rules below assume a well-formed record
        v = rec["page_version"]
        if rec["persona"] is not None:
            by_pair.setdefault((rec["crowd_id"], rec["persona"]["persona_id"], v), rec)
        if v not in pgs:
            errors.append(f"{tag}: page_version {v!r} is not in pages.json")
            continue
        if v not in index:
            continue  # the page itself is already reported as invalid
        secs, ids = index[v]
        here = [s for s in rec["steps"] if s["page_hash"] == pgs[v].get("page_hash")]
        if not here:
            errors.append(f"{tag}: no step is on page {v} of pages.json (page_hash {pgs[v].get('page_hash')!r})")
            continue
        if len(here) < len(rec["steps"]):
            off_steps += len(rec["steps"]) - len(here)
            off_sessions += 1
        for s in here:
            i = s["step"]
            if s["section"] is not None and s["section"] not in secs:
                errors.append(f"{tag}: steps[{i}].section {s['section']!r} is not a section of page {v}")
            t = s["target"]
            if t is not None and t["id"] not in (secs if t["role"] == "section" else ids):
                errors.append(f"{tag}: steps[{i}].target.id {t['id']!r} is not "
                              f"{'a section' if t['role'] == 'section' else 'an element'} of page {v}")
    if off_steps:
        warnings.append(f"{off_steps} step(s) in {off_sessions} session(s) are on pages that are not in pages.json; "
                        f"the page and replay views cannot place them")
    # fork at first exposure (plan 3.2): the steps before it are the baseline's, apart from the page_hash
    base = next((v for v, pg in sorted(pgs.items()) if isinstance(pg, dict) and pg.get("edit") is None), None)
    for (crowd, pid, v), rec in by_pair.items():
        k = rec["first_exposure_step"]
        b = by_pair.get((crowd, pid, base))
        if v == base or b is None:
            continue
        k = len(rec["steps"]) if k is None else k
        if _sans_page_hash(rec["steps"][:k]) != _sans_page_hash(b["steps"][:k]):
            warnings.append(f"session {rec['session_id']}: steps[:{k}] differ from baseline "
                            f"session {b['session_id']} (fork at first exposure)")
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
